"""Neural policies for UAV-assisted WSN joint clustering and trajectory optimization (v3).

Upgrades in v3:
  - 16-dimensional scale-aware node features incorporating heterogeneous traffic demand
    (B_i / B_max) and normalized residual sensor battery (E_i^res).
  - Native mid-mission online replanning support (init_uav_pos, init_uncovered, init_selected)
    in both AeroGraphPolicy and Seq2SeqPointerPolicy.
  - Fair 9-feature-per-node FixedMLPDQN with structured pruning (50% / 70% / 90%).
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import EnvConfig, Instance, UAVWSNEnv


# =============================================================================
# Vectorized batch preparation & exact physics evaluator
# =============================================================================

def collate_instances(instances: list[Instance], cfg: EnvConfig, device: torch.device) -> dict:
    """Pack a list of same-N instances into batched tensors."""
    if not instances or not len(instances[0].pos):
        raise ValueError("a non-empty batch of sensor layouts is required")
    if not np.isfinite(cfg.g2g_range) or cfg.g2g_range <= 0:
        raise ValueError("positive finite radio range required")
    N = len(instances[0].pos)
    pos = np.stack([inst.pos for inst in instances], axis=0).astype(np.float32)               # (B, N, 2)
    alive = np.stack([inst.alive for inst in instances], axis=0)                              # (B, N) bool
    depot = np.stack([inst.depot for inst in instances], axis=0).astype(np.float32)           # (B, 2)
    data_norm = np.stack([inst.data / cfg.data_max_bits for inst in instances], axis=0).astype(np.float32)  # (B, N)
    res_e = np.stack([inst.res_energy for inst in instances], axis=0).astype(np.float32)      # (B, N)

    pos_t = torch.from_numpy(pos).to(device)
    alive_t = torch.from_numpy(alive).to(device)
    depot_t = torch.from_numpy(depot).to(device)
    data_t = torch.from_numpy(data_norm).to(device)
    res_e_t = torch.from_numpy(res_e).to(device)

    diff = pos_t[:, :, None, :] - pos_t[:, None, :, :]
    dmat = torch.linalg.norm(diff, dim=-1)  # (B, N, N)
    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
    alive_pair = alive_t[:, :, None] & alive_t[:, None, :]
    # Match the simulator even for links near the radius. Casting positions
    # before the threshold test can give a decoder a false coverage edge.
    coords = np.stack([inst.pos for inst in instances]).astype(np.float64, copy=False)
    links = np.linalg.norm(coords[:, :, None] - coords[:, None, :], axis=-1) <= cfg.g2g_range + 1e-9
    cov_mat = torch.from_numpy(links).to(device) & alive_pair  # includes self
    adj_g2g = cov_mat & (~eye)                                        # excludes self
    edge_w = torch.exp(-dmat / cfg.g2g_range) * adj_g2g.float()       # distance-aware G2G weights

    return {
        "pos": pos_t,
        "alive": alive_t,
        "depot": depot_t,
        "data_norm": data_t,
        "res_energy": res_e_t,
        "dmat": dmat,
        "cov_mat": cov_mat,
        "adj_g2g": adj_g2g,
        "edge_w": edge_w,
    }


def evaluate_batch_costs(
    instances: list[Instance],
    orders: list[list[int]],
    env: UAVWSNEnv,
) -> tuple[np.ndarray, list[dict]]:
    """Compute exact weighted_energy_J for a batch using UAVWSNEnv."""
    metrics = [env.evaluate(inst, ord_i) for inst, ord_i in zip(instances, orders)]
    costs = np.array([m["weighted_energy_J"] for m in metrics], dtype=np.float32)
    return costs, metrics


def build_dynamic_features(
    batch: dict,
    cfg: EnvConfig,
    uav_pos: torch.Tensor,      # (B, 2)
    uncovered: torch.Tensor,    # (B, N) bool
    selected: torch.Tensor,     # (B, N) bool
    use_scale_feats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build dynamic node features (B,N,16), UAV features (B,6), A2G edge features (B,N,3),
    and candidate mask (B,N) bool."""
    pos = batch["pos"]
    alive = batch["alive"]
    depot = batch["depot"]
    data_norm = batch["data_norm"]
    res_energy = batch["res_energy"]
    dmat = batch["dmat"]
    cov_mat = batch["cov_mat"]
    adj_g2g = batch["adj_g2g"]
    area = float(cfg.area)
    B, N, _ = pos.shape

    pos_n = pos / area
    uav_n = uav_pos / area
    depot_n = depot / area

    rel_uav = pos_n - uav_n[:, None, :]                                      # (B, N, 2)
    dist_uav = torch.linalg.norm(rel_uav, dim=-1)                            # (B, N)
    dist_depot = torch.linalg.norm(pos_n - depot_n[:, None, :], dim=-1)      # (B, N)

    # Coverage gain for each node over currently uncovered sensors
    uncov_cov = cov_mat & uncovered[:, None, :]                              # (B, N, N)
    gains = uncov_cov.sum(dim=2).float()                                     # (B, N)
    rem_uncov = uncovered.sum(dim=1, keepdim=True).float().clamp(min=1.0)    # (B, 1)
    max_gain = gains.max(dim=1, keepdim=True).values.clamp(min=1.0)          # (B, 1)

    cov_gain_norm = gains / max_gain                                         # (B, N) in [0, 1]
    cov_gain_frac_rem = gains / rem_uncov                                    # (B, N) in [0, 1]

    # Mean G2G distance from node i to its currently uncovered neighbors (cluster compactness)
    sum_g2g_d = ((dmat / cfg.g2g_range) * uncov_cov.float()).sum(dim=2)
    mean_g2g_d = sum_g2g_d / gains.clamp(min=1.0)                            # (B, N) in [0, 1]

    # Scale-aware features
    n_alive = alive.sum(dim=1, keepdim=True).float().clamp(min=1.0)          # (B, 1)
    deg = adj_g2g.sum(dim=2).float()                                         # (B, N)
    if use_scale_feats:
        density = deg / n_alive                                              # (B, N)
        logn = torch.log(n_alive.clamp(min=2.0)) / math.log(200.0)           # (B, 1)
        logn_node = logn.expand(B, N)
        gain_rem_feat = cov_gain_frac_rem
    else:
        density = torch.zeros_like(deg)
        logn = torch.zeros_like(n_alive)
        logn_node = torch.zeros((B, N), device=pos.device)
        gain_rem_feat = gains / 10.0

    node_feats = torch.stack([
        pos_n[:, :, 0],
        pos_n[:, :, 1],
        rel_uav[:, :, 0],
        rel_uav[:, :, 1],
        dist_uav,
        dist_depot,
        alive.float(),
        uncovered.float(),
        selected.float(),
        cov_gain_norm,
        gain_rem_feat,
        mean_g2g_d,
        density,
        logn_node,
        data_norm,
        res_energy,
    ], dim=-1)  # (B, N, 16)

    uav_dist_depot = torch.linalg.norm(uav_n - depot_n, dim=-1, keepdim=True)
    uncov_frac = uncovered.sum(dim=1, keepdim=True).float() / n_alive
    ch_frac = selected.sum(dim=1, keepdim=True).float() / n_alive
    uav_feats = torch.cat([
        uav_n,
        uav_dist_depot,
        uncov_frac,
        ch_frac,
        logn,
    ], dim=-1)  # (B, 6)

    # A2G edge features: [dx, dy, dist_uav]
    a2g_edge_feats = torch.stack([rel_uav[:, :, 0], rel_uav[:, :, 1], dist_uav], dim=-1)  # (B, N, 3)

    candidates = alive & (~selected) & (gains > 0.5)
    return node_feats, uav_feats, a2g_edge_feats, candidates


# =============================================================================
# 1. AeroGraph: Air-Ground Heterogeneous GNN Pointer Policy
# =============================================================================

# M is a weighted mean on ground links or an arithmetic mean in a
# global pool. The columns are ground, aircraft update and pointer readout.
# The codes preserve the original "mean" and "sum" configurations.
POOLING = {
    "mean": "MMM", "g2g_sum": "SMM",
    "uav_sum": "MSM", "g2g_uav_sum": "SSM",
    "pointer_sum": "MMS", "g2g_pointer_sum": "SMS",
    "context_sum": "MSS", "sum": "SSS",
}


class HeteroAirGroundLayer(nn.Module):
    """One heterogeneous message-passing layer over G2G and A2G edges."""

    def __init__(self, dim: int, use_g2g: bool = True, agg: str = "mean"):
        super().__init__()
        self.use_g2g = use_g2g
        self.agg = agg
        self.self_lin = nn.Linear(dim, dim)
        if use_g2g:
            self.g2g_lin = nn.Linear(dim, dim)
        self.a2g_uav_lin = nn.Linear(dim, dim)
        self.a2g_edge_lin = nn.Linear(3, dim)
        self.node_norm = nn.LayerNorm(dim)

        self.uav_self_lin = nn.Linear(dim, dim)
        self.uav_ctx_lin = nn.Linear(dim, dim)
        self.uav_norm = nn.LayerNorm(dim)

    def forward(
        self,
        h: torch.Tensor,              # (B, N, D)
        u: torch.Tensor,              # (B, D)
        edge_w: torch.Tensor,         # (B, N, N)
        a2g_edge: torch.Tensor,       # (B, N, 3)
        uncovered: torch.Tensor,      # (B, N) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.self_lin(h)
        if self.use_g2g:
            msg = torch.bmm(edge_w, self.g2g_lin(h))
            if POOLING[self.agg][0] == "M":
                denom = edge_w.sum(dim=2, keepdim=True).clamp(min=1e-6)
                msg = msg / denom
            out = out + msg

        out = out + self.a2g_uav_lin(u).unsqueeze(1) + self.a2g_edge_lin(a2g_edge)
        h_new = self.node_norm(h + F.gelu(out))

        mask = uncovered.float().unsqueeze(-1)  # (B, N, 1)
        if POOLING[self.agg][1] == "M":
            ctx = (h_new * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            ctx = (h_new * mask).sum(dim=1)
        u_new = self.uav_norm(u + F.gelu(self.uav_self_lin(u) + self.uav_ctx_lin(ctx)))
        return h_new, u_new


class AeroGraphPolicy(nn.Module):
    """Unified autoregressive Air-Ground Heterogeneous GNN Pointer Policy."""

    NODE_DIM = 16
    UAV_DIM = 6

    def __init__(
        self,
        dim: int = 64,
        layers: int = 2,
        use_g2g: bool = True,
        agg: str = "mean",
        use_scale_feats: bool = True,
        clip_logit: float = 10.0,
    ):
        super().__init__()
        self.dim = dim
        self.use_g2g = use_g2g
        # The local G2G denominator and the two global context denominators
        # can be varied independently. Legacy "sum" changes all three.
        if agg not in POOLING:
            raise ValueError(f"unknown aggregation: {agg}")
        self.agg = agg
        self.use_scale_feats = use_scale_feats
        self.clip_logit = clip_logit

        self.node_in = nn.Linear(self.NODE_DIM, dim)
        self.uav_in = nn.Linear(self.UAV_DIM, dim)
        self.layers = nn.ModuleList([
            HeteroAirGroundLayer(dim, use_g2g=use_g2g, agg=agg)
            for _ in range(layers)
        ])
        self.ptr_q = nn.Linear(2 * dim, dim)
        self.ptr_k = nn.Linear(dim, dim)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def step_logits(
        self,
        node_feats: torch.Tensor,
        uav_feats: torch.Tensor,
        a2g_edge: torch.Tensor,
        edge_w: torch.Tensor,
        uncovered: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        h = F.gelu(self.node_in(node_feats))
        u = F.gelu(self.uav_in(uav_feats))
        for layer in self.layers:
            h, u = layer(h, u, edge_w, a2g_edge, uncovered)

        mask = uncovered.float().unsqueeze(-1)
        if POOLING[self.agg][2] == "M":
            ctx = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            ctx = (h * mask).sum(dim=1)
        q = self.ptr_q(torch.cat([u, ctx], dim=-1))                 # (B, D)
        k = self.ptr_k(h)                                           # (B, N, D)
        raw = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.dim)
        logits = self.clip_logit * torch.tanh(raw)
        logits = logits.masked_fill(~candidates, -1e9)
        return logits

    def rollout_batch(
        self,
        batch: dict,
        cfg: EnvConfig,
        greedy: bool = False,
        init_uav_pos: torch.Tensor | None = None,
        init_uncovered: torch.Tensor | None = None,
        init_selected: torch.Tensor | None = None,
    ) -> tuple[list[list[int]], torch.Tensor, torch.Tensor]:
        """Autoregressively construct CH visiting sequences (supports mid-mission online replanning)."""
        pos = batch["pos"]
        alive = batch["alive"]
        depot = batch["depot"]
        cov_mat = batch["cov_mat"]
        edge_w = batch["edge_w"]
        B, N, _ = pos.shape
        device = pos.device

        uncovered = alive.clone() if init_uncovered is None else (init_uncovered & alive).clone()
        selected = torch.zeros((B, N), dtype=torch.bool, device=device) if init_selected is None else init_selected.clone()
        uav_pos = depot.clone() if init_uav_pos is None else init_uav_pos.clone()
        orders: list[list[int]] = [[] for _ in range(B)]

        logp_sum = torch.zeros(B, device=device)
        ent_sum = torch.zeros(B, device=device)
        step_cnt = torch.zeros(B, device=device)

        for _ in range(N):
            done = ~uncovered.any(dim=1)
            if done.all():
                break

            node_feats, uav_feats, a2g_edge, cands = build_dynamic_features(
                batch, cfg, uav_pos, uncovered, selected,
                use_scale_feats=self.use_scale_feats,
            )
            no_cand = ~cands.any(dim=1)
            done = done | no_cand
            safe_cands = cands.clone()
            if done.any():
                safe_cands[done, 0] = True

            logits = self.step_logits(node_feats, uav_feats, a2g_edge, edge_w, uncovered, safe_cands)
            dist = torch.distributions.Categorical(logits=logits)
            if greedy:
                actions = torch.argmax(logits, dim=-1)
            else:
                actions = dist.sample()
                active = (~done).float()
                logp_sum = logp_sum + dist.log_prob(actions) * active
                ent_sum = ent_sum + dist.entropy() * active
                step_cnt = step_cnt + active

            active_idx = torch.where(~done)[0]
            for b in active_idx.tolist():
                a = int(actions[b].item())
                orders[b].append(a)
                selected[b, a] = True
                uncovered[b] = uncovered[b] & (~cov_mat[b, a])
                uav_pos[b] = pos[b, a]

        mean_ent = ent_sum / step_cnt.clamp(min=1.0)
        return orders, logp_sum, mean_ent


# =============================================================================
# 2. Seq2Seq-RL Baseline (Zhu et al., IEEE IoT-J 2021 style: no explicit G2G graph)
# =============================================================================

class Seq2SeqPointerPolicy(nn.Module):
    """Sequence-to-sequence Transformer/Self-Attention Pointer Policy without G2G adjacency."""

    NODE_DIM = 16
    UAV_DIM = 6

    def __init__(self, dim: int = 64, layers: int = 2, heads: int = 4, clip_logit: float = 10.0):
        super().__init__()
        self.dim = dim
        self.clip_logit = clip_logit
        self.node_in = nn.Linear(self.NODE_DIM, dim)
        self.uav_in = nn.Linear(self.UAV_DIM, dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.ptr_q = nn.Linear(2 * dim, dim)
        self.ptr_k = nn.Linear(dim, dim)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def step_logits(
        self,
        node_feats: torch.Tensor,
        uav_feats: torch.Tensor,
        alive: torch.Tensor,
        uncovered: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        # Remove G2G-graph features (mean_g2g_d, density) while retaining heterogeneous data & residual battery
        nf = node_feats.clone()
        nf[:, :, 11] = 0.0
        nf[:, :, 12] = 0.0
        h = F.gelu(self.node_in(nf))
        u = F.gelu(self.uav_in(uav_feats))
        seq = torch.cat([u.unsqueeze(1), h], dim=1)  # (B, 1+N, D)
        key_pad = torch.cat([
            torch.zeros((alive.size(0), 1), dtype=torch.bool, device=alive.device),
            ~alive,
        ], dim=1)
        out = self.encoder(seq, src_key_padding_mask=key_pad)
        u_out = out[:, 0, :]
        h_out = out[:, 1:, :]
        mask = uncovered.float().unsqueeze(-1)
        ctx = (h_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        q = self.ptr_q(torch.cat([u_out, ctx], dim=-1))
        k = self.ptr_k(h_out)
        raw = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.dim)
        logits = self.clip_logit * torch.tanh(raw)
        logits = logits.masked_fill(~candidates, -1e9)
        return logits

    def rollout_batch(
        self,
        batch: dict,
        cfg: EnvConfig,
        greedy: bool = False,
        init_uav_pos: torch.Tensor | None = None,
        init_uncovered: torch.Tensor | None = None,
        init_selected: torch.Tensor | None = None,
    ) -> tuple[list[list[int]], torch.Tensor, torch.Tensor]:
        pos = batch["pos"]
        alive = batch["alive"]
        depot = batch["depot"]
        cov_mat = batch["cov_mat"]
        B, N, _ = pos.shape
        device = pos.device

        uncovered = alive.clone() if init_uncovered is None else (init_uncovered & alive).clone()
        selected = torch.zeros((B, N), dtype=torch.bool, device=device) if init_selected is None else init_selected.clone()
        uav_pos = depot.clone() if init_uav_pos is None else init_uav_pos.clone()
        orders: list[list[int]] = [[] for _ in range(B)]

        logp_sum = torch.zeros(B, device=device)
        ent_sum = torch.zeros(B, device=device)
        step_cnt = torch.zeros(B, device=device)

        for _ in range(N):
            done = ~uncovered.any(dim=1)
            if done.all():
                break
            node_feats, uav_feats, _, cands = build_dynamic_features(
                batch, cfg, uav_pos, uncovered, selected, use_scale_feats=True
            )
            no_cand = ~cands.any(dim=1)
            done = done | no_cand
            safe_cands = cands.clone()
            if done.any():
                safe_cands[done, 0] = True

            logits = self.step_logits(node_feats, uav_feats, alive, uncovered, safe_cands)
            dist = torch.distributions.Categorical(logits=logits)
            if greedy:
                actions = torch.argmax(logits, dim=-1)
            else:
                actions = dist.sample()
                active = (~done).float()
                logp_sum = logp_sum + dist.log_prob(actions) * active
                ent_sum = ent_sum + dist.entropy() * active
                step_cnt = step_cnt + active

            active_idx = torch.where(~done)[0]
            for b in active_idx.tolist():
                a = int(actions[b].item())
                orders[b].append(a)
                selected[b, a] = True
                uncovered[b] = uncovered[b] & (~cov_mat[b, a])
                uav_pos[b] = pos[b, a]

        mean_ent = ent_sum / step_cnt.clamp(min=1.0)
        return orders, logp_sum, mean_ent


# =============================================================================
# 3. Fixed-dim MLP-DQN + Forward-Activation Structured Pruning (Chu & Xiao 2026)
# =============================================================================

class FixedMLPDQN(nn.Module):
    """Fixed-dimension MLP Q-network for N_fix sensors.

    Input: flattened sensor features (N_fix * 9) + UAV position (2) = N_fix * 9 + 2.
    Output: Q-values over N_fix candidate CH actions.
    """

    FEAT_PER_NODE = 9

    def __init__(self, n_fix: int = 50, h1: int = 256, h2: int = 256):
        super().__init__()
        self.n_fix = n_fix
        in_dim = n_fix * self.FEAT_PER_NODE + 2
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, n_fix)

    def forward(self, x: torch.Tensor, return_acts: bool = False):
        a1 = F.relu(self.fc1(x))
        a2 = F.relu(self.fc2(a1))
        q = self.fc3(a2)
        if return_acts:
            return q, a1, a2
        return q

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def mlp_state_vector(
    inst: Instance,
    cfg: EnvConfig,
    uav_pos: np.ndarray,
    uncovered: np.ndarray,
    selected: np.ndarray,
    cov_mat: np.ndarray,
    n_fix: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Build fixed-size state vector (padded with zeros if N < n_fix; truncated if N > n_fix)."""
    n = len(inst.pos)
    m = min(n, n_fix)
    area = float(cfg.area)
    feats = np.zeros((n_fix, FixedMLPDQN.FEAT_PER_NODE), dtype=np.float32)
    cands = np.zeros(n_fix, dtype=bool)

    gains = (cov_mat[:m, :m] & uncovered[None, :m]).sum(axis=1).astype(np.float32)
    max_g = max(1.0, float(gains.max())) if m > 0 else 1.0
    dist_uav = np.linalg.norm(inst.pos[:m] - uav_pos[None, :], axis=-1) / area

    feats[:m, 0] = inst.pos[:m, 0] / area
    feats[:m, 1] = inst.pos[:m, 1] / area
    feats[:m, 2] = dist_uav
    feats[:m, 3] = inst.alive[:m].astype(np.float32)
    feats[:m, 4] = uncovered[:m].astype(np.float32)
    feats[:m, 5] = selected[:m].astype(np.float32)
    feats[:m, 6] = gains / max_g
    feats[:m, 7] = (inst.data[:m] / cfg.data_max_bits).astype(np.float32)
    feats[:m, 8] = inst.res_energy[:m].astype(np.float32)

    cands[:m] = inst.alive[:m] & (~selected[:m]) & (gains > 0.5)
    uav_v = (uav_pos / area).astype(np.float32)
    state = np.concatenate([feats.reshape(-1), uav_v], axis=0)
    return state, cands


def prune_mlp_dqn(
    model: FixedMLPDQN,
    calib_states: torch.Tensor,
    prune_ratio: float,
) -> FixedMLPDQN:
    """Forward-activation-based structured pruning (physically removes neurons)."""
    model.eval()
    with torch.no_grad():
        _, a1, a2 = model(calib_states, return_acts=True)
        imp1 = a1.abs().mean(dim=0)
        imp2 = a2.abs().mean(dim=0)

    k1 = max(8, int(round(model.fc1.out_features * (1.0 - prune_ratio))))
    k2 = max(8, int(round(model.fc2.out_features * (1.0 - prune_ratio))))
    idx1 = torch.topk(imp1, k1, sorted=True).indices.sort().values
    idx2 = torch.topk(imp2, k2, sorted=True).indices.sort().values

    pruned = FixedMLPDQN(n_fix=model.n_fix, h1=k1, h2=k2)
    with torch.no_grad():
        pruned.fc1.weight.copy_(model.fc1.weight[idx1, :])
        pruned.fc1.bias.copy_(model.fc1.bias[idx1])
        pruned.fc2.weight.copy_(model.fc2.weight[idx2, :][:, idx1])
        pruned.fc2.bias.copy_(model.fc2.bias[idx2])
        pruned.fc3.weight.copy_(model.fc3.weight[:, idx2])
        pruned.fc3.bias.copy_(model.fc3.bias)
    return pruned


def evaluate_mlp_dqn_instance(
    model: FixedMLPDQN,
    inst: Instance,
    env: UAVWSNEnv,
    device: torch.device,
) -> dict:
    """Run FixedMLPDQN greedily on one instance (only covers first n_fix nodes if N > n_fix)."""
    cfg = env.cfg
    n = len(inst.pos)
    dmat = np.linalg.norm(inst.pos[:, None, :] - inst.pos[None, :, :], axis=-1)
    cov_mat = (dmat <= cfg.g2g_range + 1e-9) & inst.alive[:, None] & inst.alive[None, :]

    uncovered = inst.alive.copy()
    selected = np.zeros(n, dtype=bool)
    uav_pos = inst.depot.copy()
    order: list[int] = []

    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for _ in range(min(n, model.n_fix)):
            if not uncovered[:min(n, model.n_fix)].any():
                break
            st, cands = mlp_state_vector(inst, cfg, uav_pos, uncovered, selected, cov_mat, model.n_fix)
            if not cands.any():
                break
            q = model(torch.from_numpy(st).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
            q[~cands] = -1e9
            a = int(np.argmax(q))
            order.append(a)
            selected[a] = True
            uncovered[cov_mat[a]] = False
            uav_pos = inst.pos[a]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    m = env.evaluate(inst, order)
    m["order"] = order
    m["time_ms"] = dt_ms
    return m


# =============================================================================
# 4. GAT-DRL Baseline (2024-style Multi-Head Graph Attention Policy, e.g. GADRL)
# =============================================================================

class GATAirGroundLayer(nn.Module):
    """Multi-head Graph Attention layer over G2G links + A2G UAV context."""

    def __init__(self, dim: int = 64, heads: int = 4, negative_slope: float = 0.2):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.negative_slope = negative_slope

        self.w_lin = nn.Linear(dim, dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(1, heads, 1, self.head_dim))
        self.a_dst = nn.Parameter(torch.empty(1, heads, 1, self.head_dim))
        self.a_edge = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

        self.out_proj = nn.Linear(dim, dim)
        self.a2g_uav_lin = nn.Linear(dim, dim)
        self.a2g_edge_lin = nn.Linear(3, dim)
        self.node_norm = nn.LayerNorm(dim)

        self.uav_self_lin = nn.Linear(dim, dim)
        self.uav_ctx_lin = nn.Linear(dim, dim)
        self.uav_norm = nn.LayerNorm(dim)

    def forward(
        self,
        h: torch.Tensor,              # (B, N, D)
        u: torch.Tensor,              # (B, D)
        adj_g2g: torch.Tensor,        # (B, N, N) bool (no self-loop)
        edge_w: torch.Tensor,         # (B, N, N) float
        a2g_edge: torch.Tensor,       # (B, N, 3)
        uncovered: torch.Tensor,      # (B, N) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h.shape
        H, d_h = self.heads, self.head_dim
        wh = self.w_lin(h).view(B, N, H, d_h).transpose(1, 2)  # (B, H, N, d_h)

        e_src = (wh * self.a_src).sum(dim=-1)                  # (B, H, N)
        e_dst = (wh * self.a_dst).sum(dim=-1)                  # (B, H, N)
        e = e_src.unsqueeze(-1) + e_dst.unsqueeze(-2) + self.a_edge * edge_w.unsqueeze(1)
        e = F.leaky_relu(e, negative_slope=self.negative_slope)

        eye = torch.eye(N, dtype=torch.bool, device=h.device).unsqueeze(0)
        mask = (adj_g2g | eye).unsqueeze(1)                    # (B, 1, N, N)
        e = e.masked_fill(~mask, -1e9)
        attn = torch.softmax(e, dim=-1)                        # (B, H, N, N)

        agg = torch.matmul(attn, wh)                           # (B, H, N, d_h)
        agg = agg.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(agg) + self.a2g_uav_lin(u).unsqueeze(1) + self.a2g_edge_lin(a2g_edge)
        h_new = self.node_norm(h + F.gelu(out))

        um = uncovered.float().unsqueeze(-1)
        ctx = (h_new * um).sum(dim=1) / um.sum(dim=1).clamp(min=1.0)
        u_new = self.uav_norm(u + F.gelu(self.uav_self_lin(u) + self.uav_ctx_lin(ctx)))
        return h_new, u_new


class GATDRLPolicy(nn.Module):
    """2024-style 2-layer, 4-head Graph Attention Network Pointer Policy over G2G+A2G."""

    NODE_DIM = 16
    UAV_DIM = 6

    def __init__(self, dim: int = 64, layers: int = 2, heads: int = 4, clip_logit: float = 10.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.use_scale_feats = True
        self.clip_logit = clip_logit

        self.node_in = nn.Linear(self.NODE_DIM, dim)
        self.uav_in = nn.Linear(self.UAV_DIM, dim)
        self.layers = nn.ModuleList([
            GATAirGroundLayer(dim=dim, heads=heads)
            for _ in range(layers)
        ])
        self.ptr_q = nn.Linear(2 * dim, dim)
        self.ptr_k = nn.Linear(dim, dim)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def step_logits(
        self,
        node_feats: torch.Tensor,
        uav_feats: torch.Tensor,
        a2g_edge: torch.Tensor,
        adj_g2g: torch.Tensor,
        edge_w: torch.Tensor,
        uncovered: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        h = F.gelu(self.node_in(node_feats))
        u = F.gelu(self.uav_in(uav_feats))
        for layer in self.layers:
            h, u = layer(h, u, adj_g2g, edge_w, a2g_edge, uncovered)

        mask = uncovered.float().unsqueeze(-1)
        ctx = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        q = self.ptr_q(torch.cat([u, ctx], dim=-1))
        k = self.ptr_k(h)
        raw = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.dim)
        logits = self.clip_logit * torch.tanh(raw)
        logits = logits.masked_fill(~candidates, -1e9)
        return logits

    def rollout_batch(
        self,
        batch: dict,
        cfg: EnvConfig,
        greedy: bool = False,
        init_uav_pos: torch.Tensor | None = None,
        init_uncovered: torch.Tensor | None = None,
        init_selected: torch.Tensor | None = None,
    ) -> tuple[list[list[int]], torch.Tensor, torch.Tensor]:
        pos = batch["pos"]
        alive = batch["alive"]
        depot = batch["depot"]
        cov_mat = batch["cov_mat"]
        adj_g2g = batch["adj_g2g"]
        edge_w = batch["edge_w"]
        B, N, _ = pos.shape
        device = pos.device

        uncovered = alive.clone() if init_uncovered is None else (init_uncovered & alive).clone()
        selected = torch.zeros((B, N), dtype=torch.bool, device=device) if init_selected is None else init_selected.clone()
        uav_pos = depot.clone() if init_uav_pos is None else init_uav_pos.clone()
        orders: list[list[int]] = [[] for _ in range(B)]

        logp_sum = torch.zeros(B, device=device)
        ent_sum = torch.zeros(B, device=device)
        step_cnt = torch.zeros(B, device=device)

        for _ in range(N):
            done = ~uncovered.any(dim=1)
            if done.all():
                break

            node_feats, uav_feats, a2g_edge, cands = build_dynamic_features(
                batch, cfg, uav_pos, uncovered, selected, use_scale_feats=True
            )
            no_cand = ~cands.any(dim=1)
            done = done | no_cand
            safe_cands = cands.clone()
            if done.any():
                safe_cands[done, 0] = True

            logits = self.step_logits(node_feats, uav_feats, a2g_edge, adj_g2g, edge_w, uncovered, safe_cands)
            dist = torch.distributions.Categorical(logits=logits)
            if greedy:
                actions = torch.argmax(logits, dim=-1)
            else:
                actions = dist.sample()
                active = (~done).float()
                logp_sum = logp_sum + dist.log_prob(actions) * active
                ent_sum = ent_sum + dist.entropy() * active
                step_cnt = step_cnt + active

            active_idx = torch.where(~done)[0]
            for b in active_idx.tolist():
                a = int(actions[b].item())
                orders[b].append(a)
                selected[b, a] = True
                uncovered[b] = uncovered[b] & (~cov_mat[b, a])
                uav_pos[b] = pos[b, a]

        mean_ent = ent_sum / step_cnt.clamp(min=1.0)
        return orders, logp_sum, mean_ent
