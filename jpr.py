"""Physics-Guided Joint CH-Set & Tour Test-Time Refinement (JPR) for UAV-WSN Pointer Policies (v5).

Three-stage domain-specific test-time refinement for coupled set-cover + routing:
  (a) Stratified-Temperature Parallel Rollouts:
      1 deterministic greedy trajectory + (K - 1) parallel stochastic rollouts across
      stratified temperatures tau in {0.5, 0.75, 1.0} for structural CH-set diversity.
  (b) Physics-Guided CH-Set Prune, 2-to-1 Merge & Battery-Aware Local Swap:
      (b1) Redundant-CH Prune: iteratively removes coverage-redundant CHs whose removal
           preserves 100% G2G coverage and strictly reduces exact weighted energy E_tot.
      (b2) Physics-Guided 2-to-1 CH Merge: inspects nearby CH pairs (c_a, c_b) with
           d(c_a, c_b) <= 1.6 * R_g2g, searches alive candidates c* covering all nodes
           uniquely covered by {c_a, c_b} (prioritizing high residual battery & centroid
           proximity), and accepts iff 100% coverage holds and exact E_tot strictly drops.
      (b3) Battery-Aware Local Swap: for high-drain / low-battery or high-detour CHs,
           evaluates feasible in-range replacements preserving 100% coverage and accepts
           strict E_tot improvements.
  (c) 2-opt Tour Polish: refines CH visiting order without worsening exact E_tot.

Model-agnostic and environment-agnostic: applies identically to AeroGraphPolicy,
GATDRLPolicy, and Seq2SeqPointerPolicy under both standard UAVWSNEnv and
RealisticUAVWSNEnv (NFZ + Urban LoS/NLoS A2G channel).
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn

from baselines import polish_two_opt
from env import EnvConfig, Instance, UAVWSNEnv
from model import (
    AeroGraphPolicy,
    GATDRLPolicy,
    Seq2SeqPointerPolicy,
    build_dynamic_features,
    collate_instances,
)


def _step_logits_any(
    model: nn.Module,
    node_feats: torch.Tensor,
    uav_feats: torch.Tensor,
    a2g_edge: torch.Tensor,
    batch: dict,
    uncovered: torch.Tensor,
    safe_cands: torch.Tensor,
) -> torch.Tensor:
    if isinstance(model, AeroGraphPolicy):
        return model.step_logits(
            node_feats, uav_feats, a2g_edge, batch["edge_w"], uncovered, safe_cands
        )
    if isinstance(model, GATDRLPolicy):
        return model.step_logits(
            node_feats, uav_feats, a2g_edge, batch["adj_g2g"], batch["edge_w"], uncovered, safe_cands
        )
    if isinstance(model, Seq2SeqPointerPolicy):
        return model.step_logits(
            node_feats, uav_feats, batch["alive"], uncovered, safe_cands
        )
    raise TypeError(f"Unsupported policy type for JPR: {type(model)}")


@torch.no_grad()
def stratified_parallel_rollouts(
    model: nn.Module,
    inst: Instance,
    cfg: EnvConfig,
    env: UAVWSNEnv,
    k: int = 16,
    temps: tuple[float, ...] = (0.5, 0.75, 1.0),
    device: torch.device = torch.device("cpu"),
    rng_seed: int = 0,
) -> tuple[list[tuple[list[int], dict]], float]:
    """Generate 1 greedy + (K-1) stratified-temperature rollouts and score with exact physics."""
    if not isinstance(k, (int, np.integer)) or k < 1 or (
        k > 1 and (not temps or any(t <= 0 or not np.isfinite(t) for t in temps))
    ):
        raise ValueError("need K >= 1 and positive finite sampling temperatures")
    if cfg.g2g_range != env.cfg.g2g_range:
        raise ValueError("decoder and evaluator must use the same radio range")
    t0 = time.perf_counter()
    use_scale = getattr(model, "use_scale_feats", True)
    n_nodes = len(inst.pos)
    chunk_size = 8 if (n_nodes >= 300 and k > 8) else k

    tau_list = [0.0]
    for i in range(1, k):
        tau_list.append(float(temps[(i - 1) % len(temps)]))

    all_orders: list[list[int]] = []
    gen = torch.Generator(device=device)
    gen.manual_seed(rng_seed)

    for start in range(0, k, chunk_size):
        sub_taus = tau_list[start : start + chunk_size]
        B = len(sub_taus)
        batch = collate_instances([inst] * B, cfg, device)
        pos = batch["pos"]
        alive = batch["alive"]
        depot = batch["depot"]
        cov_mat = batch["cov_mat"]
        N = pos.shape[1]

        uncovered = alive.clone()
        selected = torch.zeros((B, N), dtype=torch.bool, device=device)
        uav_pos = depot.clone()
        orders: list[list[int]] = [[] for _ in range(B)]

        tau_t = torch.tensor(sub_taus, dtype=torch.float32, device=device)
        greedy_mask = tau_t <= 0.0

        for _ in range(N):
            done = ~uncovered.any(dim=1)
            if done.all():
                break

            node_feats, uav_feats, a2g_edge, cands = build_dynamic_features(
                batch, cfg, uav_pos, uncovered, selected, use_scale_feats=use_scale
            )
            no_cand = ~cands.any(dim=1)
            done = done | no_cand
            safe_cands = cands.clone()
            if done.any():
                safe_cands[done, 0] = True

            logits = _step_logits_any(model, node_feats, uav_feats, a2g_edge, batch, uncovered, safe_cands)

            actions = torch.argmax(logits, dim=-1)
            stoch_idx = torch.where(~greedy_mask)[0]
            if len(stoch_idx) > 0:
                scaled = logits[stoch_idx] / tau_t[stoch_idx].unsqueeze(-1)
                probs = torch.softmax(scaled, dim=-1)
                sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                actions[stoch_idx] = sampled

            active_idx = torch.where(~done)[0]
            for b in active_idx.tolist():
                a = int(actions[b].item())
                orders[b].append(a)
                selected[b, a] = True
                uncovered[b] = uncovered[b] & (~cov_mat[b, a])
                uav_pos[b] = pos[b, a]

        all_orders.extend(orders)

    candidates: list[tuple[list[int], dict]] = []
    for o in all_orders:
        m = env.evaluate(inst, o)
        if m["n_alive"] and m["collection_ratio"] != 1:
            raise ValueError("incomplete rollout coverage: check mask and environment")
        candidates.append((o, m))
    candidates.sort(key=lambda x: x[1]["weighted_energy_J"])
    rollout_ms = (time.perf_counter() - t0) * 1000.0
    return candidates, rollout_ms


def physics_guided_prune_swap(
    inst: Instance,
    order: list[int],
    env: UAVWSNEnv,
    max_prune_evals: int = 36,
    max_merge_evals: int = 24,
    max_swap_evals: int = 24,
    enable_prune: bool = True,
    enable_merge: bool = True,
    enable_swap: bool = True,
) -> tuple[list[int], dict, float]:
    """Stage (b): Fast Redundant-CH Prune + 2-to-1 CH Merge + Battery-Aware Local Swap.

    Every accepted move strictly reduces exact weighted energy E_tot while preserving 100%
    G2G coverage (collection_ratio non-decreasing).
    """
    budgets = (max_prune_evals, max_merge_evals, max_swap_evals)
    if any(not isinstance(b, (int, np.integer)) or b < 0 for b in budgets):
        raise ValueError("head trial budgets must be nonnegative integers")
    if len(set(order)) != len(order) or any(
        not isinstance(i, (int, np.integer)) or not 0 <= i < len(inst.pos) or not inst.alive[i]
        for i in order
    ):
        raise ValueError("head edits require distinct active sensors")
    t0 = time.perf_counter()
    c = env.cfg
    cur_order = list(order)
    cur_m = env.evaluate(inst, cur_order)
    best_e = cur_m["weighted_energy_J"]
    if cur_m["n_alive"] and cur_m["collection_ratio"] != 1:
        raise ValueError("head edits require a complete cover")

    if len(cur_order) <= 1:
        return cur_order, cur_m, (time.perf_counter() - t0) * 1000.0

    pos = inst.pos
    depot = inst.depot
    alive = inst.alive
    res_e = inst.res_energy
    dmat = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    cov_mat = (dmat <= c.g2g_range + 1e-9) & alive[:, None] & alive[None, :]
    fly_per_m = c.p_fly / c.speed

    def _detour_at(ord_list: list[int], idx: int, node_id: int) -> float:
        p_prev = depot if idx == 0 else pos[ord_list[idx - 1]]
        p_next = depot if idx == len(ord_list) - 1 else pos[ord_list[idx + 1]]
        p_cur = pos[node_id]
        return float(
            np.linalg.norm(p_cur - p_prev)
            + np.linalg.norm(p_next - p_cur)
            - np.linalg.norm(p_next - p_prev)
        )

    cov_cnt = cov_mat[cur_order].sum(axis=0).astype(np.int32)

    # ---- Stage (b1): Redundant-CH Prune ----
    if enable_prune:
        prune_evals = 0
        while len(cur_order) > 1 and prune_evals < max_prune_evals:
            redundant = []
            for idx, ch in enumerate(cur_order):
                if np.all(cov_cnt[cov_mat[ch]] >= 2):
                    score = fly_per_m * _detour_at(cur_order, idx, ch) + 200.0 / max(float(res_e[ch]), 0.1)
                    redundant.append((score, idx, ch))
            if not redundant:
                break
            redundant.sort(key=lambda x: x[0], reverse=True)

            improved = False
            best_cand = None
            for _, idx, ch in redundant[:4]:
                if prune_evals >= max_prune_evals:
                    break
                cand_order = cur_order[:idx] + cur_order[idx + 1 :]
                cand_m = env.evaluate(inst, cand_order)
                prune_evals += 1
                if cand_m["weighted_energy_J"] < best_e - 1e-6 and cand_m["collection_ratio"] >= cur_m["collection_ratio"] - 1e-9:
                    best_e = cand_m["weighted_energy_J"]
                    best_cand = (cand_order, cand_m, ch)
                    improved = True
            if improved and best_cand is not None:
                cur_order, cur_m, dropped_ch = best_cand
                cov_cnt -= cov_mat[dropped_ch].astype(np.int32)
            else:
                break

    # ---- Stage (b2): Physics-Guided 2-to-1 CH Merge ----
    if enable_merge and max_merge_evals > 0:
        merge_evals = 0
        merge_dist_thresh = 1.6 * c.g2g_range
        while len(cur_order) > 2 and merge_evals < max_merge_evals:
            cur_set = set(cur_order)
            m_ch = len(cur_order)
            # Collect nearby CH pairs (c_a, c_b) with d(c_a, c_b) <= 1.6 * R_g2g
            pair_cands = []
            for ia in range(m_ch - 1):
                ca = cur_order[ia]
                for ib in range(ia + 1, m_ch):
                    cb = cur_order[ib]
                    dab = float(dmat[ca, cb])
                    if dab <= merge_dist_thresh:
                        # Prioritize closer pairs with larger combined detour
                        pair_score = (
                            fly_per_m * (_detour_at(cur_order, ia, ca) + _detour_at(cur_order, ib, cb))
                            - 0.5 * fly_per_m * dab
                        )
                        pair_cands.append((pair_score, ia, ib, ca, cb))
            if not pair_cands:
                break
            pair_cands.sort(key=lambda x: x[0], reverse=True)

            merged_this_round = False
            for _, ia, ib, ca, cb in pair_cands[:12]:
                if merge_evals >= max_merge_evals:
                    break
                # Alive sensors uniquely covered by {ca, cb}
                rem_cnt = cov_cnt - cov_mat[ca].astype(np.int32) - cov_mat[cb].astype(np.int32)
                need_mask = alive & (rem_cnt <= 0)
                if not np.any(need_mask):
                    # Both redundant together; dropping cb suffices
                    cand_order = cur_order[:ib] + cur_order[ib + 1 :]
                    cand_m = env.evaluate(inst, cand_order)
                    merge_evals += 1
                    if cand_m["weighted_energy_J"] < best_e - 1e-6 and cand_m["collection_ratio"] >= cur_m["collection_ratio"] - 1e-9:
                        cov_cnt -= cov_mat[cb].astype(np.int32)
                        cur_order, cur_m, best_e = cand_order, cand_m, cand_m["weighted_energy_J"]
                        merged_this_round = True
                        break
                    continue

                # Find alive candidates c* (not in cur_set \ {ca, cb}) covering all need_mask nodes
                cand_mask = alive.copy()
                for x in cur_set:
                    if x != ca and x != cb:
                        cand_mask[x] = False
                cand_ids = np.where(cand_mask)[0]
                if len(cand_ids) == 0:
                    continue
                feas = cov_mat[cand_ids][:, need_mask].all(axis=1)
                feas_ids = cand_ids[feas]
                if len(feas_ids) == 0:
                    continue

                # Rank feasible merge targets by residual battery & proximity to need_mask centroid
                centroid = pos[need_mask].mean(axis=0)
                dists_to_c = np.linalg.norm(pos[feas_ids] - centroid[None, :], axis=-1)
                scores = 250.0 * res_e[feas_ids] - fly_per_m * dists_to_c
                top_order = np.argsort(scores)[::-1][:2]

                best_local = None
                for k_idx in top_order:
                    if merge_evals >= max_merge_evals:
                        break
                    c_star = int(feas_ids[k_idx])
                    # Replace ca with c_star and remove cb (ia < ib)
                    cand_order = cur_order[:ia] + [c_star] + cur_order[ia + 1 : ib] + cur_order[ib + 1 :]
                    cand_m = env.evaluate(inst, cand_order)
                    merge_evals += 1
                    if cand_m["weighted_energy_J"] < best_e - 1e-6 and cand_m["collection_ratio"] >= cur_m["collection_ratio"] - 1e-9:
                        best_e = cand_m["weighted_energy_J"]
                        best_local = (cand_order, cand_m, ca, cb, c_star)
                if best_local is not None:
                    cur_order, cur_m, old_a, old_b, new_c = best_local
                    cov_cnt = cov_cnt - cov_mat[old_a].astype(np.int32) - cov_mat[old_b].astype(np.int32) + cov_mat[new_c].astype(np.int32)
                    merged_this_round = True
                    break

            if not merged_this_round:
                break

    # ---- Stage (b3): Battery-Aware Local Swap ----
    if enable_swap and max_swap_evals > 0:
        swap_evals = 0
        cur_set = set(cur_order)
        ch_scores = []
        for idx, ch in enumerate(cur_order):
            risk = 300.0 / max(float(res_e[ch]), 0.1) + fly_per_m * _detour_at(cur_order, idx, ch)
            ch_scores.append((risk, idx, ch))
        ch_scores.sort(key=lambda x: x[0], reverse=True)

        for _, idx, ch in ch_scores:
            if swap_evals >= max_swap_evals:
                break
            uniq_mask = cov_mat[ch] & (cov_cnt == 1)
            if not np.any(uniq_mask):
                continue
            nbr_mask = cov_mat[ch].copy()
            for existing_ch in cur_set:
                nbr_mask[existing_ch] = False
            nbr_ids = np.where(nbr_mask)[0]
            if len(nbr_ids) == 0:
                continue
            feas = cov_mat[nbr_ids][:, uniq_mask].all(axis=1)
            feas_ids = nbr_ids[feas]
            if len(feas_ids) == 0:
                continue

            ch_det = _detour_at(cur_order, idx, ch)
            ranked = []
            for u in feas_ids.tolist():
                u_det = _detour_at(cur_order, idx, u)
                gain_proxy = 250.0 * (float(res_e[u]) - float(res_e[ch])) - fly_per_m * (u_det - ch_det)
                ranked.append((gain_proxy, u))
            ranked.sort(key=lambda x: x[0], reverse=True)

            for _, u in ranked[:2]:
                if swap_evals >= max_swap_evals:
                    break
                cand_order = list(cur_order)
                cand_order[idx] = u
                cand_m = env.evaluate(inst, cand_order)
                swap_evals += 1
                if cand_m["weighted_energy_J"] < best_e - 1e-6 and cand_m["collection_ratio"] >= cur_m["collection_ratio"] - 1e-9:
                    cov_cnt -= cov_mat[ch].astype(np.int32)
                    cov_cnt += cov_mat[u].astype(np.int32)
                    cur_set.remove(ch)
                    cur_set.add(u)
                    cur_order = cand_order
                    cur_m = cand_m
                    best_e = cand_m["weighted_energy_J"]
                    break

    ps_ms = (time.perf_counter() - t0) * 1000.0
    return cur_order, cur_m, ps_ms


def run_jpr_pipeline(
    model: nn.Module,
    inst: Instance,
    cfg: EnvConfig,
    env: UAVWSNEnv,
    k: int = 16,
    temps: tuple[float, ...] = (0.5, 0.75, 1.0),
    device: torch.device = torch.device("cpu"),
    rng_seed: int = 0,
    max_prune_evals: int = 36,
    max_merge_evals: int = 24,
    max_swap_evals: int = 24,
    *,
    legacy_v4: bool = False,
) -> dict:
    """Run full stratified-rollout + v5 JPR (Prune + 2-to-1 Merge + Swap + 2-opt) pipeline."""
    candidates, rollout_ms = stratified_parallel_rollouts(
        model, inst, cfg, env, k=k, temps=temps, device=device, rng_seed=rng_seed
    )
    return refine_candidate(inst, env, *candidates[0], rollout_ms,
                            max_prune_evals, max_merge_evals, max_swap_evals,
                            legacy_v4=legacy_v4)


def refine_candidate(
    inst: Instance,
    env: UAVWSNEnv,
    raw_order: list[int],
    raw_m: dict,
    rollout_ms: float = 0.0,
    max_prune_evals: int = 36,
    max_merge_evals: int = 24,
    max_swap_evals: int = 24,
    *,
    legacy_v4: bool = False,
) -> dict:
    """Apply the identical postprocessor to a scored, feasible proposal.

    The v4 benchmark (588b1f3) recorded 2-opt as a separate control. It
    started Prune/Swap from the unpolished order, then polished once.
    """
    if raw_m["n_alive"] and raw_m["collection_ratio"] != 1:
        raise ValueError("JPR requires a complete initial cover")

    # Stage (c) only: S_K + 2-opt
    o_2opt, t_2opt = polish_two_opt(inst, raw_order)
    m_2opt = env.evaluate(inst, o_2opt)
    if m_2opt["weighted_energy_J"] > raw_m["weighted_energy_J"]:
        o_2opt, m_2opt = raw_order, raw_m

    # Stage (b) + (c): S_K + 2-opt + Prune/Merge/Swap + 2-opt (full v5 JPR)
    o_ps, m_ps, t_ps = physics_guided_prune_swap(
        inst,
        raw_order if legacy_v4 else o_2opt,
        env,
        max_prune_evals=max_prune_evals,
        max_merge_evals=0 if legacy_v4 else max_merge_evals,
        max_swap_evals=max_swap_evals,
    )
    o_jpr, t_jpr_2opt = polish_two_opt(inst, o_ps)
    m_jpr = env.evaluate(inst, o_jpr)
    if m_jpr["weighted_energy_J"] > m_ps["weighted_energy_J"]:
        o_jpr, m_jpr = o_ps, m_ps

    return {
        "raw_order": raw_order,
        "raw_m": raw_m,
        "raw_ms": rollout_ms,
        "two_opt_order": o_2opt,
        "two_opt_m": m_2opt,
        "two_opt_ms": rollout_ms + t_2opt,
        "jpr_order": o_jpr,
        "jpr_m": m_jpr,
        "jpr_ms": rollout_ms + (0.0 if legacy_v4 else t_2opt) + t_ps + t_jpr_2opt,
    }
