"""Training and evaluation utilities for AeroGraph, Seq2Seq-RL, Ablations, and Fixed/Pruned MLP-DQN (v3)."""
from __future__ import annotations

import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import polish_two_opt
from env import EnvConfig, Instance, UAVWSNEnv, make_instance
from model import (
    AeroGraphPolicy,
    FixedMLPDQN,
    Seq2SeqPointerPolicy,
    collate_instances,
    evaluate_batch_costs,
    evaluate_mlp_dqn_instance,
    mlp_state_vector,
    prune_mlp_dqn,
)


def _sample_train_batch(
    batch_size: int,
    n_choices: list[int],
    cfg: EnvConfig,
    rng: np.random.Generator,
    use_aug: bool = True,
) -> list[Instance]:
    n = int(rng.choice(n_choices))
    insts = []
    for _ in range(batch_size):
        seed = int(rng.integers(0, 10_000_000))
        if use_aug:
            layout = "clustered" if rng.random() < 0.35 else "uniform"
            fail_ratio = float(rng.uniform(0.0, 0.15)) if rng.random() < 0.5 else 0.0
        else:
            layout = "uniform"
            fail_ratio = 0.0
        insts.append(make_instance(n, cfg, seed=seed, layout=layout, fail_ratio=fail_ratio))
    return insts


def evaluate_policy_suite(
    policy: nn.Module,
    instances: list[Instance],
    env: UAVWSNEnv,
    device: torch.device,
    batch_size: int = 25,
    also_2opt: bool = False,
) -> tuple[list[dict], float, list[dict] | None, float | None]:
    """Evaluate a graph/sequence pointer policy greedily on a list of same-N instances.

    Measures single-instance CPU inference latency (ms/instance) on the first 10 instances.
    If also_2opt=True, also returns 2-opt polished metrics and total (inference + 2-opt) latency.
    """
    policy.eval()
    cfg = env.cfg
    all_metrics: list[dict] = []
    all_metrics_2opt: list[dict] | None = [] if also_2opt else None
    polish_times: list[float] = []

    with torch.no_grad():
        for i in range(0, len(instances), batch_size):
            sub = instances[i:i + batch_size]
            batch = collate_instances(sub, cfg, device)
            orders, _, _ = policy.rollout_batch(batch, cfg, greedy=True)
            _, ms = evaluate_batch_costs(sub, orders, env)
            for inst_j, m, o in zip(sub, ms, orders):
                m["order"] = o
                all_metrics.append(m)
                if also_2opt and all_metrics_2opt is not None:
                    o_p, p_ms = polish_two_opt(inst_j, o)
                    m_p = env.evaluate(inst_j, o_p)
                    m_p["order"] = o_p
                    all_metrics_2opt.append(m_p)
                    polish_times.append(p_ms)

        # Single-instance planning latency measurement (realistic onboard deployment)
        n_time = min(10, len(instances))
        b0 = collate_instances([instances[0]], cfg, device)
        policy.rollout_batch(b0, cfg, greedy=True)
        t0 = time.perf_counter()
        for k in range(n_time):
            bk = collate_instances([instances[k]], cfg, device)
            policy.rollout_batch(bk, cfg, greedy=True)
        ms_per_inst = (time.perf_counter() - t0) * 1000.0 / n_time

    ms_2opt = (ms_per_inst + float(np.mean(polish_times))) if also_2opt and polish_times else None
    return all_metrics, ms_per_inst, all_metrics_2opt, ms_2opt


def train_pointer_policy(
    policy: nn.Module,
    cfg: EnvConfig,
    seed: int = 0,
    num_steps: int = 600,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    n_choices: list[int] | None = None,
    use_aug: bool = True,
    val_every: int = 50,
    device: torch.device | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, list[dict]]:
    """Train AeroGraph or Seq2Seq-RL with REINFORCE + Greedy Rollout Baseline (Kool et al., ICLR 2019)."""
    if n_choices is None:
        n_choices = [30, 40, 50]
    if device is None:
        device = torch.device("cpu")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = UAVWSNEnv(cfg)
    policy = policy.to(device)
    baseline_model = copy.deepcopy(policy).to(device)
    baseline_model.eval()
    best_model = copy.deepcopy(policy).to(device)
    best_val_cost = float("inf")

    val_rng = np.random.default_rng(9000 + seed)
    val_sets = {
        n: [
            make_instance(
                n, cfg,
                seed=int(val_rng.integers(0, 10_000_000)),
                layout=("clustered" if (use_aug and k % 3 == 0) else "uniform"),
                fail_ratio=(0.1 if (use_aug and k % 4 == 0) else 0.0),
            )
            for k in range(16)
        ]
        for n in n_choices
    }

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_steps, eta_min=lr * 0.1)

    history = []
    t0 = time.perf_counter()

    for step in range(1, num_steps + 1):
        policy.train()
        insts = _sample_train_batch(batch_size, n_choices, cfg, rng, use_aug=use_aug)
        batch = collate_instances(insts, cfg, device)

        orders_s, logp_s, ent_s = policy.rollout_batch(batch, cfg, greedy=False)
        costs_s, _ = evaluate_batch_costs(insts, orders_s, env)

        with torch.no_grad():
            orders_b, _, _ = baseline_model.rollout_batch(batch, cfg, greedy=True)
            costs_b, _ = evaluate_batch_costs(insts, orders_b, env)

        adv_np = (costs_b - costs_s) / (np.std(costs_b - costs_s) + 1e-6)
        adv = torch.from_numpy(adv_np.astype(np.float32)).to(device)

        ent_coef = 0.01 * max(0.1, 1.0 - step / num_steps)
        loss = -(adv * logp_s).mean() - ent_coef * ent_s.mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % val_every == 0 or step == num_steps:
            policy.eval()
            val_costs_p = []
            val_costs_b = []
            with torch.no_grad():
                for n, vs in val_sets.items():
                    vb = collate_instances(vs, cfg, device)
                    op, _, _ = policy.rollout_batch(vb, cfg, greedy=True)
                    ob, _, _ = baseline_model.rollout_batch(vb, cfg, greedy=True)
                    cp, _ = evaluate_batch_costs(vs, op, env)
                    cb, _ = evaluate_batch_costs(vs, ob, env)
                    val_costs_p.append(cp.mean())
                    val_costs_b.append(cb.mean())
            mean_p = float(np.mean(val_costs_p))
            mean_b = float(np.mean(val_costs_b))
            updated = False
            if mean_p < mean_b:
                baseline_model.load_state_dict(policy.state_dict())
                updated = True
            if mean_p < best_val_cost:
                best_val_cost = mean_p
                best_model.load_state_dict(policy.state_dict())

            elapsed = time.perf_counter() - t0
            history.append({
                "step": step,
                "val_cost": mean_p,
                "best_val_cost": best_val_cost,
                "elapsed_s": elapsed,
            })
            if verbose and (step % (val_every * 2) == 0 or step == num_steps):
                print(f"  step {step:4d}/{num_steps} | val_W_E={mean_p:7.0f} (best={best_val_cost:7.0f}) | "
                      f"upd={'Y' if updated else 'N'} | {elapsed:5.1f}s")

    best_model.eval()
    return best_model, history


def train_fixed_mlp_dqn(
    cfg: EnvConfig,
    n_fix: int = 50,
    seed: int = 0,
    episodes: int = 800,
    lr: float = 5e-4,
    device: torch.device | None = None,
    verbose: bool = True,
) -> tuple[FixedMLPDQN, torch.Tensor]:
    """Train FixedMLPDQN (Double DQN) on N=n_fix and collect calibration states for pruning."""
    if device is None:
        device = torch.device("cpu")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    q_net = FixedMLPDQN(n_fix=n_fix, h1=256, h2=256).to(device)
    target_net = copy.deepcopy(q_net).to(device)
    target_net.eval()
    opt = torch.optim.Adam(q_net.parameters(), lr=lr)

    buf_cap = 15000
    buf = []
    buf_pos = 0
    calib_states = []

    gamma = 0.99
    batch_size = 64
    step_count = 0

    for ep in range(1, episodes + 1):
        inst = make_instance(n_fix, cfg, seed=int(rng.integers(0, 10_000_000)))
        dmat = np.linalg.norm(inst.pos[:, None, :] - inst.pos[None, :, :], axis=-1)
        cov_mat = (dmat <= cfg.g2g_range + 1e-9) & inst.alive[:, None] & inst.alive[None, :]
        uncovered = inst.alive.copy()
        selected = np.zeros(n_fix, dtype=bool)
        uav_pos = inst.depot.copy()

        eps = max(0.05, 0.9 * (1.0 - ep / (episodes * 0.8)))

        for _ in range(n_fix):
            st, cands = mlp_state_vector(inst, cfg, uav_pos, uncovered, selected, cov_mat, n_fix)
            if not cands.any():
                break
            if len(calib_states) < 512 and ep > episodes // 2:
                calib_states.append(st)

            if rng.random() < eps:
                a = int(rng.choice(np.where(cands)[0]))
            else:
                with torch.no_grad():
                    qv = q_net(torch.from_numpy(st).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
                    qv[~cands] = -1e9
                    a = int(np.argmax(qv))

            # Incremental physical cost for this step (heterogeneous B_i & E_i^res)
            dist_fly = float(np.linalg.norm(inst.pos[a] - uav_pos))
            e_fly = cfg.p_fly * (dist_fly / cfg.speed)
            newly_cov = cov_mat[a] & uncovered
            bits_new = inst.data[newly_cov]
            load_bits = float(bits_new.sum())
            e_hov = cfg.p_hover * (load_bits / cfg.a2g_rate_ref)

            # Member G2G TX + CH RX + CH A2G weighted by 1 / E_i^res
            mem_mask = newly_cov.copy()
            mem_mask[a] = False
            e_wsn_bal = 0.0
            if mem_mask.any():
                m_bits = inst.data[mem_mask]
                m_d = dmat[a, mem_mask]
                m_tx = m_bits * (cfg.e_tx_circuit + cfg.e_amp_g2g * (m_d ** 2))
                e_wsn_bal += float(np.sum(m_tx / inst.res_energy[mem_mask]))
                ch_rx = float(np.sum(m_bits * cfg.e_rx_circuit))
                e_wsn_bal += ch_rx / float(inst.res_energy[a])
            ch_a2g = load_bits * (cfg.e_tx_circuit + cfg.e_amp_a2g * (cfg.height ** 2))
            e_wsn_bal += ch_a2g / float(inst.res_energy[a])

            step_cost = e_fly + e_hov + cfg.w_wsn * e_wsn_bal

            selected[a] = True
            uncovered[cov_mat[a]] = False
            uav_pos = inst.pos[a]

            done = not uncovered.any()
            if done:
                back = float(np.linalg.norm(inst.depot - uav_pos))
                step_cost += cfg.p_fly * (back / cfg.speed)

            r_step = -step_cost / 5000.0
            st_next, cands_next = mlp_state_vector(inst, cfg, uav_pos, uncovered, selected, cov_mat, n_fix)

            item = (st, a, r_step, st_next, cands_next, done)
            if len(buf) < buf_cap:
                buf.append(item)
            else:
                buf[buf_pos] = item
                buf_pos = (buf_pos + 1) % buf_cap

            step_count += 1
            if len(buf) >= 256 and step_count % 2 == 0:
                idx = rng.integers(0, len(buf), size=batch_size)
                s_b = torch.from_numpy(np.stack([buf[i][0] for i in idx])).to(device)
                a_b = torch.tensor([buf[i][1] for i in idx], dtype=torch.long, device=device)
                r_b = torch.tensor([buf[i][2] for i in idx], dtype=torch.float32, device=device)
                sn_b = torch.from_numpy(np.stack([buf[i][3] for i in idx])).to(device)
                cn_b = torch.from_numpy(np.stack([buf[i][4] for i in idx])).to(device)
                d_b = torch.tensor([buf[i][5] for i in idx], dtype=torch.float32, device=device)

                q_pred = q_net(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    q_next_online = q_net(sn_b)
                    q_next_online = q_next_online.masked_fill(~cn_b, -1e9)
                    best_a = q_next_online.argmax(dim=1)
                    q_next_t = target_net(sn_b).gather(1, best_a.unsqueeze(1)).squeeze(1)
                    q_next_t = torch.where(cn_b.any(dim=1), q_next_t, torch.zeros_like(q_next_t))
                    target = r_b + gamma * (1.0 - d_b) * q_next_t

                loss = F.smooth_l1_loss(q_pred, target)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
                opt.step()

                if step_count % 200 == 0:
                    target_net.load_state_dict(q_net.state_dict())

            if done:
                break

    calib_tensor = torch.from_numpy(np.stack(calib_states[:512])).to(device)
    if verbose:
        print(f"  Trained FixedMLPDQN (N={n_fix}, params={q_net.num_params()})")
    return q_net, calib_tensor


def finetune_pruned_dqn(
    pruned: FixedMLPDQN,
    teacher: FixedMLPDQN,
    calib_states: torch.Tensor,
    steps: int = 120,
    lr: float = 1e-3,
) -> FixedMLPDQN:
    """Quick Q-value distillation/fine-tuning after forward-activation structured pruning."""
    teacher.eval()
    pruned.train()
    opt = torch.optim.Adam(pruned.parameters(), lr=lr)
    with torch.no_grad():
        target_q = teacher(calib_states)
    n_c = calib_states.size(0)
    for _ in range(steps):
        idx = torch.randint(0, n_c, (min(64, n_c),))
        pred = pruned(calib_states[idx])
        loss = F.mse_loss(pred, target_q[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    pruned.eval()
    return pruned
