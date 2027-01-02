"""Unified JPR+ Test-Time Refinement: JPR (Prune + 2-to-1 Merge + Battery-Swap + 2-opt)
extended with Exact Marginal-Cost Stop Insertion.

Wraps the frozen jpr.py module so all 55 source-only replay hashes remain intact.
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn

from baselines import polish_two_opt
from env import EnvConfig, Instance, UAVWSNEnv
from jpr import refine_candidate, stratified_parallel_rollouts


def marginal_cost_insertion(
    inst: Instance,
    ch_order: list[int],
    env: UAVWSNEnv,
    max_steps: int = 128,
    extra_stop_s: float = 0.0,
    max_realistic_evals: int = 48,
) -> tuple[list[int], dict, float, int]:
    """Stage (b4): Exact Marginal-Cost Stop Insertion (JPR+ operator)."""
    t0 = time.perf_counter()
    cur_order = list(map(int, ch_order))
    cur_m = env.evaluate(inst, cur_order)
    if len(cur_order) == 0 or max_steps <= 0:
        return cur_order, cur_m, 0.0, 0

    penalty = float(extra_stop_s) * env.cfg.p_hover
    steps = 0

    if type(env) is UAVWSNEnv:
        from insertion import InsertionCosts, TOL

        model = InsertionCosts(inst, env)
        while steps < max_steps:
            best = model.best(cur_order)
            if best is None or best[2] + penalty >= -TOL:
                break
            sensor, gap, _ = best
            cur_order.insert(gap, sensor)
            steps += 1
        cur_m = env.evaluate(inst, cur_order)
        return cur_order, cur_m, (time.perf_counter() - t0) * 1000.0, steps

    c = env.cfg
    alive_ids = np.flatnonzero(inst.alive)
    if len(alive_ids) <= len(cur_order):
        return cur_order, cur_m, (time.perf_counter() - t0) * 1000.0, 0

    fly_per_m = c.p_fly / c.speed
    best_obj = cur_m["weighted_energy_J"] + penalty * len(cur_order)
    evals = 0
    pos = inst.pos
    depot = inst.depot
    res_e = np.maximum(inst.res_energy, 1e-6)
    data = inst.data

    while steps < max_steps and evals < max_realistic_evals:
        cur_set = set(cur_order)
        free_ids = [int(i) for i in alive_ids if int(i) not in cur_set]
        if not free_ids:
            break
        free_arr = np.array(free_ids, dtype=np.int64)
        ch_arr = np.array(cur_order, dtype=np.int64)

        d_alive_ch = np.linalg.norm(pos[alive_ids][:, None, :] - pos[ch_arr][None, :, :], axis=-1)
        cur_nearest = d_alive_ch.min(axis=1)
        d_free_alive = np.linalg.norm(pos[free_arr][:, None, :] - pos[alive_ids][None, :, :], axis=-1)
        saved_sq = np.maximum(0.0, cur_nearest[None, :] ** 2 - d_free_alive ** 2)
        radio_gain = (c.w_wsn * c.e_amp_g2g * (data[alive_ids] / res_e[alive_ids])[None, :] * saved_sq).sum(axis=1)

        tour_pts = np.vstack([depot[None, :], pos[ch_arr], depot[None, :]])
        seg_lens = np.linalg.norm(tour_pts[1:] - tour_pts[:-1], axis=1)
        d_free_pts = np.linalg.norm(pos[free_arr][:, None, :] - tour_pts[None, :, :], axis=-1)
        detours = d_free_pts[:, :-1] + d_free_pts[:, 1:] - seg_lens[None, :]
        best_gap = detours.argmin(axis=1)
        min_detour = detours[np.arange(len(free_arr)), best_gap]
        proxy_gain = radio_gain - fly_per_m * min_detour - penalty

        top_k = np.argsort(proxy_gain)[::-1][:4]
        accepted = False
        for idx in top_k:
            if evals >= max_realistic_evals:
                break
            u = int(free_arr[idx])
            g = int(best_gap[idx])
            cand = cur_order[:g] + [u] + cur_order[g:]
            cand_m = env.evaluate(inst, cand)
            evals += 1
            cand_obj = cand_m["weighted_energy_J"] + penalty * len(cand)
            if cand_obj < best_obj - 1e-6 and cand_m["collection_ratio"] >= cur_m["collection_ratio"] - 1e-9:
                cur_order = cand
                cur_m = cand_m
                best_obj = cand_obj
                steps += 1
                accepted = True
                break
        if not accepted:
            break

    return cur_order, cur_m, (time.perf_counter() - t0) * 1000.0, steps


def run_jpr_plus_pipeline(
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
    max_insert_steps: int = 128,
    extra_stop_s: float = 0.0,
) -> dict:
    """Run stratified rollouts + JPR + Marginal-Cost Stop Insertion + final 2-opt."""
    candidates, rollout_ms = stratified_parallel_rollouts(
        model, inst, cfg, env, k=k, temps=temps, device=device, rng_seed=rng_seed
    )
    out = refine_candidate(
        inst, env, *candidates[0], rollout_ms,
        max_prune_evals, max_merge_evals, max_swap_evals,
    )
    o_ins, m_ins, t_ins, n_ins = marginal_cost_insertion(
        inst, out["jpr_order"], env, max_steps=max_insert_steps, extra_stop_s=extra_stop_s
    )
    o_plus, t_plus_2opt = polish_two_opt(inst, o_ins)
    m_plus = env.evaluate(inst, o_plus)
    if m_plus["weighted_energy_J"] > m_ins["weighted_energy_J"]:
        o_plus, m_plus = o_ins, m_ins
    out["jpr_plus_order"] = o_plus
    out["jpr_plus_m"] = m_plus
    out["jpr_plus_ms"] = out["jpr_ms"] + t_ins + t_plus_2opt
    out["insert_steps"] = n_ins
    return out
