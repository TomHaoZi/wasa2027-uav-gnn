"""Classical, metaheuristic, and offline reference baselines for UAV-assisted WSN (v3).

Implemented methods:
  1. kmeans_repair_tsp: Adaptive-K K-means clustering -> energy-aware centroid CH selection
                        -> Greedy Set-Cover repair for 100% CR -> NN + 2-opt TSP.
  2. greedy_tsp:        Energy-aware Greedy Set-Cover CH selection -> NN + 2-opt TSP.
  3. aco_joint:         Joint Covering-Tour Ant Colony Optimization (energy-aware heuristic,
                        evaluates exact lifetime-aware objective).
  4. polish_two_opt:    Sub-millisecond 2-opt tour polish for any CH sequence (AeroGraph+2opt).
  5. offline_ils_ref:   Multi-start Iterated Local Search (drop/replace/add CH + 2-opt)
                        offline near-global-optimum reference solver for N=30 Optimality Gap.
"""
from __future__ import annotations

import math
import time
import numpy as np

from env import EnvConfig, Instance, UAVWSNEnv


def _kmeans(pos: np.ndarray, k: int, seed: int = 0, iters: int = 50):
    rng = np.random.default_rng(seed)
    n = len(pos)
    k = max(1, min(k, n))
    centers = pos[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = np.linalg.norm(pos[:, None, :] - centers[None, :, :], axis=-1)
        new_labels = d.argmin(axis=1)
        new_centers = centers.copy()
        for j in range(k):
            members = pos[new_labels == j]
            if len(members):
                new_centers[j] = members.mean(axis=0)
        if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers):
            break
        labels, centers = new_labels, new_centers
    return labels, centers


def tour_length(
    points: np.ndarray,
    order: list[int],
    start_pos: np.ndarray,
    end_pos: np.ndarray | None = None,
) -> float:
    end = start_pos if end_pos is None else end_pos
    if not order:
        return float(np.linalg.norm(end - start_pos))
    pts = np.vstack([start_pos[None, :], points[order], end[None, :]])
    return float(np.linalg.norm(pts[1:] - pts[:-1], axis=-1).sum())


def nearest_neighbour(points: np.ndarray, start_pos: np.ndarray) -> list[int]:
    left = set(range(len(points)))
    order, cur = [], start_pos
    while left:
        nxt = min(left, key=lambda i: float(np.linalg.norm(points[i] - cur)))
        order.append(nxt)
        left.remove(nxt)
        cur = points[nxt]
    return order


def two_opt(
    points: np.ndarray,
    order: list[int],
    start_pos: np.ndarray,
    end_pos: np.ndarray | None = None,
    max_pass: int = 25,
) -> list[int]:
    if len(order) <= 2:
        return order[:]
    end = start_pos if end_pos is None else end_pos
    best = order[:]
    best_len = tour_length(points, best, start_pos, end)
    improved = True
    passes = 0
    while improved and passes < max_pass:
        improved = False
        passes += 1
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                cand_len = tour_length(points, cand, start_pos, end)
                if cand_len + 1e-9 < best_len:
                    best, best_len = cand, cand_len
                    improved = True
    return best


def polish_two_opt(
    inst: Instance,
    order: list[int],
    start_pos: np.ndarray | None = None,
    end_pos: np.ndarray | None = None,
    max_pass: int = 20,
) -> tuple[list[int], float]:
    """Run fast 2-opt tour polish on an existing CH list; returns (polished_order, polish_ms)."""
    t0 = time.perf_counter()
    if len(order) <= 2:
        return list(order), (time.perf_counter() - t0) * 1000.0
    s_pos = inst.depot if start_pos is None else start_pos
    e_pos = inst.depot if end_pos is None else end_pos
    pts = inst.pos[order]
    idx = two_opt(pts, list(range(len(order))), s_pos, e_pos, max_pass=max_pass)
    polished = [order[i] for i in idx]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return polished, dt_ms


def kmeans_repair_tsp(
    inst: Instance,
    cfg: EnvConfig,
    k: int | None = None,
    seed: int = 0,
    start_pos: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> list[int]:
    """Fair adaptive-K K-means + energy-aware CH selection + coverage repair (100% CR) + 2-opt."""
    alive_mask = inst.alive if active_mask is None else (inst.alive & active_mask)
    alive_idx = np.where(alive_mask)[0]
    if len(alive_idx) == 0:
        return []
    pos = inst.pos[alive_idx]
    if k is None:
        # Scale-adaptive K balancing G2G compactness and UAV tour length
        k = int(round(4.0 + 1.15 * math.sqrt(len(alive_idx))))
        k = max(2, min(k, len(pos)))
    labels, centers = _kmeans(pos, k, seed=seed)
    ch_ids = []
    seen = set()
    for j in range(centers.shape[0]):
        members = np.where(labels == j)[0]
        if len(members) == 0:
            continue
        g_members = alive_idx[members]
        # Energy-aware centroid representative
        d_c = np.linalg.norm(pos[members] - centers[j], axis=-1)
        score = d_c / (0.4 + inst.res_energy[g_members])
        gid = int(g_members[int(np.argmin(score))])
        if gid not in seen:
            seen.add(gid)
            ch_ids.append(gid)

    # Coverage repair: greedily cover any alive node outside g2g_range of chosen CHs
    n = len(inst.pos)
    dmat = np.linalg.norm(inst.pos[:, None, :] - inst.pos[None, :, :], axis=-1)
    cover = (dmat <= cfg.g2g_range + 1e-9) & inst.alive[:, None] & alive_mask[None, :]
    uncovered = alive_mask.copy()
    selected = np.zeros(n, dtype=bool)
    for ch in ch_ids:
        selected[ch] = True
        uncovered[cover[ch]] = False

    while uncovered.any():
        gains = (cover & uncovered[None, :]).sum(axis=1).astype(np.float64)
        score = gains * (inst.res_energy ** 0.5)
        score = np.where(inst.alive & (~selected) & (gains > 0), score, -1.0)
        best = int(np.argmax(score))
        if score[best] <= 0:
            break
        selected[best] = True
        ch_ids.append(best)
        uncovered[cover[best]] = False

    s_pos = inst.depot if start_pos is None else start_pos
    pts = inst.pos[ch_ids]
    order_local = two_opt(pts, nearest_neighbour(pts, s_pos), s_pos, inst.depot)
    return [ch_ids[i] for i in order_local]


def greedy_tsp(
    inst: Instance,
    cfg: EnvConfig,
    start_pos: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> list[int]:
    """Energy-aware Greedy Set-Cover CH selection + NN & 2-opt TSP."""
    alive_mask = inst.alive if active_mask is None else (inst.alive & active_mask)
    if not alive_mask.any():
        return []
    pos = inst.pos
    dmat = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    cover = (dmat <= cfg.g2g_range + 1e-9) & inst.alive[:, None] & alive_mask[None, :]

    uncovered = alive_mask.copy()
    ch_ids = []
    selected = np.zeros(len(pos), dtype=bool)
    while uncovered.any():
        uncov_bits = ((cover & uncovered[None, :]) * inst.data[None, :]).sum(axis=1)
        score = uncov_bits * (inst.res_energy ** 0.5)
        score = np.where(inst.alive & (~selected) & (uncov_bits > 0), score, -1.0)
        best = int(np.argmax(score))
        if score[best] <= 0:
            break
        selected[best] = True
        ch_ids.append(best)
        uncovered[cover[best]] = False

    s_pos = inst.depot if start_pos is None else start_pos
    pts = inst.pos[ch_ids]
    order_local = two_opt(pts, nearest_neighbour(pts, s_pos), s_pos, inst.depot)
    return [ch_ids[i] for i in order_local]


def aco_joint(
    inst: Instance,
    cfg: EnvConfig,
    n_ants: int = 16,
    n_iters: int = 20,
    alpha: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.2,
    seed: int = 0,
    start_pos: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> list[int]:
    """Joint Covering-Tour Ant Colony Optimization (energy-aware, exact lifetime objective)."""
    rng = np.random.default_rng(seed)
    env = UAVWSNEnv(cfg)
    n = len(inst.pos)
    alive_mask = inst.alive if active_mask is None else (inst.alive & active_mask)
    if not alive_mask.any():
        return []

    s_pos = inst.depot if start_pos is None else start_pos
    coords = np.vstack([inst.pos, s_pos[None, :]])  # node N = start_pos
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    cover = (dmat[:n, :n] <= cfg.g2g_range + 1e-9) & inst.alive[:, None] & alive_mask[None, :]

    tau = np.ones((n + 1, n + 1), dtype=np.float64)
    best_order: list[int] = []
    best_cost = float("inf")

    for _ in range(n_iters):
        ant_orders = []
        ant_costs = []
        for _ in range(n_ants):
            uncovered = alive_mask.copy()
            selected = np.zeros(n, dtype=bool)
            cur = n
            order = []
            while uncovered.any():
                gains = (cover & uncovered[None, :]).sum(axis=1)
                valid = inst.alive & (~selected) & (gains > 0)
                cands = np.where(valid)[0]
                if len(cands) == 0:
                    break
                eta = ((gains[cands].astype(np.float64) ** 1.15) * (inst.res_energy[cands] ** 0.6)) / (dmat[cur, cands] + 60.0)
                score = (tau[cur, cands] ** alpha) * (eta ** beta)
                s_sum = score.sum()
                if s_sum <= 0 or not np.isfinite(s_sum):
                    probs = np.ones(len(cands)) / len(cands)
                else:
                    probs = score / s_sum
                nxt = int(rng.choice(cands, p=probs))
                order.append(nxt)
                selected[nxt] = True
                uncovered[cover[nxt]] = False
                cur = nxt
            m = env.evaluate(inst, order, start_pos=s_pos, active_mask=alive_mask)
            cost = m["weighted_energy_J"]
            ant_orders.append(order)
            ant_costs.append(cost)
            if cost < best_cost:
                best_cost = cost
                best_order = order

        tau *= (1.0 - rho)
        tau = np.clip(tau, 0.05, 20.0)
        top_idx = np.argsort(ant_costs)[:3]
        for idx in top_idx:
            ord_k = ant_orders[idx]
            dep_val = 1e4 / max(1.0, ant_costs[idx])
            prev = n
            for node in ord_k:
                tau[prev, node] += dep_val
                prev = node
            tau[prev, n] += dep_val

    if len(best_order) > 2:
        pts = inst.pos[best_order]
        polished = two_opt(pts, list(range(len(best_order))), s_pos, inst.depot, max_pass=15)
        best_order = [best_order[i] for i in polished]
    return best_order


def offline_ils_ref(
    inst: Instance,
    cfg: EnvConfig,
    restarts: int = 8,
    iters: int = 120,
    seed: int = 0,
) -> list[int]:
    """Strong multi-start Iterated Local Search offline reference solver (for N=30 Optimality Gap)."""
    rng = np.random.default_rng(seed)
    env = UAVWSNEnv(cfg)
    n = len(inst.pos)
    alive_idx = np.where(inst.alive)[0]
    if len(alive_idx) == 0:
        return []
    dmat = np.linalg.norm(inst.pos[:, None, :] - inst.pos[None, :, :], axis=-1)
    cover = (dmat <= cfg.g2g_range + 1e-9) & inst.alive[:, None] & inst.alive[None, :]

    def is_feasible(ch_set: list[int]) -> bool:
        if not ch_set:
            return False
        cov = cover[ch_set].any(axis=0)
        return bool(cov[alive_idx].all())

    def eval_set(ch_set: list[int]) -> tuple[float, list[int]]:
        pts = inst.pos[ch_set]
        loc = two_opt(pts, nearest_neighbour(pts, inst.depot), inst.depot, max_pass=15)
        ord_g = [ch_set[i] for i in loc]
        cost = env.evaluate(inst, ord_g)["weighted_energy_J"]
        return cost, ord_g

    # Diverse initial solutions
    init_sets: list[list[int]] = [
        greedy_tsp(inst, cfg),
        kmeans_repair_tsp(inst, cfg, seed=seed),
        aco_joint(inst, cfg, n_ants=20, n_iters=25, seed=seed),
    ]
    for r in range(max(0, restarts - len(init_sets))):
        uncovered = inst.alive.copy()
        selected = np.zeros(n, dtype=bool)
        chs = []
        while uncovered.any():
            gains = (cover & uncovered[None, :]).sum(axis=1).astype(np.float64)
            noise = rng.uniform(0.6, 1.4, size=n)
            sc = gains * (inst.res_energy ** 0.7) * noise
            sc = np.where(inst.alive & (~selected) & (gains > 0), sc, -1.0)
            best = int(np.argmax(sc))
            if sc[best] <= 0:
                break
            selected[best] = True
            chs.append(best)
            uncovered[cover[best]] = False
        init_sets.append(chs)

    global_best_cost = float("inf")
    global_best_order: list[int] = []

    for init_ch in init_sets:
        cur_set = list(dict.fromkeys(init_ch))
        cur_cost, cur_ord = eval_set(cur_set)
        if cur_cost < global_best_cost:
            global_best_cost, global_best_order = cur_cost, cur_ord

        for _ in range(iters):
            move_type = rng.random()
            cand_set = None
            if move_type < 0.30 and len(cur_set) > 1:
                # Drop a CH
                idx = int(rng.integers(0, len(cur_set)))
                tmp = cur_set[:idx] + cur_set[idx + 1:]
                if is_feasible(tmp):
                    cand_set = tmp
            elif move_type < 0.75:
                # Replace one CH with an unselected alive node
                in_set = set(cur_set)
                out_nodes = [int(i) for i in alive_idx if int(i) not in in_set]
                if out_nodes:
                    idx = int(rng.integers(0, len(cur_set)))
                    rep = out_nodes[int(rng.integers(0, len(out_nodes)))]
                    tmp = cur_set[:idx] + [rep] + cur_set[idx + 1:]
                    if is_feasible(tmp):
                        cand_set = tmp
            else:
                # Add a new CH to reduce WSN energy
                in_set = set(cur_set)
                out_nodes = [int(i) for i in alive_idx if int(i) not in in_set]
                if out_nodes:
                    add_node = out_nodes[int(rng.integers(0, len(out_nodes)))]
                    cand_set = cur_set + [add_node]

            if cand_set is not None:
                c_cost, c_ord = eval_set(cand_set)
                if c_cost < cur_cost - 1e-6:
                    cur_set, cur_cost, cur_ord = cand_set, c_cost, c_ord
                    if cur_cost < global_best_cost:
                        global_best_cost, global_best_order = cur_cost, cur_ord

    return global_best_order


def run_baseline(
    name: str,
    inst: Instance,
    env: UAVWSNEnv,
    seed: int = 0,
    start_pos: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> dict:
    t0 = time.perf_counter()
    if name == "kmeans_repair_tsp":
        order = kmeans_repair_tsp(inst, env.cfg, seed=seed, start_pos=start_pos, active_mask=active_mask)
    elif name == "greedy_tsp":
        order = greedy_tsp(inst, env.cfg, start_pos=start_pos, active_mask=active_mask)
    elif name == "aco_joint":
        order = aco_joint(inst, env.cfg, seed=seed, start_pos=start_pos, active_mask=active_mask)
    elif name == "offline_ils":
        order = offline_ils_ref(inst, env.cfg, seed=seed)
    else:
        raise ValueError(f"Unknown baseline: {name}")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    m = env.evaluate(inst, order, start_pos=start_pos, active_mask=active_mask)
    m["order"] = order
    m["time_ms"] = dt_ms
    return m
