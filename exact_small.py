"""Exact reference for the small, constant-rate, single-UAV problem.

Enumerate all covers and solve the closed Euclidean tour for every subset with
one Bellman--Held--Karp table. The member assignment is order-independent only
in the absence of distance ties. Reject ambiguous cases rather than silently
optimizing a different tie rule.
"""

from __future__ import annotations

import numpy as np

from env import EnvConfig, Instance, UAVWSNEnv


def exact_cover_tour(inst: Instance, cfg: EnvConfig) -> dict:
    active = np.flatnonzero(inst.alive)
    n = len(active)
    if not 1 <= n <= 18:
        raise ValueError("exact reference needs 1 to 18 active sensors")
    xy = inst.pos[active]
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    if (np.diff(np.sort(d, axis=1), axis=1) == 0).any():
        raise ValueError("equal member distances could make assignment order-dependent")
    base = np.linalg.norm(xy - inst.depot, axis=-1)
    bits = 1 << np.arange(n)
    masks = np.arange(1 << n)
    members = (masks[:, None] & bits) != 0
    sizes = members.sum(axis=1)
    # dp[S,j] is the shortest depot-to-j path through exactly S.
    dp = np.full((1 << n, n), np.inf)
    dp[bits, np.arange(n)] = base
    for count in range(2, n + 1):
        level = masks[sizes == count]
        for j, bit in enumerate(bits):
            reached = level[(level & bit) != 0]
            dp[reached, j] = np.min(dp[reached ^ bit] + d[j], axis=1)

    # Every bit incurs one A2G transmission at its chosen head. Non-head
    # bits additionally require a member transmission and head reception.
    res = np.maximum(inst.res_energy[active], 1e-6)
    data = inst.data[active]
    uplink = cfg.e_tx_circuit + cfg.e_amp_a2g * cfg.height**2
    sensor = np.zeros(len(masks))
    feasible = masks != 0
    for i in range(n):
        nearest = np.argmin(np.where(members, d[i], np.inf), axis=1)
        dist = d[i, nearest]
        feasible &= dist <= cfg.g2g_range + 1e-9
        ground = (cfg.e_tx_circuit + cfg.e_amp_g2g * dist**2) / res[i] + cfg.e_rx_circuit / res[nearest]
        sensor += data[i] * (uplink / res[nearest] + (nearest != i) * ground)
    length = np.min(dp + base, axis=1)
    costs = (
        cfg.p_fly / cfg.speed * length
        + cfg.p_hover * data.sum() / cfg.a2g_rate_ref
        + cfg.w_wsn * sensor
    )
    best = int(np.argmin(np.where(feasible, costs, np.inf)))
    subset = best
    last = int(np.argmin(dp[subset] + base))
    rev = []
    while subset:
        rev.append(int(active[last]))
        subset ^= int(bits[last])
        if subset:
            last = int(np.argmin(dp[subset] + d[last]))
    order = rev[::-1]
    result = UAVWSNEnv(cfg).evaluate(inst, order)
    if result["collection_ratio"] != 1 or not np.isclose(
        result["weighted_energy_J"], costs[best], rtol=1e-11, atol=1e-7
    ):
        raise ArithmeticError("DP and independent simulator disagree")
    return {
        "order": order,
        "optimum_J": result["weighted_energy_J"],
        "feasible_sets": int(feasible.sum()),
        "nonempty_sets": len(masks) - 1,
    }
