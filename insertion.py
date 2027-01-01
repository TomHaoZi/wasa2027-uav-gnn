"""Exact single-stop insertion diagnostic for the standard constant-rate model.

See docs/insertion.md. This is separate from JPR and from its evaluation cap.
"""

from __future__ import annotations

import math

import numpy as np

from env import Instance, UAVWSNEnv

TOL = 1e-6
W = "weighted_energy_J"


class InsertionCosts:
    """Precompute battery-weighted cost by head (row) and bit origin (column)."""

    def __init__(self, inst: Instance, env: UAVWSNEnv):
        if type(env) is not UAVWSNEnv:
            raise TypeError("the marginal formula assumes the standard environment")
        self.inst, self.env = inst, env
        cfg = env.cfg
        self.ids = ids = np.flatnonzero(inst.alive)
        if not len(ids):
            raise ValueError("need an active sensor")
        self.lookup = {int(sensor): i for i, sensor in enumerate(ids)}
        points = np.vstack([inst.pos[ids], inst.depot])
        self.dist = d = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        charge = np.maximum(inst.res_energy[ids], 1e-6)
        forward = cfg.e_tx_circuit + cfg.e_amp_a2g * cfg.height**2
        unit = (cfg.e_tx_circuit + cfg.e_amp_g2g * d[:-1, :-1] ** 2) / charge[None, :]
        unit += (cfg.e_rx_circuit + forward) / charge[:, None]
        np.fill_diagonal(unit, forward / charge)
        self.radio = unit * inst.data[ids][None, :] * cfg.w_wsn
        self.cruise = cfg.p_fly / cfg.speed

    def changes(self, tour):
        """Return candidate IDs and exact objective changes by candidate and gap.

        Gap t is immediately before the current stop at index t. Gap len(tour)
        precedes the return to depot. The last matrix row/column in dist is depot.
        """
        if not tour or len(tour) != len(set(tour)) or any(i not in self.lookup for i in tour):
            raise ValueError("expected a nonempty list of distinct active heads")
        heads = np.array([self.lookup[i] for i in tour])
        d = self.dist
        current = d[heads, :-1]
        idx = current.argmin(axis=0)
        cols = np.arange(len(self.ids))
        nearest = current[idx, cols]
        if np.any(nearest > self.env.cfg.g2g_range + 1e-9):
            raise ValueError("expected a covering tour")
        free = np.ones(len(cols), dtype=bool)
        free[heads] = False
        x = cols[free]
        edge = np.r_[-1, heads, -1]
        added = d[x, :][:, edge]
        delta = self.cruise * (added[:, 1:] + added[:, :-1] - d[edge[1:], edge[:-1]])

        # Old stops retain their relative order. A strictly closer member
        # switches in every gap. A tied member switches only in the prefix.
        diff = self.radio[x] - self.radio[heads[idx], cols]
        link = d[x, :-1]
        delta += np.where(link < nearest, diff, 0.0).sum(axis=1, keepdims=True)
        row, col = np.nonzero(link == nearest)
        if row.size:
            tied = np.zeros_like(delta)
            np.add.at(tied, (row, idx[col]), diff[row, col])
            delta += np.cumsum(tied[:, ::-1], axis=1)[:, ::-1]
        return self.ids[x], delta

    def best(self, tour):
        candidates, delta = self.changes(tour)
        if not len(candidates):
            return None
        row, gap = np.unravel_index(delta.argmin(), delta.shape)
        return int(candidates[row]), int(gap), float(delta[row, gap])

    def score(self, tour):
        m = self.env.evaluate(self.inst, tour)
        if m["collection_ratio"] != 1 or m["n_ch"] != len(tour):
            raise ValueError("invalid order or lost coverage")
        return {k: float(m[k]) for k in (W, "node_energy_J", "uav_energy_J", "route_length_m")}

    def descend(self, order):
        tour = list(map(int, order))
        start = self.score(tour)
        metrics = start
        moves = []
        while True:
            best = self.best(tour)
            if best is None or best[2] >= -TOL:
                break
            sensor, gap, delta = best
            tour.insert(gap, sensor)
            result = self.score(tour)
            actual = result[W] - metrics[W]
            if actual >= -TOL or not math.isclose(actual, delta, rel_tol=1e-9, abs_tol=1e-7):
                raise ArithmeticError("insertion does not match full rescoring")
            metrics = result
            moves.append([sensor, gap, result[W]])
        return {
            "initial_order": list(map(int, order)),
            "initial": start,
            "edits": moves,
            "final_order": tour,
            "final": metrics,
            "next_delta_J": None if best is None else best[2],
        }
