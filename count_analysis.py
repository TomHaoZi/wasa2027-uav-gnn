"""Review classical search budgets, head-count variation and cost trade-offs."""

from __future__ import annotations

import numpy as np

from env import EnvConfig, UAVWSNEnv, make_instance
from paired_stats import adjust_family, contrast
from run_count_control import INSTANCES, SCALES, SCENES, SEEDS, K, W, counts


def verify_counts(name, block, references, baselines=None):
    """Recompute both winning scores from their routes and check restart pairing."""
    n, layout, first = SCENES[name]
    if (n, layout, first) != (block["n"], block["layout"], block["instance_seed0"]):
        raise ValueError("mismatched deployment")
    rows = block["by_seed_and_instance"]
    if block["cluster_counts"] != counts(n) or len(rows) != len(SEEDS):
        raise ValueError("unexpected cluster counts or seeds")
    env = UAVWSNEnv(EnvConfig())
    deployments = [
        make_instance(n, env.cfg, seed=first + i, layout=layout) for i in range(INSTANCES)
    ]
    data = {
        k: np.zeros((len(SEEDS), INSTANCES))
        for k in (
            "proposal_J",
            "refined_J",
            "heads",
            "cpu_ms",
            "wall_ms",
            "winning_k",
            "length_m",
            "uav_J",
            "balanced_node_J",
        )
    }
    choices = np.zeros(len(SCALES), dtype=int)
    for s, seed in enumerate(rows):
        if len(seed) != INSTANCES:
            raise ValueError("missing deployment")
        for i, (r, inst) in enumerate(zip(seed, deployments, strict=True)):
            c = np.asarray(r["candidate_costs_J"], dtype=float)
            if c.shape != (K,) or not np.isfinite(c).all() or not np.all(c > 0):
                raise ValueError("incomplete candidate bank")
            j = r["chosen_index"]
            if j != np.argmin(c) or r["refined_J"] > c[j]:
                raise ValueError("wrong winning proposal or nonmonotone JPR")
            if baselines is not None and s == 0:
                np.testing.assert_allclose(c[0], baselines[i], rtol=1e-11)
            if references is not None and r["refined_J"] < references[i] - 1e-6:
                raise ValueError("refined cover beats exact reference")
            for stage, cost in (("proposal", c[j]), ("refined", r["refined_J"])):
                order = r[stage + "_order"]
                if not order or len(set(order)) != len(order) or min(order) < 0 or max(order) >= n:
                    raise ValueError("invalid tour")
                m = env.evaluate(inst, order)
                if m["collection_ratio"] != 1 or not np.isclose(m[W], cost, rtol=1e-11, atol=1e-8):
                    raise ValueError("route or cost mismatch")
                data[stage + "_J"][s, i] = cost
            choices[j % len(SCALES)] += 1
            data["winning_k"][s, i] = block["cluster_counts"][j]
            for key in ("cpu_ms", "wall_ms"):
                if not np.isfinite(r[key]) or r[key] <= 0:
                    raise ValueError("invalid duration")
                data[key][s, i] = r[key]
            for key, field in (
                ("heads", "n_ch"),
                ("length_m", "route_length_m"),
                ("uav_J", "uav_energy_J"),
                ("balanced_node_J", "node_energy_J"),
            ):
                data[key][s, i] = m[field]
    return data, choices.tolist()


def compare_counts(raw, control, scaling, baseline_name):
    """Test a fixed cluster count, a count grid and an expanded restart budget.

    The large budget pools five K-means runs per topology. Its comparator stays
    fixed when taking the mean over neural seeds and when omitting a policy.
    """
    if (raw["seeds"], raw["instances"], raw["proposals"], tuple(raw["scale_cycle"])) != (
        SEEDS,
        INSTANCES,
        K,
        SCALES,
    ) or raw["scenes"].keys() != SCENES.keys():
        raise ValueError("unexpected count study design")
    out, grid, expanded, parts = {}, {}, {}, {}
    cfg = EnvConfig()
    for name, scene in control.items():
        base = None
        opt = None
        if name in scaling:
            base = [r[baseline_name]["cost_J"] for r in scaling[name]["baselines"]]
        else:
            opt = np.array([r["optimum_J"] for r in scene["exact"]])
        data, choices = verify_counts(name, raw["scenes"][name], opt, base)
        v = data["refined_J"]
        a, b = (scene[k]["by_seed_and_instance"] for k in ("aero", "kmeans"))
        x, y = (np.asarray(obs["refined_J"]) for obs in (a, b))
        z = y.min(axis=0)
        grid[name + "_aero"] = contrast(x - v)
        grid[name + "_fixed"] = contrast(y - v)
        expanded[name] = contrast(x - z)
        du = np.subtract(a["uav_J"], b["uav_J"])
        dg = cfg.w_wsn * np.subtract(a["balanced_node_J"], b["balanced_node_J"])
        dl = np.subtract(a["length_m"], b["length_m"])
        np.testing.assert_allclose(x - y, du + dg, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(du, dl * cfg.p_fly / cfg.speed, rtol=1e-10, atol=1e-8)
        parts[name + "_flight"] = contrast(du)
        parts[name + "_ground"] = contrast(dg)
        parts[name + "_heads"] = contrast(np.subtract(a["heads"], b["heads"]))
        summary = {"counts": counts(scene["n"]), "winning_scale_frequencies": choices}
        for key, values in data.items():
            summary[key] = float(values.mean())
            summary[key + "_std"] = float(values.mean(axis=1).std(ddof=1))
        if opt is not None:
            summary["gap_pct"] = float(100 * (v / opt - 1).mean())
        out[name] = {
            "varied_count": summary,
            "pooled_fixed_count": {
                "starts": K * len(SEEDS),
                "jpr_calls": len(SEEDS),
                "refined_J": float(z.mean()),
                "cpu_ms": float(np.asarray(b["cpu_ms"]).sum(axis=0).mean()),
                "by_layout_J": z.tolist(),
            },
        }
    return out, {
        "count_grid": adjust_family(grid),
        "expanded": adjust_family(expanded),
        "components": adjust_family(parts),
    }
