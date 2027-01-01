"""Paired inference on independent layouts, conditional on the five fitted models."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest, rankdata

TOL = 1e-9
DRAWS = 10000
BOOTSTRAP_SEED = 1771


def holm(tests):
    """Holm step-down adjustment over exactly the supplied family."""
    adjusted = {}
    value = 0.0
    for i, name in enumerate(sorted(tests, key=tests.get)):
        p = tests[name]
        if not (0 <= p <= 1):
            raise ValueError("invalid probability")
        value = max(value, min(1.0, (len(tests) - i) * p))
        adjusted[name] = value
    return adjusted


def signed_rank_exact(diff):
    """Conditional two-sided signed-rank p, including ties by midranks.

    Delete zeros, double the ranks to make midranks integral and count all
    sign patterns via subset-sum dynamic programming. The null conditions
    on the magnitudes and assigns independent fair signs. This tests symmetry
    about zero. It is not a general test of equality of means.
    """
    delta = np.asarray(diff, dtype=float)
    if delta.ndim != 1 or not np.isfinite(delta).all():
        raise ValueError("expected finite 1-D differences")
    delta = delta[np.abs(delta) > TOL]
    if delta.size == 0:
        return 1.0
    ranks = np.rint(2 * rankdata(np.abs(delta), method="average")).astype(int)
    target = int(ranks[delta > 0].sum())
    total = int(ranks.sum())
    tail = min(target, total - target)
    # Complementing all signs swaps the tails. Include a central observation
    # only once when the two tails meet.
    if tail * 2 == total:
        return 1.0
    counts = [1] + [0] * tail
    for rank in ranks.tolist():
        for k in range(tail, rank - 1, -1):
            counts[k] += counts[k - rank]
    return (2 * sum(counts)) / (1 << len(delta))


def mean_ci(diff):
    diff = np.asarray(diff)
    bootstrap = np.random.default_rng(BOOTSTRAP_SEED).choice(diff, (DRAWS, len(diff)), replace=True)
    return np.quantile(bootstrap.mean(axis=1), [0.025, 0.975]).tolist()


class PairedEstimate(dict):
    """Retain matched measurements during analysis without duplicating raw JSON.

    The public mapping contains summary statistics only. Its private, read-only
    copy of the input supports paired exclusions while all seed rows are still
    available. A deserialized summary cannot be used as raw evidence.
    """

    def __init__(self, matrix):
        x = np.array(matrix, dtype=float, copy=True)
        if x.ndim != 2 or x.shape[0] != 5 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("expected five finite rows with at least one layout")
        x.flags.writeable = False
        self._measurements = x
        super().__init__(_estimate(x))

    def omit_layouts(self, indices):
        indices = list(indices)
        if len(indices) != len(set(indices)) or any(
            not isinstance(i, int) or i < 0 or i >= self["n"] for i in indices
        ):
            raise ValueError("invalid layout exclusion")
        # Even np.delete(x, [], axis=1) can transpose memory strides and
        # change the last bits of floating-point reductions. Preserve the
        # original summation order for any unaffected contrast.
        if not indices:
            return PairedEstimate(self._measurements)
        return PairedEstimate(np.ascontiguousarray(np.delete(self._measurements, indices, axis=1)))

    def layout_differences(self):
        return self._measurements.mean(axis=0).tolist()


def _estimate(x):
    d = x.mean(axis=0)
    pos = int(np.count_nonzero(d > TOL))
    neg = int(np.count_nonzero(d < -TOL))
    sign_p = binomtest(pos, pos + neg).pvalue if pos + neg else 1.0
    return {
        "n": len(d),
        "positive": pos,
        "negative": neg,
        "ties": len(d) - pos - neg,
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "ci95": mean_ci(d),
        "by_seed": x.mean(axis=1).tolist(),
        "p_exact": signed_rank_exact(d),
        "p_sign": float(sign_p),
    }


def contrast(matrix):
    """Average seed differences within each topology before any inference.

    Store all seed means as a separate descriptive check of stability under
    training variation. No topology/seed cell is counted as an independent
    topology. Positive and negative refer to the actual supplied differences.
    """
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or x.shape[0] != 5 or x.shape[1] not in (20, 30, 50) or not np.isfinite(x).all():
        raise ValueError("expected 5 seeds by 20, 30 or 50 topologies")
    return PairedEstimate(x)


def adjust_family(results):
    for key, p in holm({name: v["p_exact"] for name, v in results.items()}).items():
        results[key]["p_holm"] = p
        results[key]["family_size"] = len(results)
    return results


def robustness(families):
    """Secondary exact sign tests and descriptive leave-one-training-seed-out results.

    Keep the very same multiplicity families as for the signed-rank analyses.
    Removing one row changes the trained/restart sample but keeps every layout.
    """
    checked = {}
    for name, tests in families.items():
        if name == "factorial":
            tests = {n + "_" + k: entry for n, case in tests.items() for k, entry in case.items()}
        adjusted = holm({k: entry["p_sign"] for k, entry in tests.items()})
        blocks = {}
        for k, entry in tests.items():
            means = np.array(entry["by_seed"])
            if means.shape != (5,) or entry["family_size"] != len(tests):
                raise ValueError(f"unexpected paired family or seed count for {name}/{k}")
            if not math.isclose(float(means.mean()), entry["mean"], rel_tol=1e-10, abs_tol=1e-9):
                raise ValueError("seed and layout averages disagree")
            remaining = (means.sum() - means) / 4
            blocks[k] = {
                "mean": entry["mean"],
                "leave_one_seed_out": remaining.tolist(),
                "min": float(remaining.min()),
                "max": float(remaining.max()),
                "stable_direction": bool((remaining > TOL).all() or (remaining < -TOL).all()),
                "sign_p_holm": adjusted[k],
                "signed_rank_p_holm": entry["p_holm"],
                "family_size": len(tests),
            }
        checked[name] = blocks
    return checked


def pooling_effects(block):
    """Three one-at-a-time changes, the joint change, and seven factorial contrasts.

    For a selected set of factors, take successive sum-minus-mean differences.
    Average over the remaining factors, keeping each seed and layout paired.
    """
    from itertools import combinations, product

    if set(block) != {"".join(code) for code in product("MS", repeat=3)}:
        raise ValueError("all eight pooling regimes are required")
    effects = {
        name: block[code] - block["MMM"]
        for name, code in (("local", "SMM"), ("uav", "MSM"), ("pointer", "MMS"), ("all", "SSS"))
    }
    labels = ("local", "uav", "pointer")
    for k in range(1, 4):
        for selected in combinations(range(3), k):
            name = ("marginal_" if k == 1 else "interaction_") + "_".join(
                labels[i] for i in selected
            )
            terms = [
                value * math.prod(1 if code[j] == "S" else -1 for j in selected)
                for code, value in block.items()
            ]
            effects[name] = sum(terms) / (2 ** (3 - k))
    return effects


def factorial(groups):
    """Adjust the full family across contrasts and evaluated sizes."""
    result = {}
    family = {}
    for size, block in groups.items():
        result[size] = {k: contrast(values) for k, values in pooling_effects(block).items()}
        family.update({size + "_" + name: r for name, r in result[size].items()})
    adjust_family(family)
    return result


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray, lower_is_better: bool = True) -> dict:
    """Historical two-sided normal approximation with continuity and tie corrections."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 1 or not a_arr.size:
        raise ValueError("expected nonempty paired vectors")
    if not np.isfinite(a_arr).all() or not np.isfinite(b_arr).all():
        raise ValueError("expected finite measurements")
    diff = (b_arr - a_arr) if lower_is_better else (a_arr - b_arr)
    n = len(diff)
    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    nz = diff[np.abs(diff) > 1e-9]
    m = len(nz)
    if m == 0:
        p_w = 1.0
    else:
        abs_d = np.abs(nz)
        order = np.argsort(abs_d)
        sorted_abs = abs_d[order]
        ranks_sorted = np.empty(m, dtype=np.float64)
        tie_term = 0.0
        i = 0
        while i < m:
            j = i + 1
            while j < m and abs(sorted_abs[j] - sorted_abs[i]) <= 1e-12:
                j += 1
            avg_r = 0.5 * (i + 1 + j)
            ranks_sorted[i:j] = avg_r
            t_len = j - i
            if t_len > 1:
                tie_term += t_len * (t_len * t_len - 1.0)
            i = j
        ranks = np.empty(m, dtype=np.float64)
        ranks[order] = ranks_sorted
        w_pos = float(np.sum(ranks[nz > 0]))
        mean_w = m * (m + 1.0) / 4.0
        var_w = (m * (m + 1.0) * (2.0 * m + 1.0) - 0.5 * tie_term) / 24.0
        if var_w <= 1e-12:
            p_w = 1.0
        else:
            z_w = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
            p_w = 2.0 * _norm_sf(max(0.0, z_w))

    mean_a = float(np.mean(a_arr))
    mean_b = float(np.mean(b_arr))
    pct_diff = (
        100.0 * (mean_b - mean_a) / max(abs(mean_b), 1e-9)
        if lower_is_better
        else 100.0 * (mean_a - mean_b) / max(abs(mean_b), 1e-9)
    )
    return {
        "n": n,
        "wins": wins,
        "ties": ties,
        "win_rate_pct": 100.0 * wins / max(1, n),
        "saving_pct": float(pct_diff),
        "p_wilcoxon": float(p_w),
    }
