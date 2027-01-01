"""Independent checks from the saved layout vectors, with no model dependency.

The main signed-rank code uses SciPy midranks and a lower-tail recurrence.
Here we count both tails of the full permutation distribution and compute
the ranks from pairwise comparisons. An external run needs only NumPy,
wasa_statistics.json and wasa_split_sensitivity.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results"


def exact_probabilities(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not 0 < len(x) <= 50 or not np.isfinite(x).all():
        raise ValueError("expected 1 to 50 finite paired observations")
    d = x[np.abs(x) > 1e-9]
    n = len(d)
    positive = int((d > 0).sum())
    sign_count = sum(
        math.comb(n, i) for i in range(n + 1) if abs(2 * i - n) >= abs(2 * positive - n)
    )
    # Twice the midrank is the sum of the first and last ranks of the group.
    a = np.abs(d)
    ranks = 1 + (a[:, None] > a).sum(1) + (a[:, None] >= a).sum(1)
    total = n * (n + 1)
    actual = abs(2 * int(ranks[d > 0].sum()) - total)
    # Coefficients of the product of (1 + z^rank), including all ties.
    # At most 2^50 sign patterns, so integer coefficients fit in int64.
    coefficients = np.ones(1, dtype=np.int64)
    for rank in ranks:
        new = np.zeros(len(coefficients) + rank, dtype=np.int64)
        new[: len(coefficients)] = coefficients
        new[rank:] += coefficients
        coefficients = new
    if len(coefficients) != total + 1 or coefficients.sum() != (1 << n):
        raise ArithmeticError("invalid randomization distribution")
    extreme = np.abs(2 * np.arange(total + 1) - total) >= actual
    rank_count = int(coefficients[extreme].sum())
    return {
        "n": len(x),
        "positive": positive,
        "negative": n - positive,
        "ties": len(x) - n,
        "p_exact": rank_count / (1 << n),
        "p_sign": sign_count / (1 << n),
    }


def interval(x, seed, draws):
    indices = np.random.default_rng(seed).integers(0, len(x), (draws, len(x)))
    ordered = np.sort(x[indices].sum(1) / len(x))
    result = []
    for fraction in (0.025, 0.975):
        i = fraction * (draws - 1)
        lo = int(i)
        result.append(ordered[lo] + (i - lo) * (ordered[lo + 1] - ordered[lo]))
    return result


def step_down(raw):
    names = list(raw)
    values = np.array([raw[key] for key in names])
    idx = values.argsort(kind="stable")
    adjusted = np.maximum.accumulate(values[idx] * np.arange(len(values), 0, -1))
    return {names[i]: min(p, 1.0) for i, p in zip(idx, adjusted, strict=True)}


def same_p(actual, expected, label):
    # An absolute tolerance could miss even an order-of-magnitude error in a small p.
    if not 0 < actual <= 1 or not math.isclose(actual, expected, rel_tol=2e-14, abs_tol=0):
        raise ValueError(f"{label}: probability {actual} vs {expected}")


def verify(stats, restricted):
    draws, seed = stats["bootstrap_draws"], stats["bootstrap_seed"]
    if (draws, seed) != (10000, 1771):
        raise ValueError("unexpected bootstrap protocol")
    estimates = {}
    for family, tests in stats["tests"].items():
        if family == "factorial":
            tests = {n + "_" + k: e for n, group in tests.items() for k, e in group.items()}
        if tests.keys() != restricted["tests"][family].keys():
            raise ValueError("mismatched families")
        for key, entry in tests.items():
            estimates[family, key] = {**entry, **stats["sensitivity_checks"][family][key]}
    sizes = {}
    for variant in ("original", "restricted"):
        full = variant == "original"
        ranks, signs = {}, {}
        for name, primary in estimates.items():
            family, key = name
            design = restricted["design"][family][key]
            original = np.array(design["original_by_layout"], dtype=float)
            included = [i for i in range(len(original)) if i not in design["omit_zero_based"]]
            x = original if full else original[included]
            entry = primary if full else restricted["tests"][family][key]
            state = exact_probabilities(x)
            for field in ("n", "positive", "negative", "ties"):
                if entry[field] != state[field]:
                    raise ValueError(f"{name}: unexpected {field}")
            avg = math.fsum(x) / len(x)
            for value in (entry["mean"], math.fsum(entry["by_seed"]) / 5):
                if not math.isclose(avg, value, rel_tol=1e-12, abs_tol=1e-9):
                    raise ValueError(f"{name}: inconsistent mean")
            if entry["median"] != np.median(x):
                raise ValueError(f"{name}: inconsistent median")
            if not np.allclose(interval(x, seed, draws), entry["ci95"], rtol=1e-12, atol=1e-10):
                raise ValueError(f"{name}: inconsistent paired interval")
            for field in ("p_exact", "p_sign"):
                same_p(entry[field], state[field], (name, field))
            ranks[name], signs[name] = state["p_exact"], state["p_sign"]
        for raw, local, global_field in (
            (ranks, "p_holm", "signed_rank_p_holm_all"),
            (signs, "sign_p_holm", "sign_p_holm_all"),
        ):
            pooled = step_down(raw)
            for family in stats["tests"]:
                subset = step_down({k: v for k, v in raw.items() if k[0] == family})
                for name in subset:
                    entry = estimates[name] if full else restricted["tests"][family][name[1]]
                    if entry["family_size"] != len(subset):
                        raise ValueError("wrong number of tests in family " + family)
                    same_p(entry[local], subset[name], (name, local))
                    same_p(entry[global_field], pooled[name], (name, global_field))
        sizes[variant] = len(ranks)
    return {
        "checked_contrasts": sizes,
        "checked_families": len(stats["tests"]),
        "statistics": [
            "counts",
            "means",
            "medians",
            "percentile_intervals",
            "exact_signed_rank",
            "exact_sign",
            "within_family_holm",
            "pooled_holm",
        ],
    }


if __name__ == "__main__":
    stats = json.loads((ROOT / "wasa_statistics.json").read_text())
    restricted = json.loads((ROOT / "wasa_split_sensitivity.json").read_text())
    verified = verify(stats, restricted)
    if verified != restricted["independent_check"]:
        raise ValueError("outdated independent check")
    print(verified)
