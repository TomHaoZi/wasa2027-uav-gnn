"""Delete reused generator draws from complete paired blocks and repeat inference.

Keep the original family boundaries, even for unchanged contrasts. Changing
a single p-value can also change adjusted decisions on other endpoints.
"""

from __future__ import annotations

from paired_stats import TOL, PairedEstimate, adjust_family, holm

ALPHA = 0.05
SCALING = {
    "control",
    "control_cpu",
    "exact_gaps",
    "exact_bounds",
    "extensions",
    "control_stages",
    "count_grid",
    "components",
    "expanded",
    "scaling",
    "single",
    "classical",
    "full_vs_ps",
    "cpu",
    "grid_cpu",
    "grid_neural",
}
CONDITIONS = {
    "pre": ("pre",),
    "mid": ("uniform100", "mid_mask"),
    "wind": ("uniform100", "wind_direction"),
    "burst": ("uniform100", "burst_loads"),
    "urban": ("uniform100", "urban_scene"),
}
SENSITIVITY = ("w25", "w50", "w100", "w200", "R180", "R260")


def streams(family, key):
    """The deployment and any additional condition draws behind one contrast."""
    first = key.split("_", 1)[0]
    if family in SCALING:
        return (first,)
    if family in ("operators", "merge_control"):
        return (first + "100",)
    if family in ("messages", "slope", "factorial", "fleet", "fleet_grid", "fleet_matched"):
        return ("uniform" + first,)
    if family == "refit100":
        family = "disjoint"
    if family in ("heldout", "disjoint"):
        if first == "interaction":
            return (family + "_uniform", family + "_clustered")
        return (family + "_" + first,)
    if family in ("lifetime", "life_single", "life_matched", "life_grid"):
        return ("lifetime",)
    if family in ("insertion", "refit500", "stop_time"):
        return ("insertion",)
    if family in ("concentration", "population"):
        return ("cloud",)
    if family in ("concentration_disjoint", "population_disjoint"):
        return ("cloud_disjoint",)
    if family == "urban":
        return CONDITIONS["urban"]
    if family in ("shifts", "grid_transfer"):
        return ("sensitivity",) if key in SENSITIVITY else CONDITIONS[key]
    raise ValueError("unmapped test family " + family)


def excluded(family, key, n, audit):
    names = streams(family, key)
    source = audit["layout_streams"]
    if names[0] not in source:
        raise ValueError(f"unknown deployment stream for {family}/{key}")
    drop = set()
    for name in names:
        # One cloud observation consists of two consecutive independent fields.
        stride = 2 if name in ("cloud", "cloud_disjoint") else 1
        if name in source:
            count = source[name][-1]
            # Fleet experiments use just the first 30 of 50 common layouts.
            expected = 30 if family.startswith("fleet") else count // stride
            if n != expected or n * stride > count:
                raise ValueError(f"inconsistent layout count for {family}/{key}")
        for i in audit["exclude_indices"].get(name, []):
            if not isinstance(i, int) or i < 0 or (name in source and i >= source[name][-1]):
                raise ValueError("invalid generator index")
            if i // stride < n:
                drop.add(i // stride)
    return sorted(drop)


def flatten(tests):
    for family, entries in tests.items():
        if family == "factorial":
            entries = {n + "_" + k: v for n, block in entries.items() for k, v in block.items()}
        yield family, entries


def corrections(families):
    """Apply the same within-family and study-wide tests to the retained units."""
    for rows in families.values():
        adjust_family(rows)
        sign = holm({key: entry["p_sign"] for key, entry in rows.items()})
        for key, entry in rows.items():
            entry["sign_p_holm"] = sign[key]
    for raw, label in (("p_exact", "signed_rank"), ("p_sign", "sign")):
        all_p = holm(
            {
                (name, key): entry[raw]
                for name, rows in families.items()
                for key, entry in rows.items()
            }
        )
        for (name, key), p in all_p.items():
            families[name][key][label + "_p_holm_all"] = p


def direction(value):
    return int(value > TOL) - int(value < -TOL)


def analyze(stats, splits):
    audit = splits["cross_size"]
    filtered, provenance = {}, {}
    affected = 0
    used = set()
    tests = dict(flatten(stats["tests"]))
    for family, entries in tests.items():
        filtered[family], provenance[family] = {}, {}
        for key, estimate in entries.items():
            if not isinstance(estimate, PairedEstimate):
                raise TypeError(f"{family}/{key} requires the original matched observations")
            names = streams(family, key)
            used.update(names)
            indices = excluded(family, key, estimate["n"], audit)
            if indices:
                affected += 1
            provenance[family][key] = {
                "streams": list(names),
                "omit_zero_based": indices,
                "original_by_layout": estimate.layout_differences(),
            }
            filtered[family][key] = estimate.omit_layouts(indices)
    if set(audit["exclude_indices"]) - used:
        raise ValueError("unaccounted generator reuse")
    corrections(filtered)
    changes = {
        field: []
        for field in (
            "direction",
            "p_holm",
            "sign_p_holm",
            "signed_rank_p_holm_all",
            "sign_p_holm_all",
        )
    }
    for family, entries in tests.items():
        for key, old in entries.items():
            tag = family + "/" + key
            new = filtered[family][key]
            checks = stats["sensitivity_checks"][family][key]
            if new["n"] == old["n"] and any(new[k] != v for k, v in old.items() if k != "p_holm"):
                raise ValueError("changed estimate without exclusions for " + tag)
            for field, changed in changes.items():
                if field == "direction":
                    differs = direction(old["mean"]) != direction(new["mean"])
                else:
                    before = old[field] if field == "p_holm" else checks[field]
                    differs = (before < ALPHA) != (new[field] < ALPHA)
                if differs:
                    changed.append(tag)
    return {
        "rule": (
            "Delete any matched deployment or scenario using an input generator seed "
            "from any training or validation stream. Drop full pairs for cloud and "
            "interaction contrasts, keeping all five policy or restart rows together. "
            "Retain original multiplicity families and adjust all hypotheses again."
        ),
        "summary": {
            "alpha": ALPHA,
            "distinct_generator_seeds": audit["distinct_generator_seeds"],
            "total_contrasts": sum(map(len, filtered.values())),
            "affected_contrasts": affected,
            "change_counts": {k: len(v) for k, v in changes.items()},
        },
        "changes": changes,
        "design": provenance,
        "tests": filtered,
    }
