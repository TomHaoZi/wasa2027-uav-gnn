"""Make all inferential families readable without parsing the simulation logs."""

from __future__ import annotations

import re
from pathlib import Path

OUT = Path(__file__).resolve().parent / "docs" / "paired_results.md"

# Ordered by research question, never by effect size or significance.
FAMILIES = {
    "control": (
        "Matched starts",
        "AeroGraph minus fixed-count K-means. Each method has 16 starts and one JPR call.",
    ),
    "exact_gaps": (
        "Exact optimality gaps at 15 sensors",
        "AeroGraph minus the named K-means method in percentage points of the optimum. Total is the sum of visit order, placement given the count, and final head count given the best placement and order.",
    ),
    "exact_bounds": (
        "Limits of refinement without insertions",
        "AeroGraph minus the named K-means method in percentage points. Each term measures the gap from optimum of the best cover with at most the number of stops in the selected proposal or returned tour.",
    ),
    "extensions": (
        "Allowing additional stops on the exact instances",
        "AeroGraph minus the named K-means method in percentage points above the unrestricted optimum. After uses identical insertion descent. Change subtracts the corresponding JPR difference before insertion.",
    ),
    "count_grid": (
        "Varying the cluster count",
        "Each named constructor minus KM grid. All methods have 16 starts. The fixed count follows the size rule.",
    ),
    "heldout": (
        "Fresh layouts",
        "AeroGraph minus the named comparator on new 100-sensor layouts. The interaction subtracts the uniform difference from the clustered difference, pairing draws by index.",
    ),
    "disjoint": (
        "Layouts outside the training seed range",
        "Same comparisons and interactions as for the first fresh cohort. The two new streams have generator seeds above the training and validation range.",
    ),
    "insertion": (
        "Adding stops after refinement",
        "AeroGraph minus KM grid at 500 sensors on fresh layouts, before and after identical insertion searches. Change is the final difference minus the initial one.",
    ),
    "refit100": (
        "Training from a known initialization at 100 sensors",
        "Refitted AeroGraph minus each named comparator on the second replication layouts. Original denotes the archived AeroGraph network. The GAT and Transformer use refitted weights. Interaction is clustered minus uniform.",
    ),
    "refit500": (
        "Training from a known initialization at 500 sensors",
        "First method minus second, with refitted neural policies except where the archived AeroGraph is labeled original. Initial and final denote JPR and subsequent insertion, respectively. Change is the final gap minus the initial one.",
    ),
    "stop_time": (
        "Additional hover at every stop",
        "On the 500-sensor insertion layouts, charge all heads the stated setup time. Starting orders are fixed. Initial and final denote AeroGraph minus KM grid before and after insertion. Change is final minus initial. Interaction subtracts the change at zero delay.",
    ),
    "expanded": (
        "Additional restarts",
        "AeroGraph with 16 starts minus the best of five fixed-count K-means runs on each layout. Omitting one policy keeps the 80-start reference fixed.",
    ),
    "components": (
        "Flight, ground and head counts",
        "AeroGraph minus fixed-count K-means at 16 starts. The ground difference includes the preference weight. The head contrast counts stops.",
    ),
    "control_stages": (
        "Construction and subsequent edits",
        "AeroGraph minus fixed-count K-means before JPR, and the change in this difference from applying JPR.",
    ),
    "scaling": (
        "Scaling benchmarks",
        "Refined AeroGraph minus each comparator. The km entry here uses one K-means start without JPR. Neural policies use 16 starts with JPR.",
    ),
    "single": (
        "Single tours",
        "Greedy AeroGraph minus the named greedy policy or one repaired K-means start, without JPR.",
    ),
    "classical": (
        "Classical search",
        "AeroGraph with 16 starts and JPR minus greedy set cover, ant colony optimization or offline ILS. Each classical solver retains its own internal search budget.",
    ),
    "grid_neural": (
        "Other policies against KM grid",
        "The named neural constructor minus KM grid, with 16 starts and JPR.",
    ),
    "full_vs_ps": (
        "Full refinement and the earlier variant",
        "Full JPR minus prune and swap with a final polish, applied to the same winning AeroGraph proposal.",
    ),
    "operators": (
        "Successive refinement stages",
        "Named stage minus its predecessor. The stages are the greedy tour, 2-opt, pruning, merging, swapping and finally the move to 16 starts.",
    ),
    "merge_control": (
        "Reallocating the merge allowance",
        "Full JPR minus a version that reallocates 24 merge trials to swaps. Both start from one greedy cover.",
    ),
    "factorial": (
        "Pooling and interactions",
        "Sum minus mean for a single change from MMM, the joint change from MMM to SSS, or a marginal contrast. Interactions are successive differences, averaged over any unselected factors. The unit is greedy tour cost.",
    ),
    "messages": (
        "First-layer magnitude",
        "Unnormalized minus normalized ground-to-air message norm ratio at the first decision.",
    ),
    "slope": (
        "Pointer saturation",
        "Sum minus mean pooling at the pointer input, measured by the average slope of tanh at the first decision.",
    ),
    "concentration": (
        "Conditional message fluctuations",
        "Half squared message distance at 500 sensors minus that at 50 with shared prefixes. Each observation is a pair of independent clouds.",
    ),
    "population": (
        "Error about the population target",
        "Mean squared first-message error at 500 sensors minus that at 50. Two independent clouds form a pair with shared prefixes across sizes. Each size uses its own quadrature reference.",
    ),
    "concentration_disjoint": (
        "Conditional fluctuations on independent clouds",
        "Same paired half squared distance comparison, using fresh clouds with generator seeds above the training and validation range.",
    ),
    "population_disjoint": (
        "Population error on independent clouds",
        "Same mean squared error comparison against size-specific quadrature targets, on the new clouds outside the training and validation seed range.",
    ),
    "lifetime": (
        "Original lifetime comparator",
        "AeroGraph with prune and swap minus one-start K-means without JPR.",
    ),
    "life_single": (
        "Single tours over repeated flights",
        "Greedy AeroGraph minus one K-means start or another greedy policy per round, without JPR.",
    ),
    "life_matched": (
        "One proposal per round",
        "AeroGraph minus the indicated alternative, each with JPR. The raw score omits inverse-charge weighting at evaluation only.",
    ),
    "life_grid": (
        "Sixteen proposals per round",
        "AeroGraph minus fixed-count K-means or KM grid. Each method applies full JPR once per round.",
    ),
    "shifts": (
        "Parameters and operational changes",
        "AeroGraph minus fixed-count K-means. Mid-flight replanning uses one proposal and the same prefix. All other rows use 16 starts and JPR.",
    ),
    "grid_transfer": (
        "Cluster-count search across settings",
        "AeroGraph minus KM grid at 16 starts and one JPR pass each, including joint disk routing in the urban case.",
    ),
    "urban": (
        "Urban flights",
        "AeroGraph with joint routing minus K-means with one start or 16 starts. Both use the same obstacle geometry.",
    ),
    "fleet": (
        "Fleet against one classical start",
        "Eight-start AeroGraph minus one-start K-means. The first two numbers give sensor and aircraft counts.",
    ),
    "fleet_matched": (
        "Fleet with matched restarts",
        "AeroGraph minus K-means with eight proposals and JPR per sector. The first two numbers give sensor and aircraft counts.",
    ),
    "fleet_grid": (
        "Fleet with cluster-count search",
        "AeroGraph minus KM grid at eight starts and one JPR pass per sector. Makespan is the longest sector time.",
    ),
    "cpu": (
        "CPU time for neural policies",
        "AeroGraph minus the named policy, using 16 starts and JPR.",
    ),
    "control_cpu": (
        "CPU time for matched starts",
        "AeroGraph minus fixed-count K-means. Both methods use 16 starts and JPR.",
    ),
    "grid_cpu": (
        "CPU time against KM grid",
        "Named policy minus KM grid. These measurements come from separate evaluation jobs on a shared host.",
    ),
}


def unit(name, key):
    if name in ("exact_gaps", "exact_bounds", "extensions"):
        return "pp", 1
    if name in ("cpu", "control_cpu", "grid_cpu"):
        return "ms", 1
    if name in ("life_grid", "life_matched", "lifetime", "life_single"):
        return ("pp", 1) if "alive" in key or "rate" in key else ("rounds", 1)
    if name.removesuffix("_disjoint") in ("messages", "slope", "concentration", "population"):
        return "unitless", 1
    if key.endswith("_heads"):
        return "heads", 1
    if key.endswith("_makespan_s"):
        return "s", 1
    return "kJ-eq", 1000


def natural_order(key):
    return tuple(int(piece) if piece.isdigit() else piece for piece in re.split(r"(\d+)", key))


def interval(values, divisor):
    return "[" + ", ".join(f"{v / divisor:.4g}" for v in values) + "]"


def render(stats):
    tests, other = stats["tests"], stats["sensitivity_checks"]
    if tests.keys() != FAMILIES.keys() or tests.keys() != other.keys():
        raise ValueError(f"undocumented paired families: {tests.keys() ^ FAMILIES.keys()}")
    total = sum(len(f) for f in other.values())
    lines = [
        "# Paired results",
        "",
        (
            f"All {total} paired contrasts in {len(tests)} families are listed below. "
            "The [experimental protocol](protocol.md) defines the comparison units. "
            "The [full precision JSON](../results/wasa_statistics.json) records the five seed means and exact probabilities."
        ),
        "",
        (
            "Each row averages differences over seeds within each layout before inference. "
            "The three counts are negative, tied and positive layout differences in that order. "
            "Lower cost and time are preferable. Larger survival times and alive fractions are preferable. "
            "The unit pp means percentage points."
        ),
        "",
        (
            "The mean has a marginal 95% paired bootstrap interval. "
            "Rank p is the two-sided exact signed-rank probability. Rank Holm and Sign Holm adjust "
            "the signed-rank and exact sign tests separately within a family. Rank all repeats "
            "the signed-rank correction across every contrast in this report. A corresponding "
            "global adjustment for the sign test is in the JSON. The last column gives the range "
            "of mean differences after omitting one seed at a time. It is a sensitivity check. "
            "These comparisons condition on the supplied policies. Families may reuse layouts. "
            "The [split sensitivity results](../results/wasa_split_sensitivity.json) repeat the "
            "tests after removing generator draws shared with training or validation."
        ),
        "",
        "The tables follow the research questions. Expand a heading to inspect its complete family.",
        "",
    ]
    for family, (title, description) in FAMILIES.items():
        entries = tests[family]
        if family == "factorial":
            entries = {n + "_" + k: v for n, block in entries.items() for k, v in block.items()}
        if entries.keys() != other[family].keys():
            raise ValueError("missing sign or seed checks in " + family)
        lines.extend(
            [
                "<details>",
                f"<summary>{title} ({len(entries)})</summary>",
                "",
                description,
                "",
                "| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |",
                "|---|---|---|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for key in sorted(entries, key=natural_order):
            r, sensitivity = entries[key], other[family][key]
            if (
                r["family_size"] != len(entries)
                or r["positive"] + r["negative"] + r["ties"] != r["n"]
            ):
                raise ValueError("inconsistent counts for " + family + "/" + key)
            label, d = unit(family, key)
            counts = " / ".join(str(r[k]) for k in ("negative", "ties", "positive"))
            omitted = interval([sensitivity["min"], sensitivity["max"]], d)
            lines.append(
                f"| `{key}` | {label} | {counts} | {r['mean'] / d:.4g} | {interval(r['ci95'], d)} | "
                f"{r['p_exact']:.3g} | {r['p_holm']:.3g} | "
                f"{sensitivity['signed_rank_p_holm_all']:.3g} | {sensitivity['sign_p_holm']:.3g} | {omitted} |"
            )
        lines.extend(["", "</details>", ""])
    return "\n".join(lines)


def verify_or_write(stats, write):
    expected = render(stats)
    if write:
        OUT.write_text(expected)
    elif not OUT.exists() or OUT.read_text() != expected:
        raise ValueError("stale paired tables. Run python paper_data.py --write")


def restricted_report(stats, restricted):
    """Show every changed sample and every crossed decision threshold."""
    summary = restricted["summary"]
    fields = {
        "direction": "Mean direction",
        "p_holm": "Signed rank, family",
        "signed_rank_p_holm_all": "Signed rank, study",
        "sign_p_holm": "Sign, family",
        "sign_p_holm_all": "Sign, study",
    }
    lines = [
        "# Sensitivity to shared input seeds",
        "",
        (
            f"Of {summary['total_contrasts']} contrasts, {summary['affected_contrasts']} lose "
            f"observations when excluding {summary['distinct_generator_seeds']} generator seeds "
            "also found in training or validation. The [split audit](audit.md) gives the indices. "
            "The [protocol](protocol.md) describes the paired exclusions. The primary estimates "
            "are in [the complete tables](paired_results.md)."
        ),
        "",
        (
            f"The decision threshold is p < {summary['alpha']}. The first row below compares "
            "directions regardless of significance. Other rows identify threshold crossings "
            "after each type of multiplicity adjustment. A changed p-value may affect other "
            "contrasts in the same Holm procedure."
        ),
        "",
        "| Check | Changes | Affected contrasts |",
        "|---|---:|---|",
    ]
    changed = set()
    for field, label in fields.items():
        tags = restricted["changes"][field]
        changed.update(tags)
        listing = ", ".join(f"`{k}`" for k in sorted(tags)) or "None"
        lines.append(f"| {label} | {len(tags)} | {listing} |")
    lines.extend(
        [
            "",
            (
                "The table includes every contrast with omitted units and any further changes "
                "listed above. Columns show full → restricted values. Rank and sign probabilities "
                "use within-family Holm adjustment. The [JSON](../results/wasa_split_sensitivity.json) "
                "also includes all remaining sample sizes, intervals and study-wide probabilities. "
                "The [independent check](../inference_audit.py) regenerates the inferences from "
                "layout differences."
            ),
            "",
            "| Family | Contrast | Unit | Pairs | Mean | Rank Holm | Sign Holm |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    omitted = 0
    for family in FAMILIES:
        current = restricted["tests"][family]
        old = stats["tests"][family]
        if family == "factorial":
            old = {n + "_" + k: v for n, group in old.items() for k, v in group.items()}
        for key in sorted(current, key=natural_order):
            a, b = old[key], current[key]
            if a["n"] != b["n"]:
                omitted += 1
            elif family + "/" + key not in changed:
                continue
            label, d = unit(family, key)
            before = stats["sensitivity_checks"][family][key]["sign_p_holm"]
            lines.append(
                f"| `{family}` | `{key}` | {label} | {a['n']} → {b['n']} | "
                f"{a['mean'] / d:.4g} → {b['mean'] / d:.4g} | "
                f"{a['p_holm']:.3g} → {b['p_holm']:.3g} | "
                f"{before:.3g} → {b['sign_p_holm']:.3g} |"
            )
    if omitted != summary["affected_contrasts"]:
        raise ValueError("wrong number of affected contrasts")
    return "\n".join(lines) + "\n"


def check_restricted_report(stats, restricted, write):
    path = OUT.with_name("split_sensitivity.md")
    expected = restricted_report(stats, restricted)
    if write:
        path.write_text(expected)
    elif not path.is_file() or path.read_text() != expected:
        raise ValueError("stale split sensitivities. Run python paper_data.py --write")
