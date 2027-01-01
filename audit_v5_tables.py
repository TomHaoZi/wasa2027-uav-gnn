"""One-time cell-level comparison of the five tables in the submitted-for-review v5 source.

Read the fixed historical revision, never the current paper. The release includes
the resulting JSON so a source-only download does not need a Git history to build.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORT = RESULTS / "wasa_v5_table_audit.json"
BASE = "0cfb5a4c1085b76b24a97fb4398e7eb03dd294c9"
A, G, S, U = "AeroGraph", "GAT-DRL", "Seq2Seq-RL", "AeroGraph-Uni"
KM, GR, ACO, ILS = "K-means-Repair+2opt", "Greedy+2opt", "ACO-Joint", "Offline-ILS (Ref.)"
W = "weighted_energy_J"


def original(name):
    return subprocess.check_output(["git", "show", BASE + ":" + name], cwd=ROOT, text=True)


def inspect():
    lines = original("paper/main.tex").splitlines()
    v4 = json.loads(original("results/wasa_v4_results.json"))
    v5 = json.loads(original("results/wasa_v5_results.json"))
    p1 = v4["part1_scaling_clustered"]
    p2 = v4["part2_lifetime_sens_robust_abl"]
    cells = []

    def check(table, line, pairs):
        src = lines[line - 1].split("&")[1:]
        if len(src) != len(pairs):
            raise ValueError(f"column mismatch on line {line}")
        for column, (printed, (origin, values)) in enumerate(zip(src, pairs), 1):
            printed = printed.replace(r"{\times}10^{-6}", "e-6")
            tokens = re.findall(r"[-+]?\d+(?:\.\d+)?(?:e-6)?", printed)
            if not tokens and "---" not in printed:
                raise ValueError(f"invalid cell at line {line}")
            if len(tokens) != len(values):
                raise ValueError(f"wrong value count at line {line}, cell {column}: {tokens} {values}")
            if not tokens:
                cells.append(
                    {"table": table, "line": line, "column": column, "source": origin, "omitted": True}
                )
            for pos, (text, val) in enumerate(zip(tokens, values)):
                # Historical precision varies even within a column. Accept a
                # difference of at most half the last reported decimal place.
                digits = len(text.split("e")[0].partition(".")[2])
                unit = 10.0 ** (-digits + (-6 if "e" in text else 0))
                cells.append(
                    {
                        "table": table,
                        "line": line,
                        "column": column,
                        "index": pos,
                        "source": origin,
                        "printed": text,
                        "measured": val,
                        "within_rounding": abs(float(text) - val) <= 0.50000001 * unit,
                    }
                )

    for line, name in (
        (201, ILS),
        (203, GR),
        (204, ACO),
        (205, KM),
        (207, S),
        (208, G),
        (209, U),
        (210, A),
        (212, A),
        (213, A),
        (214, A),
        (216, S),
        (217, G),
        (218, U),
        (219, A),
    ):
        pairs = []
        for i, n in enumerate(("30", "50", "100", "200", "300", "500")):
            block = p1["uniform"][n]
            key = f"v4/uniform/{n}/{name}"
            if line < 207:
                d = block["baselines"].get(name)
            elif n == "500" and line in (216, 217, 219):
                d = v5["exp1_v5_jpr"]["uniform"][n]["neural"][name]["s16_jpr"]
                key = f"v5/uniform/500/{name}/s16_jpr"
            else:
                stage = "raw" if line <= 210 else "two_opt" if line in (212, 214) else "jpr"
                budget = "K16" if line >= 214 else "K1"
                key += "/" + budget + "/" + stage
                d = block["neural"][name][budget][stage] if name in block["neural"] else None
            if d is None:
                vals = []
            elif 207 <= line <= 214:
                vals = [d[W] / 1000, d[W + "_std"] / 1000]
            else:
                part = lines[line - 1].split("&")[i + 1]
                vals = [d[W] / 1000, d["time_ms"] / (1 if "ms" in part else 1000)]
            pairs.append((key, vals))
        check("scaling", line, pairs)

    for line, name in (
        (260, GR),
        (261, ACO),
        (262, KM),
        (264, S),
        (265, G),
        (266, A),
        (267, A + "+JPR"),
    ):
        ref = p2["exp3_lifetime"]["summary"][name]
        key = "v4/lifetime/" + name + "/"
        pairs = [
            (key + k, [ref[k]] + ([ref[k + "_std"]] if line >= 264 else []))
            for k in ("fnd", "tnd10", "tnd25")
        ]
        pairs.extend((key + "alive_curve/" + str(i), [ref["alive_curve"][i]]) for i in (19, 29))
        check("lifetime", line, pairs)

    for line, tag in zip(
        (288, 289, 290, 291, 293, 294), ("w25", "w50", "w100", "w200", "R180", "R260")
    ):
        b = p2["exp4_sensitivity"][tag]
        km, aco = b["baselines"][KM], b["baselines"][ACO]
        a = b["neural"][A + "-S16+JPR"]
        w = int(tag[1:]) if tag.startswith("w") else 100
        key = "v4/sensitivity/" + tag + "/"
        check(
            "sensitivity",
            line,
            [
                (key + name, [d[W] / 1000])
                for name, d in ((KM, km), (ACO, aco), (G, b["neural"][G]), (A, b["neural"][A]))
            ]
            + [
                (key + "PS", [a[W] / 1000, a[W + "_std"] / 1000, 100 * (a[W] / km[W] - 1)]),
                (key + "components", [a["uav_energy_J"] / 1000, w * a["node_energy_J"] / 1000]),
                (key + "head_counts", [km["n_ch"], a["n_ch"]]),
            ],
        )

    robustness = p2["exp5_robustness"]
    for line, name in (
        (315, GR),
        (316, ACO),
        (317, KM),
        (319, S),
        (320, G),
        (321, U),
        (322, A),
        (324, S),
        (325, G),
        (326, U),
        (327, A),
    ):
        pairs = []
        for n in ("50", "100", "200"):
            if name == U:
                d = p1["clustered"][n]["neural"][name]["K16" if line >= 324 else "K1"][
                    "jpr" if line >= 324 else "raw"
                ]
            else:
                block = v5["exp1_v5_jpr"]["clustered"][n]
                d = (
                    block["baselines"][name]
                    if line <= 317
                    else block["neural"][name]["s16_jpr" if line >= 324 else "greedy"]
                )
            pairs.append((("v4" if name == U else "v5") + f"/clustered/{n}/{name}", [d[W] / 1000]))
        label = name + ("-S16+JPR" if line >= 324 else "")
        for tag, b in (
            ("pre", robustness["pre_failure"]["20pct"]),
            ("mid", robustness["mid_replan"]["20pct"]),
            ("wind", robustness["wind"]["8ms"]),
            ("burst", robustness["bursty"]),
        ):
            methods = b if tag == "mid" else {**b["baselines"], **b["neural"]}
            d = methods.get(label)
            pairs.append(
                (
                    f"v4/{tag}/{label}",
                    [] if d is None else [d[W] / 1000] + ([d["replan_ms"]] if tag == "mid" else []),
                )
            )
        check("robustness", line, pairs)
    for i, line in enumerate(range(374, 380)):
        n, m = ("200" if i < 3 else "300"), "M" + str(2 + i % 3)
        block = v5["exp4_multi_uav"][n][m]
        key = "v5/fleet/" + n + "/" + m + "/"
        km = block["baselines"][KM]
        pairs = [(key + KM, [km[W] / 1000, km["makespan_s"]])]
        for name in (G, S, A):
            b = block["neural"][name]["s8_jpr"]
            pairs.append(
                (
                    key + name,
                    [b[W] / 1000] + ([b["makespan_s"]] if name == A else []) + [b["parallel_time_ms"]],
                )
            )
        test = block["stats"]["AeroGraph_S8_JPR_vs_Kmeans_Makespan"]
        pairs.extend([(key + "delta", [-test["saving_pct"]]), (key + "p", [test["p_wilcoxon"]])])
        check("fleet", line, pairs)
    numbers = [item for item in cells if "printed" in item]
    return {
        "revision": BASE,
        "numeric_entries": len(numbers),
        "omitted_cells": len(cells) - len(numbers),
        "outside_rounding": sum(not item["within_rounding"] for item in numbers),
        "cells": cells,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    comparison = inspect()
    if args.write:
        REPORT.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
    elif json.loads(REPORT.read_text()) != comparison:
        raise ValueError("stale historical table comparison")
    print({k: v for k, v in comparison.items() if k != "cells"})
    for item in comparison["cells"]:
        if not item.get("within_rounding", True):
            print(item["line"], item["source"], item["printed"], item["measured"])
