"""Check archive consistency and quantify differences in independent replays."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from env import EnvConfig

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TEX = ROOT / "paper" / "main.tex"
REPORT = RESULTS / "paper_metrics.json"
A, G, S = "AeroGraph", "GAT-DRL", "Seq2Seq-RL"
KM, GREEDY, ACO, ILS = (
    "K-means-Repair+2opt",
    "Greedy+2opt",
    "ACO-Joint",
    "Offline-ILS (Ref.)",
)
PS, AJ = A + "-S16+JPR", A + "+JPR"
W = "weighted_energy_J"
P = "p_wilcoxon"
NS = ("30", "50", "100", "200", "300", "500")
SEEDS = [0, 1, 2, 3, 4]


def load(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def close(given, expected):
    if not math.isclose(given, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"expected {expected}, found {given}")


def audit_archives(v4, v5):
    p1, p2 = v4["part1_scaling_clustered"], v4["part2_lifetime_sens_robust_abl"]
    if p1 != load("wasa_v4_part1") or p2 != load("wasa_v4_part2"):
        raise ValueError("v4 merged archive differs from its parts")
    cfg = EnvConfig()
    for key, value in zip(
        ("p_hover_W", "p_fly_W", "speed_ms", "w_wsn", "r_g2g_m"),
        (cfg.p_hover, cfg.p_fly, cfg.speed, cfg.w_wsn, cfg.g2g_range),
    ):
        close(v4["physics"][key], value)

    def count_tests(data):
        if not isinstance(data, dict):
            return 0
        if P in data:
            if not (0 <= data[P] <= 1 and 0 <= data["wins"] <= data["n"] - data["ties"]):
                raise ValueError("invalid paired summary")
            close(data["win_rate_pct"], 100 * data["wins"] / data["n"])
            return 1
        return sum(count_tests(d) for d in data.values())

    count = count_tests(v4) + count_tests(v5)
    for tag, b in p2["exp4_sensitivity"].items():
        w = int(tag[1:]) if tag.startswith("w") else cfg.w_wsn
        for group in ("neural", "baselines"):
            for r in b[group].values():
                close(r[W], r["uav_energy_J"] + w * r["node_energy_J"])
    lifetime = p2["exp3_lifetime"]
    for d in lifetime["summary"].values():
        close(d["alive_r20"], d["alive_curve"][19])
        if len(d["alive_curve"]) != 40 or np.any(np.diff(d["alive_curve"]) > 0):
            raise ValueError("invalid survival trace")
    for key, r in lifetime["stats"].items():
        a, b = key.split("_vs_")
        for metric, pair in r.items():
            delta = 100 * (lifetime["summary"][a][metric] / lifetime["summary"][b][metric] - 1)
            close(pair["saving_pct"], -delta if metric == "low_bat_ch_rate_pct" else delta)

    for layout in ("uniform", "clustered"):
        for b in p1[layout].values():
            model = b["neural"]
            metrics = {
                "KM": b["baselines"][KM],
                "AeroS162opt": model[A]["K16"]["two_opt"],
                "AeroK12opt": model[A]["K1"]["two_opt"],
                "AeroK1JPR": model[A]["K1"]["jpr"],
            }
            if ACO in b["baselines"]:
                metrics["ACO"] = b["baselines"][ACO]
            for name, code in ((A, "Aero"), (G, "GAT"), (S, "Seq")):
                metrics[code + "S16JPR"] = model[name]["K16"]["jpr"]
                metrics[code + "K1Raw"] = model[name]["K1"]["raw"]
            for key, pair in b["stats"].items():
                left, right = key.split("_vs_")
                close(pair["saving_pct"], 100 * (1 - metrics[left][W] / metrics[right][W]))
            for m in model.values():
                for k in m.values():
                    for stage in ("raw", "two_opt", "jpr"):
                        d = k[stage]
                        close(d[W], d["uav_energy_J"] + cfg.w_wsn * d["node_energy_J"])

    blocks = [v5["exp3_realistic_nfz_los"]]
    for layout in v5["exp1_v5_jpr"].values():
        blocks.extend(layout.values())
    for b in blocks:
        metrics = {**b["baselines"], "AeroGraph_Greedy": b["neural"][A]["greedy"]}
        for name, m in b["neural"].items():
            metrics[name + "_S16_JPR"] = m["s16_jpr"]
        for d in metrics.values():
            close(d[W], d["uav_energy_J"] + cfg.w_wsn * d["node_energy_J"])
        for key, pair in b["stats"].items():
            left, right = key.split("_vs_")
            close(pair["saving_pct"], 100 * (1 - metrics[left][W] / metrics[right][W]))
    for cases in v5["exp4_multi_uav"].values():
        for b in cases.values():
            for key, pair in b["stats"].items():
                ref, outcome = key.split("_vs_")[1].rsplit("_", 1)
                metric = W if outcome == "Energy" else "makespan_s"
                comp = b["baselines"][KM] if ref == "Kmeans" else b["neural"][ref]["s8_jpr"]
                close(
                    pair["saving_pct"],
                    100 * (1 - b["neural"][A]["s8_jpr"][metric] / comp[metric]),
                )
    return count


def compare_replay(v4, v5, replay, stats, urban, shifts):
    """Only compare identical definitions. Keep differing sampling budgets separate."""
    from run_replication import METHODS, SUITES
    from run_wasa_v5 import paired_wilcoxon

    count = audit_archives(v4, v5)
    archived = stats["archived_baselines"]
    p1 = v4["part1_scaling_clustered"]
    p2 = v4["part2_lifetime_sens_robust_abl"]
    report = {}

    def compare(label, original, observed, digits=2, divisor=1):
        old, now = float(original) / divisor, float(observed) / divisor
        report[label] = {
            "archive": old,
            "replay": now,
            "delta": now - old,
            "printed_match": format(old, f".{digits}f") == format(now, f".{digits}f"),
        }

    def paired(label, old, x, y, lower=True):
        new = paired_wilcoxon(np.mean(x, axis=0), np.mean(y, axis=0), lower)
        for k in ("n", "wins", "ties"):
            compare(label + "/" + k, old[k], new[k], 0)
        compare(label + "/saving_pct", old["saving_pct"], new["saving_pct"])
        compare(label + "/p_asymptotic", old[P], new[P], 12)

    for case, (n, layout, _) in SUITES.items():
        result = stats["scaling"][layout][str(n)]
        old4 = p1[layout][str(n)]
        old5 = v5["exp1_v5_jpr"][layout].get(str(n))
        for name, b in archived["scaling"][case].items():
            for version, original in (("v4", old4), ("v5", old5)):
                if original and name in original["baselines"]:
                    compare(
                        f"{version}/{case}/{name}/kJeq",
                        original["baselines"][name][W],
                        b[W],
                        2,
                        1000,
                    )
        for name in METHODS:
            reference = old4["neural"][name]
            current = result["neural"][name]
            for k, stage, observed in (("K1", "raw", "raw"), ("K16", "jpr", "ps")):
                for field in (W, W + "_std"):
                    compare(
                        f"v4/{case}/{name}/{observed}/{field}",
                        reference[k][stage][field],
                        current[k][observed][field],
                        2,
                        1000,
                    )
            if old5:
                for k, stage, observed in (
                    ("K1", "greedy", "raw"),
                    ("K16", "s16_jpr", "full"),
                ):
                    for field in (W, W + "_std", "n_ch"):
                        compare(
                            f"v5/{case}/{name}/{observed}/{field}",
                            old5["neural"][name][stage][field],
                            current[k][observed][field],
                            2,
                            1 if field == "n_ch" else 1000,
                        )
        if old5:
            arrays = replay["scaling"][case]
            costs = {
                name + "_S16_JPR": [
                    [r[name]["K16"]["full"]["cost_J"] for r in s] for s in arrays["neural"]
                ]
                for name in METHODS
            }
            costs.update(
                {
                    name: [[r[name]["cost_J"] for r in arrays["baselines"]]]
                    for name in old5["baselines"]
                }
            )
            for key, old in old5["stats"].items():
                left, right = key.split("_vs_")
                paired("v5/" + case + "/" + key, old, costs[left], costs[right])
    for layout, stages in stats["operators"].items():
        for stage, values in stages.items():
            for field in (W, W + "_std"):
                compare(
                    f"v5/operators/{layout}/{stage}/{field}",
                    v5["exp2_jpr_ablation"][layout][stage][field],
                    values[field],
                    2,
                    1000,
                )
    for n, blocks in stats["fleet"].items():
        for tag, block in blocks.items():
            original = v5["exp4_multi_uav"][n][tag]
            arrays = replay["fleet"][n + "_" + tag[1:]]
            for name in [KM, *METHODS]:
                if name == KM:
                    old_values = original["baselines"][KM]
                    replay_values = archived["fleet"][n + "_" + tag[1:]]
                else:
                    old_values = original["neural"][name]["s8_jpr"]
                    replay_values = block["neural"][name]["s8_jpr"]
                for k, d in ((W, 1000), ("makespan_s", 1)):
                    compare(
                        f"v5/fleet/{n}/{tag}/{name}/{k}",
                        old_values[k],
                        replay_values[k],
                        2,
                        d,
                    )
            for key, old in original["stats"].items():
                name, metric = key.split("_vs_")[1].rsplit("_", 1)
                name = KM if name == "Kmeans" else name
                field = "makespan_s" if metric == "Makespan" else "cost_J"
                paired(
                    f"v5/fleet/{n}/{tag}/{key}",
                    old,
                    [s[field] for s in arrays[A]],
                    [s[field] for s in arrays[name]],
                )
    life = p2["exp3_lifetime"]
    for name, b in {**stats["lifetime"], KM: archived["lifetime"]}.items():
        old = life["summary"][name]
        for k, val in b.items():
            # v4 stores only the mean survival curve. The across-seed
            # deviation for round 30 is available solely in the new replay.
            if k not in ("alive_curve", "alive_r30_std"):
                ref = old["alive_curve"][29] if k == "alive_r30" else old[k]
                compare(f"v4/lifetime/{name}/{k}", ref, val)
        compare(
            f"v4/lifetime/{name}/curve_max_abs_error",
            0,
            np.max(np.abs(np.subtract(old["alive_curve"], b["alive_curve"]))),
        )

    def lifetime_array(name, k):
        return [[r[k] for r in seed] for seed in replay["lifetime"][name]]

    for key, metrics in life["stats"].items():
        left, right = key.split("_vs_")
        for k, old in metrics.items():
            paired(
                f"v4/lifetime/{key}/{k}",
                old,
                lifetime_array(left, k),
                lifetime_array(right, k),
                k == "low_bat_ch_rate_pct",
            )
    old = v5["exp3_realistic_nfz_los"]
    for name, key in ((KM, "km_proxy_J"), (A, "aero_proxy_J")):
        data = old["baselines"][KM] if name == KM else old["neural"][A]["s16_jpr"]
        observed = urban["by_seed_and_instance"][key]
        # The original urban reference ran one restart per layout.
        value = np.mean(observed[0] if name == KM else observed)
        compare("v5/urban/" + name, data[W], value, 2, 1000)
    paired(
        "v5/urban/paired",
        old["stats"]["AeroGraph_S16_JPR_vs_" + KM],
        urban["by_seed_and_instance"]["aero_proxy_J"],
        urban["by_seed_and_instance"]["km_proxy_J"][:1],
    )
    robust = p2["exp5_robustness"]
    for tag, archive in {
        **p2["exp4_sensitivity"],
        "wind": robust["wind"]["8ms"],
        "burst": robust["bursty"],
        "pre": robust["pre_failure"]["20pct"],
    }.items():
        compare(
            f"v4/shifts/{tag}/aero_greedy",
            archive["neural"][A][W],
            shifts["summary"][tag]["aero_single_J"],
            2,
            1000,
        )
        compare(
            f"v4/shifts/{tag}/km_first_seed",
            archive["baselines"][KM][W],
            np.mean(shifts["by_seed_and_instance"][tag]["km_single_J"][0]),
            2,
            1000,
        )
    return {
        "archived_paired_summaries": count,
        "compared": len(report),
        "printed_differences": sum(not r["printed_match"] for r in report.values()),
        "max_abs_change_kJeq": max(
            abs(r["delta"]) for k, r in report.items() if W in k or k.endswith("kJeq")
        ),
        "units": "Energies in kJ-eq. Times are excluded except simulated makespan in seconds.",
        "tests": "Replay uses the archive normal approximation here only. Main analyses use exact sign enumeration.",
        "comparisons": report,
    }


if __name__ == "__main__":
    report = compare_replay(
        *(
            load("wasa_" + name)
            for name in (
                "v4_results",
                "v5_results",
                "replication",
                "statistics",
                "urban_validation",
                "shifts",
            )
        )
    )
    print(
        report["compared"],
        "measurements checked,",
        report["printed_differences"],
        "rounded differences",
    )
