"""Map empirical quantities in the original prose and plot annotations to their sources.

Line numbers and rounding rules refer only to the fixed v5 commit. Run in a clone
with that history. The current manuscript has its own source-driven checks.
"""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal

from audit_v5_tables import ACO, BASE, GR, ILS, KM, RESULTS, A, G, S, U, W, original
from env import EnvConfig
from realistic_env import RealisticChannelNFZConfig

REPORT = RESULTS / "wasa_v5_claim_audit.json"
K, T, P = "s16_jpr", "time_ms", "p_wilcoxon"


def inspect():
    lines = original("paper/main.tex").splitlines()
    plots = original("plot_wasa_v5_figures.py")
    v4, v5, summary = (
        json.loads(original("results/" + k + ".json"))
        for k in ("wasa_v4_results", "wasa_v5_results", "summary")
    )
    uniform = v4["part1_scaling_clustered"]["uniform"]
    p2 = v4["part2_lifetime_sens_robust_abl"]
    footprint = p2["exp6_ablation_footprint"]["footprint"]
    new = v5["exp1_v5_jpr"]
    b = new["uniform"]["500"]
    old = uniform["500"]
    urban = v5["exp3_realistic_nfz_los"]
    fleet = v5["exp4_multi_uav"]
    life = p2["exp3_lifetime"]
    cells = []

    def record(ref, units, description, printed, actual, rule="rounded"):
        number = Decimal(printed)
        error = abs(float(number) - actual)
        limit = 0.50000001 * 10 ** number.as_tuple().exponent
        passed = actual <= float(number) if rule == "upper_bound" else error <= limit
        cells.append(
            dict(
                reference=ref,
                source=units,
                measure=description,
                printed=printed,
                measured=actual,
                rule=rule,
                consistent=passed,
            )
        )

    def line(i, source, claims):
        text = re.sub(r"\{?\\times\}?\s*10\^\{(-?\d+)\}", r"e\1", lines[i - 1])
        # Include all decimals and win fractions. Omit the symbolic exponent 1/2.
        tokens = re.findall(r"\d+\.\d+(?:e-\d+)?|\d+/(?:20|50)", text)
        if len(tokens) != len(claims):
            raise ValueError(f"line {i} has {tokens} versus {claims}")
        for token, (measure, value) in zip(tokens, claims):
            if "/" in token:
                wins, count = token.split("/")
                record(i, source, measure + " wins", wins, value["wins"])
                record(i, source, measure + " instances", count, value["n"])
            else:
                record(
                    i,
                    source,
                    measure,
                    token,
                    value,
                    "upper_bound" if measure == "maximum makespan p" else "rounded",
                )

    def params(name):
        return (name + " parameters (thousands)", footprint[name]["params"] / 1000)

    def size(name):
        return (name + " file (KiB)", footprint[name]["size_kb"])

    def energy(block):
        return block[W] / 1000

    def ms(name, block):
        return [
            (name + " mean (kJ-eq)", energy(block)),
            (name + " seed SD (kJ-eq)", block[W + "_std"] / 1000),
        ]

    def part(x, name=A):
        return x["neural"][name][K]

    def paired(x, name=KM):
        return x["stats"][A + "_S16_JPR_vs_" + name + ("_S16_JPR" if name in (S, G) else "")]

    def saving(block, ref):
        return 100 * (1 - block[W] / ref[W])

    def ref_gap(n):
        u = uniform[n]
        m = u["neural"][A]["K16"]["jpr"]
        ref = u["baselines"][ILS]
        return [
            (f"N={n} PS gap vs ILS (%)", -saving(m, ref)),
            (f"N={n} ILS / PS time", ref[T] / m[T]),
        ]

    def ratio(x, name):
        return name + " / AeroGraph time", part(x, name)[T] / part(x)[T]

    def lstat(name, metric):
        return life["stats"][A + "+JPR_vs_" + name][metric]

    # Ranges are computed over the full original arrays before rounding.
    regimes = [fleet[n]["M" + str(m)] for n in ("200", "300") for m in (2, 3, 4)]
    times = [r["neural"][A]["s8_jpr"]["parallel_time_ms"] for r in regimes]
    multiples = [
        r["neural"][name]["s8_jpr"]["parallel_time_ms"] / t
        for r, t in zip(regimes, times)
        for name in (G, S)
    ]
    makespan = [
        100 * (1 - r["neural"][A]["s8_jpr"]["makespan_s"] / r["baselines"][KM]["makespan_s"])
        for r in regimes
    ]
    cap = (
        "maximum makespan p",
        max(r["stats"][A + "_S8_JPR_vs_Kmeans_Makespan"][P] for r in regimes),
    )
    fm = [
        ("minimum makespan saving (%)", min(makespan)),
        ("maximum makespan saving (%)", max(makespan)),
        cap,
    ]
    gap30, gap50 = ref_gap("30"), ref_gap("50")
    a = part(b)
    cost = ("AeroGraph N=500 (kJ-eq)", energy(a))
    kme = ("KM N=500 (kJ-eq)", energy(b["baselines"][KM]))
    kcomp = [("KM saving (%)", paired(b)["saving_pct"]), ("KM p", paired(b)[P])]
    gcomp = [
        ("GAT saving (%)", paired(b, G)["saving_pct"]),
        ("GAT p", paired(b, G)[P]),
        ratio(b, G),
    ]
    tnd = ("25% loss gain (%)", lstat(KM, "tnd25")["saving_pct"])
    joint = [("urban KM saving (%)", paired(urban)["saving_pct"]), ("urban KM p", paired(urban)[P])]
    common = [cost, *kcomp, *gcomp, ratio(b, S), tnd, *joint, *fm]
    shared = "v4/footprint, v4/ILS and PS, v4/lifetime, v5/uniform500, v5/urban and v5/fleet"
    settings = [("temperature", t) for t in (0.5, 0.75, 1.0)]
    line(
        44,
        shared,
        [
            params(A),
            size(A),
            *settings,
            gap30[0],
            gap50[0],
            gap30[1],
            gap50[1],
            *ms(A, a),
            kme,
            *kcomp,
            ("GAT energy", energy(part(b, G))),
            *gcomp,
            ("Seq energy", energy(part(b, S))),
            ratio(b, S),
            tnd,
            ("25% loss p", lstat(KM, "tnd25")[P]),
            *joint,
            *fm,
        ],
    )
    line(
        54,
        "v4/uniform/500/K16/jpr",
        [(m + " PS time (s)", old["neural"][m]["K16"]["jpr"][T] / 1000) for m in (S, G)],
    )
    line(56, "v4/footprint", [params(A), size(A)])
    line(60, shared, common)
    line(388, shared, [params(A), *common])
    c = EnvConfig()
    line(
        75,
        "EnvConfig",
        [("minimum charge", c.res_energy_min), ("maximum charge", c.res_energy_max)],
    )
    line(84, "EnvConfig", [("uplink amplifier (pJ)", c.e_amp_a2g * 1e12)])
    line(
        92,
        "EnvConfig and v4/physics",
        [
            (k, getattr(c, k))
            for k in (
                "p0_blade",
                "pi_induced",
                "v0_hover",
                "d0_drag",
                "rho_air",
                "s_solidity",
                "a_rotor",
                "p_hover",
                "p_fly",
            )
        ],
    )
    line(155, "jpr.py", settings)
    line(160, "jpr.py", [("merge radius multiple", 1.6)])
    line(
        186,
        "v4/uniform, v4/footprint",
        [(f"ILS {n} (s)", uniform[n]["baselines"][ILS][T] / 1000) for n in ("30", "50")]
        + [params("MLP-DQN"), params(S), params(G)],
    )
    dqn = summary["uniform_scaling"]["50"]
    line(
        225,
        "summary/uniform_scaling/50, v4/uniform/50",
        [
            *ms("MLP-DQN", dqn["MLP-DQN"]),
            ("50% pruned", energy(dqn["Pruned-DQN-50%"])),
            ("90% pruned", energy(dqn["Pruned-DQN-90%"])),
            ("AeroGraph raw", energy(uniform["50"]["neural"][A]["K1"]["raw"])),
        ],
    )
    greedy = old["neural"][A]["K1"]["raw"]
    line(
        226,
        "v4/uniform/500/raw and v5/uniform/500",
        [
            ("raw energy", energy(greedy)),
            kme,
            ("raw heads", greedy["n_ch"]),
            ("KM heads", b["baselines"][KM]["n_ch"]),
            ("Aero heads", a["n_ch"]),
            *ms(A, a),
            ("vs KM", paired(b)),
            *kcomp,
            ("vs GAT", paired(b, G)),
            *ms(G, part(b, G)),
            *gcomp,
            *ms(S, part(b, S)),
            ("Seq p", paired(b, S)[P]),
            ratio(b, S),
            ("Aero (s)", a[T] / 1000),
            ("Seq (s)", part(b, S)[T] / 1000),
        ],
    )
    stages = []
    for key in ("uniform", "clustered"):
        d = v5["exp2_jpr_ablation"][key]
        stages.extend(
            (key + " " + name, energy(d[name]))
            for name in ("raw_k1", "plus_2opt", "plus_prune", "plus_merge", "plus_swap", K)
        )
        stages.append((key + " saving (%)", saving(d[K], d["raw_k1"])))
    line(
        227,
        "v5/exp2_jpr_ablation",
        stages + [("clustered merge saving", energy(d["plus_prune"]) - energy(d["plus_merge"]))],
    )
    record(
        227,
        "v5/exp2_jpr_ablation",
        "merge / prune saving",
        "3",
        (energy(d["plus_prune"]) - energy(d["plus_merge"]))
        / (energy(d["plus_2opt"]) - energy(d["plus_prune"])),
    )
    t = []
    for m in (GR, KM):
        t.extend((m + str(n) + " (ms)", uniform[n]["baselines"][m][T]) for n in ("30", "500"))
    saved = [saving(u["neural"][A]["K16"]["jpr"], u["baselines"][KM]) for u in uniform.values()]
    line(
        228,
        "v4/uniform/PS",
        [
            *gap30,
            *gap50,
            *t,
            ("K1 30 (ms)", uniform["30"]["neural"][A]["K1"]["raw"][T]),
            ("K1 500 (ms)", greedy[T]),
            ("K16 30 (ms)", uniform["30"]["neural"][A]["K16"]["jpr"][T]),
            ("K16 500 (s)", old["neural"][A]["K16"]["jpr"][T] / 1000),
            ("min saving vs KM (%)", min(saved)),
            ("max saving vs KM (%)", max(saved)),
        ],
    )

    z = life["summary"][A + "+JPR"]

    def life_measure(k):
        return [(k, z[k]), (k + " SD", z[k + "_std"])]

    fnd = []
    for name in (KM, G, S):
        ref = lstat(name, "fnd")
        fnd.extend(
            [
                (name + " gain", ref["saving_pct"]),
                (name + " FND", life["summary"][name]["fnd"]),
                (name + " p", ref[P]),
            ]
        )
    x = lstat(KM, "tnd10")
    y = lstat(KM, "tnd25")
    line(
        247,
        "v4/lifetime and v4/uniform/100 proxy",
        [
            *life_measure("fnd"),
            *fnd,
            *life_measure("tnd10"),
            ("10% gain", x["saving_pct"]),
            ("10% p", x[P]),
            *life_measure("tnd25"),
            tnd,
            ("KM 25% loss", life["summary"][KM]["tnd25"]),
            ("25% loss", y),
            ("25% loss p", y[P]),
            ("round 20", z["alive_curve"][19]),
            ("round 20 p", lstat(KM, "alive_r20")[P]),
            ("round 30", z["alive_curve"][29]),
            ("KM round 30", life["summary"][KM]["alive_curve"][29]),
            ("KM heads (single-flight proxy only)", uniform["100"]["baselines"][KM]["n_ch"]),
            ("Aero raw FND", life["summary"][A]["fnd"]),
            ("Aero PS FND", z["fnd"]),
        ],
    )
    ps = A + "-S16+JPR"
    sens = p2["exp4_sensitivity"]
    benefit = [saving(d["neural"][ps], d["baselines"][KM]) for d in sens.values()]
    line(
        276,
        "v4/sensitivity",
        [("raw head count", sens["w25"]["neural"][A]["n_ch"])]
        + [
            (tag + " " + name, energy(sens[tag][key][name]))
            for tag in ("w25", "R260")
            for key, name in (("neural", A), ("baselines", KM))
        ]
        + [
            (tag + " PS heads", sens[tag]["neural"][ps]["n_ch"])
            for tag in ("w25", "w200", "R180", "R260")
        ]
        + [("min saving", min(benefit)), ("max saving", max(benefit))],
    )
    b50 = new["clustered"]["50"]
    r = p2["exp5_robustness"]
    pre, mid, wind, burst = (
        r["pre_failure"]["20pct"],
        r["mid_replan"]["20pct"],
        r["wind"]["8ms"],
        r["bursty"],
    )
    clustered = []
    for n in ("100", "200"):
        group = new["clustered"][n]
        clustered.extend(
            [
                (n + " KM", energy(group["baselines"][KM])),
                (n + " Aero", energy(part(group))),
                (n + " Aero excess vs KM (%)", -paired(group)["saving_pct"]),
            ]
        )
    for name in (G, S):
        clustered.extend(
            [
                (name + " 200", energy(part(group, name))),
                (name + " 200 p", paired(group, name)[P]),
                ratio(group, name),
            ]
        )
    line(
        334,
        "v5/clustered and v4/robustness",
        [
            ("50 Aero", energy(part(b50))),
            ("50 KM", energy(b50["baselines"][KM])),
            ("50 vs KM", paired(b50)),
            ("50 KM p", paired(b50)[P]),
            ("50 Seq", energy(part(b50, S))),
            ("50 Seq p", paired(b50, S)[P]),
            *clustered,
            ("pre PS", energy(pre["neural"][ps])),
            ("pre PS time", pre["neural"][ps][T]),
            ("pre Uni PS", energy(pre["neural"][U + "-S16+JPR"])),
            ("pre saving", saving(pre["neural"][ps], pre["baselines"][KM])),
            ("pre KM", energy(pre["baselines"][KM])),
            ("replan Aero", mid[A]["replan_ms"]),
            ("mid Aero", energy(mid[A])),
            ("mid KM", energy(mid[KM])),
            ("replan KM", mid[KM]["replan_ms"]),
            ("replan GAT", mid[G]["replan_ms"]),
            ("mid GAT", energy(mid[G])),
            ("minimum burst load", 0.5),
            ("maximum burst load", 6.0),
            ("wind PS", energy(wind["neural"][ps])),
            ("burst PS", energy(burst["neural"][ps])),
            ("wind saving", saving(wind["neural"][ps], wind["baselines"][KM])),
            ("burst saving", saving(burst["neural"][ps], burst["baselines"][KM])),
        ],
    )
    record(
        334,
        "v4/robustness",
        "replan time reduction vs GAT (%)",
        "29",
        100 * (1 - mid[A]["replan_ms"] / mid[G]["replan_ms"]),
    )
    ab = p2["exp6_ablation_footprint"]["ablation"]["Uni-200"]
    line(
        337,
        "v4/ablation, uniform/200 PS and footprint",
        [
            *ms(A, ab[A]),
            *ms("sum", ab["Abl_SumAgg"]),
            ("sum penalty", -saving(ab["Abl_SumAgg"], ab[A])),
            *ms("no G2G", ab["Abl_wo_G2G"]),
            *ms("uniform", ab["Abl_wo_Aug"]),
            *ms("no scale", ab["Abl_wo_Scale"]),
            *[(k + " PS", energy(uniform["200"]["neural"][A][k]["jpr"])) for k in ("K1", "K16")],
            *[f(name) for name in (A, S, "MLP-DQN") for f in (params, size)],
        ],
    )
    env = RealisticChannelNFZConfig()
    line(
        351,
        "v5/urban and RealisticChannelNFZConfig",
        [
            ("a", env.a_urban),
            ("b", env.b_urban),
            ("Aero detour", part(urban)["detour_m"]),
            ("KM detour", urban["baselines"][KM]["detour_m"]),
            *ms(A, part(urban)),
            ("KM", energy(urban["baselines"][KM])),
            joint[0],
            ("vs KM", paired(urban)),
            joint[1],
            ("ACO", energy(urban["baselines"][ACO])),
            ("ACO saving", paired(urban, ACO)["saving_pct"]),
            ("Seq", energy(part(urban, S))),
            ("Seq p", paired(urban, S)[P]),
            ratio(urban, S),
            ("GAT", energy(part(urban, G))),
            ratio(urban, G),
            ("greedy", energy(urban["neural"][A]["greedy"])),
            ("greedy vs KM p", urban["stats"][A + "_Greedy_vs_" + KM][P]),
        ],
    )
    for name, printed in ((A, "176"), (G, "333")):
        record(351, "v5/urban", name + " time (ms)", printed, part(urban, name)[T])
    aero, km = regimes[0]["neural"][A]["s8_jpr"], regimes[0]["baselines"][KM]
    line(
        354,
        "v5/fleet",
        [
            *fm,
            ("minimum sector time", min(times)),
            ("maximum sector time", max(times)),
            ("minimum ratio", min(multiples)),
            ("maximum ratio", max(multiples)),
            ("200/2 Aero", energy(aero)),
            ("200/2 KM", energy(km)),
            ("200/2 energy p", regimes[0]["stats"][A + "_S8_JPR_vs_Kmeans_Energy"][P]),
            ("200/2 Aero time", aero["makespan_s"]),
            ("200/2 KM time", km["makespan_s"]),
            *[
                (f"300/{i} penalty", -saving(row["neural"][A]["s8_jpr"], row["baselines"][KM]))
                for i, row in enumerate(regimes[-2:], 3)
            ],
            ("300/4 saving", makespan[-1]),
            ("300/3 saving", makespan[-2]),
        ],
    )
    line(359, "v5/fleet", [cap])

    # Manually placed annotations in addition to paths, markers and labels
    # derived from JSON by the original plotting script.
    for number, items in (
        (
            2,
            [
                ("182.7", cost),
                ("2.5", kcomp[0]),
                ("1.4e-8", kcomp[1]),
                (
                    "10.7",
                    (
                        "GAT / Aero PS",
                        old["neural"][G]["K16"]["jpr"][T] / old["neural"][A]["K16"]["jpr"][T],
                    ),
                ),
                (
                    "7.0",
                    (
                        "Seq / Aero PS",
                        old["neural"][S]["K16"]["jpr"][T] / old["neural"][A]["K16"]["jpr"][T],
                    ),
                ),
                ("19.7", ("GAT PS time", old["neural"][G]["K16"]["jpr"][T] / 1000)),
                ("12.7", ("Seq PS time", old["neural"][S]["K16"]["jpr"][T] / 1000)),
                ("1.83", ("Aero PS time", old["neural"][A]["K16"]["jpr"][T] / 1000)),
            ],
        ),
        (
            3,
            [
                ("3.88", ("ILS seconds", uniform["50"]["baselines"][ILS][T] / 1000)),
                ("4.21", gap50[0]),
                ("81.8", gap50[1]),
                ("29.3", tnd),
                ("9.5e-5", ("25% loss p", y[P])),
            ],
        ),
        (
            5,
            [
                ("11.9", joint[0]),
                ("8.3e-10", joint[1]),
                ("7.4", ("300/2", makespan[3])),
                ("7.0", ("300/4", makespan[5])),
                ("7.8", ("200/4", makespan[2])),
            ],
        ),
    ):
        area = plots.split(f"def draw_fig{number}():")[1].split("def draw_fig")[0]
        for printed, (description, value) in items:
            if printed not in area:
                raise ValueError(f"missing original figure annotation {printed}")
            record(
                f"figure {number}", "historical plot script, v4 and v5", description, printed, value
            )
    return {
        "source_commit": BASE,
        "checks": len(cells),
        "inconsistent": sum(not x["consistent"] for x in cells),
        "scope": "Decimal measurements, win counts and specified labels. DQN uses summary.json. Protocol and inference issues are reported in docs/audit.md.",
        "records": cells,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = inspect()
    if args.write:
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    elif json.loads(REPORT.read_text()) != report:
        raise ValueError("stale historical prose and figure comparison")
    for item in report["records"]:
        if not item["consistent"]:
            print(item["reference"], item["measure"], item["printed"], item["measured"])
    print(report["checks"], "prose and figure entries,", report["inconsistent"], "inconsistent.")
