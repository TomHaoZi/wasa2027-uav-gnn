"""WASA 2027 v4 Evaluation Suite — Part 1:
  Exp 1: Uniform Cross-Scale Generalization (N in {30, 50, 100, 200, 300, 500}, 50 instances each, 5 seeds)
         + Offline-ILS Reference at BOTH N=30 and N=50 (50 instances each)
         + Fair-Budget JPR comparison across AeroGraph, GAT-DRL, Seq2Seq-RL, and AeroGraph (Uniform-Only)
         + Component-wise JPR ablation (Raw -> +2opt -> +JPR -> S4/S8/S16+2opt -> S16+JPR)
  Exp 2: Clustered Hotspots across ALL 3 scales (N in {50, 100, 200}, 50 instances each, 5 seeds)
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from baselines import run_baseline
from env import EnvConfig, UAVWSNEnv, make_test_suite
from jpr import run_jpr_pipeline
from model import AeroGraphPolicy, GATDRLPolicy, Seq2SeqPointerPolicy

ROOT = Path("/workspace/wasa2027-uav-gnn")
CKPT_DIR = ROOT / "results" / "checkpoints_v3"
OUT_PATH = ROOT / "results" / "wasa_v4_part1.json"
SEEDS = [0, 1, 2, 3, 4]


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray, lower_is_better: bool = True) -> dict:
    """Two-sided paired Wilcoxon signed-rank test with average-rank tie correction & continuity correction.
    Positive diff means A outperforms B.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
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
    pct_diff = 100.0 * (mean_b - mean_a) / max(abs(mean_b), 1e-9) if lower_is_better else 100.0 * (mean_a - mean_b) / max(abs(mean_b), 1e-9)
    return {
        "n": n,
        "wins": wins,
        "ties": ties,
        "win_rate_pct": 100.0 * wins / max(1, n),
        "saving_pct": float(pct_diff),
        "p_wilcoxon": float(p_w),
    }


def _load_model(name: str, seed: int, device: torch.device):
    if name in ("AeroGraph", "AeroGraph-Uni"):
        m = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True).to(device)
        fname = "AeroGraph" if name == "AeroGraph" else "Abl_wo_Aug"
    elif name == "GAT-DRL":
        m = GATDRLPolicy(dim=64, layers=2, heads=4).to(device)
        fname = "GAT-DRL"
    elif name == "Seq2Seq-RL":
        m = Seq2SeqPointerPolicy(dim=64, layers=2, heads=4).to(device)
        fname = "Seq2Seq-RL"
    else:
        raise ValueError(name)
    state = torch.load(CKPT_DIR / f"{fname}_seed{seed}.pt", map_location=device, weights_only=True)
    m.load_state_dict(state)
    m.eval()
    return m


def _summarize_metrics(ms: list[dict], times_ms: list[float]) -> dict:
    return {
        "weighted_energy_J": float(np.mean([m["weighted_energy_J"] for m in ms])),
        "uav_energy_J": float(np.mean([m["uav_energy_J"] for m in ms])),
        "raw_wsn_energy_J": float(np.mean([m["raw_wsn_energy_J"] for m in ms])),
        "node_energy_J": float(np.mean([m["node_energy_J"] for m in ms])),
        "n_ch": float(np.mean([m["n_ch"] for m in ms])),
        "max_drain_ratio": float(np.mean([m["max_drain_ratio"] for m in ms])),
        "route_length_m": float(np.mean([m["route_length_m"] for m in ms])),
        "time_ms": float(np.mean(times_ms)),
    }


def _eval_baseline_job(job: dict) -> dict:
    bname = job["bname"]
    n = job["n"]
    layout = job["layout"]
    num_inst = job["num_inst"]
    seed0 = job["seed0"]
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    insts = make_test_suite(n, cfg, num_instances=num_inst, seed0=seed0, layout=layout, fail_ratio=0.0)
    ms = [run_baseline(bname, inst, env, seed=i) for i, inst in enumerate(insts)]
    times = [m["time_ms"] for m in ms]
    return {
        "key": job["key"],
        "summary": _summarize_metrics(ms, times),
        "per_inst_J": [float(m["weighted_energy_J"]) for m in ms],
    }


def _eval_neural_seed_job(job: dict) -> dict:
    torch.set_num_threads(2)
    name = job["name"]
    seed = job["seed"]
    n = job["n"]
    layout = job["layout"]
    num_inst = job["num_inst"]
    seed0 = job["seed0"]
    ks = job["ks"]

    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    model = _load_model(name, seed, dev)
    insts = make_test_suite(n, cfg, num_instances=num_inst, seed0=seed0, layout=layout, fail_ratio=0.0)

    out_k = {}
    for k in ks:
        raw_ms_list, opt_ms_list, jpr_ms_list = [], [], []
        raw_t, opt_t, jpr_t = [], [], []
        for idx, inst in enumerate(insts):
            res = run_jpr_pipeline(
                model, inst, cfg, env, k=k,
                temps=(0.5, 0.75, 1.0),
                device=dev,
                rng_seed=70000 + seed * 10000 + n * 17 + (1000 if layout == "clustered" else 0) + idx,
            )
            raw_ms_list.append(res["raw_m"])
            opt_ms_list.append(res["two_opt_m"])
            jpr_ms_list.append(res["jpr_m"])
            raw_t.append(res["raw_ms"])
            opt_t.append(res["two_opt_ms"])
            jpr_t.append(res["jpr_ms"])
        out_k[f"K{k}"] = {
            "raw": _summarize_metrics(raw_ms_list, raw_t),
            "two_opt": _summarize_metrics(opt_ms_list, opt_t),
            "jpr": _summarize_metrics(jpr_ms_list, jpr_t),
            "raw_per_inst_J": [float(m["weighted_energy_J"]) for m in raw_ms_list],
            "two_opt_per_inst_J": [float(m["weighted_energy_J"]) for m in opt_ms_list],
            "jpr_per_inst_J": [float(m["weighted_energy_J"]) for m in jpr_ms_list],
        }
    return {"name": name, "seed": seed, "n": n, "layout": layout, "ks": out_k}


def _agg_seeds(seed_summaries: list[dict]) -> dict:
    keys = list(seed_summaries[0].keys())
    out = {}
    for k in keys:
        vals = [d[k] for d in seed_summaries]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def main():
    t0 = time.perf_counter()
    print("=== WASA 2027 v4 Part 1: Uniform Scaling (N=30..500, 50 inst, 5 seeds) & Clustered Hotspots ===", flush=True)

    uni_scales = [30, 50, 100, 200, 300, 500]
    clus_scales = [50, 100, 200]

    # 1. Run all deterministic/heuristic baselines in parallel
    base_jobs = []
    for n in uni_scales:
        seed0 = 10000 + n * 100
        for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt")]:
            base_jobs.append({"key": ("uniform", str(n), label), "bname": bname, "n": n, "layout": "uniform", "num_inst": 50, "seed0": seed0})
        if n <= 300:
            base_jobs.append({"key": ("uniform", str(n), "ACO-Joint"), "bname": "aco_joint", "n": n, "layout": "uniform", "num_inst": 50, "seed0": seed0})
        if n in (30, 50):
            base_jobs.append({"key": ("uniform", str(n), "Offline-ILS (Ref.)"), "bname": "offline_ils", "n": n, "layout": "uniform", "num_inst": 50, "seed0": seed0})
    for n in clus_scales:
        seed0 = 30000 + n * 100
        for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt"), ("aco_joint", "ACO-Joint")]:
            base_jobs.append({"key": ("clustered", str(n), label), "bname": bname, "n": n, "layout": "clustered", "num_inst": 50, "seed0": seed0})

    results = {"uniform": {str(n): {"baselines": {}, "neural": {}, "stats": {}} for n in uni_scales},
               "clustered": {str(n): {"baselines": {}, "neural": {}, "stats": {}} for n in clus_scales}}
    base_per_inst = {}

    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_eval_baseline_job, j) for j in base_jobs]
        for fut in as_completed(futs):
            r = fut.result()
            lay, ns, label = r["key"]
            results[lay][ns]["baselines"][label] = r["summary"]
            base_per_inst[(lay, ns, label)] = np.array(r["per_inst_J"], dtype=np.float64)
            print(f"  [BASE] {lay:9s} N={int(ns):3d} {label:20s}: {r['summary']['weighted_energy_J']/1e3:6.2f} kJ ({r['summary']['time_ms']:6.1f} ms, CH={r['summary']['n_ch']:.1f})", flush=True)

    # 2. Run all 5-seed neural evaluations in parallel (4 workers x 2 threads)
    neural_jobs = []
    for n in uni_scales:
        seed0 = 10000 + n * 100
        for s in SEEDS:
            neural_jobs.append({"name": "AeroGraph", "seed": s, "n": n, "layout": "uniform", "num_inst": 50, "seed0": seed0, "ks": [1, 4, 8, 16]})
            neural_jobs.append({"name": "GAT-DRL", "seed": s, "n": n, "layout": "uniform", "num_inst": 50, "seed0": seed0, "ks": [1, 16]})
            neural_jobs.append({"name": "Seq2Seq-RL", "seed": s, "n": n, "layout": "uniform", "num_inst": 50, "seed0": seed0, "ks": [1, 16]})
            if n in (50, 100, 200, 500):
                neural_jobs.append({"name": "AeroGraph-Uni", "seed": s, "n": n, "layout": "uniform", "num_inst": 50, "seed0": seed0, "ks": [1, 16]})
    for n in clus_scales:
        seed0 = 30000 + n * 100
        for s in SEEDS:
            neural_jobs.append({"name": "AeroGraph", "seed": s, "n": n, "layout": "clustered", "num_inst": 50, "seed0": seed0, "ks": [1, 16]})
            neural_jobs.append({"name": "GAT-DRL", "seed": s, "n": n, "layout": "clustered", "num_inst": 50, "seed0": seed0, "ks": [1, 16]})
            neural_jobs.append({"name": "Seq2Seq-RL", "seed": s, "n": n, "layout": "clustered", "num_inst": 50, "seed0": seed0, "ks": [1, 16]})
            neural_jobs.append({"name": "AeroGraph-Uni", "seed": s, "n": n, "layout": "clustered", "num_inst": 50, "seed0": seed0, "ks": [1, 16]})

    # Group raw seed outputs
    collected: dict[tuple[str, str, str], list[dict]] = {}
    done_cnt = 0
    total_jobs = len(neural_jobs)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_eval_neural_seed_job, j) for j in neural_jobs]
        for fut in as_completed(futs):
            r = fut.result()
            done_cnt += 1
            key = (r["layout"], str(r["n"]), r["name"])
            collected.setdefault(key, []).append(r)
            if done_cnt % 15 == 0 or done_cnt == total_jobs:
                print(f"  [NEURAL] progress {done_cnt}/{total_jobs} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Aggregate across 5 seeds and compute exact paired Wilcoxon tests
    neural_per_inst = {}
    for (lay, ns, name), seed_list in collected.items():
        ks_keys = list(seed_list[0]["ks"].keys())
        entry = {}
        for kk in ks_keys:
            entry[kk] = {}
            for stage in ("raw", "two_opt", "jpr"):
                entry[kk][stage] = _agg_seeds([r["ks"][kk][stage] for r in seed_list])
                arr = np.mean(np.array([r["ks"][kk][f"{stage}_per_inst_J"] for r in seed_list]), axis=0)
                neural_per_inst[(lay, ns, name, kk, stage)] = arr
        results[lay][ns]["neural"][name] = entry

    # Paired Wilcoxon statistics
    for lay, scales in [("uniform", uni_scales), ("clustered", clus_scales)]:
        for n in scales:
            ns = str(n)
            st = {}
            aero_s16_jpr = neural_per_inst[(lay, ns, "AeroGraph", "K16", "jpr")]
            aero_s16_2opt = neural_per_inst[(lay, ns, "AeroGraph", "K16", "two_opt")]
            aero_k1_jpr = neural_per_inst[(lay, ns, "AeroGraph", "K1", "jpr")]
            aero_k1_2opt = neural_per_inst[(lay, ns, "AeroGraph", "K1", "two_opt")]
            aero_k1_raw = neural_per_inst[(lay, ns, "AeroGraph", "K1", "raw")]
            gat_s16_jpr = neural_per_inst[(lay, ns, "GAT-DRL", "K16", "jpr")]
            gat_k1_raw = neural_per_inst[(lay, ns, "GAT-DRL", "K1", "raw")]
            seq_s16_jpr = neural_per_inst[(lay, ns, "Seq2Seq-RL", "K16", "jpr")]
            seq_k1_raw = neural_per_inst[(lay, ns, "Seq2Seq-RL", "K1", "raw")]
            km = base_per_inst[(lay, ns, "K-means-Repair+2opt")]

            st["AeroS16JPR_vs_KM"] = paired_wilcoxon(aero_s16_jpr, km)
            st["AeroS16JPR_vs_GATS16JPR"] = paired_wilcoxon(aero_s16_jpr, gat_s16_jpr)
            st["AeroS16JPR_vs_SeqS16JPR"] = paired_wilcoxon(aero_s16_jpr, seq_s16_jpr)
            st["AeroS16JPR_vs_AeroS162opt"] = paired_wilcoxon(aero_s16_jpr, aero_s16_2opt)
            st["AeroS16JPR_vs_AeroK1JPR"] = paired_wilcoxon(aero_s16_jpr, aero_k1_jpr)
            st["AeroK1JPR_vs_AeroK12opt"] = paired_wilcoxon(aero_k1_jpr, aero_k1_2opt)
            st["AeroK1Raw_vs_GATK1Raw"] = paired_wilcoxon(aero_k1_raw, gat_k1_raw)
            st["AeroK1Raw_vs_SeqK1Raw"] = paired_wilcoxon(aero_k1_raw, seq_k1_raw)
            if (lay, ns, "ACO-Joint") in base_per_inst:
                st["AeroS16JPR_vs_ACO"] = paired_wilcoxon(aero_s16_jpr, base_per_inst[(lay, ns, "ACO-Joint")])
            results[lay][ns]["stats"] = st

            # Print concise summary line
            ils_str = ""
            if (lay, ns, "Offline-ILS (Ref.)") in base_per_inst:
                ils_m = results[lay][ns]["baselines"]["Offline-ILS (Ref.)"]["weighted_energy_J"]
                gap_s16 = 100.0 * (results[lay][ns]["neural"]["AeroGraph"]["K16"]["jpr"]["weighted_energy_J"] - ils_m) / ils_m
                ils_str = f" | gap_vs_ILS={gap_s16:+.2f}%"
            print(
                f"  ==> {lay:9s} N={n:3d} | KM={results[lay][ns]['baselines']['K-means-Repair+2opt']['weighted_energy_J']/1e3:.2f} "
                f"| SeqS16+JPR={results[lay][ns]['neural']['Seq2Seq-RL']['K16']['jpr']['weighted_energy_J']/1e3:.2f} "
                f"| GATS16+JPR={results[lay][ns]['neural']['GAT-DRL']['K16']['jpr']['weighted_energy_J']/1e3:.2f} "
                f"| AeroS16+JPR={results[lay][ns]['neural']['AeroGraph']['K16']['jpr']['weighted_energy_J']/1e3:.2f} "
                f"(vs KM p={st['AeroS16JPR_vs_KM']['p_wilcoxon']:.2e}, vs GAT p={st['AeroS16JPR_vs_GATS16JPR']['p_wilcoxon']:.2e}){ils_str}",
                flush=True,
            )

    results["elapsed_s"] = time.perf_counter() - t0
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved Part 1 results to {OUT_PATH} in {results['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
