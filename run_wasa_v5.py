"""WASA 2027 v5 "Bulletproof" Evaluation Suite (5 Seeds, 100% Real, Zero-Retrain):
  Exp 1: Upgraded v5 JPR (Prune + 2-to-1 Merge + Battery-Swap + 2-opt)
         - Clustered Hotspots (N in {50, 100, 200}, 50 instances, 5 seeds)
         - Uniform N=500 (50 instances, 5 seeds)
         - Fair-budget S16+JPR across AeroGraph, GAT-DRL, Seq2Seq-RL
  Exp 2: JPR Operator-Level Ablation (N=100, Uniform & Clustered, 50 instances, 5 seeds)
         - Raw(K=1) -> +2opt -> +Prune -> +Merge -> +Swap -> S16+JPR
  Exp 3: Realistic Extension A — Urban Probabilistic LoS/NLoS A2G Channel (Al-Hourani 2014)
         + 3 Cylindrical No-Fly-Zone (NFZ, r=90m) Obstacles (N=100, 50 instances, 5 seeds)
  Exp 4: Realistic Extension B — Cooperative Multi-UAV (M in {2, 3, 4} on N=200 & N=300,
         30 instances each, 5 seeds) with Balanced Angular Demand Partitioning
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from baselines import polish_two_opt, run_baseline
from env import EnvConfig, UAVWSNEnv, make_test_suite
from jpr import physics_guided_prune_swap, run_jpr_pipeline, stratified_parallel_rollouts
from model import AeroGraphPolicy, GATDRLPolicy, Seq2SeqPointerPolicy
from realistic_env import (
    RealisticChannelNFZConfig,
    RealisticUAVWSNEnv,
    make_nfz_and_channel,
    partition_multi_uav,
)

ROOT = Path("/workspace/wasa2027-uav-gnn")
CKPT_DIR = ROOT / "results" / "checkpoints_v3"
OUT_PATH = ROOT / "results" / "wasa_v5_results.json"
SEEDS = [0, 1, 2, 3, 4]


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray, lower_is_better: bool = True) -> dict:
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


def _load_model(name: str, seed: int, device: torch.device):
    if name == "AeroGraph":
        m = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True).to(device)
        fname = "AeroGraph"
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


def _agg_seeds(seed_dicts: list[dict]) -> dict:
    keys = list(seed_dicts[0].keys())
    out = {}
    for k in keys:
        vals = [d[k] for d in seed_dicts]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def _summarize(ms: list[dict], times_ms: list[float], extra_keys: tuple[str, ...] = ()) -> dict:
    out = {
        "weighted_energy_J": float(np.mean([m["weighted_energy_J"] for m in ms])),
        "uav_energy_J": float(np.mean([m["uav_energy_J"] for m in ms])),
        "raw_wsn_energy_J": float(np.mean([m["raw_wsn_energy_J"] for m in ms])),
        "node_energy_J": float(np.mean([m["node_energy_J"] for m in ms])),
        "n_ch": float(np.mean([m["n_ch"] for m in ms])),
        "route_length_m": float(np.mean([m["route_length_m"] for m in ms])),
        "completion_time_s": float(np.mean([m["completion_time_s"] for m in ms])),
        "time_ms": float(np.mean(times_ms)),
    }
    for ek in extra_keys:
        out[ek] = float(np.mean([m[ek] for m in ms]))
    return out


# ---------------- Worker 1: Upgraded v5 JPR (Clustered N=50/100/200 & Uniform N=500) ----------------
def _job_v5_jpr_base(job: dict) -> dict:
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    insts = make_test_suite(job["n"], cfg, num_instances=job["num_inst"], seed0=job["seed0"], layout=job["layout"])
    ms = [run_baseline(job["bname"], inst, env, seed=i) for i, inst in enumerate(insts)]
    return {
        "kind": "v5_jpr_base",
        "layout": job["layout"],
        "n": job["n"],
        "label": job["label"],
        "summary": _summarize(ms, [m["time_ms"] for m in ms]),
        "per_inst_J": [float(m["weighted_energy_J"]) for m in ms],
    }


def _job_v5_jpr_neural(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    model = _load_model(job["name"], job["seed"], dev)
    insts = make_test_suite(job["n"], cfg, num_instances=job["num_inst"], seed0=job["seed0"], layout=job["layout"])

    g_ms, g_t = [], []
    j_ms, j_t = [], []
    for idx, inst in enumerate(insts):
        rng_s = 70000 + job["seed"] * 10000 + job["n"] * 17 + (1000 if job["layout"] == "clustered" else 0) + idx
        r1 = run_jpr_pipeline(model, inst, cfg, env, k=1, device=dev, rng_seed=rng_s)
        r16 = run_jpr_pipeline(model, inst, cfg, env, k=16, device=dev, rng_seed=rng_s)
        g_ms.append(r1["raw_m"])
        g_t.append(r1["raw_ms"])
        j_ms.append(r16["jpr_m"])
        j_t.append(r16["jpr_ms"])
    return {
        "kind": "v5_jpr_neural",
        "layout": job["layout"],
        "n": job["n"],
        "name": job["name"],
        "seed": job["seed"],
        "greedy": _summarize(g_ms, g_t),
        "s16_jpr": _summarize(j_ms, j_t),
        "s16_jpr_per_inst_J": [float(m["weighted_energy_J"]) for m in j_ms],
    }


# ---------------- Worker 2: JPR Operator Ablation (N=100, Uniform & Clustered) ----------------
def _job_jpr_ablation(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    model = _load_model("AeroGraph", job["seed"], dev)
    insts = make_test_suite(100, cfg, num_instances=50, seed0=job["seed0"], layout=job["layout"])

    stages = ["raw_k1", "plus_2opt", "plus_prune", "plus_merge", "plus_swap", "s16_jpr"]
    ms_map = {s: [] for s in stages}
    t_map = {s: [] for s in stages}

    for idx, inst in enumerate(insts):
        rng_s = 80000 + job["seed"] * 1000 + idx
        # K=1 greedy rollout
        cands1, t_raw = stratified_parallel_rollouts(model, inst, cfg, env, k=1, device=dev, rng_seed=rng_s)
        o_raw, m_raw = cands1[0]
        ms_map["raw_k1"].append(m_raw); t_map["raw_k1"].append(t_raw)

        # +2opt
        o_2, t_2 = polish_two_opt(inst, o_raw)
        m_2 = env.evaluate(inst, o_2)
        if m_2["weighted_energy_J"] > m_raw["weighted_energy_J"]:
            o_2, m_2 = o_raw, m_raw
        ms_map["plus_2opt"].append(m_2); t_map["plus_2opt"].append(t_raw + t_2)

        # +Prune + 2opt
        o_p, m_p, t_p = physics_guided_prune_swap(inst, o_2, env, enable_prune=True, enable_merge=False, enable_swap=False)
        o_p2, t_p2 = polish_two_opt(inst, o_p)
        m_p2 = env.evaluate(inst, o_p2)
        if m_p2["weighted_energy_J"] > m_p["weighted_energy_J"]:
            o_p2, m_p2 = o_p, m_p
        ms_map["plus_prune"].append(m_p2); t_map["plus_prune"].append(t_raw + t_2 + t_p + t_p2)

        # +Prune + Merge + 2opt
        o_pm, m_pm, t_pm = physics_guided_prune_swap(inst, o_2, env, enable_prune=True, enable_merge=True, enable_swap=False)
        o_pm2, t_pm2 = polish_two_opt(inst, o_pm)
        m_pm2 = env.evaluate(inst, o_pm2)
        if m_pm2["weighted_energy_J"] > m_pm["weighted_energy_J"]:
            o_pm2, m_pm2 = o_pm, m_pm
        ms_map["plus_merge"].append(m_pm2); t_map["plus_merge"].append(t_raw + t_2 + t_pm + t_pm2)

        # +Prune + Merge + Swap + 2opt (K=1 full JPR)
        o_pms, m_pms, t_pms = physics_guided_prune_swap(inst, o_2, env, enable_prune=True, enable_merge=True, enable_swap=True)
        o_pms2, t_pms2 = polish_two_opt(inst, o_pms)
        m_pms2 = env.evaluate(inst, o_pms2)
        if m_pms2["weighted_energy_J"] > m_pms["weighted_energy_J"]:
            o_pms2, m_pms2 = o_pms, m_pms
        ms_map["plus_swap"].append(m_pms2); t_map["plus_swap"].append(t_raw + t_2 + t_pms + t_pms2)

        # S16 + full JPR
        r16 = run_jpr_pipeline(model, inst, cfg, env, k=16, device=dev, rng_seed=rng_s)
        ms_map["s16_jpr"].append(r16["jpr_m"]); t_map["s16_jpr"].append(r16["jpr_ms"])

    return {
        "kind": "jpr_ablation",
        "layout": job["layout"],
        "seed": job["seed"],
        "stages": {s: _summarize(ms_map[s], t_map[s]) for s in stages},
    }


# ---------------- Worker 3: Realistic Extension A (NFZ + Urban LoS/NLoS, N=100, 50 inst) ----------------
def _job_realistic_base(job: dict) -> dict:
    cfg = EnvConfig()
    rcfg = RealisticChannelNFZConfig()
    insts = make_test_suite(100, cfg, num_instances=50, seed0=20000, layout="uniform")
    ms = []
    for i, inst in enumerate(insts):
        sc = make_nfz_and_channel(inst, cfg, rcfg, seed=50000 + i)
        renv = RealisticUAVWSNEnv(cfg, rcfg, sc)
        ms.append(run_baseline(job["bname"], inst, renv, seed=i))
    return {
        "kind": "real_base",
        "label": job["label"],
        "summary": _summarize(ms, [m["time_ms"] for m in ms], extra_keys=("detour_m", "hover_time_s", "mean_a2g_rate_mbps")),
        "per_inst_J": [float(m["weighted_energy_J"]) for m in ms],
    }


def _job_realistic_neural(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    rcfg = RealisticChannelNFZConfig()
    dev = torch.device("cpu")
    model = _load_model(job["name"], job["seed"], dev)
    insts = make_test_suite(100, cfg, num_instances=50, seed0=20000, layout="uniform")

    g_ms, g_t = [], []
    j_ms, j_t = [], []
    for i, inst in enumerate(insts):
        sc = make_nfz_and_channel(inst, cfg, rcfg, seed=50000 + i)
        renv = RealisticUAVWSNEnv(cfg, rcfg, sc)
        rng_s = 90000 + job["seed"] * 1000 + i
        r1 = run_jpr_pipeline(model, inst, cfg, renv, k=1, device=dev, rng_seed=rng_s)
        r16 = run_jpr_pipeline(model, inst, cfg, renv, k=16, device=dev, rng_seed=rng_s)
        g_ms.append(r1["raw_m"]); g_t.append(r1["raw_ms"])
        j_ms.append(r16["jpr_m"]); j_t.append(r16["jpr_ms"])
    return {
        "kind": "real_neural",
        "name": job["name"],
        "seed": job["seed"],
        "greedy": _summarize(g_ms, g_t, extra_keys=("detour_m", "hover_time_s", "mean_a2g_rate_mbps")),
        "s16_jpr": _summarize(j_ms, j_t, extra_keys=("detour_m", "hover_time_s", "mean_a2g_rate_mbps")),
        "greedy_per_inst_J": [float(m["weighted_energy_J"]) for m in g_ms],
        "s16_jpr_per_inst_J": [float(m["weighted_energy_J"]) for m in j_ms],
    }


# ---------------- Worker 4: Realistic Extension B (Multi-UAV M in {2,3,4}, N=200 & 300, 30 inst) ----------------
def _job_multiuav_base(job: dict) -> dict:
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    n, m_uav = job["n"], job["m_uav"]
    insts = make_test_suite(n, cfg, num_instances=30, seed0=10000 + n * 100, layout="uniform")

    tot_e, makespans, par_ms, tot_ch = [], [], [], []
    for i, inst in enumerate(insts):
        subs = partition_multi_uav(inst, m_uav)
        e_sum, t_max, p_max, ch_sum = 0.0, 0.0, 0.0, 0
        for u, sub in enumerate(subs):
            res = run_baseline("kmeans_repair_tsp", sub, env, seed=i * 10 + u)
            e_sum += res["weighted_energy_J"]
            t_max = max(t_max, res["completion_time_s"])
            p_max = max(p_max, res["time_ms"])
            ch_sum += res["n_ch"]
        tot_e.append(e_sum); makespans.append(t_max); par_ms.append(p_max); tot_ch.append(ch_sum)
    return {
        "kind": "muav_base",
        "n": n,
        "m_uav": m_uav,
        "summary": {
            "weighted_energy_J": float(np.mean(tot_e)),
            "makespan_s": float(np.mean(makespans)),
            "parallel_time_ms": float(np.mean(par_ms)),
            "n_ch": float(np.mean(tot_ch)),
        },
        "per_inst_J": tot_e,
        "per_inst_T": makespans,
    }


def _job_multiuav_neural(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    n, m_uav, name, seed = job["n"], job["m_uav"], job["name"], job["seed"]
    model = _load_model(name, seed, dev)
    insts = make_test_suite(n, cfg, num_instances=30, seed0=10000 + n * 100, layout="uniform")

    g_e, g_t, g_p, g_ch = [], [], [], []
    j_e, j_t, j_p, j_ch = [], [], [], []
    for i, inst in enumerate(insts):
        subs = partition_multi_uav(inst, m_uav)
        ge_s, gt_m, gp_m, gch_s = 0.0, 0.0, 0.0, 0
        je_s, jt_m, jp_m, jch_s = 0.0, 0.0, 0.0, 0
        for u, sub in enumerate(subs):
            rng_s = 95000 + seed * 1000 + n * 10 + m_uav * 100 + i * 5 + u
            r1 = run_jpr_pipeline(model, sub, cfg, env, k=1, device=dev, rng_seed=rng_s)
            r8 = run_jpr_pipeline(model, sub, cfg, env, k=8, device=dev, rng_seed=rng_s)
            ge_s += r1["raw_m"]["weighted_energy_J"]
            gt_m = max(gt_m, r1["raw_m"]["completion_time_s"])
            gp_m = max(gp_m, r1["raw_ms"])
            gch_s += r1["raw_m"]["n_ch"]

            je_s += r8["jpr_m"]["weighted_energy_J"]
            jt_m = max(jt_m, r8["jpr_m"]["completion_time_s"])
            jp_m = max(jp_m, r8["jpr_ms"])
            jch_s += r8["jpr_m"]["n_ch"]

        g_e.append(ge_s); g_t.append(gt_m); g_p.append(gp_m); g_ch.append(gch_s)
        j_e.append(je_s); j_t.append(jt_m); j_p.append(jp_m); j_ch.append(jch_s)

    return {
        "kind": "muav_neural",
        "n": n,
        "m_uav": m_uav,
        "name": name,
        "seed": seed,
        "greedy": {
            "weighted_energy_J": float(np.mean(g_e)),
            "makespan_s": float(np.mean(g_t)),
            "parallel_time_ms": float(np.mean(g_p)),
            "n_ch": float(np.mean(g_ch)),
        },
        "s8_jpr": {
            "weighted_energy_J": float(np.mean(j_e)),
            "makespan_s": float(np.mean(j_t)),
            "parallel_time_ms": float(np.mean(j_p)),
            "n_ch": float(np.mean(j_ch)),
        },
        "s8_jpr_per_inst_J": j_e,
        "s8_jpr_per_inst_T": j_t,
    }


def main():
    t0 = time.perf_counter()
    print("=== WASA 2027 v5 Bulletproof Evaluation Suite (5 seeds, 6 workers) ===", flush=True)

    # Build all jobs
    jobs_fn_args = []

    # Exp 1: Clustered N=50, 100, 200 & Uniform N=500
    for n in [50, 100, 200]:
        s0 = 30000 + n * 100
        for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt"), ("aco_joint", "ACO-Joint")]:
            jobs_fn_args.append((_job_v5_jpr_base, {"layout": "clustered", "n": n, "num_inst": 50, "seed0": s0, "bname": bname, "label": label}))
        for name in ["AeroGraph", "GAT-DRL", "Seq2Seq-RL"]:
            for sd in SEEDS:
                jobs_fn_args.append((_job_v5_jpr_neural, {"layout": "clustered", "n": n, "num_inst": 50, "seed0": s0, "name": name, "seed": sd}))

    # Uniform N=500 (50 instances, 5 seeds)
    for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt")]:
        jobs_fn_args.append((_job_v5_jpr_base, {"layout": "uniform", "n": 500, "num_inst": 50, "seed0": 60000, "bname": bname, "label": label}))
    for name in ["AeroGraph", "GAT-DRL", "Seq2Seq-RL"]:
        for sd in SEEDS:
            jobs_fn_args.append((_job_v5_jpr_neural, {"layout": "uniform", "n": 500, "num_inst": 50, "seed0": 60000, "name": name, "seed": sd}))

    # Exp 2: JPR Operator Ablation (N=100, Uniform & Clustered)
    for layout, s0 in [("uniform", 20000), ("clustered", 40000)]:
        for sd in SEEDS:
            jobs_fn_args.append((_job_jpr_ablation, {"layout": layout, "seed0": s0, "seed": sd}))

    # Exp 3: Realistic NFZ + Urban LoS/NLoS (N=100, 50 instances)
    for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt"), ("aco_joint", "ACO-Joint")]:
        jobs_fn_args.append((_job_realistic_base, {"bname": bname, "label": label}))
    for name in ["AeroGraph", "GAT-DRL", "Seq2Seq-RL"]:
        for sd in SEEDS:
            jobs_fn_args.append((_job_realistic_neural, {"name": name, "seed": sd}))

    # Exp 4: Multi-UAV (M in {2,3,4}, N=200 & 300, 30 instances)
    for n in [200, 300]:
        for m_uav in [2, 3, 4]:
            jobs_fn_args.append((_job_multiuav_base, {"n": n, "m_uav": m_uav}))
            for name in ["AeroGraph", "GAT-DRL", "Seq2Seq-RL"]:
                for sd in SEEDS:
                    jobs_fn_args.append((_job_multiuav_neural, {"n": n, "m_uav": m_uav, "name": name, "seed": sd}))

    print(f"Total parallel jobs queued: {len(jobs_fn_args)}", flush=True)

    raw_outputs = []
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fn, arg) for fn, arg in jobs_fn_args]
        for fut in as_completed(futs):
            r = fut.result()
            raw_outputs.append(r)
            done_cnt += 1
            if done_cnt % 15 == 0 or done_cnt == len(jobs_fn_args):
                elapsed = time.perf_counter() - t0
                print(f"  Progress: {done_cnt}/{len(jobs_fn_args)} jobs done ({elapsed:.1f}s)", flush=True)

    # ---- Aggregate all results cleanly ----
    out = {
        "exp1_v5_jpr": {"clustered": {}, "uniform": {}},
        "exp2_jpr_ablation": {},
        "exp3_realistic_nfz_los": {"baselines": {}, "neural": {}, "stats": {}},
        "exp4_multi_uav": {},
    }

    # Aggregate Exp 1
    for lay, scales in [("clustered", [50, 100, 200]), ("uniform", [500])]:
        for n in scales:
            ns = str(n)
            out["exp1_v5_jpr"][lay][ns] = {"baselines": {}, "neural": {}, "stats": {}}
            base_pi = {}
            for r in raw_outputs:
                if r["kind"] == "v5_jpr_base" and r["layout"] == lay and r["n"] == n:
                    out["exp1_v5_jpr"][lay][ns]["baselines"][r["label"]] = r["summary"]
                    base_pi[r["label"]] = np.array(r["per_inst_J"])
            neu_pi = {}
            for name in ["AeroGraph", "GAT-DRL", "Seq2Seq-RL"]:
                rows = [r for r in raw_outputs if r["kind"] == "v5_jpr_neural" and r["layout"] == lay and r["n"] == n and r["name"] == name]
                rows.sort(key=lambda x: x["seed"])
                out["exp1_v5_jpr"][lay][ns]["neural"][name] = {
                    "greedy": _agg_seeds([x["greedy"] for x in rows]),
                    "s16_jpr": _agg_seeds([x["s16_jpr"] for x in rows]),
                }
                neu_pi[name] = np.mean([x["s16_jpr_per_inst_J"] for x in rows], axis=0)
            ag = neu_pi["AeroGraph"]
            for bl in base_pi:
                out["exp1_v5_jpr"][lay][ns]["stats"][f"AeroGraph_S16_JPR_vs_{bl}"] = paired_wilcoxon(ag, base_pi[bl])
            for oname in ["GAT-DRL", "Seq2Seq-RL"]:
                out["exp1_v5_jpr"][lay][ns]["stats"][f"AeroGraph_S16_JPR_vs_{oname}_S16_JPR"] = paired_wilcoxon(ag, neu_pi[oname])

    # Aggregate Exp 2
    for lay in ["uniform", "clustered"]:
        rows = [r for r in raw_outputs if r["kind"] == "jpr_ablation" and r["layout"] == lay]
        rows.sort(key=lambda x: x["seed"])
        stages = list(rows[0]["stages"].keys())
        out["exp2_jpr_ablation"][lay] = {s: _agg_seeds([x["stages"][s] for x in rows]) for s in stages}

    # Aggregate Exp 3
    r_base_pi = {}
    for r in raw_outputs:
        if r["kind"] == "real_base":
            out["exp3_realistic_nfz_los"]["baselines"][r["label"]] = r["summary"]
            r_base_pi[r["label"]] = np.array(r["per_inst_J"])
    r_neu_pi = {}
    r_neu_g_pi = {}
    for name in ["AeroGraph", "GAT-DRL", "Seq2Seq-RL"]:
        rows = [r for r in raw_outputs if r["kind"] == "real_neural" and r["name"] == name]
        rows.sort(key=lambda x: x["seed"])
        out["exp3_realistic_nfz_los"]["neural"][name] = {
            "greedy": _agg_seeds([x["greedy"] for x in rows]),
            "s16_jpr": _agg_seeds([x["s16_jpr"] for x in rows]),
        }
        r_neu_pi[name] = np.mean([x["s16_jpr_per_inst_J"] for x in rows], axis=0)
        r_neu_g_pi[name] = np.mean([x["greedy_per_inst_J"] for x in rows], axis=0)
    ag_r = r_neu_pi["AeroGraph"]
    for bl in r_base_pi:
        out["exp3_realistic_nfz_los"]["stats"][f"AeroGraph_S16_JPR_vs_{bl}"] = paired_wilcoxon(ag_r, r_base_pi[bl])
        out["exp3_realistic_nfz_los"]["stats"][f"AeroGraph_Greedy_vs_{bl}"] = paired_wilcoxon(r_neu_g_pi["AeroGraph"], r_base_pi[bl])
    for oname in ["GAT-DRL", "Seq2Seq-RL"]:
        out["exp3_realistic_nfz_los"]["stats"][f"AeroGraph_S16_JPR_vs_{oname}_S16_JPR"] = paired_wilcoxon(ag_r, r_neu_pi[oname])

    # Aggregate Exp 4
    for n in [200, 300]:
        out["exp4_multi_uav"][str(n)] = {}
        for m_uav in [2, 3, 4]:
            ms_key = f"M{m_uav}"
            b_row = [r for r in raw_outputs if r["kind"] == "muav_base" and r["n"] == n and r["m_uav"] == m_uav][0]
            block = {
                "baselines": {"K-means-Repair+2opt": b_row["summary"]},
                "neural": {},
                "stats": {},
            }
            km_e = np.array(b_row["per_inst_J"])
            km_t = np.array(b_row["per_inst_T"])
            m_pi_e, m_pi_t = {}, {}
            for name in ["AeroGraph", "GAT-DRL", "Seq2Seq-RL"]:
                rows = [r for r in raw_outputs if r["kind"] == "muav_neural" and r["n"] == n and r["m_uav"] == m_uav and r["name"] == name]
                rows.sort(key=lambda x: x["seed"])
                block["neural"][name] = {
                    "greedy": _agg_seeds([x["greedy"] for x in rows]),
                    "s8_jpr": _agg_seeds([x["s8_jpr"] for x in rows]),
                }
                m_pi_e[name] = np.mean([x["s8_jpr_per_inst_J"] for x in rows], axis=0)
                m_pi_t[name] = np.mean([x["s8_jpr_per_inst_T"] for x in rows], axis=0)
            block["stats"]["AeroGraph_S8_JPR_vs_Kmeans_Energy"] = paired_wilcoxon(m_pi_e["AeroGraph"], km_e)
            block["stats"]["AeroGraph_S8_JPR_vs_Kmeans_Makespan"] = paired_wilcoxon(m_pi_t["AeroGraph"], km_t)
            for oname in ["GAT-DRL", "Seq2Seq-RL"]:
                block["stats"][f"AeroGraph_S8_JPR_vs_{oname}_Energy"] = paired_wilcoxon(m_pi_e["AeroGraph"], m_pi_e[oname])
            out["exp4_multi_uav"][str(n)][ms_key] = block

    OUT_PATH.write_text(json.dumps(out, indent=2))
    total_s = time.perf_counter() - t0
    print(f"=== WASA v5 Suite COMPLETE in {total_s:.1f}s -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
