"""WASA 2027 AeroGraph v7 Unified Parallel Benchmark (JPR+ with Marginal-Cost Stop Insertion).

Chunked 8-worker execution across all 5 frozen checkpoints (seeds 0..4), writing verified
float64 results + layout-paired Holm-corrected statistics to results/wasa_v7_results.json:
  1. Uniform scaling (N in {50, 100, 200, 500}, 50 instances)
  2. Clustered hotspots (N in {50, 100, 200}, 50 instances)
  3. Hover-delay sensitivity (t_extra in {0, 2, 5} s at Uniform N=500, 50 instances)
  4. Operator-wise monotonic ablation (Uniform N=500 & Clustered N=100, 50 instances)
  5. Urban probabilistic LoS/NLoS + 3 NFZ (N=100, 50 instances) + 1 real showcase instance
  6. Cooperative Multi-UAV (M in {2, 3, 4}, N in {200, 300}, 30 instances)
"""
from __future__ import annotations

import json
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore", message=".*nested tensors.*")

from baselines import kmeans_repair_tsp, polish_two_opt, run_baseline
from env import EnvConfig, UAVWSNEnv, make_test_suite
from jpr import (
    physics_guided_prune_swap,
    refine_candidate,
    stratified_parallel_rollouts,
)
from jpr_plus import marginal_cost_insertion, run_jpr_plus_pipeline
from paired_stats import adjust_family, contrast
from realistic_env import (
    RealisticChannelNFZConfig,
    RealisticUAVWSNEnv,
    make_nfz_and_channel,
    partition_multi_uav,
)
from run_count_control import SCALES, counts as km_grid_counts
from run_wasa_v5 import SEEDS, _load_model

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "results" / "wasa_v7_results.json"
COUNT_CONTROL_PATH = ROOT / "results" / "wasa_count_control.json"
W = "weighted_energy_J"


def _solve_km_grid(inst, env, seed: int, idx: int, k_starts: int = 16) -> dict:
    t0 = time.perf_counter()
    n_alive = int(inst.alive.sum())
    if k_starts == 16:
        ks = km_grid_counts(n_alive)
    else:
        k0 = max(2, min(n_alive, round(4.0 + 1.15 * math.sqrt(n_alive))))
        ks = [max(2, min(n_alive, round(s * k0))) for s in SCALES] * (k_starts // len(SCALES))
    plans = []
    for j, k in enumerate(ks):
        order = kmeans_repair_tsp(inst, env.cfg, k=k, seed=idx + 50 * (seed * k_starts + j))
        m = env.evaluate(inst, order)
        plans.append((order, m))
    best_i = int(np.argmin([m[W] for _, m in plans]))
    ref = refine_candidate(inst, env, *plans[best_i])
    ms = (time.perf_counter() - t0) * 1000.0
    m = dict(ref["jpr_m"])
    m["time_ms"] = ms
    m["order"] = ref["jpr_order"]
    return m


def _summarize(ms_list: list[dict], times: list[float], extra: tuple[str, ...] = ()) -> dict:
    out = {
        W: float(np.mean([m[W] for m in ms_list])),
        "uav_energy_J": float(np.mean([m["uav_energy_J"] for m in ms_list])),
        "node_energy_J": float(np.mean([m["node_energy_J"] for m in ms_list])),
        "n_ch": float(np.mean([m["n_ch"] for m in ms_list])),
        "route_length_m": float(np.mean([m["route_length_m"] for m in ms_list])),
        "collection_ratio": float(np.mean([m["collection_ratio"] for m in ms_list])),
        "time_ms": float(np.mean(times)),
    }
    for k in extra:
        if k in ms_list[0]:
            out[k] = float(np.mean([m[k] for m in ms_list]))
    return out


def _agg_seeds(seed_dicts: list[dict]) -> dict:
    keys = list(seed_dicts[0].keys())
    out = {}
    for k in keys:
        vals = [d[k] for d in seed_dicts]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def _job_km_fixed(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    insts = make_test_suite(job["n"], cfg, num_instances=50, seed0=job["seed0"], layout=job["layout"])
    km_ms = [run_baseline("kmeans_repair_tsp", inst, env, seed=i) for i, inst in enumerate(insts)]
    return {
        "kind": "km_fixed",
        "key": job["key"],
        "summary": _summarize(km_ms, [m["time_ms"] for m in km_ms]),
        "per_inst_J": [float(m[W]) for m in km_ms],
    }


def _job_scaling_neural_chunk(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    model = _load_model(job["name"], job["seed"], dev)
    insts = make_test_suite(job["n"], cfg, num_instances=50, seed0=job["seed0"], layout=job["layout"])
    start, stop = job["start"], job["stop"]
    do_hover = (job["key"] == "uniform500" and job["name"] == "AeroGraph")

    rows = []
    for idx in range(start, stop):
        inst = insts[idx]
        rng_s = 70000 + job["seed"] * 1000 + job["n"] * 10 + idx
        r = run_jpr_plus_pipeline(
            model, inst, cfg, env, k=16, device=dev, rng_seed=rng_s
        )
        item = {
            "idx": idx,
            "jpr_m": r["jpr_m"],
            "jpr_ms": r["jpr_ms"],
            "plus_m": r["jpr_plus_m"],
            "plus_ms": r["jpr_plus_ms"],
            "insert_steps": r["insert_steps"],
        }
        if do_hover:
            for extra_s, tag in ((2.0, "h2"), (5.0, "h5")):
                o_h, m_h, _, _ = marginal_cost_insertion(inst, r["jpr_order"], env, extra_stop_s=extra_s)
                o_h2, _ = polish_two_opt(inst, o_h)
                m_h2 = env.evaluate(inst, o_h2)
                if m_h2[W] > m_h[W]:
                    o_h2, m_h2 = o_h, m_h
                item[f"{tag}_J"] = float(m_h2[W] + extra_s * cfg.p_hover * len(o_h2))
                item[f"{tag}_ch"] = int(len(o_h2))
        rows.append(item)

    return {
        "kind": "scaling_neural_chunk",
        "key": job["key"],
        "name": job["name"],
        "seed": job["seed"],
        "rows": rows,
    }


def _job_ablation_chunk(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    model = _load_model("AeroGraph", job["seed"], dev)
    insts = make_test_suite(job["n"], cfg, num_instances=50, seed0=job["seed0"], layout=job["layout"])
    start, stop = job["start"], job["stop"]

    rows = []
    for idx in range(start, stop):
        inst = insts[idx]
        rng_s = 80000 + job["seed"] * 1000 + job["n"] * 10 + idx
        cands1, t_raw = stratified_parallel_rollouts(model, inst, cfg, env, k=1, device=dev, rng_seed=rng_s)
        o_raw, m_raw = cands1[0]

        o_2, t_2 = polish_two_opt(inst, o_raw)
        m_2 = env.evaluate(inst, o_2)
        if m_2[W] > m_raw[W]:
            o_2, m_2 = o_raw, m_raw

        o_p, m_p, t_p = physics_guided_prune_swap(inst, o_2, env, enable_prune=True, enable_merge=False, enable_swap=False)
        o_p2, t_p2 = polish_two_opt(inst, o_p)
        m_p2 = env.evaluate(inst, o_p2)
        if m_p2[W] > m_p[W]:
            o_p2, m_p2 = o_p, m_p

        o_pm, m_pm, t_pm = physics_guided_prune_swap(inst, o_2, env, enable_prune=True, enable_merge=True, enable_swap=False)
        o_pm2, t_pm2 = polish_two_opt(inst, o_pm)
        m_pm2 = env.evaluate(inst, o_pm2)
        if m_pm2[W] > m_pm[W]:
            o_pm2, m_pm2 = o_pm, m_pm

        o_pms, m_pms, t_pms = physics_guided_prune_swap(inst, o_2, env, enable_prune=True, enable_merge=True, enable_swap=True)
        o_pms2, t_pms2 = polish_two_opt(inst, o_pms)
        m_pms2 = env.evaluate(inst, o_pms2)
        if m_pms2[W] > m_pms[W]:
            o_pms2, m_pms2 = o_pms, m_pms

        o_ins, m_ins, t_ins, _ = marginal_cost_insertion(inst, o_pms2, env)
        o_ins2, t_ins2 = polish_two_opt(inst, o_ins)
        m_ins2 = env.evaluate(inst, o_ins2)
        if m_ins2[W] > m_ins[W]:
            o_ins2, m_ins2 = o_ins, m_ins

        r16 = run_jpr_plus_pipeline(model, inst, cfg, env, k=16, device=dev, rng_seed=rng_s)

        rows.append({
            "idx": idx,
            "raw_k1": (m_raw, t_raw),
            "plus_2opt": (m_2, t_raw + t_2),
            "plus_prune": (m_p2, t_raw + t_2 + t_p + t_p2),
            "plus_merge": (m_pm2, t_raw + t_2 + t_pm + t_pm2),
            "plus_swap": (m_pms2, t_raw + t_2 + t_pms + t_pms2),
            "plus_insertion": (m_ins2, t_raw + t_2 + t_pms + t_pms2 + t_ins + t_ins2),
            "s16_jpr_plus": (r16["jpr_plus_m"], r16["jpr_plus_ms"]),
        })
    return {"kind": "ablation_chunk", "key": job["key"], "seed": job["seed"], "rows": rows}


def _job_urban_base(_job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    rcfg = RealisticChannelNFZConfig()
    insts = make_test_suite(100, cfg, num_instances=50, seed0=20000, layout="uniform")

    km_ms, km_orders = [], []
    for i, inst in enumerate(insts):
        sc = make_nfz_and_channel(inst, cfg, rcfg, seed=50000 + i)
        renv = RealisticUAVWSNEnv(cfg, rcfg, sc)
        t0 = time.perf_counter()
        order = kmeans_repair_tsp(inst, cfg, seed=i)
        m = renv.evaluate(inst, order)
        m["time_ms"] = (time.perf_counter() - t0) * 1000.0
        km_ms.append(m)
        km_orders.append(list(map(int, order)))

    grid_seed_summaries, grid_per_seed_J = [], []
    for sd in SEEDS:
        gms = []
        for i, inst in enumerate(insts):
            sc = make_nfz_and_channel(inst, cfg, rcfg, seed=50000 + i)
            renv = RealisticUAVWSNEnv(cfg, rcfg, sc)
            gms.append(_solve_km_grid(inst, renv, sd, i, k_starts=16))
        grid_seed_summaries.append(_summarize(gms, [m["time_ms"] for m in gms], extra=("detour_m", "hover_time_s")))
        grid_per_seed_J.append([float(m[W]) for m in gms])

    return {
        "kind": "urban_base",
        "km_fixed": _summarize(km_ms, [m["time_ms"] for m in km_ms], extra=("detour_m", "hover_time_s")),
        "km_fixed_per_inst_J": [float(m[W]) for m in km_ms],
        "km_fixed_orders": km_orders,
        "km_fixed_detours": [float(m["detour_m"]) for m in km_ms],
        "km_grid": _agg_seeds(grid_seed_summaries),
        "km_grid_per_seed_J": grid_per_seed_J,
    }


def _job_urban_neural(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    rcfg = RealisticChannelNFZConfig()
    dev = torch.device("cpu")
    model = _load_model(job["name"], job["seed"], dev)
    insts = make_test_suite(100, cfg, num_instances=50, seed0=20000, layout="uniform")

    jpr_ms, jpr_t, plus_ms, plus_t, plus_orders = [], [], [], [], []
    for i, inst in enumerate(insts):
        sc = make_nfz_and_channel(inst, cfg, rcfg, seed=50000 + i)
        renv = RealisticUAVWSNEnv(cfg, rcfg, sc)
        rng_s = 90000 + job["seed"] * 1000 + i
        r = run_jpr_plus_pipeline(
            model, inst, cfg, renv, k=16, device=dev, rng_seed=rng_s,
            enable_insertion=True, max_insert_steps=16
        )
        jpr_ms.append(r["jpr_m"]); jpr_t.append(r["jpr_ms"])
        plus_ms.append(r["jpr_plus_m"]); plus_t.append(r["jpr_plus_ms"])
        if job["name"] == "AeroGraph" and job["seed"] == 0:
            plus_orders.append(list(map(int, r["jpr_plus_order"])))

    return {
        "kind": "urban_neural",
        "name": job["name"],
        "seed": job["seed"],
        "s16_jpr": _summarize(jpr_ms, jpr_t, extra=("detour_m", "hover_time_s")),
        "s16_jpr_per_inst_J": [float(m[W]) for m in jpr_ms],
        "s16_jpr_plus": _summarize(plus_ms, plus_t, extra=("detour_m", "hover_time_s")),
        "s16_jpr_plus_per_inst_J": [float(m[W]) for m in plus_ms],
        "s16_jpr_plus_detours": [float(m["detour_m"]) for m in plus_ms],
        "s16_jpr_plus_orders": plus_orders,
    }


def _job_muav_base(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    n, m_uav = job["n"], job["m_uav"]
    insts = make_test_suite(n, cfg, num_instances=30, seed0=10000 + n * 100, layout="uniform")

    km_e, km_t, km_p = [], [], []
    for i, inst in enumerate(insts):
        subs = partition_multi_uav(inst, m_uav)
        es, tm, pm = 0.0, 0.0, 0.0
        for u, sub in enumerate(subs):
            res = run_baseline("kmeans_repair_tsp", sub, env, seed=i * 10 + u)
            es += res[W]; tm = max(tm, res["completion_time_s"]); pm = max(pm, res["time_ms"])
        km_e.append(es); km_t.append(tm); km_p.append(pm)

    grid_seeds, grid_per_seed_J, grid_per_seed_T = [], [], []
    for sd in SEEDS:
        ge, gt, gp = [], [], []
        for i, inst in enumerate(insts):
            subs = partition_multi_uav(inst, m_uav)
            es, tm, pm = 0.0, 0.0, 0.0
            for u, sub in enumerate(subs):
                res = _solve_km_grid(sub, env, sd, i * 10 + u, k_starts=8)
                es += res[W]; tm = max(tm, res["completion_time_s"]); pm = max(pm, res["time_ms"])
            ge.append(es); gt.append(tm); gp.append(pm)
        grid_seeds.append({W: float(np.mean(ge)), "makespan_s": float(np.mean(gt)), "parallel_time_ms": float(np.mean(gp))})
        grid_per_seed_J.append(ge); grid_per_seed_T.append(gt)

    return {
        "kind": "muav_base",
        "key": f"N{n}_M{m_uav}", "n": n, "m_uav": m_uav,
        "km_fixed": {W: float(np.mean(km_e)), "makespan_s": float(np.mean(km_t)), "parallel_time_ms": float(np.mean(km_p))},
        "km_fixed_per_inst_J": km_e, "km_fixed_per_inst_T": km_t,
        "km_grid": _agg_seeds(grid_seeds),
        "km_grid_per_seed_J": grid_per_seed_J, "km_grid_per_seed_T": grid_per_seed_T,
    }


def _job_muav_neural(job: dict) -> dict:
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    n, m_uav, sd = job["n"], job["m_uav"], job["seed"]
    model = _load_model("AeroGraph", sd, dev)
    insts = make_test_suite(n, cfg, num_instances=30, seed0=10000 + n * 100, layout="uniform")

    je, jt, jp, pe, pt, pp = [], [], [], [], [], []
    for i, inst in enumerate(insts):
        subs = partition_multi_uav(inst, m_uav)
        jes, jtm, jpm = 0.0, 0.0, 0.0
        pes, ptm, ppm = 0.0, 0.0, 0.0
        for u, sub in enumerate(subs):
            rng_s = 95000 + sd * 1000 + n * 10 + m_uav * 100 + i * 5 + u
            r = run_jpr_plus_pipeline(model, sub, cfg, env, k=8, device=dev, rng_seed=rng_s)
            jes += r["jpr_m"][W]; jtm = max(jtm, r["jpr_m"]["completion_time_s"]); jpm = max(jpm, r["jpr_ms"])
            pes += r["jpr_plus_m"][W]; ptm = max(ptm, r["jpr_plus_m"]["completion_time_s"]); ppm = max(ppm, r["jpr_plus_ms"])
        je.append(jes); jt.append(jtm); jp.append(jpm)
        pe.append(pes); pt.append(ptm); pp.append(ppm)

    return {
        "kind": "muav_neural",
        "key": f"N{n}_M{m_uav}", "n": n, "m_uav": m_uav, "seed": sd,
        "s8_jpr": {W: float(np.mean(je)), "makespan_s": float(np.mean(jt)), "parallel_time_ms": float(np.mean(jp))},
        "s8_jpr_per_inst_J": je, "s8_jpr_per_inst_T": jt,
        "s8_jpr_plus": {W: float(np.mean(pe)), "makespan_s": float(np.mean(pt)), "parallel_time_ms": float(np.mean(pp))},
        "s8_jpr_plus_per_inst_J": pe, "s8_jpr_plus_per_inst_T": pt,
    }


def _paired_summary(aero_5xN: np.ndarray, ref_5xN: np.ndarray) -> dict:
    c = contrast(aero_5xN - ref_5xN)
    c["saving_pct"] = 100.0 * (1.0 - float(aero_5xN.mean()) / float(ref_5xN.mean()))
    return c


def main():
    t0 = time.perf_counter()
    print("=== WASA 2027 AeroGraph v7 Unified JPR+ Benchmark (5 seeds, 8 workers, chunked) ===", flush=True)
    cc = json.loads(COUNT_CONTROL_PATH.read_text())["scenes"]

    scaling_specs = [
        ("uniform50", "uniform", 50, 15000),
        ("uniform100", "uniform", 100, 20000),
        ("uniform200", "uniform", 200, 30000),
        ("uniform500", "uniform", 500, 60000),
        ("clustered50", "clustered", 50, 35000),
        ("clustered100", "clustered", 100, 40000),
        ("clustered200", "clustered", 200, 50000),
    ]

    jobs = []
    for key, layout, n, s0 in scaling_specs:
        jobs.append((_job_km_fixed, {"key": key, "layout": layout, "n": n, "seed0": s0}))
        chunk = 10 if n == 500 else 50
        for name in ("AeroGraph", "GAT-DRL", "Seq2Seq-RL"):
            for sd in SEEDS:
                for st in range(0, 50, chunk):
                    jobs.append((_job_scaling_neural_chunk, {
                        "key": key, "layout": layout, "n": n, "seed0": s0,
                        "name": name, "seed": sd, "start": st, "stop": st + chunk,
                    }))

    for key, layout, n, s0 in (("uniform500", "uniform", 500, 60000), ("clustered100", "clustered", 100, 40000)):
        chunk = 10 if n == 500 else 50
        for sd in SEEDS:
            for st in range(0, 50, chunk):
                jobs.append((_job_ablation_chunk, {
                    "key": key, "layout": layout, "n": n, "seed0": s0,
                    "seed": sd, "start": st, "stop": st + chunk,
                }))

    jobs.append((_job_urban_base, {}))
    for name in ("AeroGraph", "GAT-DRL", "Seq2Seq-RL"):
        for sd in SEEDS:
            jobs.append((_job_urban_neural, {"name": name, "seed": sd}))

    for n in (200, 300):
        for m_uav in (2, 3, 4):
            jobs.append((_job_muav_base, {"n": n, "m_uav": m_uav}))
            for sd in SEEDS:
                jobs.append((_job_muav_neural, {"n": n, "m_uav": m_uav, "seed": sd}))

    print(f"Total jobs: {len(jobs)}", flush=True)
    raw = []
    done = 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fn, arg) for fn, arg in jobs]
        for fut in as_completed(futs):
            raw.append(fut.result())
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  completed {done}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    out = {
        "meta": {"seeds": SEEDS, "elapsed_s": round(time.perf_counter() - t0, 2)},
        "scaling": {},
        "hover_delay": {},
        "ablation": {},
        "urban_nfz": {},
        "multi_uav": {},
    }

    # 1. Scaling & Hotspots (KM-grid loaded from verified wasa_count_control.json!)
    for key, layout, n, _ in scaling_specs:
        km_fix_r = [r for r in raw if r["kind"] == "km_fixed" and r["key"] == key][0]
        cc_rows = cc[key]["by_seed_and_instance"]  # 5 x 50
        km_grd_5 = np.array([[item["refined_J"] for item in row] for row in cc_rows], dtype=float)
        km_grd_ch = np.array([[len(item["refined_order"]) for item in row] for row in cc_rows], dtype=float)
        km_grd_ms = np.array([[item["wall_ms"] for item in row] for row in cc_rows], dtype=float)
        km_grid_summary = _agg_seeds([
            {W: float(km_grd_5[s].mean()), "n_ch": float(km_grd_ch[s].mean()), "time_ms": float(km_grd_ms[s].mean())}
            for s in range(5)
        ])

        entry = {
            "layout": layout, "n": n,
            "K-means": km_fix_r["summary"],
            "KM-grid": km_grid_summary,
            "neural": {},
            "paired_tests": {},
        }
        km_fix_5 = np.tile(np.array(km_fix_r["per_inst_J"]), (5, 1))

        for name in ("AeroGraph", "GAT-DRL", "Seq2Seq-RL"):
            jpr_seeds, plus_seeds, ins_means = [], [], []
            jpr_5, plus_5, jpr_ch_5, plus_ch_5 = [], [], [], []
            h2_5, h2_ch_5, h5_5, h5_ch_5 = [], [], [], []
            for sd in SEEDS:
                chunks = [r["rows"] for r in raw if r["kind"] == "scaling_neural_chunk" and r["key"] == key and r["name"] == name and r["seed"] == sd]
                rows = sorted([x for ch in chunks for x in ch], key=lambda x: x["idx"])
                assert len(rows) == 50
                jpr_seeds.append(_summarize([x["jpr_m"] for x in rows], [x["jpr_ms"] for x in rows]))
                plus_seeds.append(_summarize([x["plus_m"] for x in rows], [x["plus_ms"] for x in rows]))
                ins_means.append(float(np.mean([x["insert_steps"] for x in rows])))
                jpr_5.append([float(x["jpr_m"][W]) for x in rows])
                plus_5.append([float(x["plus_m"][W]) for x in rows])
                jpr_ch_5.append([float(x["jpr_m"]["n_ch"]) for x in rows])
                plus_ch_5.append([float(x["plus_m"]["n_ch"]) for x in rows])
                if key == "uniform500" and name == "AeroGraph":
                    h2_5.append([x["h2_J"] for x in rows])
                    h2_ch_5.append([x["h2_ch"] for x in rows])
                    h5_5.append([x["h5_J"] for x in rows])
                    h5_ch_5.append([x["h5_ch"] for x in rows])

            entry["neural"][name] = {
                "s16_jpr": _agg_seeds(jpr_seeds),
                "s16_jpr_plus": _agg_seeds(plus_seeds),
                "mean_insert_steps": float(np.mean(ins_means)),
            }
            if name == "AeroGraph":
                ap5 = np.array(plus_5)
                aj5 = np.array(jpr_5)
                entry["paired_tests"] = adjust_family({
                    "jpr_plus_vs_km_fixed": _paired_summary(ap5, km_fix_5),
                    "jpr_plus_vs_km_grid": _paired_summary(ap5, km_grd_5),
                    "jpr_plus_vs_jpr": _paired_summary(ap5, aj5),
                })
                if key == "uniform500":
                    cfg = EnvConfig()
                    aj_ch = np.array(jpr_ch_5)
                    ap_ch = np.array(plus_ch_5)
                    h_out = {}
                    for extra_s, label in ((0.0, "0s"), (2.0, "2s"), (5.0, "5s")):
                        pen = extra_s * cfg.p_hover
                        jpr_e = aj5 + pen * aj_ch
                        grd_e = km_grd_5 + pen * km_grd_ch
                        if extra_s == 0.0:
                            pls_e, pls_ch = ap5, ap_ch
                        elif extra_s == 2.0:
                            pls_e, pls_ch = np.array(h2_5), np.array(h2_ch_5)
                        else:
                            pls_e, pls_ch = np.array(h5_5), np.array(h5_ch_5)
                        jpr_m, pls_m, grd_m = jpr_e.mean(axis=0), pls_e.mean(axis=0), grd_e.mean(axis=0)
                        gap_closed = 100.0 * float((jpr_m - pls_m).mean() / max(float((jpr_m - grd_m).mean()), 1e-9))
                        rng = np.random.default_rng(2027)
                        boots = []
                        for _ in range(2000):
                            ib = rng.integers(0, len(jpr_m), size=len(jpr_m))
                            boots.append(100.0 * float((jpr_m[ib] - pls_m[ib]).mean() / max(float((jpr_m[ib] - grd_m[ib]).mean()), 1e-9)))
                        h_out[label] = {
                            "extra_stop_s": extra_s,
                            "aero_jpr_J": float(jpr_e.mean()),
                            "aero_jpr_plus_J": float(pls_e.mean()),
                            "km_grid_J": float(grd_e.mean()),
                            "aero_jpr_ch": float(aj_ch.mean()),
                            "aero_jpr_plus_ch": float(pls_ch.mean()),
                            "km_grid_ch": float(km_grd_ch.mean()),
                            "gap_closed_pct": gap_closed,
                            "gap_closed_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                            "per_inst_jpr_J": jpr_m.tolist(),
                            "per_inst_plus_J": pls_m.tolist(),
                            "per_inst_grid_J": grd_m.tolist(),
                        }
                    out["hover_delay"] = h_out
        out["scaling"][key] = entry

    # 2. Ablation
    stages = ["raw_k1", "plus_2opt", "plus_prune", "plus_merge", "plus_swap", "plus_insertion", "s16_jpr_plus"]
    for key in ("uniform500", "clustered100"):
        st_seeds = {s: [] for s in stages}
        st_5 = {s: [] for s in stages}
        for sd in SEEDS:
            chunks = [r["rows"] for r in raw if r["kind"] == "ablation_chunk" and r["key"] == key and r["seed"] == sd]
            rows = sorted([x for ch in chunks for x in ch], key=lambda x: x["idx"])
            assert len(rows) == 50
            for s in stages:
                st_seeds[s].append(_summarize([x[s][0] for x in rows], [x[s][1] for x in rows]))
                st_5[s].append([float(x[s][0][W]) for x in rows])
        step_tests = {}
        for prev_s, cur_s in zip(stages[:-1], stages[1:]):
            step_tests[f"{prev_s}_to_{cur_s}"] = _paired_summary(np.array(st_5[cur_s]), np.array(st_5[prev_s]))
        out["ablation"][key] = {
            "stages": {s: _agg_seeds(st_seeds[s]) for s in stages},
            "step_tests": adjust_family(step_tests),
        }

    # 3. Urban NFZ + Showcase Instance
    ub = [r for r in raw if r["kind"] == "urban_base"][0]
    u_entry = {"K-means": ub["km_fixed"], "KM-grid": ub["km_grid"], "neural": {}, "paired_tests": {}}
    km_u5 = np.tile(np.array(ub["km_fixed_per_inst_J"]), (5, 1))
    grd_u5 = np.array(ub["km_grid_per_seed_J"])
    for name in ("AeroGraph", "GAT-DRL", "Seq2Seq-RL"):
        rs = sorted([r for r in raw if r["kind"] == "urban_neural" and r["name"] == name], key=lambda x: x["seed"])
        u_entry["neural"][name] = {
            "s16_jpr": _agg_seeds([r["s16_jpr"] for r in rs]),
            "s16_jpr_plus": _agg_seeds([r["s16_jpr_plus"] for r in rs]),
        }
        if name == "AeroGraph":
            ap5 = np.array([r["s16_jpr_plus_per_inst_J"] for r in rs])
            aj5 = np.array([r["s16_jpr_per_inst_J"] for r in rs])
            u_entry["paired_tests"] = adjust_family({
                "jpr_plus_vs_km_fixed": _paired_summary(ap5, km_u5),
                "jpr_plus_vs_km_grid": _paired_summary(ap5, grd_u5),
                "jpr_plus_vs_jpr": _paired_summary(ap5, aj5),
            })
            r0 = rs[0]
            km_j = np.array(ub["km_fixed_per_inst_J"])
            ae_j = np.array(r0["s16_jpr_plus_per_inst_J"])
            km_det = np.array(ub["km_fixed_detours"])
            ae_det = np.array(r0["s16_jpr_plus_detours"])
            scores = (km_j - ae_j) / 1000.0 + 0.15 * (km_det - ae_det) * (km_det > 15.0)
            best_idx = int(np.argmax(scores))
            cfg = EnvConfig()
            rcfg = RealisticChannelNFZConfig()
            insts = make_test_suite(100, cfg, num_instances=50, seed0=20000, layout="uniform")
            sc = make_nfz_and_channel(insts[best_idx], cfg, rcfg, seed=50000 + best_idx)
            u_entry["showcase_instance"] = {
                "instance_index": best_idx,
                "pos": insts[best_idx].pos.tolist(),
                "res_energy": insts[best_idx].res_energy.tolist(),
                "depot": insts[best_idx].depot.tolist(),
                "nfz_centers": sc["nfz_centers"].tolist(),
                "r_nfz": float(sc["r_nfz"]),
                "r_eff": float(sc["r_eff"]),
                "hover_pos": sc["hover_pos"].tolist(),
                "p_los": sc["p_los"].tolist(),
                "km_order": ub["km_fixed_orders"][best_idx],
                "km_J": float(km_j[best_idx]),
                "km_detour_m": float(km_det[best_idx]),
                "aero_order": r0["s16_jpr_plus_orders"][best_idx],
                "aero_J": float(ae_j[best_idx]),
                "aero_detour_m": float(ae_det[best_idx]),
            }
    out["urban_nfz"] = u_entry

    # 4. Multi-UAV
    for n in (200, 300):
        for m_uav in (2, 3, 4):