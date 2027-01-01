"""WASA 2027 v4 Evaluation Suite — Part 2:
  Exp 3: Multi-Round Network Lifetime Simulation (N=100, 40 rounds, 20 topologies, 5 seeds)
         with direct battery-protection metrics (Mean CH Res-Energy, Low-Battery CH Rate <0.35, Max Drain)
         and paired Wilcoxon tests for FND, TND-10%, TND-25%, Alive@R20.
  Exp 4: Sensitivity & Energy Decomposition at N=100 (w_wsn in {25,50,100,200}, R_g2g in {180,220,260} m, 5 seeds).
  Exp 5: Robustness & OOD Shifts at N=100 (Pre-Mission Fail 10/20%, Mid-Mission Online Replan 10/20%,
         Wind 4/8 m/s, 12x Bursty Traffic [0.5, 6.0] Mbits, 5 seeds).
  Exp 6: Architecture Ablations & Model Footprint Summary.
Merges Part 1 + Part 2 into results/wasa_v4_results.json.
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from functools import partial

import numpy as np
import torch

from baselines import polish_two_opt, run_baseline
from env import EnvConfig, Instance, UAVWSNEnv, make_instance, make_test_suite, rotary_wing_power
from jpr import run_jpr_pipeline as _pipeline
from model import AeroGraphPolicy, FixedMLPDQN, GATDRLPolicy, Seq2SeqPointerPolicy, collate_instances
from run_wasa_v4_part1 import _agg_seeds, _load_model, _summarize_metrics, paired_wilcoxon

# Restore the algorithm used for the archived v4 results.
run_jpr_pipeline = partial(_pipeline, legacy_v4=True)
ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "results" / "checkpoints_v3"
PART1_PATH = ROOT / "results" / "wasa_v4_part1.json"
PART2_PATH = ROOT / "results" / "wasa_v4_part2.json"
MERGED_PATH = ROOT / "results" / "wasa_v4_results.json"
SEEDS = [0, 1, 2, 3, 4]


def compute_per_node_energy(env: UAVWSNEnv, inst: Instance, order: list[int]) -> tuple[np.ndarray, dict]:
    c = env.cfg
    n = len(inst.pos)
    alive_idx = np.where(inst.alive)[0]
    seen = set()
    clean_order = []
    for ch in order:
        ch = int(ch)
        if 0 <= ch < n and inst.alive[ch] and ch not in seen:
            seen.add(ch)
            clean_order.append(ch)
    ch_arr = np.array(clean_order, dtype=int)
    per_node_e = np.zeros(n, dtype=np.float64)
    ch_load = np.zeros(len(ch_arr), dtype=np.float64)

    if len(ch_arr) > 0 and len(alive_idx) > 0:
        d = np.linalg.norm(inst.pos[alive_idx][:, None, :] - inst.pos[ch_arr][None, :, :], axis=-1)
        nearest_k = d.argmin(axis=1)
        min_d = d[np.arange(len(alive_idx)), nearest_k]
        feas = min_d <= c.g2g_range + 1e-9
        feas_alive = alive_idx[feas]
        feas_k = nearest_k[feas]
        feas_ch = ch_arr[feas_k]
        feas_d = min_d[feas]
        feas_bits = inst.data[feas_alive]

        is_member = feas_alive != feas_ch
        if np.any(is_member):
            m_nodes = feas_alive[is_member]
            m_chs = feas_ch[is_member]
            m_bits = feas_bits[is_member]
            m_d = feas_d[is_member]
            tx_e = m_bits * (c.e_tx_circuit + c.e_amp_g2g * (m_d ** 2))
            rx_e = m_bits * c.e_rx_circuit
            np.add.at(per_node_e, m_nodes, tx_e)
            np.add.at(per_node_e, m_chs, rx_e)

        np.add.at(ch_load, feas_k, feas_bits)
        a2g_factor = c.e_tx_circuit + c.e_amp_a2g * (c.height ** 2)
        per_node_e[ch_arr] += ch_load * a2g_factor

    m = env.evaluate(inst, clean_order)
    return per_node_e, m


def evaluate_with_wind(env: UAVWSNEnv, inst: Instance, order: list[int], wind_vec: np.ndarray) -> dict:
    m = env.evaluate(inst, order)
    c = env.cfg
    n = len(inst.pos)
    seen = set()
    clean_order = []
    for ch in order:
        ch = int(ch)
        if 0 <= ch < n and inst.alive[ch] and ch not in seen:
            seen.add(ch)
            clean_order.append(ch)
    pts = [inst.depot] + [inst.pos[ch] for ch in clean_order] + [inst.depot]
    flight_e = 0.0
    for i in range(len(pts) - 1):
        seg = pts[i + 1] - pts[i]
        dist = float(np.linalg.norm(seg))
        if dist < 1e-9:
            continue
        v_air = c.speed * (seg / dist) - wind_vec
        p_seg = rotary_wing_power(
            float(np.linalg.norm(v_air)), c.p0_blade, c.pi_induced, c.u_tip,
            c.v0_hover, c.d0_drag, c.rho_air, c.s_solidity, c.a_rotor,
        )
        flight_e += p_seg * (dist / c.speed)
    p_hov_w = rotary_wing_power(
        float(np.linalg.norm(wind_vec)), c.p0_blade, c.pi_induced, c.u_tip,
        c.v0_hover, c.d0_drag, c.rho_air, c.s_solidity, c.a_rotor,
    )
    hover_time = m["completion_time_s"] - (m["route_length_m"] / c.speed)
    uav_e = flight_e + p_hov_w * max(0.0, hover_time)
    out = dict(m)
    out["uav_energy_J"] = float(uav_e)
    out["weighted_energy_J"] = float(uav_e + c.w_wsn * m["node_energy_J"])
    return out


# =============================================================================
# Exp 3: Multi-Round Lifetime Simulation (N=100, 40 rounds, 20 topologies)
# =============================================================================

def _sim_lifetime_one(method: str, base_inst: Instance, cfg: EnvConfig, env: UAVWSNEnv,
                      model, device: torch.device, n_rounds: int = 40, topo_idx: int = 0, *, planner=None) -> dict:
    n = len(base_inst.pos)
    energy = base_inst.res_energy.copy() * cfg.node_energy  # E_0 = 50 J
    alive = np.ones(n, dtype=bool)
    fnd = n_rounds + 1
    tnd10 = n_rounds + 1
    tnd25 = n_rounds + 1
    alive_curve = []
    ch_res_list = []
    low_bat_ch = 0
    total_ch = 0
    max_drains = []

    for r in range(1, n_rounds + 1):
        if not np.any(alive):
            alive_curve.append(0)
            continue
        res_e = np.clip(energy / cfg.node_energy, 0.01, 1.0)
        cur_inst = Instance(
            pos=base_inst.pos,
            alive=alive.copy(),
            data=base_inst.data,
            res_energy=res_e,
            energy=energy.copy(),
            depot=base_inst.depot,
        )
        if planner is not None:
            order = planner(cur_inst, r)
        elif method == "Greedy+2opt":
            order = run_baseline("greedy_tsp", cur_inst, env, seed=topo_idx * 100 + r)["order"]
        elif method == "K-means-Repair+2opt":
            order = run_baseline("kmeans_repair_tsp", cur_inst, env, seed=topo_idx * 100 + r)["order"]
        elif method == "ACO-Joint":
            order = run_baseline("aco_joint", cur_inst, env, seed=topo_idx * 100 + r)["order"]
        elif method in ("Seq2Seq-RL", "GAT-DRL", "AeroGraph"):
            with torch.no_grad():
                b = collate_instances([cur_inst], cfg, device)
                orders, _, _ = model.rollout_batch(b, cfg, greedy=True)
                order = orders[0]
        elif method == "AeroGraph+JPR":
            res_j = run_jpr_pipeline(model, cur_inst, cfg, env, k=1, device=device, rng_seed=topo_idx * 100 + r,
                                     max_prune_evals=20, max_swap_evals=16)
            order = res_j["jpr_order"]
        else:
            raise ValueError(method)

        if r <= 20 and len(order) > 0:
            for ch in order:
                if alive[ch]:
                    ch_res_list.append(float(res_e[ch]))
                    total_ch += 1
                    if float(res_e[ch]) < 0.35:
                        low_bat_ch += 1

        per_node_e, m_r = compute_per_node_energy(env, cur_inst, order)
        if m_r["collection_ratio"] != 1 or not np.isclose(per_node_e.sum(), m_r["raw_wsn_energy_J"]):
            raise AssertionError("incomplete collection or inconsistent node energy")
        if r <= 20:
            max_drains.append(float(m_r["max_drain_ratio"]))

        energy = energy - per_node_e
        newly_dead = (energy <= 1e-6) & alive
        energy = np.maximum(energy, 0.0)
        alive[newly_dead] = False
        n_alive = int(alive.sum())
        alive_curve.append(n_alive)
        if n_alive < n and fnd > n_rounds:
            fnd = r
        if n_alive <= int(0.90 * n) and tnd10 > n_rounds:
            tnd10 = r
        if n_alive <= int(0.75 * n) and tnd25 > n_rounds:
            tnd25 = r

    return {
        "fnd": float(fnd),
        "tnd10": float(tnd10),
        "tnd25": float(tnd25),
        "alive_r20": float(alive_curve[19]),
        "alive_curve": alive_curve,
        "mean_ch_res_e": float(np.mean(ch_res_list)) if ch_res_list else 0.0,
        "low_bat_ch_rate_pct": 100.0 * low_bat_ch / max(1, total_ch),
        "mean_max_drain_pct": 100.0 * float(np.mean(max_drains)) if max_drains else 0.0,
    }


def _lifetime_worker(job: dict) -> dict:
    torch.set_num_threads(2)
    method = job["method"]
    seed = job.get("seed", 0)
    cfg = EnvConfig(node_energy=50.0)
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    model = None
    if method in ("Seq2Seq-RL", "GAT-DRL", "AeroGraph", "AeroGraph+JPR"):
        mname = "AeroGraph" if method.startswith("AeroGraph") else method
        model = _load_model(mname, seed, dev)

    topos = [make_instance(100, cfg, seed=50000 + i, layout="uniform", fail_ratio=0.0) for i in range(20)]
    per_topo = [_sim_lifetime_one(method, inst, cfg, env, model, dev, n_rounds=40, topo_idx=i) for i, inst in enumerate(topos)]
    return {"method": method, "seed": seed, "per_topo": per_topo}


def run_exp3_lifetime() -> dict:
    print("\n=== Exp 3: Multi-Round Lifetime Simulation (N=100, 40 rounds, 20 topos, 5 seeds) ===", flush=True)
    jobs = [
        {"method": "Greedy+2opt", "seed": 0},
        {"method": "K-means-Repair+2opt", "seed": 0},
        {"method": "ACO-Joint", "seed": 0},
    ]
    for m in ("Seq2Seq-RL", "GAT-DRL", "AeroGraph", "AeroGraph+JPR"):
        for s in SEEDS:
            jobs.append({"method": m, "seed": s})

    raw_by_method: dict[str, list[list[dict]]] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(_lifetime_worker, j) for j in jobs]):
            r = fut.result()
            raw_by_method.setdefault(r["method"], []).append(r["per_topo"])

    summary = {}
    per_topo_arrays = {}
    metrics_keys = ["fnd", "tnd10", "tnd25", "alive_r20", "mean_ch_res_e", "low_bat_ch_rate_pct", "mean_max_drain_pct"]
    for m, seed_lists in raw_by_method.items():
        # seed_lists: list of (20 topos)
        seed_means = []
        for s_list in seed_lists:
            seed_means.append({k: float(np.mean([t[k] for t in s_list])) for k in metrics_keys})
        agg = _agg_seeds(seed_means)
        # Alive curve averaged over seeds and topos
        curves = np.array([[t["alive_curve"] for t in s_list] for s_list in seed_lists], dtype=np.float64)  # (S, 20, 40)
        agg["alive_curve"] = curves.mean(axis=(0, 1)).tolist()
        summary[m] = agg
        # Per-topology arrays averaged over seeds for paired Wilcoxon
        per_topo_arrays[m] = {
            k: np.mean(np.array([[t[k] for t in s_list] for s_list in seed_lists], dtype=np.float64), axis=0)
            for k in metrics_keys
        }
        print(
            f"  {m:20s} | FND={agg['fnd']:5.2f} | TND10={agg['tnd10']:5.2f} | TND25={agg['tnd25']:5.2f} "
            f"| Alive@20={agg['alive_r20']:5.1f} | CH_Eres={agg['mean_ch_res_e']:.3f} | LowBatCH={agg['low_bat_ch_rate_pct']:4.1f}%",
            flush=True,
        )

    stats = {}
    for target in ("AeroGraph", "AeroGraph+JPR"):
        for ref in ("K-means-Repair+2opt", "GAT-DRL", "Seq2Seq-RL", "Greedy+2opt"):
            stats[f"{target}_vs_{ref}"] = {
                "fnd": paired_wilcoxon(per_topo_arrays[target]["fnd"], per_topo_arrays[ref]["fnd"], lower_is_better=False),
                "tnd10": paired_wilcoxon(per_topo_arrays[target]["tnd10"], per_topo_arrays[ref]["tnd10"], lower_is_better=False),
                "tnd25": paired_wilcoxon(per_topo_arrays[target]["tnd25"], per_topo_arrays[ref]["tnd25"], lower_is_better=False),
                "alive_r20": paired_wilcoxon(per_topo_arrays[target]["alive_r20"], per_topo_arrays[ref]["alive_r20"], lower_is_better=False),
                "low_bat_ch_rate_pct": paired_wilcoxon(per_topo_arrays[target]["low_bat_ch_rate_pct"], per_topo_arrays[ref]["low_bat_ch_rate_pct"], lower_is_better=True),
            }
    return {"summary": summary, "stats": stats}


# =============================================================================
# Exp 4: Sensitivity & Energy Decomposition at N=100
# =============================================================================

def _sens_worker(job: dict) -> dict:
    torch.set_num_threads(2)
    w_wsn = job["w_wsn"]
    r_g2g = job["r_g2g"]
    tag = job["tag"]
    cfg = EnvConfig(w_wsn=w_wsn, g2g_range=r_g2g)
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    insts = make_test_suite(100, cfg, num_instances=50, seed0=60000, layout="uniform", fail_ratio=0.0)

    out = {"baselines": {}, "neural": {}}
    for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt"), ("aco_joint", "ACO-Joint")]:
        ms = [run_baseline(bname, inst, env, seed=i) for i, inst in enumerate(insts)]
        out["baselines"][label] = _summarize_metrics(ms, [m["time_ms"] for m in ms])

    for mname in ("Seq2Seq-RL", "GAT-DRL", "AeroGraph"):
        s_k1, s_jpr, s_s16 = [], [], []
        for s in SEEDS:
            model = _load_model(mname, s, dev)
            ms_raw, t_raw, ms_j1, t_j1, ms_s16, t_s16 = [], [], [], [], [], []
            for idx, inst in enumerate(insts):
                r1 = run_jpr_pipeline(model, inst, cfg, env, k=1, device=dev, rng_seed=90000 + s * 1000 + idx)
                ms_raw.append(r1["raw_m"])
                t_raw.append(r1["raw_ms"])
                if mname == "AeroGraph":
                    ms_j1.append(r1["jpr_m"])
                    t_j1.append(r1["jpr_ms"])
                    r16 = run_jpr_pipeline(model, inst, cfg, env, k=16, device=dev, rng_seed=95000 + s * 1000 + idx)
                    ms_s16.append(r16["jpr_m"])
                    t_s16.append(r16["jpr_ms"])
            s_k1.append(_summarize_metrics(ms_raw, t_raw))
            if mname == "AeroGraph":
                s_jpr.append(_summarize_metrics(ms_j1, t_j1))
                s_s16.append(_summarize_metrics(ms_s16, t_s16))
        out["neural"][mname] = _agg_seeds(s_k1)
        if mname == "AeroGraph":
            out["neural"]["AeroGraph+JPR"] = _agg_seeds(s_jpr)
            out["neural"]["AeroGraph-S16+JPR"] = _agg_seeds(s_s16)

    print(
        f"  [SENS {tag:10s}] KM={out['baselines']['K-means-Repair+2opt']['weighted_energy_J']/1e3:.2f} "
        f"| GAT={out['neural']['GAT-DRL']['weighted_energy_J']/1e3:.2f} "
        f"| Aero={out['neural']['AeroGraph']['weighted_energy_J']/1e3:.2f} "
        f"| AeroS16+JPR={out['neural']['AeroGraph-S16+JPR']['weighted_energy_J']/1e3:.2f} "
        f"(UAV={out['neural']['AeroGraph-S16+JPR']['uav_energy_J']/1e3:.2f}, WSNbal={out['neural']['AeroGraph-S16+JPR']['node_energy_J']*w_wsn/1e3:.2f}, CH={out['neural']['AeroGraph-S16+JPR']['n_ch']:.1f})",
        flush=True,
    )
    return {"tag": tag, "w_wsn": w_wsn, "r_g2g": r_g2g, "data": out}


def run_exp4_sensitivity() -> dict:
    print("\n=== Exp 4: Sensitivity & Energy Decomposition at N=100 (50 inst, 5 seeds) ===", flush=True)
    jobs = [
        {"tag": "w25", "w_wsn": 25.0, "r_g2g": 220.0},
        {"tag": "w50", "w_wsn": 50.0, "r_g2g": 220.0},
        {"tag": "w100", "w_wsn": 100.0, "r_g2g": 220.0},
        {"tag": "w200", "w_wsn": 200.0, "r_g2g": 220.0},
        {"tag": "R180", "w_wsn": 100.0, "r_g2g": 180.0},
        {"tag": "R260", "w_wsn": 100.0, "r_g2g": 260.0},
    ]
    res = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(_sens_worker, j) for j in jobs]):
            r = fut.result()
            res[r["tag"]] = r["data"]
    return res


# =============================================================================
# Exp 5: Robustness & OOD Shifts at N=100 (50 inst, 5 seeds)
# =============================================================================

def _eval_mid_mission(insts: list[Instance], fail_ratio: float, cfg: EnvConfig, env: UAVWSNEnv, dev: torch.device) -> dict:
    """Mid-mission online replanning when fail_ratio of remaining uncovered nodes fail at 50% progress."""
    out = {}
    # Prepare failure masks deterministically per instance
    rng = np.random.default_rng(77000 + int(fail_ratio * 100))
    fail_draws = [rng.random(len(inst.pos)) for inst in insts]

    def _run_mid_for_policy(label: str, mode: str, model=None):
        tot_e, rep_ms = [], []
        for idx, inst in enumerate(insts):
            n = len(inst.pos)
            # Phase 1: initial full plan
            if mode == "base":
                o1 = run_baseline(label, inst, env, seed=idx)["order"]
            else:
                with torch.no_grad():
                    b1 = collate_instances([inst], cfg, dev)
                    o1 = model.rollout_batch(b1, cfg, greedy=True)[0][0]
            split = max(1, len(o1) // 2)
            p1_order = o1[:split]
            # Nodes covered in Phase 1
            dmat = np.linalg.norm(inst.pos[:, None, :] - inst.pos[None, :, :], axis=-1)
            cov_mat = (dmat <= cfg.g2g_range + 1e-9) & inst.alive[:, None] & inst.alive[None, :]
            cov_p1 = cov_mat[p1_order].any(axis=0) if len(p1_order) > 0 else np.zeros(n, dtype=bool)
            rem = inst.alive & (~cov_p1)

            # Mid-mission failure on remaining uncovered nodes
            rem_ids = np.where(rem)[0]
            n_f = int(round(fail_ratio * len(rem_ids)))
            alive_p2 = inst.alive.copy()
            if n_f > 0 and len(rem_ids) > 1:
                fail_ids = rem_ids[np.argsort(fail_draws[idx][rem_ids])[:min(n_f, len(rem_ids) - 1)]]
                alive_p2[fail_ids] = False
            rem_surv = rem & alive_p2
            u_t = inst.pos[p1_order[-1]].copy() if len(p1_order) > 0 else inst.depot.copy()

            m1 = env.evaluate(inst, p1_order, start_pos=inst.depot, return_to_depot=False, active_mask=cov_p1)
            inst_p2 = Instance(pos=inst.pos, alive=alive_p2, data=inst.data, res_energy=inst.res_energy, energy=inst.energy, depot=inst.depot)

            if not np.any(rem_surv):
                back_d = float(np.linalg.norm(inst.depot - u_t))
                e_back = cfg.p_fly * (back_d / cfg.speed)
                tot_e.append(m1["weighted_energy_J"] + e_back)
                rep_ms.append(0.0)
                continue

            t0 = time.perf_counter()
            if mode == "base":
                m2 = run_baseline(label, inst_p2, env, seed=idx + 500, start_pos=u_t, active_mask=rem_surv)
                dt = m2["time_ms"]
            else:
                with torch.no_grad():
                    b2 = collate_instances([inst_p2], cfg, dev)
                    init_u = torch.from_numpy(u_t.astype(np.float32)).unsqueeze(0).to(dev)
                    init_unc = torch.from_numpy(rem_surv).unsqueeze(0).to(dev)
                    init_sel = torch.zeros((1, n), dtype=torch.bool, device=dev)
                    for ch in p1_order:
                        init_sel[0, ch] = True
                    o2 = model.rollout_batch(b2, cfg, greedy=True, init_uav_pos=init_u, init_uncovered=init_unc, init_selected=init_sel)[0][0]
                if mode == "neural_jpr":
                    o2, _ = polish_two_opt(inst_p2, o2)
                dt = (time.perf_counter() - t0) * 1000.0
                m2 = env.evaluate(inst_p2, o2, start_pos=u_t, return_to_depot=True, active_mask=rem_surv)
            tot_e.append(m1["weighted_energy_J"] + m2["weighted_energy_J"])
            rep_ms.append(dt)
        return {"weighted_energy_J": float(np.mean(tot_e)), "replan_ms": float(np.mean(rep_ms))}

    for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt"), ("aco_joint", "ACO-Joint")]:
        out[label] = _run_mid_for_policy(bname, "base")
    for mname in ("Seq2Seq-RL", "GAT-DRL", "AeroGraph"):
        sd, sd_j = [], []
        for s in SEEDS:
            mod = _load_model(mname, s, dev)
            sd.append(_run_mid_for_policy(mname, "neural", mod))
            if mname == "AeroGraph":
                sd_j.append(_run_mid_for_policy(mname, "neural_jpr", mod))
        out[mname] = _agg_seeds(sd)
        if mname == "AeroGraph":
            out["AeroGraph+2opt"] = _agg_seeds(sd_j)
    return out


def run_exp5_robustness() -> dict:
    print("\n=== Exp 5: Robustness & OOD Shifts at N=100 (50 inst, 5 seeds) ===", flush=True)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")
    res = {"pre_failure": {}, "mid_replan": {}, "wind": {}, "bursty": {}}

    # 5a. Pre-mission failure 10%, 20%
    for fr in (0.10, 0.20):
        tag = f"{int(fr*100)}pct"
        insts = make_test_suite(100, cfg, num_instances=50, seed0=20000 + int(fr * 1000), layout="uniform", fail_ratio=fr)
        row = {"baselines": {}, "neural": {}}
        for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt"), ("aco_joint", "ACO-Joint")]:
            ms = [run_baseline(bname, inst, env, seed=i) for i, inst in enumerate(insts)]
            row["baselines"][label] = _summarize_metrics(ms, [m["time_ms"] for m in ms])
        for mname in ("Seq2Seq-RL", "GAT-DRL", "AeroGraph-Uni", "AeroGraph"):
            sd_k1, sd_s16 = [], []
            for s in SEEDS:
                mod = _load_model(mname, s, dev)
                ms1, t1, ms16, t16 = [], [], [], []
                for idx, inst in enumerate(insts):
                    r1 = run_jpr_pipeline(mod, inst, cfg, env, k=1, device=dev, rng_seed=30000 + s * 1000 + idx)
                    ms1.append(r1["raw_m"])
                    t1.append(r1["raw_ms"])
                    if mname in ("AeroGraph", "AeroGraph-Uni", "GAT-DRL"):
                        r16 = run_jpr_pipeline(mod, inst, cfg, env, k=16, device=dev, rng_seed=35000 + s * 1000 + idx)
                        ms16.append(r16["jpr_m"])
                        t16.append(r16["jpr_ms"])
                sd_k1.append(_summarize_metrics(ms1, t1))
                if ms16:
                    sd_s16.append(_summarize_metrics(ms16, t16))
            row["neural"][mname] = _agg_seeds(sd_k1)
            if sd_s16:
                row["neural"][f"{mname}-S16+JPR"] = _agg_seeds(sd_s16)
        res["pre_failure"][tag] = row
        print(f"  [Pre-Fail {tag}] KM={row['baselines']['K-means-Repair+2opt']['weighted_energy_J']/1e3:.2f} | GAT={row['neural']['GAT-DRL']['weighted_energy_J']/1e3:.2f} | Uni={row['neural']['AeroGraph-Uni']['weighted_energy_J']/1e3:.2f} | Aero={row['neural']['AeroGraph']['weighted_energy_J']/1e3:.2f} | AeroS16+JPR={row['neural']['AeroGraph-S16+JPR']['weighted_energy_J']/1e3:.2f}", flush=True)

    # 5b. Mid-mission online replanning 10%, 20%
    insts_mid = make_test_suite(100, cfg, num_instances=50, seed0=10000 + 100 * 100, layout="uniform", fail_ratio=0.0)
    for fr in (0.10, 0.20):
        tag = f"{int(fr*100)}pct"
        res["mid_replan"][tag] = _eval_mid_mission(insts_mid, fr, cfg, env, dev)
        mr = res["mid_replan"][tag]
        print(f"  [Mid-Replan {tag}] Greedy={mr['Greedy+2opt']['weighted_energy_J']/1e3:.2f} ({mr['Greedy+2opt']['replan_ms']:.1f}ms) | KM={mr['K-means-Repair+2opt']['weighted_energy_J']/1e3:.2f} ({mr['K-means-Repair+2opt']['replan_ms']:.1f}ms) | GAT={mr['GAT-DRL']['weighted_energy_J']/1e3:.2f} ({mr['GAT-DRL']['replan_ms']:.1f}ms) | Aero={mr['AeroGraph']['weighted_energy_J']/1e3:.2f} ({mr['AeroGraph']['replan_ms']:.1f}ms)", flush=True)

    # 5c. Aerodynamic wind v_w in {4, 8} m/s
    insts_uni = make_test_suite(100, cfg, num_instances=50, seed0=10000 + 100 * 100, layout="uniform", fail_ratio=0.0)
    rng_w = np.random.default_rng(66000)
    wind_angles = rng_w.uniform(0.0, 2.0 * math.pi, size=50)
    for vw in (4.0, 8.0):
        tag = f"{int(vw)}ms"
        wvecs = [np.array([vw * math.cos(a), vw * math.sin(a)]) for a in wind_angles]
        row = {"baselines": {}, "neural": {}}
        for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt"), ("aco_joint", "ACO-Joint")]:
            ms = [evaluate_with_wind(env, inst, run_baseline(bname, inst, env, seed=i)["order"], wvecs[i]) for i, inst in enumerate(insts_uni)]
            row["baselines"][label] = {"weighted_energy_J": float(np.mean([m["weighted_energy_J"] for m in ms]))}
        for mname in ("Seq2Seq-RL", "GAT-DRL", "AeroGraph"):
            sd1, sd16 = [], []
            for s in SEEDS:
                mod = _load_model(mname, s, dev)
                e1, e16 = [], []
                for idx, inst in enumerate(insts_uni):
                    r1 = run_jpr_pipeline(mod, inst, cfg, env, k=1, device=dev, rng_seed=41000 + s * 1000 + idx)
                    e1.append(evaluate_with_wind(env, inst, r1["raw_order"], wvecs[idx])["weighted_energy_J"])
                    if mname in ("AeroGraph", "GAT-DRL"):
                        r16 = run_jpr_pipeline(mod, inst, cfg, env, k=16, device=dev, rng_seed=45000 + s * 1000 + idx)
                        e16.append(evaluate_with_wind(env, inst, r16["jpr_order"], wvecs[idx])["weighted_energy_J"])
                sd1.append({"weighted_energy_J": float(np.mean(e1))})
                if e16:
                    sd16.append({"weighted_energy_J": float(np.mean(e16))})
            row["neural"][mname] = _agg_seeds(sd1)
            if sd16:
                row["neural"][f"{mname}-S16+JPR"] = _agg_seeds(sd16)
        res["wind"][tag] = row
        print(f"  [Wind {tag}] KM={row['baselines']['K-means-Repair+2opt']['weighted_energy_J']/1e3:.2f} | GAT={row['neural']['GAT-DRL']['weighted_energy_J']/1e3:.2f} | Aero={row['neural']['AeroGraph']['weighted_energy_J']/1e3:.2f} | AeroS16+JPR={row['neural']['AeroGraph-S16+JPR']['weighted_energy_J']/1e3:.2f}", flush=True)

    # 5d. 12x Bursty traffic [0.5, 6.0] Mbits
    rng_b = np.random.default_rng(68000)
    insts_burst = []
    for i, inst in enumerate(insts_uni):
        is_burst = rng_b.random(len(inst.pos)) < 0.20
        b_data = np.where(is_burst, rng_b.uniform(4.5e6, 6.0e6, size=len(inst.pos)), rng_b.uniform(0.5e6, 1.5e6, size=len(inst.pos)))
        insts_burst.append(Instance(pos=inst.pos, alive=inst.alive, data=b_data, res_energy=inst.res_energy, energy=inst.energy, depot=inst.depot))
    row_b = {"baselines": {}, "neural": {}}
    for bname, label in [("greedy_tsp", "Greedy+2opt"), ("kmeans_repair_tsp", "K-means-Repair+2opt"), ("aco_joint", "ACO-Joint")]:
        ms = [run_baseline(bname, inst, env, seed=i) for i, inst in enumerate(insts_burst)]
        row_b["baselines"][label] = _summarize_metrics(ms, [m["time_ms"] for m in ms])
    for mname in ("Seq2Seq-RL", "GAT-DRL", "AeroGraph"):
        sd1, sd16 = [], []
        for s in SEEDS:
            mod = _load_model(mname, s, dev)
            ms1, t1, ms16, t16 = [], [], [], []
            for idx, inst in enumerate(insts_burst):
                r1 = run_jpr_pipeline(mod, inst, cfg, env, k=1, device=dev, rng_seed=51000 + s * 1000 + idx)
                ms1.append(r1["raw_m"])
                t1.append(r1["raw_ms"])
                if mname in ("AeroGraph", "GAT-DRL"):
                    r16 = run_jpr_pipeline(mod, inst, cfg, env, k=16, device=dev, rng_seed=55000 + s * 1000 + idx)
                    ms16.append(r16["jpr_m"])
                    t16.append(r16["jpr_ms"])
            sd1.append(_summarize_metrics(ms1, t1))
            if ms16:
                sd16.append(_summarize_metrics(ms16, t16))
        row_b["neural"][mname] = _agg_seeds(sd1)
        if sd16:
            row_b["neural"][f"{mname}-S16+JPR"] = _agg_seeds(sd16)
    res["bursty"] = row_b
    print(f"  [Bursty 12x] KM={row_b['baselines']['K-means-Repair+2opt']['weighted_energy_J']/1e3:.2f} | GAT={row_b['neural']['GAT-DRL']['weighted_energy_J']/1e3:.2f} | Aero={row_b['neural']['AeroGraph']['weighted_energy_J']/1e3:.2f} | AeroS16+JPR={row_b['neural']['AeroGraph-S16+JPR']['weighted_energy_J']/1e3:.2f}", flush=True)
    return res


# =============================================================================
# Exp 6: Architecture Ablations & Footprint
# =============================================================================

def run_exp6_ablation_and_footprint() -> dict:
    print("\n=== Exp 6: Architecture Ablations & Model Footprint ===", flush=True)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")

    abl_specs = [
        ("AeroGraph", lambda: AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True), SEEDS),
        ("Abl_wo_G2G", lambda: AeroGraphPolicy(dim=64, layers=2, use_g2g=False, agg="mean", use_scale_feats=True), [0, 1, 2]),
        ("Abl_SumAgg", lambda: AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="sum", use_scale_feats=True), [0, 1, 2]),
        ("Abl_wo_Scale", lambda: AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=False), [0, 1, 2]),
        ("Abl_wo_Aug", lambda: AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True), SEEDS),
    ]
    suites = {
        "Uni-50": make_test_suite(50, cfg, num_instances=50, seed0=10000 + 50 * 100, layout="uniform"),
        "Uni-100": make_test_suite(100, cfg, num_instances=50, seed0=10000 + 100 * 100, layout="uniform"),
        "Uni-200": make_test_suite(200, cfg, num_instances=50, seed0=10000 + 200 * 100, layout="uniform"),
        "Uni-300": make_test_suite(300, cfg, num_instances=50, seed0=10000 + 300 * 100, layout="uniform"),
        "Clus-100": make_test_suite(100, cfg, num_instances=50, seed0=30000 + 100 * 100, layout="clustered"),
        "Clus-200": make_test_suite(200, cfg, num_instances=50, seed0=30000 + 200 * 100, layout="clustered"),
    }
    abl_res = {sname: {} for sname in suites}
    for name, ctor, s_list in abl_specs:
        for sname, insts in suites.items():
            sd = []
            for s in s_list:
                m = ctor().to(dev)
                m.load_state_dict(torch.load(CKPT_DIR / f"{name}_seed{s}.pt", map_location=dev, weights_only=True))
                m.eval()
                with torch.no_grad():
                    b = collate_instances(insts, cfg, dev)
                    orders, _, _ = m.rollout_batch(b, cfg, greedy=True)
                ms = [env.evaluate(inst, o) for inst, o in zip(insts, orders)]
                sd.append({"weighted_energy_J": float(np.mean([x["weighted_energy_J"] for x in ms]))})
            abl_res[sname][name] = _agg_seeds(sd)

    footprint = {
        "AeroGraph": {"params": AeroGraphPolicy().num_params(), "size_kb": os.path.getsize(CKPT_DIR / "AeroGraph_seed0.pt") / 1024.0},
        "GAT-DRL": {"params": GATDRLPolicy().num_params(), "size_kb": os.path.getsize(CKPT_DIR / "GAT-DRL_seed0.pt") / 1024.0},
        "Seq2Seq-RL": {"params": Seq2SeqPointerPolicy().num_params(), "size_kb": os.path.getsize(CKPT_DIR / "Seq2Seq-RL_seed0.pt") / 1024.0},
        "MLP-DQN": {"params": FixedMLPDQN(n_fix=50).num_params(), "size_kb": os.path.getsize(CKPT_DIR / "MLP-DQN_seed0.pt") / 1024.0},
    }
    return {"ablation": abl_res, "footprint": footprint}


def main():
    t0 = time.perf_counter()
    exp3 = run_exp3_lifetime()
    exp4 = run_exp4_sensitivity()
    exp5 = run_exp5_robustness()
    exp6 = run_exp6_ablation_and_footprint()
    part2 = {"exp3_lifetime": exp3, "exp4_sensitivity": exp4, "exp5_robustness": exp5, "exp6_ablation_footprint": exp6, "elapsed_s": time.perf_counter() - t0}
    PART2_PATH.write_text(json.dumps(part2, indent=2))
    print(f"Saved Part 2 to {PART2_PATH} in {part2['elapsed_s']:.1f}s", flush=True)

    if PART1_PATH.exists():
        p1 = json.loads(PART1_PATH.read_text())
        merged = {
            "physics": {"p_hover_W": EnvConfig().p_hover, "p_fly_W": EnvConfig().p_fly, "speed_ms": EnvConfig().speed, "w_wsn": EnvConfig().w_wsn, "r_g2g_m": EnvConfig().g2g_range},
            "part1_scaling_clustered": p1,
            "part2_lifetime_sens_robust_abl": part2,
        }
        MERGED_PATH.write_text(json.dumps(merged, indent=2))
        print(f"Merged full v4 results to {MERGED_PATH}", flush=True)


if __name__ == "__main__":
    main()
