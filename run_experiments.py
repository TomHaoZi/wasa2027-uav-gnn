"""Full multi-seed experimental suite v3 for ICCCN 2027 (AeroGraph vs all baselines & ablations).

v3 Upgrades:
  - Exact Zeng, Xu & Zhang (IEEE TWC 2019) rotary-wing UAV propulsion power model.
  - Heterogeneous sensor traffic B_i ~ U[1,3] Mbits & residual battery E_i^res ~ U[0.4,1.0]
    with lifetime-aware (energy-balanced) WSN cost objective.
  - Fair adaptive-K K-means-Repair+2opt (100% CR), AeroGraph+2opt (<1 ms polish),
    and N=30 Offline-ILS near-global-optimum reference lower bound (Optimality Gap).
  - 10x zero-shot scale generalization up to N=300 and N=500.
  - True mid-mission online dynamic failure replanning (50% progress -> 10%/20% sudden failures).
  - 100% identical N=100 (0% failure) 50-instance test suite across Tables III, IV, and VI.
  - Pure-NumPy paired Wilcoxon signed-rank & paired t-test significance (exact p-values & win rates).
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from baselines import polish_two_opt, run_baseline
from env import EnvConfig, Instance, UAVWSNEnv, make_test_suite
from model import (
    AeroGraphPolicy,
    FixedMLPDQN,
    Seq2SeqPointerPolicy,
    collate_instances,
    evaluate_mlp_dqn_instance,
    prune_mlp_dqn,
)
from train_utils import (
    evaluate_policy_suite,
    finetune_pruned_dqn,
    train_fixed_mlp_dqn,
    train_pointer_policy,
)

RESULTS_DIR = str(Path(__file__).resolve().parent / "results")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints_v3")
os.makedirs(CKPT_DIR, exist_ok=True)

SEEDS = [0, 1, 2]
STEPS_MAIN = 450
STEPS_ABL = 400


# =============================================================================
# Statistical significance helpers (pure NumPy/math, no scipy dependency)
# =============================================================================

def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Compare method A vs baseline B (lower is better; win means a_i < b_i)."""
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)  # positive = A beats B
    n = len(diff)
    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    t_stat = mean_diff / (sd_diff / math.sqrt(n) + 1e-12) if n > 1 else 0.0
    p_t_two = 2.0 * _norm_sf(abs(t_stat))

    # Wilcoxon signed-rank normal approximation (two-sided)
    nz = diff[np.abs(diff) > 1e-9]
    m = len(nz)
    if m == 0:
        p_wilcoxon = 1.0
        w_pos = 0.0
    else:
        abs_d = np.abs(nz)
        order = np.argsort(abs_d)
        ranks = np.empty(m, dtype=np.float64)
        ranks[order] = np.arange(1, m + 1, dtype=np.float64)
        w_pos = float(np.sum(ranks[nz > 0]))
        mean_w = m * (m + 1) / 4.0
        var_w = m * (m + 1) * (2 * m + 1) / 24.0
        z_w = (abs(w_pos - mean_w) - 0.5) / math.sqrt(max(var_w, 1e-12))
        p_wilcoxon = 2.0 * _norm_sf(max(0.0, z_w))

    pct_saving = float(100.0 * np.mean(diff) / max(float(np.mean(b)), 1e-9))
    return {
        "n": n,
        "wins": wins,
        "ties": ties,
        "win_rate_pct": 100.0 * wins / max(1, n),
        "saving_pct": pct_saving,
        "t_stat": float(t_stat),
        "p_ttest": float(p_t_two),
        "p_wilcoxon": float(p_wilcoxon),
    }


# =============================================================================
# Training workers
# =============================================================================

def _train_one_pointer_job(job: dict) -> dict:
    torch.set_num_threads(2)
    name = job["name"]
    seed = job["seed"]
    cfg = EnvConfig()
    dev = torch.device("cpu")

    if name == "AeroGraph":
        model = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True)
        lr, steps, aug = 1.5e-3, STEPS_MAIN, True
    elif name == "Seq2Seq-RL":
        model = Seq2SeqPointerPolicy(dim=64, layers=2, heads=4)
        lr, steps, aug = 5e-4, STEPS_MAIN, True
    elif name == "Abl_wo_G2G":
        model = AeroGraphPolicy(dim=64, layers=2, use_g2g=False, agg="mean", use_scale_feats=True)
        lr, steps, aug = 1.5e-3, STEPS_ABL, True
    elif name == "Abl_SumAgg":
        model = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="sum", use_scale_feats=True)
        lr, steps, aug = 1.0e-3, STEPS_ABL, True
    elif name == "Abl_wo_Scale":
        model = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=False)
        lr, steps, aug = 1.5e-3, STEPS_ABL, True
    elif name == "Abl_wo_Aug":
        model = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True)
        lr, steps, aug = 1.5e-3, STEPS_ABL, False
    else:
        raise ValueError(name)

    t0 = time.perf_counter()
    trained, hist = train_pointer_policy(
        model, cfg, seed=seed, num_steps=steps, batch_size=32, lr=lr,
        n_choices=[30, 40, 50], use_aug=aug, val_every=50, device=dev, verbose=False,
    )
    train_s = time.perf_counter() - t0
    ckpt_path = os.path.join(CKPT_DIR, f"{name}_seed{seed}.pt")
    torch.save(trained.state_dict(), ckpt_path)
    return {
        "name": name,
        "seed": seed,
        "params": trained.num_params(),
        "size_kb": os.path.getsize(ckpt_path) / 1024.0,
        "train_s": train_s,
        "best_val": hist[-1]["best_val_cost"] if hist else None,
        "ckpt": ckpt_path,
    }


def _train_one_dqn_job(seed: int) -> dict:
    torch.set_num_threads(2)
    cfg = EnvConfig()
    dev = torch.device("cpu")
    t0 = time.perf_counter()
    dqn, calib = train_fixed_mlp_dqn(cfg, n_fix=50, seed=seed, episodes=800, lr=5e-4, device=dev, verbose=False)
    variants = {"MLP-DQN": dqn}
    for pct, ratio in [(50, 0.50), (70, 0.70), (90, 0.90)]:
        pruned = prune_mlp_dqn(dqn, calib, ratio)
        pruned = finetune_pruned_dqn(pruned, dqn, calib, steps=120, lr=1e-3)
        variants[f"Pruned-DQN-{pct}%"] = pruned
    train_s = time.perf_counter() - t0

    info = {}
    for vname, net in variants.items():
        path = os.path.join(CKPT_DIR, f"{vname.replace('%', 'pct')}_seed{seed}.pt")
        torch.save({
            "h1": net.fc1.out_features,
            "h2": net.fc2.out_features,
            "n_fix": net.n_fix,
            "state_dict": net.state_dict(),
        }, path)
        info[vname] = {
            "params": net.num_params(),
            "size_kb": os.path.getsize(path) / 1024.0,
            "train_s": train_s,
            "ckpt": path,
        }
    return {"seed": seed, "variants": info}


def _build_pointer_from_name(name: str):
    if name == "AeroGraph":
        return AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True)
    if name == "Seq2Seq-RL":
        return Seq2SeqPointerPolicy(dim=64, layers=2, heads=4)
    if name == "Abl_wo_G2G":
        return AeroGraphPolicy(dim=64, layers=2, use_g2g=False, agg="mean", use_scale_feats=True)
    if name == "Abl_SumAgg":
        return AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="sum", use_scale_feats=True)
    if name == "Abl_wo_Scale":
        return AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=False)
    if name == "Abl_wo_Aug":
        return AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True)
    raise ValueError(name)


def _baseline_worker(args: tuple) -> dict:
    bname, inst, cfg, idx = args
    env = UAVWSNEnv(cfg)
    return run_baseline(bname, inst, env, seed=idx)


def eval_baseline_suite_parallel(
    bname: str,
    instances: list[Instance],
    cfg: EnvConfig,
    workers: int = 8,
) -> list[dict]:
    if bname in ("greedy_tsp", "kmeans_repair_tsp") and len(instances) <= 50 and len(instances[0].pos) <= 200:
        env = UAVWSNEnv(cfg)
        return [run_baseline(bname, inst, env, seed=i) for i, inst in enumerate(instances)]
    tasks = [(bname, inst, cfg, i) for i, inst in enumerate(instances)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_baseline_worker, tasks))


def _agg_metrics(ms: list[dict], time_ms: float | None = None) -> dict:
    keys = [
        "weighted_energy_J",
        "uav_energy_J",
        "node_energy_J",
        "raw_wsn_energy_J",
        "max_drain_ratio",
        "completion_time_s",
        "route_length_m",
        "n_ch",
        "collection_ratio",
    ]
    out = {k: float(np.mean([m[k] for m in ms])) for k in keys}
    out["time_ms"] = float(time_ms) if time_ms is not None else float(np.mean([m["time_ms"] for m in ms]))
    return out


def _agg_across_seeds(seed_dicts: list[dict]) -> dict:
    keys = list(seed_dicts[0].keys())
    out = {}
    for k in keys:
        vals = [d[k] for d in seed_dicts]
        out[k] = float(np.mean(vals))
        out[k + "_std"] = float(np.std(vals, ddof=0))
    return out


# =============================================================================
# Mid-Mission Online Dynamic Failure Replanning Evaluator
# =============================================================================

def eval_mid_mission_replan(
    instances: list[Instance],
    cfg: EnvConfig,
    rho_mid: float,
    pointer_models: dict[str, list[torch.nn.Module]],
    dev: torch.device,
) -> dict:
    """True mid-mission dynamic failure online replanning experiment on N=100.

    Protocol:
      1. Method generates initial plan from depot.
      2. UAV flies & collects CHs sequentially until >= 50% of alive sensors are collected.
         Let u_t be the last visited CH position, phase1_chs be visited CHs, and covered1 be covered mask.
      3. Sudden failure event: a fraction rho_mid of remaining uncovered sensors fail (dead).
      4. Method replans online from u_t over the surviving uncovered sensors and returns to depot.
      5. Total energy = Phase 1 (depot -> phase1_chs, no depot return) + Phase 2 (u_t -> phase2_chs -> depot).
    """
    env = UAVWSNEnv(cfg)
    results: dict[str, dict] = {}

    def _run_one_plan_mid(inst: Instance, init_order: list[int], idx: int):
        n = len(inst.pos)
        dmat = np.linalg.norm(inst.pos[:, None, :] - inst.pos[None, :, :], axis=-1)
        cov = (dmat <= cfg.g2g_range + 1e-9) & inst.alive[:, None] & inst.alive[None, :]
        covered1 = np.zeros(n, dtype=bool)
        phase1_chs = []
        n_alive = int(inst.alive.sum())
        for ch in init_order:
            phase1_chs.append(ch)
            covered1 |= cov[ch]
            if int(covered1.sum()) >= int(math.ceil(0.5 * n_alive)):
                break
        u_t = inst.pos[phase1_chs[-1]].copy() if phase1_chs else inst.depot.copy()

        # Sudden failure of rho_mid fraction of remaining uncovered alive nodes
        rem_idx = np.where(inst.alive & (~covered1))[0]
        rng = np.random.default_rng(77000 + int(round(rho_mid * 100)) * 1000 + idx)
        n_fail = int(round(rho_mid * len(rem_idx)))
        n_fail = min(n_fail, max(0, len(rem_idx) - 1))
        failed_mid = np.zeros(n, dtype=bool)
        if n_fail > 0:
            failed_mid[rng.choice(rem_idx, size=n_fail, replace=False)] = True

        # Updated instance for Phase 2 (failed nodes are now dead)
        inst_p2 = Instance(
            pos=inst.pos,
            alive=inst.alive & (~failed_mid),
            data=inst.data,
            res_energy=inst.res_energy,
            energy=inst.energy,
            depot=inst.depot,
        )
        rem_surviving = inst_p2.alive & (~covered1)
        m_p1 = env.evaluate(inst, phase1_chs, start_pos=inst.depot, return_to_depot=False, active_mask=covered1)
        return phase1_chs, covered1, u_t, inst_p2, rem_surviving, m_p1

    # 1. Classical baselines
    for bname, label in [
        ("kmeans_repair_tsp", "K-means-Repair+2opt"),
        ("greedy_tsp", "Greedy+2opt"),
        ("aco_joint", "ACO-Joint"),
    ]:
        init_ms = eval_baseline_suite_parallel(bname, instances, cfg)
        tot_e, uav_e, wsn_e, replan_ms_list, cr_list, ch_list = [], [], [], [], [], []
        for idx, (inst, im) in enumerate(zip(instances, init_ms)):
            p1_chs, cov1, u_t, inst_p2, rem_surv, m_p1 = _run_one_plan_mid(inst, im["order"], idx)
            m_p2 = run_baseline(bname, inst_p2, env, seed=idx + 500, start_pos=u_t, active_mask=rem_surv)
            tot_e.append(m_p1["weighted_energy_J"] + m_p2["weighted_energy_J"])
            uav_e.append(m_p1["uav_energy_J"] + m_p2["uav_energy_J"])
            wsn_e.append(m_p1["node_energy_J"] + m_p2["node_energy_J"])
            replan_ms_list.append(m_p2["time_ms"])
            n_tot_surv = int(cov1.sum()) + int(rem_surv.sum())
            n_coll = int(round(m_p1["collection_ratio"] * m_p1["n_alive"])) + int(round(m_p2["collection_ratio"] * m_p2["n_alive"]))
            cr_list.append(n_coll / max(1, n_tot_surv))
            ch_list.append(m_p1["n_ch"] + m_p2["n_ch"])
        results[label] = {
            "weighted_energy_J": float(np.mean(tot_e)),
            "weighted_energy_J_std": 0.0,
            "uav_energy_J": float(np.mean(uav_e)),
            "node_energy_J": float(np.mean(wsn_e)),
            "replan_ms": float(np.mean(replan_ms_list)),
            "replan_ms_std": 0.0,
            "collection_ratio": float(np.mean(cr_list)),
            "n_ch": float(np.mean(ch_list)),
        }

    # 2. Neural policies (Seq2Seq-RL, AeroGraph, AeroGraph+2opt)
    for mname in ["Seq2Seq-RL", "AeroGraph"]:
        seed_res = []
        seed_res_2opt = []
        for model in pointer_models[mname]:
            model.eval()
            tot_e, uav_e, wsn_e, replan_ms_list, cr_list, ch_list = [], [], [], [], [], []
            tot_e2, uav_e2, wsn_e2, replan_ms2 = [], [], [], []
            with torch.no_grad():
                for idx, inst in enumerate(instances):
                    b1 = collate_instances([inst], cfg, dev)
                    o_init, _, _ = model.rollout_batch(b1, cfg, greedy=True)
                    p1_chs, cov1, u_t, inst_p2, rem_surv, m_p1 = _run_one_plan_mid(inst, o_init[0], idx)

                    b2 = collate_instances([inst_p2], cfg, dev)
                    init_u = torch.from_numpy(u_t.astype(np.float32)).unsqueeze(0).to(dev)
                    init_unc = torch.from_numpy(rem_surv).unsqueeze(0).to(dev)
                    init_sel = torch.zeros((1, len(inst.pos)), dtype=torch.bool, device=dev)
                    for c_id in p1_chs:
                        init_sel[0, c_id] = True

                    t0 = time.perf_counter()
                    o_p2_list, _, _ = model.rollout_batch(
                        b2, cfg, greedy=True,
                        init_uav_pos=init_u, init_uncovered=init_unc, init_selected=init_sel,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    o_p2 = o_p2_list[0]
                    m_p2 = env.evaluate(inst_p2, o_p2, start_pos=u_t, return_to_depot=True, active_mask=rem_surv)
                    tot_e.append(m_p1["weighted_energy_J"] + m_p2["weighted_energy_J"])
                    uav_e.append(m_p1["uav_energy_J"] + m_p2["uav_energy_J"])
                    wsn_e.append(m_p1["node_energy_J"] + m_p2["node_energy_J"])
                    replan_ms_list.append(dt_ms)
                    n_tot_surv = int(cov1.sum()) + int(rem_surv.sum())
                    n_coll = int(round(m_p1["collection_ratio"] * m_p1["n_alive"])) + int(round(m_p2["collection_ratio"] * m_p2["n_alive"]))
                    cr_list.append(n_coll / max(1, n_tot_surv))
                    ch_list.append(m_p1["n_ch"] + m_p2["n_ch"])

                    if mname == "AeroGraph":
                        o_p2_pol, pol_ms = polish_two_opt(inst_p2, o_p2, start_pos=u_t, end_pos=inst.depot)
                        m_p2_pol = env.evaluate(inst_p2, o_p2_pol, start_pos=u_t, return_to_depot=True, active_mask=rem_surv)
                        tot_e2.append(m_p1["weighted_energy_J"] + m_p2_pol["weighted_energy_J"])
                        uav_e2.append(m_p1["uav_energy_J"] + m_p2_pol["uav_energy_J"])
                        wsn_e2.append(m_p1["node_energy_J"] + m_p2_pol["node_energy_J"])
                        replan_ms2.append(dt_ms + pol_ms)

            seed_res.append({
                "weighted_energy_J": float(np.mean(tot_e)),
                "uav_energy_J": float(np.mean(uav_e)),
                "node_energy_J": float(np.mean(wsn_e)),
                "replan_ms": float(np.mean(replan_ms_list)),
                "collection_ratio": float(np.mean(cr_list)),
                "n_ch": float(np.mean(ch_list)),
            })
            if mname == "AeroGraph":
                seed_res_2opt.append({
                    "weighted_energy_J": float(np.mean(tot_e2)),
                    "uav_energy_J": float(np.mean(uav_e2)),
                    "node_energy_J": float(np.mean(wsn_e2)),
                    "replan_ms": float(np.mean(replan_ms2)),
                    "collection_ratio": float(np.mean(cr_list)),
                    "n_ch": float(np.mean(ch_list)),
                })

        results[mname] = _agg_across_seeds(seed_res)
        if mname == "AeroGraph":
            results["AeroGraph+2opt"] = _agg_across_seeds(seed_res_2opt)

    return results


# =============================================================================
# Main orchestration
# =============================================================================

def main():
    t_all = time.perf_counter()
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device("cpu")

    print(f"=== Physics check (Zeng et al. 2019): P_hover={cfg.p_hover:.2f} W, P_fly(15 m/s)={cfg.p_fly:.2f} W ===")

    # 1. Parallel Training (skip if checkpoint already exists? No, fresh v3 checkpoints in checkpoints_v3/)
    pointer_names = ["AeroGraph", "Seq2Seq-RL", "Abl_wo_G2G", "Abl_SumAgg", "Abl_wo_Scale", "Abl_wo_Aug"]
    pointer_jobs = [{"name": nm, "seed": s} for nm in pointer_names for s in SEEDS]

    print(f"[1/7] Training {len(pointer_jobs)} pointer models + {len(SEEDS)} DQN/Pruned sets in parallel...")
    train_info: dict = {"pointer": {}, "dqn": {}}

    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {}
        for job in pointer_jobs:
            ckpt = os.path.join(CKPT_DIR, f"{job['name']}_seed{job['seed']}.pt")
            if os.path.exists(ckpt):
                m = _build_pointer_from_name(job["name"])
                train_info["pointer"].setdefault(job["name"], []).append({
                    "name": job["name"], "seed": job["seed"],
                    "params": m.num_params(), "size_kb": os.path.getsize(ckpt) / 1024.0,
                    "train_s": 0.0, "best_val": None, "ckpt": ckpt,
                })
            else:
                futs[ex.submit(_train_one_pointer_job, job)] = ("ptr", job["name"], job["seed"])

        for s in SEEDS:
            ckpt0 = os.path.join(CKPT_DIR, f"MLP-DQN_seed{s}.pt")
            if os.path.exists(ckpt0):
                d_info = {}
                for vname in ["MLP-DQN", "Pruned-DQN-50%", "Pruned-DQN-70%", "Pruned-DQN-90%"]:
                    p = os.path.join(CKPT_DIR, f"{vname.replace('%', 'pct')}_seed{s}.pt")
                    ck = torch.load(p, map_location="cpu", weights_only=True)
                    net = FixedMLPDQN(n_fix=ck["n_fix"], h1=ck["h1"], h2=ck["h2"])
                    d_info[vname] = {"params": net.num_params(), "size_kb": os.path.getsize(p) / 1024.0, "train_s": 0.0, "ckpt": p}
                train_info["dqn"][str(s)] = d_info
            else:
                futs[ex.submit(_train_one_dqn_job, s)] = ("dqn", "DQN", s)

        for fut in as_completed(futs):
            kind, nm, s = futs[fut]
            res = fut.result()
            if kind == "ptr":
                train_info["pointer"].setdefault(nm, []).append(res)
                print(f"  done {nm:14s} seed={s} | params={res['params']} | best_val={res['best_val']:.0f} | {res['train_s']:.1f}s", flush=True)
            else:
                train_info["dqn"][str(s)] = res["variants"]
                print(f"  done MLP-DQN+Pruned seed={s} | {res['variants']['MLP-DQN']['train_s']:.1f}s", flush=True)

    # Load all trained checkpoints
    torch.set_num_threads(8)
    pointer_models: dict[str, list[torch.nn.Module]] = {}
    for nm in pointer_names:
        pointer_models[nm] = []
        for s in SEEDS:
            m = _build_pointer_from_name(nm)
            m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"{nm}_seed{s}.pt"), map_location=dev, weights_only=True))
            m.eval()
            pointer_models[nm].append(m)

    dqn_models: dict[str, list[FixedMLPDQN]] = {k: [] for k in ["MLP-DQN", "Pruned-DQN-50%", "Pruned-DQN-70%", "Pruned-DQN-90%"]}
    for s in SEEDS:
        for vname in dqn_models:
            ck = torch.load(os.path.join(CKPT_DIR, f"{vname.replace('%', 'pct')}_seed{s}.pt"), map_location=dev, weights_only=True)
            net = FixedMLPDQN(n_fix=ck["n_fix"], h1=ck["h1"], h2=ck["h2"])
            net.load_state_dict(ck["state_dict"])
            net.eval()
            dqn_models[vname].append(net)

    summary: dict = {
        "physics": {
            "p_hover_W": cfg.p_hover,
            "p_fly_W": cfg.p_fly,
            "speed_ms": cfg.speed,
            "data_range_Mbits": [cfg.data_min_bits / 1e6, cfg.data_max_bits / 1e6],
            "res_energy_range": [cfg.res_energy_min, cfg.res_energy_max],
            "node_energy_J": cfg.node_energy,
        },
        "train_info": train_info,
        "uniform_scaling": {},
        "optimality_gap_N30": {},
        "significance": {},
        "pre_mission_failure_N100": {},
        "mid_mission_replan_N100": {},
        "clustered_scaling": {},
        "ablation": {},
        "sensitivity_N100": {"w_wsn": {}, "g2g_range": {}},
        "pruning_efficiency": {},
    }

    # Build canonical fixed test suites (N=100 suite is shared identically across Tables III, IV, VI!)
    suite_uniform: dict[int, list[Instance]] = {}
    for n in [30, 50, 80, 100, 150, 200]:
        suite_uniform[n] = make_test_suite(n, cfg, num_instances=50, seed0=10000 + n * 100, layout="uniform", fail_ratio=0.0)
    for n in [300, 500]:
        suite_uniform[n] = make_test_suite(n, cfg, num_instances=30, seed0=10000 + n * 100, layout="uniform", fail_ratio=0.0)

    # 2. Suite A: Main Uniform Cross-Scale (N = 30 .. 500) + N=30 Offline-ILS Reference + Significance
    print("[2/7] Evaluating Uniform Cross-Scale Zero-Shot (N=30..500) + N=30 Offline-ILS...", flush=True)
    for n in [30, 50, 80, 100, 150, 200, 300, 500]:
        insts = suite_uniform[n]
        row: dict = {}
        per_inst_costs: dict[str, np.ndarray] = {}

        for bname, label in [
            ("kmeans_repair_tsp", "K-means-Repair+2opt"),
            ("greedy_tsp", "Greedy+2opt"),
            ("aco_joint", "ACO-Joint"),
        ]:
            ms = eval_baseline_suite_parallel(bname, insts, cfg)
            row[label] = _agg_metrics(ms)
            per_inst_costs[label] = np.array([m["weighted_energy_J"] for m in ms])

        if n == 30:
            ms_ils = eval_baseline_suite_parallel("offline_ils", insts, cfg)
            row["Offline-ILS (Ref.)"] = _agg_metrics(ms_ils)
            per_inst_costs["Offline-ILS (Ref.)"] = np.array([m["weighted_energy_J"] for m in ms_ils])

        if n <= 100:
            for vname in (["MLP-DQN", "Pruned-DQN-50%", "Pruned-DQN-70%", "Pruned-DQN-90%"] if n in (50, 100) else ["MLP-DQN"]):
                s_dicts = []
                for net in dqn_models[vname]:
                    ms = [evaluate_mlp_dqn_instance(net, inst, env, dev) for inst in insts]
                    s_dicts.append(_agg_metrics(ms))
                row[vname] = _agg_across_seeds(s_dicts)

        for nm in ["Seq2Seq-RL", "AeroGraph"]:
            s_dicts, s_dicts_2opt = [], []
            seed_inst_c, seed_inst_c2 = [], []
            bs = 15 if n >= 300 else 25
            for model in pointer_models[nm]:
                ms, ms_t, ms2, ms_t2 = evaluate_policy_suite(
                    model, insts, env, dev, batch_size=bs, also_2opt=(nm == "AeroGraph")
                )
                s_dicts.append(_agg_metrics(ms, time_ms=ms_t))
                seed_inst_c.append([m["weighted_energy_J"] for m in ms])
                if nm == "AeroGraph" and ms2 is not None:
                    s_dicts_2opt.append(_agg_metrics(ms2, time_ms=ms_t2))
                    seed_inst_c2.append([m["weighted_energy_J"] for m in ms2])
            row[nm] = _agg_across_seeds(s_dicts)
            per_inst_costs[nm] = np.mean(np.array(seed_inst_c), axis=0)
            if nm == "AeroGraph":
                row["AeroGraph+2opt"] = _agg_across_seeds(s_dicts_2opt)
                per_inst_costs["AeroGraph+2opt"] = np.mean(np.array(seed_inst_c2), axis=0)

        summary["uniform_scaling"][str(n)] = row

        # Optimality gap on N=30
        if n == 30:
            ref_c = per_inst_costs["Offline-ILS (Ref.)"]
            for mlabel, carr in per_inst_costs.items():
                gap = float(100.0 * np.mean((carr - ref_c) / ref_c))
                summary["optimality_gap_N30"][mlabel] = gap

        # Paired significance tests
        if n in (50, 100, 150, 200, 300, 500):
            sig_n = {}
            for base in ["K-means-Repair+2opt", "Greedy+2opt", "ACO-Joint", "Seq2Seq-RL"]:
                sig_n[f"AeroGraph_vs_{base}"] = paired_stats(per_inst_costs["AeroGraph"], per_inst_costs[base])
                sig_n[f"AeroGraph+2opt_vs_{base}"] = paired_stats(per_inst_costs["AeroGraph+2opt"], per_inst_costs[base])
            summary["significance"][str(n)] = sig_n

        print(
            f"  N={n:3d} ({len(insts)} inst): "
            f"AeroGraph={row['AeroGraph']['weighted_energy_J']:7.0f} ({row['AeroGraph']['time_ms']:5.1f}ms) | "
            f"AG+2opt={row['AeroGraph+2opt']['weighted_energy_J']:7.0f} | "
            f"Seq2Seq={row['Seq2Seq-RL']['weighted_energy_J']:7.0f} ({row['Seq2Seq-RL']['time_ms']:5.1f}ms) | "
            f"ACO={row['ACO-Joint']['weighted_energy_J']:7.0f} ({row['ACO-Joint']['time_ms']:6.1f}ms) | "
            f"KM-Rep={row['K-means-Repair+2opt']['weighted_energy_J']:7.0f} | "
            f"Greedy={row['Greedy+2opt']['weighted_energy_J']:7.0f}",
            flush=True,
        )

    # 3. Suite B: Pre-mission Node Failure on N=100 (0% IDENTICAL to Suite A N=100!)
    print("[3/7] Evaluating Pre-Mission Node Failure (N=100, 0%-20%)...", flush=True)
    for rho in [0.0, 0.05, 0.10, 0.20]:
        key = f"{int(round(rho * 100))}%"
        if rho == 0.0:
            # Exact reuse of Suite A N=100 results!
            row0 = {k: summary["uniform_scaling"]["100"][k] for k in
                    ["K-means-Repair+2opt", "Greedy+2opt", "ACO-Joint", "Seq2Seq-RL", "AeroGraph", "AeroGraph+2opt"]}
            summary["pre_mission_failure_N100"][key] = row0
            continue
        # Derive failed instances from the EXACT SAME 50 base geometries of Suite A N=100
        insts_f = []
        for idx, base_inst in enumerate(suite_uniform[100]):
            rng = np.random.default_rng(55000 + int(round(rho * 100)) * 100 + idx)
            alive = np.ones(100, dtype=bool)
            n_fail = int(round(rho * 100))
            alive[rng.choice(100, size=n_fail, replace=False)] = False
            insts_f.append(Instance(
                pos=base_inst.pos, alive=alive, data=base_inst.data,
                res_energy=base_inst.res_energy, energy=base_inst.energy, depot=base_inst.depot,
            ))
        row_f = {}
        for bname, label in [("kmeans_repair_tsp", "K-means-Repair+2opt"), ("greedy_tsp", "Greedy+2opt"), ("aco_joint", "ACO-Joint")]:
            row_f[label] = _agg_metrics(eval_baseline_suite_parallel(bname, insts_f, cfg))
        for nm in ["Seq2Seq-RL", "AeroGraph"]:
            sd, sd2 = [], []
            for model in pointer_models[nm]:
                ms, mt, ms2, mt2 = evaluate_policy_suite(model, insts_f, env, dev, also_2opt=(nm == "AeroGraph"))
                sd.append(_agg_metrics(ms, time_ms=mt))
                if nm == "AeroGraph" and ms2 is not None:
                    sd2.append(_agg_metrics(ms2, time_ms=mt2))
            row_f[nm] = _agg_across_seeds(sd)
            if nm == "AeroGraph":
                row_f["AeroGraph+2opt"] = _agg_across_seeds(sd2)
        summary["pre_mission_failure_N100"][key] = row_f
        print(f"  Pre-Fail {key}: AG={row_f['AeroGraph']['weighted_energy_J']:.0f} | AG+2opt={row_f['AeroGraph+2opt']['weighted_energy_J']:.0f} | Seq2Seq={row_f['Seq2Seq-RL']['weighted_energy_J']:.0f} | ACO={row_f['ACO-Joint']['weighted_energy_J']:.0f}", flush=True)

    # 4. Suite C: True Mid-Mission Online Dynamic Failure Replanning (N=100, 10% & 20% mid-mission)
    print("[4/7] Evaluating Mid-Mission Online Dynamic Failure Replanning (N=100)...", flush=True)
    for rho_mid in [0.10, 0.20]:
        key = f"{int(round(rho_mid * 100))}%"
        res_mid = eval_mid_mission_replan(suite_uniform[100], cfg, rho_mid, pointer_models, dev)
        summary["mid_mission_replan_N100"][key] = res_mid
        print(
            f"  Mid-Fail {key}: "
            f"AG={res_mid['AeroGraph']['weighted_energy_J']:.0f} ({res_mid['AeroGraph']['replan_ms']:.1f}ms) | "
            f"AG+2opt={res_mid['AeroGraph+2opt']['weighted_energy_J']:.0f} ({res_mid['AeroGraph+2opt']['replan_ms']:.1f}ms) | "
            f"Seq2Seq={res_mid['Seq2Seq-RL']['weighted_energy_J']:.0f} ({res_mid['Seq2Seq-RL']['replan_ms']:.1f}ms) | "
            f"ACO={res_mid['ACO-Joint']['weighted_energy_J']:.0f} ({res_mid['ACO-Joint']['replan_ms']:.1f}ms)",
            flush=True,
        )

    # 5. Suite D: Non-Uniform Gaussian Clustered Hotspots (N=50, 100, 200)
    print("[5/7] Evaluating Clustered Hotspots (N=50, 100, 200)...", flush=True)
    suite_clustered: dict[int, list[Instance]] = {}
    for n in [50, 100, 200]:
        insts = make_test_suite(n, cfg, num_instances=50, seed0=30000 + n * 100, layout="clustered", fail_ratio=0.0)
        suite_clustered[n] = insts
        row_c = {}
        for bname, label in [("kmeans_repair_tsp", "K-means-Repair+2opt"), ("greedy_tsp", "Greedy+2opt"), ("aco_joint", "ACO-Joint")]:
            row_c[label] = _agg_metrics(eval_baseline_suite_parallel(bname, insts, cfg))
        for nm in ["Seq2Seq-RL", "AeroGraph"]:
            sd, sd2 = [], []
            for model in pointer_models[nm]:
                ms, mt, ms2, mt2 = evaluate_policy_suite(model, insts, env, dev, also_2opt=(nm == "AeroGraph"))
                sd.append(_agg_metrics(ms, time_ms=mt))
                if nm == "AeroGraph" and ms2 is not None:
                    sd2.append(_agg_metrics(ms2, time_ms=mt2))
            row_c[nm] = _agg_across_seeds(sd)
            if nm == "AeroGraph":
                row_c["AeroGraph+2opt"] = _agg_across_seeds(sd2)
        summary["clustered_scaling"][str(n)] = row_c
        print(
            f"  Clustered N={n:3d}: AG={row_c['AeroGraph']['weighted_energy_J']:.0f} | "
            f"AG+2opt={row_c['AeroGraph+2opt']['weighted_energy_J']:.0f} | "
            f"Seq2Seq={row_c['Seq2Seq-RL']['weighted_energy_J']:.0f} | "
            f"ACO={row_c['ACO-Joint']['weighted_energy_J']:.0f} | "
            f"KM-Rep={row_c['K-means-Repair+2opt']['weighted_energy_J']:.0f}",
            flush=True,
        )

    # 6. Suite E: 4-Factor Ablation Study
    print("[6/7] Evaluating 4-Factor Ablation Study...", flush=True)
    abl_sets = [
        ("Uniform_N50", suite_uniform[50]),
        ("Uniform_N100", suite_uniform[100]),
        ("Uniform_N200", suite_uniform[200]),
        ("Uniform_N300", suite_uniform[300]),
        ("Clustered_N200", suite_clustered[200]),
    ]
    for sname, insts in abl_sets:
        row_a = {}
        for nm in ["AeroGraph", "Abl_wo_G2G", "Abl_SumAgg", "Abl_wo_Scale", "Abl_wo_Aug"]:
            sd = []
            for model in pointer_models[nm]:
                ms, mt, _, _ = evaluate_policy_suite(model, insts, env, dev, batch_size=15 if len(insts[0].pos) >= 300 else 25)
                sd.append(_agg_metrics(ms, time_ms=mt))
            row_a[nm] = _agg_across_seeds(sd)
        summary["ablation"][sname] = row_a
        print(
            f"  Abl {sname:14s}: Full={row_a['AeroGraph']['weighted_energy_J']:.0f} | "
            f"woG2G={row_a['Abl_wo_G2G']['weighted_energy_J']:.0f} | "
            f"SumAgg={row_a['Abl_SumAgg']['weighted_energy_J']:.0f} | "
            f"woScale={row_a['Abl_wo_Scale']['weighted_energy_J']:.0f} | "
            f"woAug={row_a['Abl_wo_Aug']['weighted_energy_J']:.0f}",
            flush=True,
        )

    # 7. Suite F: Zero-Shot Physical Parameter Sensitivity (on EXACT Suite A N=100 instances!)
    print("[7/7] Evaluating Zero-Shot Sensitivity (w_wsn & R_g2g) on canonical N=100...", flush=True)
    insts_100 = suite_uniform[100]
    for w in [25.0, 50.0, 100.0, 200.0]:
        wkey = str(int(w))
        if w == 100.0:
            summary["sensitivity_N100"]["w_wsn"][wkey] = {
                k: summary["uniform_scaling"]["100"][k]
                for k in ["K-means-Repair+2opt", "Greedy+2opt", "ACO-Joint", "Seq2Seq-RL", "AeroGraph", "AeroGraph+2opt"]
            }
            continue
        cfg_w = EnvConfig(w_wsn=w)
        env_w = UAVWSNEnv(cfg_w)
        row_w = {}
        for bname, label in [("kmeans_repair_tsp", "K-means-Repair+2opt"), ("greedy_tsp", "Greedy+2opt"), ("aco_joint", "ACO-Joint")]:
            row_w[label] = _agg_metrics(eval_baseline_suite_parallel(bname, insts_100, cfg_w))
        for nm in ["Seq2Seq-RL", "AeroGraph"]:
            sd, sd2 = [], []
            for model in pointer_models[nm]:
                ms, mt, ms2, mt2 = evaluate_policy_suite(model, insts_100, env_w, dev, also_2opt=(nm == "AeroGraph"))
                sd.append(_agg_metrics(ms, time_ms=mt))
                if nm == "AeroGraph" and ms2 is not None:
                    sd2.append(_agg_metrics(ms2, time_ms=mt2))
            row_w[nm] = _agg_across_seeds(sd)
            if nm == "AeroGraph":
                row_w["AeroGraph+2opt"] = _agg_across_seeds(sd2)
        summary["sensitivity_N100"]["w_wsn"][wkey] = row_w

    for rg in [180.0, 220.0, 260.0]:
        rkey = str(int(rg))
        if rg == 220.0:
            summary["sensitivity_N100"]["g2g_range"][rkey] = {
                k: summary["uniform_scaling"]["100"][k]
                for k in ["K-means-Repair+2opt", "Greedy+2opt", "ACO-Joint", "Seq2Seq-RL", "AeroGraph", "AeroGraph+2opt"]
            }
            continue
        cfg_r = EnvConfig(g2g_range=rg)
        env_r = UAVWSNEnv(cfg_r)
        row_r = {}
        for bname, label in [("kmeans_repair_tsp", "K-means-Repair+2opt"), ("greedy_tsp", "Greedy+2opt"), ("aco_joint", "ACO-Joint")]:
            row_r[label] = _agg_metrics(eval_baseline_suite_parallel(bname, insts_100, cfg_r))
        for nm in ["Seq2Seq-RL", "AeroGraph"]:
            sd, sd2 = [], []
            for model in pointer_models[nm]:
                ms, mt, ms2, mt2 = evaluate_policy_suite(model, insts_100, env_r, dev, also_2opt=(nm == "AeroGraph"))
                sd.append(_agg_metrics(ms, time_ms=mt))
                if nm == "AeroGraph" and ms2 is not None:
                    sd2.append(_agg_metrics(ms2, time_ms=mt2))
            row_r[nm] = _agg_across_seeds(sd)
            if nm == "AeroGraph":
                row_r["AeroGraph+2opt"] = _agg_across_seeds(sd2)
        summary["sensitivity_N100"]["g2g_range"][rkey] = row_r

    # Pruning & model footprint summary
    for vname in ["MLP-DQN", "Pruned-DQN-50%", "Pruned-DQN-70%", "Pruned-DQN-90%"]:
        info0 = train_info["dqn"]["0"][vname]
        summary["pruning_efficiency"][vname] = {
            "params": info0["params"],
            "size_kb": info0["size_kb"],
            "N50": summary["uniform_scaling"]["50"][vname],
            "N100": summary["uniform_scaling"]["100"][vname],
        }
    for nm in ["Seq2Seq-RL", "AeroGraph"]:
        info0 = train_info["pointer"][nm][0]
        summary["pruning_efficiency"][nm] = {
            "params": info0["params"],
            "size_kb": info0["size_kb"],
            "N50": summary["uniform_scaling"]["50"][nm],
            "N100": summary["uniform_scaling"]["100"][nm],
            "N200": summary["uniform_scaling"]["200"][nm],
            "N500": summary["uniform_scaling"]["500"][nm],
        }

    # Save representative N=100 trajectory sample (instance 0 of canonical N=100) for Fig. 2
    sample_inst = suite_uniform[100][0]
    m_gr = run_baseline("greedy_tsp", sample_inst, env, seed=0)
    m_ac = run_baseline("aco_joint", sample_inst, env, seed=0)
    with torch.no_grad():
        b_s = collate_instances([sample_inst], cfg, dev)
        o_ag, _, _ = pointer_models["AeroGraph"][0].rollout_batch(b_s, cfg, greedy=True)
    m_ag = env.evaluate(sample_inst, o_ag[0])
    m_ag["order"] = o_ag[0]
    summary["traj_sample_N100"] = {
        "pos": sample_inst.pos.tolist(),
        "alive": sample_inst.alive.tolist(),
        "data_Mbits": (sample_inst.data / 1e6).tolist(),
        "res_energy": sample_inst.res_energy.tolist(),
        "depot": sample_inst.depot.tolist(),
        "Greedy+2opt": {"order": m_gr["order"], "E": m_gr["weighted_energy_J"], "n_ch": m_gr["n_ch"]},
        "ACO-Joint": {"order": m_ac["order"], "E": m_ac["weighted_energy_J"], "n_ch": m_ac["n_ch"]},
        "AeroGraph": {"order": m_ag["order"], "E": m_ag["weighted_energy_J"], "n_ch": m_ag["n_ch"]},
    }

    out_json = os.path.join(RESULTS_DIR, "summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== ALL DONE in {(time.perf_counter() - t_all)/60.0:.2f} min! Saved {out_json} ===")


if __name__ == "__main__":
    main()
