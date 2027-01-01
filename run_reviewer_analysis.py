"""Statistical significance (paired t-test & Wilcoxon) and zero-shot sensitivity analysis
(w_wsn in {25, 50, 100, 200} and R_g2g in {180, 220, 260} m) for ICCCN 2027 reviewer strengthening.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import os
import time
import numpy as np
import torch

from baselines import run_baseline
from env import EnvConfig, UAVWSNEnv, make_test_suite
from model import AeroGraphPolicy, Seq2SeqPointerPolicy
from train_utils import evaluate_policy_suite

ROOT = str(Path(__file__).resolve().parent)
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints_v3")
SEEDS = [0, 1, 2]
NUM_TEST = 50


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Compare a (AeroGraph) vs b (baseline) across paired instances (lower is better)."""
    diff = b - a  # positive means AeroGraph is better (lower energy)
    n = len(diff)
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    t_stat = mean_d / (std_d / math.sqrt(n) + 1e-12)
    win_rate = float(np.mean(a < b))

    try:
        from scipy import stats
        t_res = stats.ttest_rel(a, b)
        w_res = stats.wilcoxon(a, b)
        p_t = float(t_res.pvalue)
        p_w = float(w_res.pvalue)
    except Exception:
        # Normal approximation fallback if scipy absent
        p_t = float(2.0 * (1.0 - _normal_cdf(abs(t_stat))))
        # Wilcoxon signed-rank normal approx
        nz = diff[diff != 0]
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
        w_pos = float(np.sum(ranks[nz > 0]))
        m = len(nz)
        mu = m * (m + 1) / 4.0
        sig = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0) + 1e-12
        z = (w_pos - mu) / sig
        p_w = float(2.0 * (1.0 - _normal_cdf(abs(z))))

    return {
        "mean_diff_J": mean_d,
        "t_stat": float(t_stat),
        "p_ttest": p_t,
        "p_wilcoxon": p_w,
        "win_rate": win_rate,
    }


def load_models(dev):
    ag_models = []
    sq_models = []
    for s in SEEDS:
        ag = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True)
        ag.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"AeroGraph_seed{s}.pt"), weights_only=True))
        ag.eval()
        ag_models.append(ag)

        sq = Seq2SeqPointerPolicy(dim=64, layers=2, heads=4)
        sq.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"Seq2Seq-RL_seed{s}.pt"), weights_only=True))
        sq.eval()
        sq_models.append(sq)
    return ag_models, sq_models


def eval_models_per_instance(models, insts, env, dev):
    """Returns (S, M) array of weighted_energy_J, plus per-seed mean dicts."""
    all_e = []
    all_uav = []
    all_wsn = []
    all_k = []
    all_cr = []
    for net in models:
        ms, *_ = evaluate_policy_suite(net, insts, env, dev)
        all_e.append([m["weighted_energy_J"] for m in ms])
        all_uav.append([m["uav_energy_J"] for m in ms])
        all_wsn.append([m["node_energy_J"] for m in ms])
        all_k.append([m["n_ch"] for m in ms])
        all_cr.append([m["collection_ratio"] for m in ms])
    return (
        np.array(all_e),
        np.array(all_uav),
        np.array(all_wsn),
        np.array(all_k),
        np.array(all_cr),
    )


def eval_baseline_per_instance(b_key, insts, env):
    if b_key == "aco_joint":
        all_e, all_uav, all_wsn, all_k, all_cr = [], [], [], [], []
        for s in SEEDS:
            ms = [run_baseline(b_key, inst, env, seed=s * 1000 + i) for i, inst in enumerate(insts)]
            all_e.append([m["weighted_energy_J"] for m in ms])
            all_uav.append([m["uav_energy_J"] for m in ms])
            all_wsn.append([m["node_energy_J"] for m in ms])
            all_k.append([m["n_ch"] for m in ms])
            all_cr.append([m["collection_ratio"] for m in ms])
        return np.array(all_e), np.array(all_uav), np.array(all_wsn), np.array(all_k), np.array(all_cr)
    else:
        ms = [run_baseline(b_key, inst, env) for inst in insts]
        return (
            np.array([[m["weighted_energy_J"] for m in ms]]),
            np.array([[m["uav_energy_J"] for m in ms]]),
            np.array([[m["node_energy_J"] for m in ms]]),
            np.array([[m["n_ch"] for m in ms]]),
            np.array([[m["collection_ratio"] for m in ms]]),
        )


def summarize(e, uav, wsn, k, cr):
    # seed-level means then mean +/- std across seeds
    se = np.mean(e, axis=1)
    su = np.mean(uav, axis=1)
    sw = np.mean(wsn, axis=1)
    sk = np.mean(k, axis=1)
    sc = np.mean(cr, axis=1)
    return {
        "E_tot_kJ_mean": float(np.mean(se) / 1000.0),
        "E_tot_kJ_std": float(np.std(se, ddof=0) / 1000.0),
        "E_uav_kJ_mean": float(np.mean(su) / 1000.0),
        "E_wsn_J_mean": float(np.mean(sw)),
        "K_ch_mean": float(np.mean(sk)),
        "CR_pct": float(np.mean(sc) * 100.0),
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    ag_models, sq_models = load_models(dev)

    out = {"significance": {}, "sensitivity_w_wsn": {}, "sensitivity_R_g2g": {}}

    # 1. Paired statistical significance on Uniform N in {50, 100, 150, 200}
    print("=== [1/3] Paired Statistical Significance ===")
    cfg0 = EnvConfig()
    env0 = UAVWSNEnv(cfg0)
    for n in [50, 100, 150, 200]:
        insts = make_test_suite(n, cfg0, num_instances=NUM_TEST, seed0=10000 + n * 100, layout="uniform", fail_ratio=0.0)
        ag_e, *_ = eval_models_per_instance(ag_models, insts, env0, dev)
        sq_e, *_ = eval_models_per_instance(sq_models, insts, env0, dev)
        gr_e, *_ = eval_baseline_per_instance("greedy_tsp", insts, env0)
        ac_e, *_ = eval_baseline_per_instance("aco_joint", insts, env0)

        ag_inst = np.mean(ag_e, axis=0)
        sq_inst = np.mean(sq_e, axis=0)
        gr_inst = np.mean(gr_e, axis=0)
        ac_inst = np.mean(ac_e, axis=0)

        res_n = {
            "vs_Greedy+2opt": paired_stats(ag_inst, gr_inst),
            "vs_ACO-Joint": paired_stats(ag_inst, ac_inst),
            "vs_Seq2Seq-RL": paired_stats(ag_inst, sq_inst),
        }
        out["significance"][f"N={n}"] = res_n
        print(f"N={n}:")
        for k, v in res_n.items():
            print(f"  {k:16s}: win={v['win_rate']*100:5.1f}%, t={v['t_stat']:6.2f}, p_t={v['p_ttest']:.2e}, p_w={v['p_wilcoxon']:.2e}")

    # 2. Sensitivity to energy weighting factor w_wsn at N=100 (zero-shot)
    print("\n=== [2/3] Sensitivity to w_wsn (N=100, Zero-Shot) ===")
    insts_100 = make_test_suite(100, cfg0, num_instances=NUM_TEST, seed0=10000 + 100 * 100, layout="uniform", fail_ratio=0.0)
    # Note: AeroGraph & Seq2Seq-RL plans depend only on graph geometry (trained at w_wsn=100),
    # so we re-evaluate their exact plans under each w_wsn, while ACO-Joint re-optimizes for each w_wsn!
    for w in [25.0, 50.0, 100.0, 200.0]:
        cfg_w = EnvConfig(w_wsn=w)
        env_w = UAVWSNEnv(cfg_w)
        ag_m = eval_models_per_instance(ag_models, insts_100, env_w, dev)
        sq_m = eval_models_per_instance(sq_models, insts_100, env_w, dev)
        gr_m = eval_baseline_per_instance("greedy_tsp", insts_100, env_w)
        ac_m = eval_baseline_per_instance("aco_joint", insts_100, env_w)
        entry = {
            "AeroGraph": summarize(*ag_m),
            "Seq2Seq-RL": summarize(*sq_m),
            "ACO-Joint": summarize(*ac_m),
            "Greedy+2opt": summarize(*gr_m),
            "p_vs_ACO": paired_stats(np.mean(ag_m[0], axis=0), np.mean(ac_m[0], axis=0))["p_wilcoxon"],
            "p_vs_Seq2Seq": paired_stats(np.mean(ag_m[0], axis=0), np.mean(sq_m[0], axis=0))["p_wilcoxon"],
        }
        out["sensitivity_w_wsn"][str(int(w))] = entry
        print(
            f"w_wsn={int(w):3d}: AG={entry['AeroGraph']['E_tot_kJ_mean']:.2f}+/-{entry['AeroGraph']['E_tot_kJ_std']:.2f} | "
            f"Seq2Seq={entry['Seq2Seq-RL']['E_tot_kJ_mean']:.2f} | "
            f"ACO={entry['ACO-Joint']['E_tot_kJ_mean']:.2f} | "
            f"Greedy={entry['Greedy+2opt']['E_tot_kJ_mean']:.2f} | "
            f"p_ACO={entry['p_vs_ACO']:.2e}, p_Seq={entry['p_vs_Seq2Seq']:.2e}"
        )

    # 3. Sensitivity to G2G communication radius R_g2g at N=100 (zero-shot)
    print("\n=== [3/3] Sensitivity to R_g2g (N=100, Zero-Shot) ===")
    for r in [180.0, 220.0, 260.0]:
        cfg_r = EnvConfig(g2g_range=r)
        env_r = UAVWSNEnv(cfg_r)
        ag_m = eval_models_per_instance(ag_models, insts_100, env_r, dev)
        sq_m = eval_models_per_instance(sq_models, insts_100, env_r, dev)
        gr_m = eval_baseline_per_instance("greedy_tsp", insts_100, env_r)
        ac_m = eval_baseline_per_instance("aco_joint", insts_100, env_r)
        entry = {
            "AeroGraph": summarize(*ag_m),
            "Seq2Seq-RL": summarize(*sq_m),
            "ACO-Joint": summarize(*ac_m),
            "Greedy+2opt": summarize(*gr_m),
            "p_vs_ACO": paired_stats(np.mean(ag_m[0], axis=0), np.mean(ac_m[0], axis=0))["p_wilcoxon"],
            "p_vs_Seq2Seq": paired_stats(np.mean(ag_m[0], axis=0), np.mean(sq_m[0], axis=0))["p_wilcoxon"],
        }
        out["sensitivity_R_g2g"][str(int(r))] = entry
        print(
            f"R_g2g={int(r):3d}m: AG={entry['AeroGraph']['E_tot_kJ_mean']:.2f}+/-{entry['AeroGraph']['E_tot_kJ_std']:.2f} "
            f"(K={entry['AeroGraph']['K_ch_mean']:.1f}, CR={entry['AeroGraph']['CR_pct']:.1f}%) | "
            f"Seq2Seq={entry['Seq2Seq-RL']['E_tot_kJ_mean']:.2f} | "
            f"ACO={entry['ACO-Joint']['E_tot_kJ_mean']:.2f} | "
            f"Greedy={entry['Greedy+2opt']['E_tot_kJ_mean']:.2f} | "
            f"p_ACO={entry['p_vs_ACO']:.2e}, p_Seq={entry['p_vs_Seq2Seq']:.2e}"
        )

    out_path = os.path.join(ROOT, "results", "reviewer_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
