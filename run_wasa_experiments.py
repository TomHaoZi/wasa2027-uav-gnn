"""Novel WASA 2027 experiments using real trained 3-seed v3 checkpoints (zero retraining).

Experiments:
  A. Zero-Retrain Test-Time Scaling (AeroGraph-S_K and AeroGraph-S_K+2opt, K in {1, 4, 8, 16})
     - N=30 Optimality Gap vs Offline-ILS (50 instances, 3 seeds)
     - Uniform Zero-Shot Scaling N in {50, 100, 200, 300, 500} (3 seeds)
     - Clustered Hotspots N in {50, 100, 200} (3 seeds)
  B. Multi-Round Network Lifetime Simulation at N=100 (20 topologies x 40 rounds, 3 seeds)
     - Exact per-round G2G/A2G battery deduction from E_i^(0) ~ U[20, 50] J (E_0 = 50 J)
     - FND, 10%-Dead, 25%-Dead, survival curves, distinct CH count & CH rotation entropy
  C. Zero-Shot Environmental & Traffic Shift at N=100 (50 instances, 3 seeds)
     - Steady aerodynamic wind perturbation v_w in {0, 4, 8} m/s via Zeng et al. P(||v_air||)
     - Heavy-tail bursty sensor traffic (bimodal/Zipf-like [0.5, 6.0] Mbits vs training [1.0, 3.0])
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from baselines import aco_joint, greedy_tsp, kmeans_repair_tsp, polish_two_opt
from env import EnvConfig, Instance, UAVWSNEnv, make_test_suite, rotary_wing_power
from model import AeroGraphPolicy, Seq2SeqPointerPolicy, build_dynamic_features, collate_instances
from run_experiments import paired_stats

SEEDS = [0, 1, 2]
ROOT = Path("/workspace/wasa2027-uav-gnn")
CKPT_DIR = ROOT / "results" / "checkpoints_v3"
OUT_PATH = ROOT / "results" / "wasa_extra.json"


def load_aerograph(seed: int, device: torch.device) -> AeroGraphPolicy:
    m = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True).to(device)
    state = torch.load(CKPT_DIR / f"AeroGraph_seed{seed}.pt", map_location=device, weights_only=True)
    m.load_state_dict(state)
    m.eval()
    return m


def load_seq2seq(seed: int, device: torch.device) -> Seq2SeqPointerPolicy:
    m = Seq2SeqPointerPolicy(dim=64, layers=2, heads=4).to(device)
    state = torch.load(CKPT_DIR / f"Seq2Seq-RL_seed{seed}.pt", map_location=device, weights_only=True)
    m.load_state_dict(state)
    m.eval()
    return m


@torch.no_grad()
def rollout_tts_single(
    model: AeroGraphPolicy,
    inst: Instance,
    cfg: EnvConfig,
    env: UAVWSNEnv,
    k: int,
    tau: float = 0.75,
    device: torch.device = torch.device("cpu"),
    rng_seed: int = 0,
) -> tuple[list[int], dict, list[int], dict, float, float]:
    """Run K-sample Test-Time Scaling (1 greedy + K-1 temperature-sampled) in one parallel batch.

    Returns:
      best_raw_order, best_raw_m, best_2opt_order, best_2opt_m, raw_ms, two_opt_ms
    """
    t0 = time.perf_counter()
    # Repeat the single instance K times into a batched tensor of size K
    batch = collate_instances([inst] * k, cfg, device)
    pos = batch["pos"]
    alive = batch["alive"]
    depot = batch["depot"]
    cov_mat = batch["cov_mat"]
    edge_w = batch["edge_w"]
    B, N, _ = pos.shape

    uncovered = alive.clone()
    selected = torch.zeros((B, N), dtype=torch.bool, device=device)
    uav_pos = depot.clone()
    orders: list[list[int]] = [[] for _ in range(B)]

    gen = torch.Generator(device=device)
    gen.manual_seed(rng_seed)

    for _ in range(N):
        done = ~uncovered.any(dim=1)
        if done.all():
            break
        node_feats, uav_feats, a2g_edge, cands = build_dynamic_features(
            batch, cfg, uav_pos, uncovered, selected, use_scale_feats=model.use_scale_feats
        )
        no_cand = ~cands.any(dim=1)
        done = done | no_cand
        safe_cands = cands.clone()
        if done.any():
            safe_cands[done, 0] = True

        logits = model.step_logits(node_feats, uav_feats, a2g_edge, edge_w, uncovered, safe_cands)

        # Trajectory 0 is always deterministic greedy; trajectories 1..K-1 sample at temperature tau
        actions = torch.empty(B, dtype=torch.long, device=device)
        actions[0] = torch.argmax(logits[0])
        if B > 1:
            scaled = logits[1:] / tau
            probs = torch.softmax(scaled, dim=-1)
            sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
            actions[1:] = sampled

        active_idx = torch.where(~done)[0]
        for b in active_idx.tolist():
            a = int(actions[b].item())
            orders[b].append(a)
            selected[b, a] = True
            uncovered[b] = uncovered[b] & (~cov_mat[b, a])
            uav_pos[b] = pos[b, a]

    # Exact physics evaluation of all K candidates
    best_idx = 0
    best_m = env.evaluate(inst, orders[0])
    for b in range(1, B):
        m = env.evaluate(inst, orders[b])
        if m["weighted_energy_J"] < best_m["weighted_energy_J"]:
            best_m = m
            best_idx = b
    best_raw_order = orders[best_idx]
    raw_ms = (time.perf_counter() - t0) * 1000.0

    # Apply <1 ms 2-opt polish to the best candidate
    polished_order, p_ms = polish_two_opt(inst, best_raw_order)
    best_2opt_m = env.evaluate(inst, polished_order)
    # Keep polished only if it does not worsen exact objective
    if best_2opt_m["weighted_energy_J"] > best_m["weighted_energy_J"]:
        polished_order = best_raw_order
        best_2opt_m = best_m
    total_2opt_ms = raw_ms + p_ms
    return best_raw_order, best_m, polished_order, best_2opt_m, raw_ms, total_2opt_ms


def evaluate_with_wind(
    env: UAVWSNEnv,
    inst: Instance,
    order: list[int],
    wind_vec: np.ndarray,
) -> dict:
    """Evaluate exact weighted energy under ambient wind vector v_wind = (wx, wy) m/s.

    To track ground velocity v_gnd = v_cruise * u_hat along each flight segment,
    airspeed is v_air = v_gnd - v_wind; while hovering, ||v_air|| = ||v_wind||.
    Propulsion power follows Zeng, Xu & Zhang (IEEE TWC 2019) P(||v_air||).
    """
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
        u_hat = seg / dist
        v_gnd = c.speed * u_hat
        v_air = v_gnd - wind_vec
        v_air_mag = float(np.linalg.norm(v_air))
        p_seg = rotary_wing_power(
            v_air_mag, c.p0_blade, c.pi_induced, c.u_tip,
            c.v0_hover, c.d0_drag, c.rho_air, c.s_solidity, c.a_rotor,
        )
        flight_e += p_seg * (dist / c.speed)

    # Hovering in wind: ground velocity = 0 -> airspeed = ||wind_vec||
    v_wind_mag = float(np.linalg.norm(wind_vec))
    p_hover_wind = rotary_wing_power(
        v_wind_mag, c.p0_blade, c.pi_induced, c.u_tip,
        c.v0_hover, c.d0_drag, c.rho_air, c.s_solidity, c.a_rotor,
    )
    hover_time = m["completion_time_s"] - (m["route_length_m"] / c.speed)
    hover_e = p_hover_wind * max(0.0, hover_time)
    uav_e_wind = flight_e + hover_e
    weighted_e_wind = uav_e_wind + c.w_wsn * m["node_energy_J"]
    out = dict(m)
    out["uav_energy_J"] = float(uav_e_wind)
    out["weighted_energy_J"] = float(weighted_e_wind)
    out["total_energy_J"] = float(weighted_e_wind)
    return out


def compute_per_node_energy(env: UAVWSNEnv, inst: Instance, order: list[int]) -> tuple[np.ndarray, dict]:
    """Return exact per-node radio energy vector (J) and standard metrics dict."""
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
        d = np.linalg.norm(
            inst.pos[alive_idx][:, None, :] - inst.pos[ch_arr][None, :, :],
            axis=-1,
        )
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


# =============================================================================
# Experiment A: Zero-Retrain Test-Time Scaling (K in {1, 4, 8, 16})
# =============================================================================

def run_exp_a(cfg: EnvConfig, env: UAVWSNEnv, aero_models: dict[int, AeroGraphPolicy], device: torch.device) -> dict:
    print("\n=== Experiment A: Zero-Retrain Test-Time Scaling (K in {1, 4, 8, 16}) ===")
    summary_v3 = json.loads((ROOT / "results" / "summary.json").read_text())
    ils_n30_mean = float(summary_v3["uniform_scaling"]["30"]["Offline-ILS (Ref.)"]["weighted_energy_J"])

    ks = [1, 4, 8, 16]
    results = {"uniform": {}, "clustered": {}, "n30_ils_mean_J": ils_n30_mean}

    # Uniform N in {30, 50, 100, 200, 300, 500}
    for n in [30, 50, 100, 200, 300, 500]:
        num_inst = 50 if n <= 200 else 30
        insts = make_test_suite(n, cfg, num_instances=num_inst, seed0=10000 + n * 100, layout="uniform", fail_ratio=0.0)
        results["uniform"][str(n)] = {}
        k_costs_2opt = {}  # k -> (3, num_inst)

        for k in ks:
            seed_raw_means, seed_2opt_means = [], []
            seed_raw_ms, seed_2opt_ms = [], []
            seed_ch_means, seed_drain_means = [], []
            all_2opt_costs = np.zeros((len(SEEDS), num_inst), dtype=np.float64)

            for s_idx, s in enumerate(SEEDS):
                m_aero = aero_models[s]
                raw_e, opt_e, raw_t, opt_t, n_ch, dr = [], [], [], [], [], []
                for idx, inst in enumerate(insts):
                    _, rm, _, om, rms, oms = rollout_tts_single(
                        m_aero, inst, cfg, env, k=k, tau=0.75, device=device,
                        rng_seed=70000 + s * 10000 + n * 10 + idx,
                    )
                    raw_e.append(rm["weighted_energy_J"])
                    opt_e.append(om["weighted_energy_J"])
                    raw_t.append(rms)
                    opt_t.append(oms)
                    n_ch.append(om["n_ch"])
                    dr.append(om["max_drain_ratio"])
                    all_2opt_costs[s_idx, idx] = om["weighted_energy_J"]

                seed_raw_means.append(float(np.mean(raw_e)))
                seed_2opt_means.append(float(np.mean(opt_e)))
                seed_raw_ms.append(float(np.mean(raw_t)))
                seed_2opt_ms.append(float(np.mean(opt_t)))
                seed_ch_means.append(float(np.mean(n_ch)))
                seed_drain_means.append(float(np.mean(dr)))

            k_costs_2opt[k] = all_2opt_costs
            entry = {
                "raw_energy_mean": float(np.mean(seed_raw_means)),
                "raw_energy_std": float(np.std(seed_raw_means, ddof=1)),
                "opt2_energy_mean": float(np.mean(seed_2opt_means)),
                "opt2_energy_std": float(np.std(seed_2opt_means, ddof=1)),
                "raw_ms": float(np.mean(seed_raw_ms)),
                "opt2_ms": float(np.mean(seed_2opt_ms)),
                "n_ch_mean": float(np.mean(seed_ch_means)),
                "max_drain_mean": float(np.mean(seed_drain_means)),
            }
            if n == 30:
                entry["gap_vs_ils_raw_pct"] = 100.0 * (entry["raw_energy_mean"] - ils_n30_mean) / ils_n30_mean
                entry["gap_vs_ils_2opt_pct"] = 100.0 * (entry["opt2_energy_mean"] - ils_n30_mean) / ils_n30_mean
            results["uniform"][str(n)][f"K{k}"] = entry
            print(
                f"  [Uniform N={n:3d}] K={k:2d}: raw={entry['raw_energy_mean']/1e3:.2f} kJ, "
                f"S{k}+2opt={entry['opt2_energy_mean']/1e3:.2f}±{entry['opt2_energy_std']/1e3:.2f} kJ "
                f"({entry['opt2_ms']:.1f} ms)"
                + (f" [gap vs ILS: +{entry['gap_vs_ils_2opt_pct']:.2f}%]" if n == 30 else "")
            )

        # Paired Wilcoxon: S8+2opt and S16+2opt vs K=1+2opt (averaged over 3 seeds per instance)
        mean_k1 = k_costs_2opt[1].mean(axis=0)
        mean_k8 = k_costs_2opt[8].mean(axis=0)
        mean_k16 = k_costs_2opt[16].mean(axis=0)
        results["uniform"][str(n)]["stats_K8_vs_K1"] = paired_stats(mean_k8, mean_k1)
        results["uniform"][str(n)]["stats_K16_vs_K1"] = paired_stats(mean_k16, mean_k1)

    # Clustered Hotspots N in {50, 100, 200}
    for n in [50, 100, 200]:
        insts = make_test_suite(n, cfg, num_instances=50, seed0=30000 + n * 100, layout="clustered", fail_ratio=0.0)
        results["clustered"][str(n)] = {}
        k_costs_2opt = {}
        for k in [1, 8, 16]:
            seed_2opt_means, seed_2opt_ms = [], []
            all_2opt_costs = np.zeros((len(SEEDS), 50), dtype=np.float64)
            for s_idx, s in enumerate(SEEDS):
                m_aero = aero_models[s]
                opt_e, opt_t = [], []
                for idx, inst in enumerate(insts):
                    _, _, _, om, _, oms = rollout_tts_single(
                        m_aero, inst, cfg, env, k=k, tau=0.75, device=device,
                        rng_seed=80000 + s * 10000 + n * 10 + idx,
                    )
                    opt_e.append(om["weighted_energy_J"])
                    opt_t.append(oms)
                    all_2opt_costs[s_idx, idx] = om["weighted_energy_J"]
                seed_2opt_means.append(float(np.mean(opt_e)))
                seed_2opt_ms.append(float(np.mean(opt_t)))
            k_costs_2opt[k] = all_2opt_costs
            results["clustered"][str(n)][f"K{k}"] = {
                "opt2_energy_mean": float(np.mean(seed_2opt_means)),
                "opt2_energy_std": float(np.std(seed_2opt_means, ddof=1)),
                "opt2_ms": float(np.mean(seed_2opt_ms)),
            }
            print(
                f"  [Clustered N={n:3d}] K={k:2d}: S{k}+2opt={np.mean(seed_2opt_means)/1e3:.2f}"
                f"±{np.std(seed_2opt_means, ddof=1)/1e3:.2f} kJ ({np.mean(seed_2opt_ms):.1f} ms)"
            )
        results["clustered"][str(n)]["stats_K8_vs_K1"] = paired_stats(
            k_costs_2opt[8].mean(axis=0), k_costs_2opt[1].mean(axis=0)
        )
        results["clustered"][str(n)]["stats_K16_vs_K1"] = paired_stats(
            k_costs_2opt[16].mean(axis=0), k_costs_2opt[1].mean(axis=0)
        )
    return results


# =============================================================================
# Experiment B: Multi-Round Network Lifetime Simulation (N=100, 20 topologies)
# =============================================================================

def _simulate_lifetime_method(
    method_name: str,
    base_insts: list[Instance],
    cfg: EnvConfig,
    env: UAVWSNEnv,
    e0_cap: float = 50.0,
    max_rounds: int = 40,
    model=None,
    device: torch.device = torch.device("cpu"),
) -> dict:
    n_topos = len(base_insts)
    n_nodes = len(base_insts[0].pos)
    fnd_list, tnd10_list, tnd25_list = [], [], []
    alive_curves = np.zeros((n_topos, max_rounds + 1), dtype=np.float64)
    distinct_ch_15 = []
    ch_entropy_15 = []
    total_bits_before_fnd = []

    for topo_i, base in enumerate(base_insts):
        # Deep copy mutable state with E_0 = e0_cap (e.g., 50 J), E_i^(0) ~ U[0.4, 1.0] * E_0
        energy = (base.res_energy * e0_cap).copy()
        alive = base.alive.copy()
        alive_curves[topo_i, 0] = 100.0 * alive.mean()

        fnd = max_rounds + 1
        tnd10 = max_rounds + 1
        tnd25 = max_rounds + 1
        ch_counts = np.zeros(n_nodes, dtype=np.float64)
        bits_accum = 0.0

        for r in range(1, max_rounds + 1):
            if not alive.any():
                alive_curves[topo_i, r:] = 0.0
                break
            cur_res = np.clip(energy / e0_cap, 0.05, 1.0)
            cur_inst = Instance(
                pos=base.pos,
                alive=alive.copy(),
                data=base.data,
                res_energy=cur_res,
                energy=energy.copy(),
                depot=base.depot,
            )
            if method_name == "AeroGraph":
                batch = collate_instances([cur_inst], cfg, device)
                with torch.no_grad():
                    orders, _, _ = model.rollout_batch(batch, cfg, greedy=True)
                order = orders[0]
            elif method_name == "Seq2Seq-RL":
                batch = collate_instances([cur_inst], cfg, device)
                with torch.no_grad():
                    orders, _, _ = model.rollout_batch(batch, cfg, greedy=True)
                order = orders[0]
            elif method_name == "K-means-Repair+2opt":
                order = kmeans_repair_tsp(cur_inst, cfg, seed=topo_i * 100 + r)
            elif method_name == "ACO-Joint":
                order = aco_joint(cur_inst, cfg, n_ants=10, n_iters=10, seed=topo_i * 100 + r)
            elif method_name == "Greedy+2opt":
                order = greedy_tsp(cur_inst, cfg)
            else:
                raise ValueError(method_name)

            per_node_e, m = compute_per_node_energy(env, cur_inst, order)
            if r <= 15:
                for ch in order:
                    ch_counts[ch] += 1.0

            if fnd > max_rounds:
                bits_accum += float(cur_inst.data[alive].sum()) / 1e6  # Mbits

            energy = np.maximum(0.0, energy - per_node_e)
            alive = energy > 1e-6
            dead_cnt = int((~alive).sum())
            alive_curves[topo_i, r] = 100.0 * alive.mean()

            if fnd > max_rounds and dead_cnt >= 1:
                fnd = r
            if tnd10 > max_rounds and dead_cnt >= int(round(0.10 * n_nodes)):
                tnd10 = r
            if tnd25 > max_rounds and dead_cnt >= int(round(0.25 * n_nodes)):
                tnd25 = r

        fnd_list.append(fnd)
        tnd10_list.append(tnd10)
        tnd25_list.append(tnd25)
        distinct_ch_15.append(int((ch_counts > 0).sum()))
        total_ch_sel = ch_counts.sum()
        if total_ch_sel > 0:
            p = ch_counts[ch_counts > 0] / total_ch_sel
            ent = float(-np.sum(p * np.log(p)) / math.log(n_nodes))
        else:
            ent = 0.0
        ch_entropy_15.append(ent)
        total_bits_before_fnd.append(bits_accum)

    return {
        "fnd_per_topo": fnd_list,
        "fnd_mean": float(np.mean(fnd_list)),
        "tnd10_mean": float(np.mean(tnd10_list)),
        "tnd25_mean": float(np.mean(tnd25_list)),
        "alive_curve_mean": alive_curves.mean(axis=0).tolist(),
        "alive_curve_std": alive_curves.std(axis=0, ddof=1).tolist(),
        "distinct_ch_15_mean": float(np.mean(distinct_ch_15)),
        "ch_entropy_15_mean": float(np.mean(ch_entropy_15)),
        "bits_before_fnd_mbits_mean": float(np.mean(total_bits_before_fnd)),
    }


def run_exp_b(
    cfg: EnvConfig,
    env: UAVWSNEnv,
    aero_models: dict[int, AeroGraphPolicy],
    seq_models: dict[int, Seq2SeqPointerPolicy],
    device: torch.device,
) -> dict:
    print("\n=== Experiment B: Multi-Round Network Lifetime (N=100, E_0=50 J, 20 topologies x 40 rounds) ===")
    e0_cap = 50.0
    max_rounds = 40
    base_insts = make_test_suite(100, cfg, num_instances=20, seed0=50000, layout="uniform", fail_ratio=0.0)
    out = {"e0_cap_J": e0_cap, "max_rounds": max_rounds, "n_topos": 20, "methods": {}}

    # Neural methods across 3 seeds
    for name, model_dict in [("AeroGraph", aero_models), ("Seq2Seq-RL", seq_models)]:
        seed_res = []
        for s in SEEDS:
            r = _simulate_lifetime_method(name, base_insts, cfg, env, e0_cap, max_rounds, model=model_dict[s], device=device)
            seed_res.append(r)
        fnd_seeds = [r["fnd_mean"] for r in seed_res]
        tnd10_seeds = [r["tnd10_mean"] for r in seed_res]
        tnd25_seeds = [r["tnd25_mean"] for r in seed_res]
        dch_seeds = [r["distinct_ch_15_mean"] for r in seed_res]
        ent_seeds = [r["ch_entropy_15_mean"] for r in seed_res]
        curves = np.array([r["alive_curve_mean"] for r in seed_res])
        fnd_topo_avg = np.mean([r["fnd_per_topo"] for r in seed_res], axis=0)
        out["methods"][name] = {
            "fnd_mean": float(np.mean(fnd_seeds)),
            "fnd_std": float(np.std(fnd_seeds, ddof=1)),
            "tnd10_mean": float(np.mean(tnd10_seeds)),
            "tnd10_std": float(np.std(tnd10_seeds, ddof=1)),
            "tnd25_mean": float(np.mean(tnd25_seeds)),
            "tnd25_std": float(np.std(tnd25_seeds, ddof=1)),
            "distinct_ch_15_mean": float(np.mean(dch_seeds)),
            "ch_entropy_15_mean": float(np.mean(ent_seeds)),
            "alive_curve_mean": curves.mean(axis=0).tolist(),
            "alive_curve_seed_std": curves.std(axis=0, ddof=1).tolist(),
            "fnd_per_topo_avg": fnd_topo_avg.tolist(),
        }
        print(
            f"  {name:20s}: FND={np.mean(fnd_seeds):.2f}±{np.std(fnd_seeds, ddof=1):.2f}, "
            f"TND10={np.mean(tnd10_seeds):.2f}, TND25={np.mean(tnd25_seeds):.2f}, "
            f"DistinctCH@15={np.mean(dch_seeds):.1f}, H_CH={np.mean(ent_seeds):.3f}"
        )

    # Classical / metaheuristic baselines
    for name in ["K-means-Repair+2opt", "ACO-Joint", "Greedy+2opt"]:
        r = _simulate_lifetime_method(name, base_insts, cfg, env, e0_cap, max_rounds)
        out["methods"][name] = {
            "fnd_mean": r["fnd_mean"],
            "fnd_std": 0.0,
            "tnd10_mean": r["tnd10_mean"],
            "tnd10_std": 0.0,
            "tnd25_mean": r["tnd25_mean"],
            "tnd25_std": 0.0,
            "distinct_ch_15_mean": r["distinct_ch_15_mean"],
            "ch_entropy_15_mean": r["ch_entropy_15_mean"],
            "alive_curve_mean": r["alive_curve_mean"],
            "alive_curve_seed_std": [0.0] * (max_rounds + 1),
            "fnd_per_topo_avg": r["fnd_per_topo"],
        }
        print(
            f"  {name:20s}: FND={r['fnd_mean']:.2f}, TND10={r['tnd10_mean']:.2f}, "
            f"TND25={r['tnd25_mean']:.2f}, DistinctCH@15={r['distinct_ch_15_mean']:.1f}, "
            f"H_CH={r['ch_entropy_15_mean']:.3f}"
        )

    # Paired Wilcoxon on FND (higher is better -> pass -fnd so lower is better)
    aero_fnd = -np.array(out["methods"]["AeroGraph"]["fnd_per_topo_avg"])
    out["fnd_significance"] = {}
    for bname in ["Seq2Seq-RL", "K-means-Repair+2opt", "ACO-Joint", "Greedy+2opt"]:
        b_fnd = -np.array(out["methods"][bname]["fnd_per_topo_avg"])
        out["fnd_significance"][bname] = paired_stats(aero_fnd, b_fnd)
    return out


# =============================================================================
# Experiment C: Zero-Shot Wind Perturbation & Heavy-Tail Bursty Traffic (N=100)
# =============================================================================

def run_exp_c(
    cfg: EnvConfig,
    env: UAVWSNEnv,
    aero_models: dict[int, AeroGraphPolicy],
    seq_models: dict[int, Seq2SeqPointerPolicy],
    device: torch.device,
) -> dict:
    print("\n=== Experiment C: Zero-Shot Wind Perturbation & Heavy-Tail Bursty Traffic (N=100, 50 insts) ===")
    base_insts = make_test_suite(100, cfg, num_instances=50, seed0=60000, layout="uniform", fail_ratio=0.0)
    rng_w = np.random.default_rng(60099)
    wind_angles = rng_w.uniform(0.0, 2.0 * math.pi, size=50)

    # Precompute routes once per method (since routes are planned without knowing wind disturbance)
    # Wait: AeroGraph-S8+2opt also plans using nominal model without wind awareness -> pure zero-shot!
    routes = {"AeroGraph": [], "AeroGraph-S8+2opt": [], "Seq2Seq-RL": []}
    for s in SEEDS:
        batch = collate_instances(base_insts, cfg, device)
        with torch.no_grad():
            ag_ord, _, _ = aero_models[s].rollout_batch(batch, cfg, greedy=True)
            sq_ord, _, _ = seq_models[s].rollout_batch(batch, cfg, greedy=True)
        routes["AeroGraph"].append(ag_ord)
        routes["Seq2Seq-RL"].append(sq_ord)
        s8_ords = []
        for idx, inst in enumerate(base_insts):
            _, _, opt_ord, _, _, _ = rollout_tts_single(
                aero_models[s], inst, cfg, env, k=8, tau=0.75, device=device,
                rng_seed=91000 + s * 1000 + idx,
            )
            s8_ords.append(opt_ord)
        routes["AeroGraph-S8+2opt"].append(s8_ords)

    km_ords = [kmeans_repair_tsp(inst, cfg, seed=60000 + i) for i, inst in enumerate(base_insts)]
    aco_ords = [aco_joint(inst, cfg, seed=60000 + i) for i, inst in enumerate(base_insts)]
    gr_ords = [greedy_tsp(inst, cfg) for inst in base_insts]

    wind_res = {}
    for vw in [0.0, 4.0, 8.0]:
        w_key = f"vw_{int(vw)}"
        wind_res[w_key] = {}
        vecs = [np.array([vw * math.cos(a), vw * math.sin(a)]) for a in wind_angles]

        for mname in ["AeroGraph", "AeroGraph-S8+2opt", "Seq2Seq-RL"]:
            seed_means = []
            for s_idx in range(len(SEEDS)):
                vals = [
                    evaluate_with_wind(env, inst, routes[mname][s_idx][i], vecs[i])["weighted_energy_J"]
                    for i, inst in enumerate(base_insts)
                ]
                seed_means.append(float(np.mean(vals)))
            wind_res[w_key][mname] = {
                "mean": float(np.mean(seed_means)),
                "std": float(np.std(seed_means, ddof=1)),
            }

        for mname, ords in [("K-means-Repair+2opt", km_ords), ("ACO-Joint", aco_ords), ("Greedy+2opt", gr_ords)]:
            vals = [evaluate_with_wind(env, inst, ords[i], vecs[i])["weighted_energy_J"] for i, inst in enumerate(base_insts)]
            wind_res[w_key][mname] = {"mean": float(np.mean(vals)), "std": 0.0}

        print(
            f"  [Wind v_w={vw:.0f} m/s] AeroGraph={wind_res[w_key]['AeroGraph']['mean']/1e3:.2f}, "
            f"AeroGraph-S8+2opt={wind_res[w_key]['AeroGraph-S8+2opt']['mean']/1e3:.2f}, "
            f"Seq2Seq={wind_res[w_key]['Seq2Seq-RL']['mean']/1e3:.2f}, "
            f"K-means={wind_res[w_key]['K-means-Repair+2opt']['mean']/1e3:.2f}, "
            f"ACO={wind_res[w_key]['ACO-Joint']['mean']/1e3:.2f}, "
            f"Greedy={wind_res[w_key]['Greedy+2opt']['mean']/1e3:.2f} kJ-eq"
        )

    # Heavy-tail bursty traffic: 20% hotspot nodes in [3.5, 6.0] Mbits, 80% normal in [0.5, 2.0] Mbits
    rng_t = np.random.default_rng(60123)
    bursty_insts = []
    for base in base_insts:
        n = len(base.pos)
        is_hot = rng_t.random(n) < 0.20
        b_data = np.where(
            is_hot,
            rng_t.uniform(3.5e6, 6.0e6, size=n),
            rng_t.uniform(0.5e6, 2.0e6, size=n),
        ).astype(np.float64)
        bursty_insts.append(Instance(
            pos=base.pos, alive=base.alive, data=b_data,
            res_energy=base.res_energy, energy=base.energy, depot=base.depot,
        ))

    bursty_res = {}
    per_inst_costs = {}
    for mname, mdict in [("AeroGraph", aero_models), ("Seq2Seq-RL", seq_models)]:
        seed_means = []
        arr = np.zeros((len(SEEDS), 50), dtype=np.float64)
        for s_idx, s in enumerate(SEEDS):
            batch = collate_instances(bursty_insts, cfg, device)
            with torch.no_grad():
                ords, _, _ = mdict[s].rollout_batch(batch, cfg, greedy=True)
            vals = [env.evaluate(inst, o)["weighted_energy_J"] for inst, o in zip(bursty_insts, ords)]
            arr[s_idx] = vals
            seed_means.append(float(np.mean(vals)))
        per_inst_costs[mname] = arr.mean(axis=0)
        bursty_res[mname] = {"mean": float(np.mean(seed_means)), "std": float(np.std(seed_means, ddof=1))}

    # AeroGraph-S8+2opt on bursty traffic
    s8_seed_means = []
    s8_arr = np.zeros((len(SEEDS), 50), dtype=np.float64)
    for s_idx, s in enumerate(SEEDS):
        vals = []
        for idx, inst in enumerate(bursty_insts):
            _, _, opt_ord, om, _, _ = rollout_tts_single(
                aero_models[s], inst, cfg, env, k=8, tau=0.75, device=device,
                rng_seed=95000 + s * 1000 + idx,
            )
            vals.append(om["weighted_energy_J"])
        s8_arr[s_idx] = vals
        s8_seed_means.append(float(np.mean(vals)))
    per_inst_costs["AeroGraph-S8+2opt"] = s8_arr.mean(axis=0)
    bursty_res["AeroGraph-S8+2opt"] = {"mean": float(np.mean(s8_seed_means)), "std": float(np.std(s8_seed_means, ddof=1))}

    for mname, fn in [
        ("K-means-Repair+2opt", lambda inst, i: kmeans_repair_tsp(inst, cfg, seed=61000 + i)),
        ("ACO-Joint", lambda inst, i: aco_joint(inst, cfg, seed=61000 + i)),
        ("Greedy+2opt", lambda inst, i: greedy_tsp(inst, cfg)),
    ]:
        vals = [env.evaluate(inst, fn(inst, i))["weighted_energy_J"] for i, inst in enumerate(bursty_insts)]
        per_inst_costs[mname] = np.array(vals, dtype=np.float64)
        bursty_res[mname] = {"mean": float(np.mean(vals)), "std": 0.0}

    bursty_sig = {}
    for bname in ["Seq2Seq-RL", "K-means-Repair+2opt", "ACO-Joint", "Greedy+2opt"]:
        bursty_sig[bname] = paired_stats(per_inst_costs["AeroGraph-S8+2opt"], per_inst_costs[bname])

    print(
        f"  [Bursty Traffic 0.5-6.0 Mb] AeroGraph={bursty_res['AeroGraph']['mean']/1e3:.2f}, "
        f"AeroGraph-S8+2opt={bursty_res['AeroGraph-S8+2opt']['mean']/1e3:.2f}, "
        f"Seq2Seq={bursty_res['Seq2Seq-RL']['mean']/1e3:.2f}, "
        f"K-means={bursty_res['K-means-Repair+2opt']['mean']/1e3:.2f}, "
        f"ACO={bursty_res['ACO-Joint']['mean']/1e3:.2f}, "
        f"Greedy={bursty_res['Greedy+2opt']['mean']/1e3:.2f} kJ-eq"
    )
    return {"wind": wind_res, "bursty_traffic": bursty_res, "bursty_sig_S8_vs_baselines": bursty_sig}


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)

    aero_models = {s: load_aerograph(s, device) for s in SEEDS}
    seq_models = {s: load_seq2seq(s, device) for s in SEEDS}

    exp_a = run_exp_a(cfg, env, aero_models, device)
    exp_b = run_exp_b(cfg, env, aero_models, seq_models, device)
    exp_c = run_exp_c(cfg, env, aero_models, seq_models, device)

    payload = {
        "exp_a_tts": exp_a,
        "exp_b_lifetime": exp_b,
        "exp_c_shift": exp_c,
        "elapsed_s": float(time.perf_counter() - t_start),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved all WASA 2027 experimental results to {OUT_PATH} in {payload['elapsed_s']:.1f}s.")


if __name__ == "__main__":
    main()
