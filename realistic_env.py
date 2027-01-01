"""Realistic Deployment Extensions for WASA 2027 v5 (Zero-Retrain):
  Extension A: Al-Hourani et al. (IEEE WCL 2014) Urban Probabilistic LoS/NLoS A2G Channel
               + 3 Cylindrical No-Fly-Zone (NFZ) Obstacles with additive single-circle detour estimates.
  Extension B: Cooperative Multi-UAV Extension (M in {2, 3, 4} UAVs) via Balanced Angular
               Demand Partitioning + independent per-UAV planning.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from env import EnvConfig, Instance, UAVWSNEnv


@dataclass
class RealisticChannelNFZConfig:
    # Al-Hourani et al. (IEEE WCL 2014) Urban environment parameters
    a_urban: float = 9.61
    b_urban: float = 0.16
    eta_los_db: float = 1.0
    eta_nlos_db: float = 20.0
    sigma_shadow_db: float = 4.0
    fc_hz: float = 2.4e9
    bandwidth_hz: float = 1.0e6
    tx_power_dbm: float = 10.0      # 10 mW sensor uplink TX
    noise_floor_dbm: float = -100.0 # thermal noise + urban interference margin
    # Cylindrical No-Fly Zones (NFZ)
    n_nfz: int = 3
    r_nfz: float = 90.0             # meters
    nfz_buffer: float = 2.0         # clearance buffer (m)


def _segment_circle_detour(p1: np.ndarray, p2: np.ndarray, center: np.ndarray, radius: float) -> float:
    """Exact shortest tangent-arc length from p1 to p2 avoiding circle (center, radius).
    Assumes p1 and p2 are outside (or on boundary of) the circle.
    Returns exact obstacle-free path length >= ||p2 - p1||.
    """
    d_vec = p2 - p1
    seg_len = float(np.linalg.norm(d_vec))
    if seg_len <= 1e-9:
        return 0.0

    # Closest point on segment p1->p2 to circle center
    f = p1 - center
    t = -float(np.dot(f, d_vec)) / (seg_len * seg_len)
    t_clamped = max(0.0, min(1.0, t))
    closest = p1 + t_clamped * d_vec
    dist_min = float(np.linalg.norm(closest - center))
    if dist_min >= radius - 1e-6:
        return seg_len

    # Segment strictly penetrates the NFZ circle -> exact shortest tangent-arc detour
    d1 = max(float(np.linalg.norm(p1 - center)), radius + 1e-6)
    d2 = max(float(np.linalg.norm(p2 - center)), radius + 1e-6)
    l1 = math.sqrt(max(0.0, d1 * d1 - radius * radius))
    l2 = math.sqrt(max(0.0, d2 * d2 - radius * radius))
    alpha1 = math.acos(min(1.0, max(-1.0, radius / d1)))
    alpha2 = math.acos(min(1.0, max(-1.0, radius / d2)))
    cos_phi = float(np.dot(p1 - center, p2 - center)) / (d1 * d2)
    phi = math.acos(min(1.0, max(-1.0, cos_phi)))
    arc_angle = max(0.0, phi - alpha1 - alpha2)
    return float(l1 + l2 + radius * arc_angle)


def make_nfz_and_channel(
    inst: Instance,
    cfg: EnvConfig,
    rcfg: RealisticChannelNFZConfig,
    seed: int,
) -> dict:
    """Deterministic per-instance NFZ centers, urban hovering standoffs, and log-normal shadowing."""
    rng = np.random.default_rng(seed)
    n = len(inst.pos)

    # Place n_nfz non-overlapping circular NFZs in [220, 780]^2 avoiding depot (0, 0)
    centers = []
    min_sep = 2.35 * rcfg.r_nfz
    for _ in range(500):
        if len(centers) >= rcfg.n_nfz:
            break
        cand = rng.uniform(0.22 * cfg.area, 0.78 * cfg.area, size=2)
        if float(np.linalg.norm(cand - inst.depot)) < rcfg.r_nfz + 140.0:
            continue
        if all(float(np.linalg.norm(cand - c)) >= min_sep for c in centers):
            centers.append(cand)
    nfz_centers = np.array(centers, dtype=np.float64)  # (M_nfz, 2)

    # Per-node urban horizontal hovering standoff (building/street-canyon setback) in [20, 100] m
    urban_standoff = rng.uniform(20.0, 100.0, size=n)

    # Project any CH hover point inside an NFZ out to the NFZ boundary (+ buffer)
    hover_pos = inst.pos.copy()
    r_eff = rcfg.r_nfz + rcfg.nfz_buffer
    eff_standoff = urban_standoff.copy()
    for i in range(n):
        for c_nfz in nfz_centers:
            vec = hover_pos[i] - c_nfz
            dist = float(np.linalg.norm(vec))
            if dist < r_eff:
                unit = vec / max(dist, 1e-6) if dist > 1e-6 else np.array([1.0, 0.0])
                hover_pos[i] = c_nfz + unit * r_eff
                # Actual horizontal distance from projected hover point to ground sensor
                eff_standoff[i] = max(eff_standoff[i], float(np.linalg.norm(hover_pos[i] - inst.pos[i])))

    # Al-Hourani et al. (IEEE WCL 2014) Urban LoS/NLoS A2G channel rates per node
    h = cfg.height
    d_3d = np.sqrt(h * h + eff_standoff * eff_standoff)
    theta_deg = np.degrees(np.arctan2(h, np.maximum(eff_standoff, 1e-3)))
    p_los = 1.0 / (1.0 + rcfg.a_urban * np.exp(-rcfg.b_urban * (theta_deg - rcfg.a_urban)))
    c_light = 299792458.0
    fspl_db = 20.0 * np.log10(4.0 * math.pi * rcfg.fc_hz * d_3d / c_light)
    shadow_db = rng.normal(0.0, rcfg.sigma_shadow_db, size=n)
    pl_db = fspl_db + p_los * rcfg.eta_los_db + (1.0 - p_los) * rcfg.eta_nlos_db + shadow_db
    snr_db = rcfg.tx_power_dbm - rcfg.noise_floor_dbm - pl_db
    snr_lin = np.power(10.0, np.clip(snr_db, -10.0, 50.0) / 10.0)
    a2g_rate_bps = rcfg.bandwidth_hz * np.log2(1.0 + snr_lin)

    return {
        "nfz_centers": nfz_centers,
        "r_nfz": rcfg.r_nfz,
        "r_eff": r_eff,
        "hover_pos": hover_pos,
        "eff_standoff": eff_standoff,
        "theta_deg": theta_deg,
        "p_los": p_los,
        "a2g_rate_bps": a2g_rate_bps,
    }


class RealisticUAVWSNEnv(UAVWSNEnv):
    """UAV-WSN evaluator with Al-Hourani Urban LoS/NLoS A2G channel & Cylindrical NFZ detours."""

    def __init__(self, cfg: EnvConfig, rcfg: RealisticChannelNFZConfig, scene: dict):
        super().__init__(cfg)
        self.rcfg = rcfg
        self.scene = scene

    def _nfz_leg_length(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """Add single-disk excess lengths, a cost proxy for multiple obstacles.

        This estimator does not construct or certify a collision-free path.
        """
        base_len = float(np.linalg.norm(p2 - p1))
        if base_len <= 1e-9:
            return 0.0
        extra = 0.0
        r_eff = float(self.scene["r_eff"])
        for c_nfz in self.scene["nfz_centers"]:
            det = _segment_circle_detour(p1, p2, c_nfz, r_eff)
            if det > base_len + 1e-9:
                extra += det - base_len
        return base_len + extra

    def evaluate(
        self,
        inst: Instance,
        ch_order: list[int],
        start_pos: np.ndarray | None = None,
        return_to_depot: bool = True,
        active_mask: np.ndarray | None = None,
    ) -> dict:
        c = self.cfg
        n = len(inst.pos)
        alive = inst.alive if active_mask is None else (inst.alive & active_mask)
        alive_idx = np.where(alive)[0]
        n_alive = len(alive_idx)

        seen = set()
        clean_order = []
        for idx in ch_order:
            if 0 <= idx < n and alive[idx] and idx not in seen:
                seen.add(idx)
                clean_order.append(int(idx))

        ch_arr = np.array(clean_order, dtype=np.int64)
        per_node_e = np.zeros(n, dtype=np.float64)
        ch_load = np.zeros(len(ch_arr), dtype=np.float64)
        collected_nodes = 0

        if len(ch_arr) > 0 and n_alive > 0:
            d_all = np.linalg.norm(inst.pos[alive_idx][:, None, :] - inst.pos[ch_arr][None, :, :], axis=-1)
            nearest_k = np.argmin(d_all, axis=1)
            nearest_d = d_all[np.arange(n_alive), nearest_k]
            in_range = nearest_d <= c.g2g_range + 1e-9

            is_ch_flag = np.isin(alive_idx, ch_arr)
            covered = in_range | is_ch_flag
            collected_nodes = int(covered.sum())

            mem_mask = covered & (~is_ch_flag)
            if mem_mask.any():
                mem_nodes = alive_idx[mem_mask]
                mem_k = nearest_k[mem_mask]
                mem_d = nearest_d[mem_mask]
                mem_bits = inst.data[mem_nodes]
                e_tx_mem = mem_bits * (c.e_tx_circuit + c.e_amp_g2g * (mem_d ** 2))
                per_node_e[mem_nodes] += e_tx_mem
                np.add.at(ch_load, mem_k, mem_bits)
                np.add.at(per_node_e, ch_arr[mem_k], mem_bits * c.e_rx_circuit)

            ch_load += inst.data[ch_arr]
            # Realistic 3D distance for A2G TX amplifier
            standoff_ch = self.scene["eff_standoff"][ch_arr]
            d3d_sq = c.height ** 2 + standoff_ch ** 2
            per_node_e[ch_arr] += ch_load * (c.e_tx_circuit + c.e_amp_a2g * d3d_sq)

        # Estimate leg costs between projected hover positions
        origin = inst.depot if start_pos is None else start_pos
        hover_pos = self.scene["hover_pos"]
        euclid_len = 0.0
        nfz_len = 0.0
        if len(ch_arr) > 0:
            pts = np.vstack([origin[None, :], hover_pos[ch_arr]])
            if return_to_depot:
                pts = np.vstack([pts, inst.depot[None, :]])
            for k_leg in range(len(pts) - 1):
                euclid_len += float(np.linalg.norm(pts[k_leg + 1] - pts[k_leg]))
                nfz_len += self._nfz_leg_length(pts[k_leg], pts[k_leg + 1])
        elif return_to_depot:
            euclid_len = float(np.linalg.norm(inst.depot - origin))
            nfz_len = self._nfz_leg_length(origin, inst.depot)

        # Per-CH Urban LoS/NLoS Shannon uplink rate -> exact hovering time
        if len(ch_arr) > 0:
            ch_rates = self.scene["a2g_rate_bps"][ch_arr]
            hover_time = float(np.sum(ch_load / ch_rates))
            mean_rate_mbps = float(np.mean(ch_rates) / 1e6)
        else:
            hover_time = 0.0
            mean_rate_mbps = 0.0

        flight_time = nfz_len / c.speed
        uav_energy = c.p_fly * flight_time + c.p_hover * hover_time
        completion_time = flight_time + hover_time
        collection_ratio = collected_nodes / max(1, n_alive)

        raw_wsn_energy = float(per_node_e.sum())
        bal_wsn_energy = float(np.sum(per_node_e / np.maximum(inst.res_energy, 1e-6)))
        weighted_energy = uav_energy + c.w_wsn * bal_wsn_energy

        if n_alive > 0:
            drain_ratios = per_node_e[alive_idx] / np.maximum(inst.energy[alive_idx], 1e-9)
            max_drain_ratio = float(drain_ratios.max())
        else:
            max_drain_ratio = 0.0

        return {
            "n_alive": int(n_alive),
            "n_ch": int(len(clean_order)),
            "collection_ratio": float(collection_ratio),
            "raw_wsn_energy_J": raw_wsn_energy,
            "node_energy_J": bal_wsn_energy,
            "uav_energy_J": float(uav_energy),
            "weighted_energy_J": float(weighted_energy),
            "total_energy_J": float(weighted_energy),
            "max_drain_ratio": max_drain_ratio,
            "completion_time_s": float(completion_time),
            "route_length_m": float(nfz_len),
            "detour_m": float(max(0.0, nfz_len - euclid_len)),
            "hover_time_s": float(hover_time),
            "mean_a2g_rate_mbps": mean_rate_mbps,
        }


def partition_multi_uav(inst: Instance, m_uavs: int) -> list[Instance]:
    """Balanced angular demand-equalized graph partitioning into M sub-instances.
    Each UAV departs from and returns to the shared depot x_0.
    """
    alive_idx = np.where(inst.alive)[0]
    if len(alive_idx) == 0 or m_uavs <= 1:
        return [inst]

    # Sort alive sensors by polar angle around depot
    rel = inst.pos[alive_idx] - inst.depot[None, :]
    angles = np.arctan2(rel[:, 1], rel[:, 0])
    order = alive_idx[np.argsort(angles)]

    # Split into M contiguous angular sectors equalized by traffic demand sum(B_i)
    demands = inst.data[order]
    cum = np.cumsum(demands)
    total_d = float(cum[-1])
    sub_instances: list[Instance] = []
    start = 0
    for u in range(m_uavs):
        if u == m_uavs - 1:
            end = len(order)
        else:
            target = total_d * (u + 1) / m_uavs
            end = int(np.searchsorted(cum, target))
            end = max(start + 1, min(end, len(order) - (m_uavs - 1 - u)))
        sub_ids = order[start:end]
        sub_instances.append(
            Instance(
                pos=inst.pos[sub_ids].copy(),
                alive=np.ones(len(sub_ids), dtype=bool),
                data=inst.data[sub_ids].copy(),
                res_energy=inst.res_energy[sub_ids].copy(),
                energy=inst.energy[sub_ids].copy(),
                depot=inst.depot.copy(),
            )
        )
        start = end
    return sub_instances
