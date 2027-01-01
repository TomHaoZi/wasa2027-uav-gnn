"""UAV-assisted WSN simulation environment for joint clustering and trajectory optimization (v3).

Physical model:
  - N ground sensor nodes deployed in an L x L square area (uniform or Gaussian-mixture clustered).
  - Each sensor has heterogeneous traffic demand B_i ~ U[1.0, 3.0] Mbits and normalized
    residual battery E_i^res ~ U[0.4, 1.0] (out of E_0 = 100 J by default, 50 J in lifetime trials).
  - A fraction fail_ratio of nodes may be inactive (failed), either pre-mission or mid-mission.
  - Selected cluster heads (CHs) collect data from alive cluster members within g2g_range
    over ground-to-ground (G2G) links, then upload aggregated data to a hovering UAV over
    an air-to-ground (A2G) link.
  - Rotary-wing UAV propulsion power follows Zeng, Xu & Zhang (IEEE TWC 2019):
      P(v) = P0 * (1 + 3*v^2 / U_tip^2)
             + Pi * (sqrt(1 + v^4 / (4*v0^4)) - v^2 / (2*v0^2))^(1/2)
             + 0.5 * d0 * rho * s * A * v^3

Objective:
  - Lifetime-aware (energy-balanced) weighted system energy:
      E_total = E_uav + w_wsn * E_wsn_bal,
    where E_uav is UAV propulsion + hovering energy (Joules),
    E_wsn_bal = sum_{i alive} e_i / E_i^res penalizes draining low-battery sensors as CHs,
    and w_wsn balances sensor battery lifetime against UAV propulsion energy.
  - Raw E_uav (J), raw E_wsn (J), balanced E_wsn_bal (J-eq), max node battery drain ratio,
    completion time (s), route length (m), number of CHs, and collection ratio are all tracked.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np


def rotary_wing_power(
    v: float,
    p0: float = 79.86,
    pi: float = 88.63,
    u_tip: float = 120.0,
    v0: float = 4.03,
    d0: float = 0.6,
    rho: float = 1.225,
    s: float = 0.05,
    rotor_area: float = 0.503,
) -> float:
    """Rotary-wing UAV propulsion power P(v) in Watts (Zeng, Xu & Zhang, IEEE TWC 2019)."""
    blade_profile = p0 * (1.0 + 3.0 * (v ** 2) / (u_tip ** 2))
    v2_term = (v ** 2) / (2.0 * (v0 ** 2))
    induced = pi * math.sqrt(max(0.0, math.sqrt(1.0 + v2_term ** 2) - v2_term))
    parasite = 0.5 * d0 * rho * s * rotor_area * (v ** 3)
    return float(blade_profile + induced + parasite)


@dataclass
class EnvConfig:
    area: float = 1000.0            # square side length (m)
    height: float = 100.0           # UAV altitude (m)
    speed: float = 15.0             # UAV cruise speed (m/s)
    g2g_range: float = 220.0        # max member -> CH communication range (m)
    a2g_rate_ref: float = 5e6       # A2G data rate when hovering directly above CH (bits/s)
    # Sensor energy model (first-order radio model)
    e_tx_circuit: float = 50e-9     # J/bit electronics
    e_rx_circuit: float = 50e-9     # J/bit CH reception electronics
    e_amp_g2g: float = 100e-12      # J/bit/m^2 G2G amplifier
    e_amp_a2g: float = 1e-13        # J/bit/m^2 A2G amplifier (LoS)
    # Zeng, Xu & Zhang (IEEE TWC 2019) rotary-wing UAV parameters
    p0_blade: float = 79.86         # W, blade profile power in hover
    pi_induced: float = 88.63       # W, induced power in hover
    u_tip: float = 120.0            # m/s, rotor blade tip speed
    v0_hover: float = 4.03          # m/s, mean rotor induced velocity in hover
    d0_drag: float = 0.6            # fuselage drag ratio
    rho_air: float = 1.225          # kg/m^3, air density
    s_solidity: float = 0.05        # rotor solidity
    a_rotor: float = 0.503          # m^2, rotor disc area
    # Derived UAV powers (computed in __post_init__)
    p_fly: float = 0.0              # W, cruising propulsion power P(speed)
    p_hover: float = 0.0            # W, hovering power P(0)
    # Heterogeneous traffic & residual battery
    data_min_bits: float = 1.0e6    # 1.0 Mbits
    data_max_bits: float = 3.0e6    # 3.0 Mbits (mean 2.0 Mbits)
    res_energy_min: float = 0.4     # normalized residual battery min
    res_energy_max: float = 1.0     # normalized residual battery max
    node_energy: float = 100.0      # J, full sensor battery capacity E_0
    w_wsn: float = 100.0            # weight on energy-balanced WSN cost (J-eq)
    # Deployment
    layout: str = "uniform"         # "uniform" or "clustered"
    fail_ratio: float = 0.0         # fraction of failed nodes in [0, 1)

    def __post_init__(self):
        self.p_hover = rotary_wing_power(
            0.0, self.p0_blade, self.pi_induced, self.u_tip,
            self.v0_hover, self.d0_drag, self.rho_air, self.s_solidity, self.a_rotor,
        )
        self.p_fly = rotary_wing_power(
            self.speed, self.p0_blade, self.pi_induced, self.u_tip,
            self.v0_hover, self.d0_drag, self.rho_air, self.s_solidity, self.a_rotor,
        )


@dataclass
class Instance:
    pos: np.ndarray                 # (N, 2) sensor coordinates in metres
    alive: np.ndarray               # (N,) bool
    data: np.ndarray                # (N,) bits per node in [data_min_bits, data_max_bits]
    res_energy: np.ndarray          # (N,) normalized residual battery in [0.4, 1.0]
    energy: np.ndarray              # (N,) physical residual battery in Joules (node_energy * res_energy)
    depot: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))


def make_instance(
    n: int,
    cfg: EnvConfig,
    seed: int | None = None,
    layout: str | None = None,
    fail_ratio: float | None = None,
) -> Instance:
    rng = np.random.default_rng(seed)
    use_layout = layout if layout is not None else cfg.layout
    use_fail = fail_ratio if fail_ratio is not None else cfg.fail_ratio

    if use_layout == "clustered":
        k = max(3, min(8, int(round(np.sqrt(n) * 0.7))))
        centers = rng.uniform(0.12, 0.88, size=(k, 2)) * cfg.area
        weights = rng.dirichlet(np.ones(k) * 1.5)
        which = rng.choice(k, size=n, p=weights)
        pos = centers[which] + rng.normal(0.0, 0.065 * cfg.area, size=(n, 2))
        pos = np.clip(pos, 10.0, cfg.area - 10.0)
    else:
        pos = rng.uniform(10.0, cfg.area - 10.0, size=(n, 2))

    alive = np.ones(n, dtype=bool)
    if use_fail > 0.0:
        n_fail = int(round(use_fail * n))
        n_fail = min(n_fail, max(0, n - 1))
        if n_fail > 0:
            alive[rng.choice(n, size=n_fail, replace=False)] = False

    data = rng.uniform(cfg.data_min_bits, cfg.data_max_bits, size=n).astype(np.float64)
    res_energy = rng.uniform(cfg.res_energy_min, cfg.res_energy_max, size=n).astype(np.float64)
    energy = res_energy * cfg.node_energy
    depot = np.array([0.0, 0.0], dtype=np.float64)
    return Instance(pos=pos, alive=alive, data=data, res_energy=res_energy, energy=energy, depot=depot)


def make_test_suite(
    n: int,
    cfg: EnvConfig,
    num_instances: int = 50,
    seed0: int = 10000,
    layout: str = "uniform",
    fail_ratio: float = 0.0,
) -> list[Instance]:
    return [
        make_instance(n, cfg, seed=seed0 + i, layout=layout, fail_ratio=fail_ratio)
        for i in range(num_instances)
    ]


class UAVWSNEnv:
    """Vectorized evaluator for any CH visiting order on an Instance."""

    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()

    def assign_clusters(self, inst: Instance, ch_ids: list[int]):
        """Assign each alive sensor to its nearest selected CH within g2g_range."""
        n = len(inst.pos)
        alive_idx = np.where(inst.alive)[0]
        ch_arr = np.array([i for i in ch_ids if inst.alive[i]], dtype=int)
        assign = np.full(n, -1, dtype=int)
        feasible = np.zeros(n, dtype=bool)
        if len(ch_arr) == 0 or len(alive_idx) == 0:
            return assign, feasible
        d = np.linalg.norm(
            inst.pos[alive_idx][:, None, :] - inst.pos[ch_arr][None, :, :],
            axis=-1,
        )
        nearest = d.argmin(axis=1)
        min_d = d[np.arange(len(alive_idx)), nearest]
        assign[alive_idx] = ch_arr[nearest]
        feasible[alive_idx] = min_d <= self.cfg.g2g_range + 1e-9
        return assign, feasible

    def evaluate(
        self,
        inst: Instance,
        order: list[int],
        start_pos: np.ndarray | None = None,
        return_to_depot: bool = True,
        active_mask: np.ndarray | None = None,
    ) -> dict:
        """Evaluate an ordered list of visited CH indices (start_pos -> order -> depot).

        Supports partial/mid-mission evaluation via start_pos and active_mask.
        """
        c = self.cfg
        n = len(inst.pos)
        alive_mask = inst.alive if active_mask is None else (inst.alive & active_mask)

        # Deduplicate while preserving order and keeping only alive nodes
        seen = set()
        clean_order = []
        for ch in order:
            ch = int(ch)
            if 0 <= ch < n and inst.alive[ch] and ch not in seen:
                seen.add(ch)
                clean_order.append(ch)

        alive_idx = np.where(alive_mask)[0]
        n_alive = len(alive_idx)
        ch_arr = np.array(clean_order, dtype=int)

        per_node_e = np.zeros(n, dtype=np.float64)
        ch_load = np.zeros(len(ch_arr), dtype=np.float64)
        collected_nodes = 0

        if len(ch_arr) > 0 and n_alive > 0:
            d = np.linalg.norm(
                inst.pos[alive_idx][:, None, :] - inst.pos[ch_arr][None, :, :],
                axis=-1,
            )  # (n_alive, n_ch)
            nearest_k = d.argmin(axis=1)
            min_d = d[np.arange(n_alive), nearest_k]
            feas = min_d <= c.g2g_range + 1e-9

            feas_alive = alive_idx[feas]
            feas_k = nearest_k[feas]
            feas_ch = ch_arr[feas_k]
            feas_d = min_d[feas]
            feas_bits = inst.data[feas_alive]
            collected_nodes = int(len(feas_alive))

            # Members (non-CH) G2G TX + CH G2G RX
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

            # Aggregated load per CH
            np.add.at(ch_load, feas_k, feas_bits)

            # CH A2G TX energy
            a2g_factor = c.e_tx_circuit + c.e_amp_a2g * (c.height ** 2)
            per_node_e[ch_arr] += ch_load * a2g_factor

        # UAV route: start_pos -> CHs in order -> depot
        origin = inst.depot if start_pos is None else start_pos
        if len(ch_arr) > 0:
            pts = np.vstack([origin[None, :], inst.pos[ch_arr]])
            if return_to_depot:
                pts = np.vstack([pts, inst.depot[None, :]])
            diffs = pts[1:] - pts[:-1]
            route_length = float(np.linalg.norm(diffs, axis=-1).sum())
        else:
            route_length = float(np.linalg.norm(inst.depot - origin)) if return_to_depot else 0.0

        hover_time = float(ch_load.sum() / c.a2g_rate_ref) if len(ch_arr) > 0 else 0.0
        flight_time = route_length / c.speed
        uav_energy = c.p_fly * flight_time + c.p_hover * hover_time
        completion_time = flight_time + hover_time
        collection_ratio = collected_nodes / max(1, n_alive)

        raw_wsn_energy = float(per_node_e.sum())
        # Lifetime-aware (energy-balanced) WSN cost: weight each node's energy by 1 / E_i^res
        bal_wsn_energy = float(np.sum(per_node_e / np.maximum(inst.res_energy, 1e-6)))
        weighted_energy = uav_energy + c.w_wsn * bal_wsn_energy

        # Max single-node battery drain fraction e_i / (E_0 * E_i^res)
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
            "node_energy_J": bal_wsn_energy,       # energy-balanced WSN cost (J-eq)
            "uav_energy_J": float(uav_energy),
            "weighted_energy_J": float(weighted_energy),
            "total_energy_J": float(weighted_energy),
            "max_drain_ratio": max_drain_ratio,
            "completion_time_s": float(completion_time),
            "route_length_m": float(route_length),
        }
