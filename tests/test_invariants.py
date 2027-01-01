"""Regression tests for masks, search guarantees, exact costs and scene geometry."""

from __future__ import annotations

import itertools
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import wilcoxon

import jpr
from disk_routes import disk_distances
from env import EnvConfig, UAVWSNEnv, make_instance
from exact_small import exact_cover_tour
from model import AeroGraphPolicy, GATDRLPolicy, Seq2SeqPointerPolicy, collate_instances
from realistic_env import _segment_circle_detour
from run_lifetime_control import RawCost
from run_shifts import shared_replan
from run_wasa_v4_part1 import run_jpr_pipeline as legacy_pipeline
from run_wasa_v4_part2 import compute_per_node_energy
from run_wasa_v5 import paired_wilcoxon


class SolverChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_dp_against_all_ordered_subsets(self):
        cfg = EnvConfig()
        env = UAVWSNEnv(cfg)
        for scenario in ("uniform", "clustered"):
            for failures in (0.0, 0.3):
                inst = make_instance(6, cfg, seed=299, layout=scenario, fail_ratio=failures)
                ids = np.flatnonzero(inst.alive)
                feasible = set()
                cost = np.inf
                for length in range(1, len(ids) + 1):
                    for tour in itertools.permutations(ids, length):
                        m = env.evaluate(inst, tour)
                        if m["collection_ratio"] == 1:
                            cost = min(cost, m["weighted_energy_J"])
                            feasible.add(frozenset(tour))
                actual = exact_cover_tour(inst, cfg)
                self.assertAlmostEqual(cost, actual["optimum_J"], places=7)
                self.assertEqual(len(feasible), actual["feasible_sets"])

    def test_exact_rejects_ambiguous_members(self):
        cfg = EnvConfig()
        inst = make_instance(3, cfg, seed=0)
        inst.pos[1] = inst.pos[0]
        with self.assertRaises(ValueError):
            exact_cover_tour(inst, cfg)

    def test_range_boundary_and_failed_sensors(self):
        cfg = EnvConfig(g2g_range=220.0)
        inst = make_instance(4, cfg, seed=0)
        inst.pos[:] = [[600, 100], [820, 100], [820.000001, 100], [660, 100]]
        inst.alive[3] = False
        batch = collate_instances([inst], cfg, torch.device("cpu"))
        env = UAVWSNEnv(cfg)
        self.assertEqual(batch["cov_mat"][0, 0].tolist(), [True, True, False, False])
        for idx in range(4):
            _, covered = env.assign_clusters(inst, [idx])
            np.testing.assert_array_equal(batch["cov_mat"][0, idx], covered)

    def test_coverage_descent_and_evaluation_cap(self):
        torch.manual_seed(1)
        cfg = EnvConfig()
        for model in (AeroGraphPolicy(), GATDRLPolicy(), Seq2SeqPointerPolicy()):
            model.eval()
            for n, faults in ((1, 0), (18, 0.4), (36, 0)):
                inst = make_instance(n, cfg, seed=5, fail_ratio=faults)
                env = UAVWSNEnv(cfg)
                calls = []
                evaluate = env.evaluate

                def checked(*args, evaluate=evaluate, calls=calls, **kwargs):
                    m = evaluate(*args, **kwargs)
                    self.assertEqual(m["collection_ratio"], 1)
                    calls.append(m["weighted_energy_J"])
                    return m

                with patch.object(env, "evaluate", side_effect=checked):
                    result = jpr.run_jpr_pipeline(
                        model,
                        inst,
                        cfg,
                        env,
                        k=4,
                        max_prune_evals=2,
                        max_merge_evals=3,
                        max_swap_evals=1,
                    )
                self.assertLessEqual(len(calls), 4 + 2 + 3 + 1 + 3)
                self.assertEqual(result["raw_m"]["weighted_energy_J"], min(calls[:4]))
                self.assertLessEqual(result["jpr_m"]["weighted_energy_J"], min(calls[:4]))
                self.assertEqual(len(set(result["jpr_order"])), len(result["jpr_order"]))

    def test_refinement_rejects_invalid_assumptions(self):
        cfg = EnvConfig()
        inst = make_instance(8, cfg, seed=902)
        env = UAVWSNEnv(cfg)
        policy = AeroGraphPolicy()
        for args in ({"k": 0}, {"k": 1.5}, {"k": 2, "temps": ()}, {"k": 2, "temps": (0.0,)}):
            with self.assertRaises(ValueError):
                jpr.run_jpr_pipeline(policy, inst, cfg, env, **args)
        with self.assertRaises(ValueError):
            jpr.run_jpr_pipeline(policy, inst, EnvConfig(g2g_range=50), env)
        for order in ([], [0, 0], [-1], [0, 8]):
            with self.assertRaises(ValueError):
                jpr.physics_guided_prune_swap(inst, order, env)
        with self.assertRaises(ValueError):
            jpr.physics_guided_prune_swap(inst, list(range(8)), env, max_prune_evals=-1)

    def test_v4_skips_prepolish_and_merge(self):
        cfg = EnvConfig()
        inst = make_instance(20, cfg, seed=100)
        env = UAVWSNEnv(cfg)
        model = AeroGraphPolicy().eval()
        with patch.object(
            jpr, "physics_guided_prune_swap", wraps=jpr.physics_guided_prune_swap
        ) as edits:
            result = legacy_pipeline(model, inst, cfg, env, k=1)
        self.assertEqual(edits.call_args.args[1], result["raw_order"])
        self.assertEqual(edits.call_args.kwargs["max_merge_evals"], 0)

    def test_2opt_is_guarded_by_score(self):
        cfg = EnvConfig()
        inst = make_instance(5, cfg, seed=12)
        env = UAVWSNEnv(cfg)
        order = list(range(5))
        metrics = env.evaluate(inst, order)
        worse = dict(metrics, weighted_energy_J=metrics["weighted_energy_J"] + 400)
        with patch.object(env, "evaluate", side_effect=[worse, metrics, worse]):
            r = jpr.refine_candidate(
                inst, env, order, metrics, max_prune_evals=0, max_merge_evals=0, max_swap_evals=0
            )
        self.assertEqual(r["two_opt_order"], order)
        self.assertEqual(r["jpr_order"], order)

    def test_only_g2g_denominator_changes(self):
        cfg = EnvConfig(g2g_range=1e-4)
        inst = make_instance(8, cfg, seed=23)
        batch = collate_instances([inst], cfg, torch.device("cpu"))
        m, s = AeroGraphPolicy(), AeroGraphPolicy(agg="g2g_sum")
        s.load_state_dict(m.state_dict())
        # With isolated nodes G2G messages vanish. UAV and readout pooling
        # must be identical even when there are many uncovered nodes.
        inputs = jpr.build_dynamic_features(
            batch, cfg, batch["depot"], batch["alive"], torch.zeros_like(batch["alive"])
        )
        args = (*inputs[:3], batch["edge_w"], batch["alive"], inputs[-1])
        torch.testing.assert_close(m.step_logits(*args), s.step_logits(*args), atol=0, rtol=0)

    def test_context_changes_only_the_two_readouts(self):
        torch.manual_seed(102)
        cfg = EnvConfig()
        inst = make_instance(11, cfg, seed=310)
        batch = collate_instances([inst], cfg, torch.device("cpu"))
        features = jpr.build_dynamic_features(
            batch, cfg, batch["depot"], batch["alive"], torch.zeros_like(batch["alive"])
        )
        args = (*features[:3], batch["edge_w"], batch["alive"], features[-1])
        m = AeroGraphPolicy()
        ctx = AeroGraphPolicy(agg="context_sum")
        ctx.load_state_dict(m.state_dict())
        captures = []
        for model in (m, ctx):
            out = {}
            handles = [
                model.layers[0].node_norm.register_forward_pre_hook(
                    lambda mod, inp, out=out: out.update(nodes=inp[0].detach())
                ),
                model.layers[0].uav_ctx_lin.register_forward_pre_hook(
                    lambda mod, inp, out=out: out.update(ctx=inp[0].detach())
                ),
                model.layers[-1].node_norm.register_forward_hook(
                    lambda mod, inp, val, out=out: out.update(last=val.detach())
                ),
                model.ptr_q.register_forward_pre_hook(
                    lambda mod, inp, out=out, dim=model.dim: out.update(ptr=inp[0][:, dim:].detach())
                ),
            ]
            try:
                model.step_logits(*args)
            finally:
                for h in handles:
                    h.remove()
            captures.append(out)
        x, y = captures
        torch.testing.assert_close(x["nodes"], y["nodes"], atol=0, rtol=0)
        torch.testing.assert_close(y["ctx"], x["ctx"] * len(inst.pos))
        torch.testing.assert_close(x["ptr"], x["last"].mean(dim=1))
        torch.testing.assert_close(y["ptr"], y["last"].sum(dim=1))
        with self.assertRaises(ValueError):
            AeroGraphPolicy(agg="unrecognized")

    def test_each_site_changes_independently(self):
        from model import POOLING
        from paired_stats import pooling_effects
        from run_paired_ablation import POOLS

        self.assertEqual(set(POOLING), {mode for modes, _ in POOLS.values() for mode in modes})
        self.assertEqual(len(set(POOLING.values())), 8)
        cfg = EnvConfig()
        inst = make_instance(14, cfg, seed=80)
        b = collate_instances([inst], cfg, torch.device("cpu"))
        alive = b["alive"]
        uncovered = alive.clone()
        uncovered[:, :3] = False
        node, uav, edge, mask = jpr.build_dynamic_features(
            b, cfg, b["depot"], uncovered, torch.zeros_like(alive)
        )
        torch.manual_seed(98)
        weights = AeroGraphPolicy().state_dict()
        outcome = {}
        for name, code in POOLING.items():
            policy = AeroGraphPolicy(agg=name)
            policy.load_state_dict(weights)
            # Derive a reference forward pass directly from the three letters.
            h = torch.nn.functional.gelu(policy.node_in(node))
            u = torch.nn.functional.gelu(policy.uav_in(uav))

            def pooled(features, letter):
                rows = features[0, uncovered[0]]
                return (rows.mean(0) if letter == "M" else rows.sum(0))[None, :]

            for layer in policy.layers:
                ground = b["edge_w"].bmm(layer.g2g_lin(h))
                if code[0] == "M":
                    ground = ground / b["edge_w"].sum(-1, keepdim=True).clamp(min=1e-6)
                terms = (
                    layer.self_lin(h)
                    + ground
                    + layer.a2g_uav_lin(u)[:, None]
                    + layer.a2g_edge_lin(edge)
                )
                h = layer.node_norm(h + torch.nn.functional.gelu(terms))
                signal = layer.uav_self_lin(u) + layer.uav_ctx_lin(pooled(h, code[1]))
                u = layer.uav_norm(u + torch.nn.functional.gelu(signal))
            q = policy.ptr_q(torch.cat((u, pooled(h, code[2])), 1))
            expected = policy.clip_logit * torch.tanh(
                (policy.ptr_k(h) * q[:, None]).sum(-1) / math.sqrt(policy.dim)
            )
            actual = policy.step_logits(node, uav, edge, b["edge_w"], uncovered, mask)
            torch.testing.assert_close(actual, expected.masked_fill(~mask, -1e9), atol=1e-5, rtol=1e-5)
            # A known multilinear function checks marginal and conditional effects.
            l, a, p = (int(c == "S") for c in code)
            outcome[code] = l + 2 * a + 3 * p + 4 * l * a + 5 * l * a * p
        effects = pooling_effects(outcome)
        self.assertEqual(effects["local"], 1)
        self.assertEqual(effects["uav"], 2)
        self.assertEqual(effects["pointer"], 3)
        self.assertEqual(effects["all"], 15)
        self.assertEqual(effects["marginal_local"], 4.25)
        self.assertEqual(effects["interaction_local_uav"], 6.5)
        self.assertEqual(effects["interaction_local_uav_pointer"], 5)
        with self.assertRaises(ValueError):
            pooling_effects({"MMM": 0})

    def test_debit_and_weighted_score_use_different_units(self):
        cfg = EnvConfig(node_energy=50.0)
        env = UAVWSNEnv(cfg)
        inst = make_instance(12, cfg, seed=310, fail_ratio=0.25)
        order = np.flatnonzero(inst.alive).tolist()
        debit, m = compute_per_node_energy(env, inst, order)
        self.assertAlmostEqual(m["raw_wsn_energy_J"], float(debit.sum()))
        self.assertAlmostEqual(m["node_energy_J"], float(np.sum(debit / inst.res_energy)))
        np.testing.assert_equal(debit[~inst.alive], 0)
        raw = RawCost(cfg).evaluate(inst, order)
        self.assertAlmostEqual(raw["weighted_energy_J"], m["uav_energy_J"] + cfg.w_wsn * debit.sum())
        self.assertLess(raw["weighted_energy_J"], m["weighted_energy_J"])

    def test_identical_replan_prefix_and_survivors(self):
        cfg = EnvConfig()
        inst = make_instance(100, cfg, seed=20000)
        env = UAVWSNEnv(cfg)
        before = inst.alive.copy()
        with torch.no_grad():
            model = AeroGraphPolicy().eval()
            runs = [shared_replan(inst, env, model, s, 0) for s in (0, 1)]
        for k in ("common_cost_J", "prefix_heads", "failed", "remaining", "aero_single_J"):
            self.assertEqual(runs[0][k], runs[1][k])
        self.assertGreater(runs[0]["remaining"], 0)
        np.testing.assert_array_equal(inst.alive, before)

    def test_signed_rank_reference(self):
        for x in ([0, 1, 1, 2, -2, 4, -5, 4, 6], [1, 2, 3, 4, 5], [1, -1]):
            y = np.zeros(len(x))
            p = paired_wilcoxon(y, x)
            wanted = wilcoxon(np.array(x)[np.nonzero(x)], correction=True, method="asymptotic")
            self.assertAlmostEqual(p["p_wilcoxon"], wanted.pvalue, places=12)
        self.assertEqual(paired_wilcoxon([1], [1])["p_wilcoxon"], 1)


class DiskChecks(unittest.TestCase):
    def test_unobstructed_and_tangent(self):
        points = np.array([[-2.0, 1.0], [2.0, 1.0], [0.0, 1.0]])
        expected = np.linalg.norm(points[:, None] - points[None], axis=-1)
        for centers in ([], [[0.0, 0.0]]):
            np.testing.assert_allclose(disk_distances(points, centers, 1.0), expected, atol=1e-8)

    def test_one_disk_analytic(self):
        rng = np.random.default_rng(790)
        pts = rng.uniform(-8, 8, (30, 2))
        pts = pts[np.linalg.norm(pts, axis=1) > 1]
        expected = [[_segment_circle_detour(p, q, np.zeros(2), 1.0) for p in pts] for q in pts]
        np.testing.assert_allclose(disk_distances(pts, [[0.0, 0.0]], 1.0), expected, atol=1e-8)
        # Diametrically opposed points on the disk.
        self.assertAlmostEqual(
            disk_distances([[1.0, 0.0], [-1.0, 0.0]], [[0.0, 0.0]], 1.0)[0, 1], math.pi
        )

    def test_two_disks_share_a_tangent(self):
        points = [[-4.0, 0.0], [4.0, 0.0]]
        centers = [[-2.0, 0.0], [2.0, 0.0]]
        # Two tangents of length sqrt(3), two 30-degree arcs and a straight 4 m.
        expected = 2 * math.sqrt(3.0) + math.pi / 3 + 4
        self.assertAlmostEqual(disk_distances(points, centers, 1.0)[0, 1], expected, places=8)

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            disk_distances([[-3.0, 0.0], [3.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]], 1.0)
        with self.assertRaises(ValueError):
            disk_distances([[0.0, 0.0], [3.0, 0.0]], [[0.0, 0.0]], 1.0)


if __name__ == "__main__":
    unittest.main()
