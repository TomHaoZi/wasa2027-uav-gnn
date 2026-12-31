"""Quick demo script for AeroGraph (trains on N in {30, 50} and tests zero-shot on N=100).

Usage:
  python train_demo.py --steps 50 --seed 0
"""
from __future__ import annotations

import argparse
import numpy as np
import torch

from baselines import run_baseline
from env import EnvConfig, UAVWSNEnv, make_test_suite
from model import AeroGraphPolicy
from train_utils import evaluate_policy_suite, train_pointer_policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    dev = torch.device(args.device)

    model = AeroGraphPolicy(dim=64, layers=2)
    print(f"AeroGraph parameters: {model.num_params()}")
    model, _ = train_pointer_policy(
        model, cfg, seed=args.seed, num_steps=args.steps,
        batch_size=32, lr=1.5e-3, n_choices=[30, 40, 50],
        use_aug=True, val_every=25, device=dev, verbose=True,
    )
    suite = make_test_suite(100, cfg, num_instances=10, seed0=10000)
    ms_ag, t_ag = evaluate_policy_suite(model, suite, env, dev)
    ms_gr = [run_baseline("greedy_tsp", inst, env) for inst in suite]
    print(f"Zero-shot N=100 | AeroGraph: {np.mean([m['weighted_energy_J'] for m in ms_ag]):.0f} J ({t_ag:.1f} ms) "
          f"| Greedy+2opt: {np.mean([m['weighted_energy_J'] for m in ms_gr]):.0f} J")


if __name__ == "__main__":
    main()
