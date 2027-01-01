"""One-command verification, evaluation, plotting and Overleaf release."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {
    **os.environ,
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "MPLBACKEND": "Agg",
    "PYTHONHASHSEED": "0",
}


def execute(*args):
    print("+ python", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, env=ENV, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument(
        "--evaluate",
        action="store_true",
        help="rerun the paper experiments from supplied checkpoints",
    )
    runs.add_argument(
        "--retrain",
        action="store_true",
        help="retrain the factorial and initialization controls and rerun evaluations",
    )
    runs.add_argument(
        "--refresh",
        action="store_true",
        help="refresh derived reports and marked TeX values after new data",
    )
    parser.add_argument(
        "--render", action="store_true", help="also render all figures and pages via pdftoppm"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("worker count must be positive")
    execute("-m", "unittest", "discover", "-s", "tests", "-v")
    rerun = args.evaluate or args.retrain
    if rerun:
        jobs = ["--workers", str(args.workers)]
        execute("audit_splits.py")
        execute("run_message_probe.py")
        execute("run_concentration.py")
        execute("run_population.py")
        execute("run_concentration.py", "--disjoint")
        execute("run_population.py", "--disjoint")
        for pool in ("mean", "sum", "uav", "pointer"):
            execute(
                "run_paired_ablation.py",
                *jobs,
                "--pooling",
                pool,
                *(["--retrain"] if args.retrain else []),
            )
        execute("audit_checkpoints.py")
        if args.retrain:
            execute("fit_controls.py", "--fit", *jobs)
        else:
            execute("fit_controls.py")
        for script in (
            "run_urban_validation",
            "run_search_control",
            "run_count_control",
            "run_heldout",
            "run_insertion",
            "run_stop_time",
            "run_refits",
            "run_lifetime_control",
            "run_survival_grid",
            "run_shifts",
            "run_fleet_control",
            "run_grid_transfer",
            "run_merge_control",
            "run_classical",
            "run_replication",
        ):
            execute(script + ".py", *jobs)
            if script == "run_heldout":
                execute("run_heldout.py", *jobs, "--cohort", "disjoint")
        execute("run_exact_gaps.py")
        execute("run_extensions.py")
    execute("paper_data.py", *(["--write"] if args.refresh or rerun else []))
    execute("plot_wasa_v5_figures.py")
    execute("build_paper.py", *(["--render"] if args.render else []))


if __name__ == "__main__":
    main()
