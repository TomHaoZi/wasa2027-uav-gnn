"""Save or verify completed, fully paired blocks of a running refit evaluation.

No inferential statistics are computed from partial data. A block includes
all three architectures and all seeds in every condition at one layout index.
The final analysis reads only wasa_refits.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json, fingerprint
from fit_controls import checkpoint
from insertion import InsertionCosts, W
from run_insertion import verify as check_insertions
from run_refits import (
    CACHE,
    CASES,
    INSTANCES,
    METHODS,
    OUT,
    ROOT,
    SEEDS,
    design,
    load,
    shard,
    verify_route,
)

PARTIAL = OUT.with_name("wasa_refits_partial.json")
PLAN = "docs/refits.md"
STATUS = "intermediate observations only"
LAST_SNAPSHOT = "ce2d99d7375ac6bf83bd17a83683560751fa8636"
PUBLISHED_BLOCKS = (7, 10, 15, 20, 25, 30, 35, 40, 45)


def jobs(i):
    for case in CASES:
        for name in METHODS:
            for seed in SEEDS:
                yield case, name, seed, i


def required_inputs(workers):
    # Build the expected list independently of the untrusted checkpoint. A
    # missing weight or missing comparator must fail even if all other hashes
    # match. fingerprint() also includes the shared simulator and model code.
    paths = [
        "run_refits.py",
        "fit_controls.py",
        "run_insertion.py",
        "insertion.py",
        "run_heldout.py",
        "run_count_control.py",
        PLAN,
        "results/wasa_refit_training.json",
        "results/wasa_disjoint.json",
        "results/wasa_insertion.json",
    ]
    policies = load("refit_training")["policies"]
    paths.extend(
        str(checkpoint(name, policies[name][seed]).relative_to(ROOT))
        for name in METHODS
        for seed in SEEDS
    )
    return fingerprint(paths, [], SEEDS, workers)


def check_sources(inputs, *, historical=False):
    actual = required_inputs(inputs["workers"])["inputs"]
    recorded = inputs["inputs"]
    if historical and actual[PLAN] != recorded.get(PLAN):
        # Only a final comparison can accept the later results section.
        # Rehash the exact original bytes, including the final blank line.
        prefix, heading, _ = (ROOT / PLAN).read_bytes().partition(b"## Results\n")
        if heading and prefix.endswith(b"\n\n"):
            actual[PLAN] = hashlib.sha256(prefix).hexdigest()
    if actual != recorded:
        raise ValueError("source or weight differs from the running study")


def snapshot():
    manifest = CACHE / "inputs.json"
    inputs = json.loads(manifest.read_text())
    check_sources(inputs)
    chunks = []
    for i in range(INSTANCES):
        files = [shard(j) for j in jobs(i)]
        if not all(path.is_file() for path in files):
            break
        chunks.append({p.stem: json.loads(p.read_text()) for p in files})
    if not chunks or json.loads(manifest.read_text()) != inputs:
        raise ValueError("no complete block or cache changed during export")
    return {
        "status": STATUS,
        "inputs": inputs,
        "planned_layouts_per_case": INSTANCES,
        "complete_layouts_per_case": len(chunks),
        "complete_evaluations": sum(map(len, chunks)),
        "blocks": chunks,
    }


def verify(data, final=None):
    check_sources(data["inputs"], historical=final is not None)
    chunks = data["blocks"]
    if (
        data["status"] != STATUS
        or data["planned_layouts_per_case"] != INSTANCES
        or not 0 < len(chunks) <= INSTANCES
        or data["complete_layouts_per_case"] != len(chunks)
        or data["complete_evaluations"] != sum(map(len, chunks))
    ):
        raise ValueError("inconsistent block count")
    env = UAVWSNEnv(EnvConfig())
    for i, block in enumerate(chunks):
        if set(block) != {shard(j).stem for j in jobs(i)}:
            raise ValueError("unpaired observations")
        for case in CASES:
            n, layout, first = CASES[case]
            inst = make_instance(n, env.cfg, seed=first + i, layout=layout)
            insert = InsertionCosts(inst, env) if case == "insertion" else None
            for name in METHODS:
                for seed in SEEDS:
                    row = block[shard((case, name, seed, i)).stem]
                    rng = design(case, seed, i)[3]
                    if (row["seed"], row["layout_seed"], row["sampling_seed"]) != (
                        seed,
                        first + i,
                        rng,
                    ):
                        raise ValueError("incorrect pairing")
                    start = verify_route(env, inst, row, "raw")
                    end = verify_route(env, inst, row, "jpr")
                    if end > start or len(row["jpr_order"]) > len(row["raw_order"]):
                        raise ValueError("invalid JPR transition")
                    if insert is not None:
                        trace = row["insertion"]
                        if trace["initial_order"] != row["jpr_order"] or trace["initial"][W] != end:
                            raise ValueError("insertion has the wrong initial tour")
                        check_insertions(insert, trace)
                    if final is not None and row != final[case][name][seed][i]:
                        raise ValueError("published observation differs from final data")


def check_prefix(early, latest, count):
    """Compare one whole record, including seed metadata and every edit."""
    if not 0 < count <= len(latest["blocks"]):
        raise ValueError("invalid earlier snapshot length")
    expected = {
        **latest,
        "complete_layouts_per_case": count,
        "complete_evaluations": count * len(CASES) * len(METHODS) * len(SEEDS),
        "blocks": latest["blocks"][:count],
    }
    if early != expected:
        raise ValueError("published observations or metadata differ from the later snapshot")


def history():
    """Read the fixed submission history locally without checking out a commit."""
    path = PARTIAL.relative_to(ROOT).as_posix()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    commits = git("log", "--reverse", "--format=%H", LAST_SNAPSHOT, "--", path).decode().split()
    if len(commits) != len(PUBLISHED_BLOCKS) or commits[-1] != LAST_SNAPSHOT:
        raise ValueError("the complete Git history of the nine snapshots is required")
    latest = json.loads(git("cat-file", "blob", LAST_SNAPSHOT + ":" + path))
    for commit, count in zip(commits, PUBLISHED_BLOCKS, strict=True):
        earlier = json.loads(git("cat-file", "blob", commit + ":" + path))
        check_prefix(earlier, latest, count)
        print(commit, earlier["complete_evaluations"], "matching evaluations")
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--save", action="store_true", help="export from the local cache")
    modes.add_argument(
        "--compare", type=Path, help="compare an earlier snapshot with the full study"
    )
    modes.add_argument(
        "--history",
        action="store_true",
        help="read all nine published Git snapshots and compare them with the full study",
    )
    args = parser.parse_args()
    if args.save:
        data = snapshot()
        if PARTIAL.exists():
            old = json.loads(PARTIAL.read_text())
            if (
                old["inputs"] != data["inputs"]
                or data["blocks"][: len(old["blocks"])] != old["blocks"]
            ):
                raise ValueError("will not replace a different checkpoint or lose observations")
        verify(data)
        atomic_json(PARTIAL, data)
    else:
        data = history() if args.history else json.loads((args.compare or PARTIAL).read_text())
        final = None
        if args.compare or args.history:
            final = json.loads(OUT.read_text())["by_case_method_seed_layout"]
        verify(data, final)
    print(
        "Verified",
        data["complete_evaluations"],
        "paired evaluations in",
        data["complete_layouts_per_case"],
        "complete layout blocks.",
    )


if __name__ == "__main__":
    main()
