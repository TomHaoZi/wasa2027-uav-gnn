# Training from a source-only directory

The [retraining audit](../audit_retraining.py) checks that a clean copy of the training code can recover the released factorial and refit models. The historical networks used in the primary benchmark do not have complete initialization records. This audit covers only the training runs for which the initialization is known.

## Procedure

1. Start in the pinned CPU environment from the [reproduction instructions](../README.md). Run `python audit_retraining.py --run --workers 2`. This separate check can take hours. It can be launched from outside the repository.
2. The program creates a temporary directory under `build/` and copies only the named Python sources listed in `FILES`. It checks all source digests and the exact starting directory contents. No result file or weight is copied. The subprocesses run with the source-only directory as their working directory, user-site packages disabled and the original Python path removed. Each worker uses one numerical thread.
3. Run `run_paired_ablation.py --retrain` in that directory for each of the four groups. Each group has two pooling settings and five seeds. Each fully trained policy is tested on 50 common layouts at each of the four sizes. Compare all measured costs and every named parameter with the stored experiment. The check covers the complete JSON records, including their selection of layout seeds, aggregate statistics and library versions.
4. Run `fit_controls.py --fit` in the same directory with the newly trained all-mean cell available for comparison. All three policies are initialized before training for each seed. The all-mean weights are consulted only **after** training to identify identical parameter sets. Check the initial and selected parameter digests, validation scores at every selection point, selected steps and all 48 validation predictions for each fitted network.
5. Fail on a discrepancy, including any training-source change while jobs are in progress. The training code writes only to the temporary directory. The optional `--save` flag records progress in `results/wasa_retraining.json` after each matched group. A shorter interim record cannot overwrite a longer one. A complete run may replace the local record. Without this flag, all released artifacts remain untouched.

The JSON digest uses sorted keys and compact separators and rejects nonfinite values. The tensor digest includes the parameter name, dtype, shape and contiguous CPU bytes. Byte-level differences in PyTorch containers can occur without any difference in the trained model. A successful comparison requires every recorded numerical value to agree, with no tolerance or rounding.

Use `python audit_retraining.py` to compare the finished audit record to the released training sources, numerical observations and weights. Use `--partial` only to check an intermediate record. A partial audit cannot pass the complete check. This check verifies the published record. The `--run` command performs the actual training again. Repeated fits use the same seeds, training observations and validation cases. They add no independent samples to the statistical analysis.

## Results of the source-only replay

We reran all 55 fits from 17 Python files in the pinned CPU environment (Linux x86-64, Python 3.12.14, PyTorch 2.9.1+cpu, NumPy 2.3.5). The [record](../results/wasa_retraining.json) contains hashes of the sources, every selected state dictionary and the complete numerical output of each stage. For the 15 archived models, we [recomputed the selected validation scores](../results/wasa_validation.json) because their original initial weights were unlogged.

In each of the first four groups we varied the ground aggregation between mean and sum, holding the other two choices fixed. The final group used the same initialization rule across AeroGraph, GAT-DRL and Seq2Seq-RL. The observation counts below are cumulative. Follow each link to the evidence at that commit.

| Commit | Group added | Cumulative fits | Greedy costs | Selected refit costs |
|---|---|---:|---:|---:|
| [315d65f](https://github.com/TomHaoZi/wasa2027-uav-gnn/blob/315d65f5303f573eee8db055932a11ea21db1548/results/wasa_retraining.json) | UAV mean, pointer mean | 10 | 2,000 | 0 |
| [e872382](https://github.com/TomHaoZi/wasa2027-uav-gnn/blob/e87238250f8922cfa22a5c9f97b11f100273adb9/results/wasa_retraining.json) | UAV sum, pointer sum | 20 | 4,000 | 0 |
| [8e63ad6](https://github.com/TomHaoZi/wasa2027-uav-gnn/blob/8e63ad63b3a813cfa2ae772be2d790006be4bc05/results/wasa_retraining.json) | UAV sum, pointer mean | 30 | 6,000 | 0 |
| [6a83528](https://github.com/TomHaoZi/wasa2027-uav-gnn/blob/6a83528a859cdf8dcbe4ff79064f322fedb4fce2/results/wasa_retraining.json) | UAV mean, pointer sum | 40 | 8,000 | 0 |
| [5abb3db](https://github.com/TomHaoZi/wasa2027-uav-gnn/blob/5abb3dba910fb51cf445d0f3984c1e9d4c71b379/results/wasa_retraining.json) | Three architecture refits | 55 | 8,000 | 720 |

All parameters and all 8,000 greedy costs matched. The 15 refits also matched their initial states, 135 validation means, selected steps and 720 validation costs. Five pairs of selected parameter sets coincided. For every seed the all-mean pooling run and the separate AeroGraph refit selected identical weights. Thus 55 training runs produced 50 distinct selected parameter sets. The analysis keeps the five original seeds and the same sampling units.

Run `python audit_retraining.py --history` from a full Git clone to check each record against the completed replay. This command checks the earlier stages, source and environment fields, all tensor and observation digests and the completion flag. It also checks the published numerical files and checkpoints. The ordinary reproduction command performs the latter check without requiring Git history.
