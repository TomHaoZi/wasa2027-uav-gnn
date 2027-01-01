# Reproducible training check

The primary evaluation uses the original released checkpoints. Their validation scores can be reproduced, but some historical initial tensors cannot be recovered from the training logs. This secondary study asks whether the conclusions about layout, neural comparators and extra stops recur under a completely specified initialization. The following design fixes the refitting and evaluation rules before training. It uses previously defined evaluation cohorts. The goal is to check reproducibility on those cohorts. Their previous results were available when this study was designed.

## Training

Train each of AeroGraph, GAT-DRL and Seq2Seq-RL once per seed 0 through 4, without choosing among initializations. Seed PyTorch **before** constructing a network. Seed it again at the start of training, alongside the NumPy instance generator with the same seed. Use deterministic CPU operations, one thread per worker and the original training recipe with the [primary model learning rates](protocol.md). The validation stream starts at 9000 plus the training seed. Compare the mean validation cost on the same 48 cases every 50 steps. Keep the first strict minimum across 450 updates. Preserve a digest of the parameters at initialization and at selection, the validation trajectory and the selected cost of each case. Check whether this independent training of AeroGraph reproduces the mean-pooling cell of the controlled factorial experiment. Reuse the identical weights on disk if it does. Never overwrite the historical weights.

## Evaluation

- Use all 50 uniform and 50 clustered layouts in the [second replication](heldout.md) at 100 sensors, and the 50 original [insertion layouts](insertion.md) at 500 sensors. These 150 layout seeds do not occur in any of the documented training or validation streams. Keep the original experiments and observations. Each new network uses exactly the topology, physical settings, 16 starts, sampling seed and JPR limits of the corresponding AeroGraph run. Preserve and rescore the winning raw and final ordered covers. Each method receives its own independent decoding call. Reusing a sampling seed across architectures does not imply matched action sequences.
- At 100 sensors compare newly trained AeroGraph to newly trained GAT-DRL, newly trained Seq2Seq-RL, historical AeroGraph and the two existing classical controls (fixed and varied count). For each classical control also compute the clustered minus uniform change in the relative cost at the same layout index. All twelve contrasts form one family.
- At 500 sensors run identical insertion descent for every newly trained policy. Compare refitted AeroGraph against each of the other two new policies and historical AeroGraph, both before and after insertion. Compare each new policy against the existing grid before and after insertion, and test the change in each of these three gaps. All fifteen contrasts form one family. Log all accepted edits and the best remaining cost change.
- All contrasts are first method minus second in J-eq. An interaction or a change in gap is a difference of those contrasts. Apply the [same paired analysis](protocol.md) as in the primary study and include the two new families in the study-wide adjustments. All results are conditional on the fitted policies. The two sets of networks draw from the same training and validation streams. They are not ten independent training seeds.

## Results

The [evaluation file](../results/wasa_refits.json) contains all 2,250 matched policy runs. The [training log](../results/wasa_refit_training.json) records the initial and selected parameter digests for each of the 15 refits. Every new selected network differs from all historical checkpoints for that architecture. All five AeroGraph refits exactly reproduce the corresponding all-mean pooling models.

### Costs and layout effects

Values are kJ-eq, reported as mean ± sample standard deviation of the five seed means on 50 layouts per column. All proposals receive the same JPR stage. The final column additionally allows single insertions until convergence with no fixed setup delay. The fixed-count KM method was outside the 500-sensor insertion study.

| Planner | Uniform, 100 | Hotspots, 100 | Uniform, 500 | Uniform, 500 after insertion |
|---|---:|---:|---:|---:|
| Refitted AeroGraph | 69.22 ± 0.18 | 50.73 ± 0.47 | 187.80 ± 5.16 | 143.11 ± 0.76 |
| Refitted GAT-DRL | 69.52 ± 0.42 | 51.01 ± 0.46 | 190.52 ± 4.75 | 142.67 ± 0.52 |
| Refitted Seq2Seq-RL | 69.43 ± 0.49 | 51.45 ± 0.57 | 187.50 ± 5.57 | 143.59 ± 0.54 |
| Archived AeroGraph | 68.99 ± 0.12 | 50.67 ± 0.34 | 184.28 ± 2.70 | 143.05 ± 0.46 |
| Fixed KM | 72.53 ± 0.11 | 46.64 ± 0.02 | — | — |
| KM grid | 68.71 ± 0.14 | 46.35 ± 0.10 | 159.54 ± 0.17 | 141.56 ± 0.12 |

The following differences use the refitted AeroGraph cost minus each reference. The interaction is the hotspot difference minus the uniform difference at the same index. Intervals are marginal paired 95% bootstrap intervals for the mean. The exact signed-rank probabilities use the twelve-test family at 100 sensors. The [paired report](paired_results.md) includes all neural contrasts and the study-wide adjustments.

| Layout | Reference | Mean (kJ-eq) | Interval | Adjusted p |
|---|---|---:|---:|---:|
| Uniform | Fixed KM | -3.307 | [-3.774, -2.849] | 4.80e-14 |
| Uniform | KM grid | +0.511 | [+0.144, +0.881] | 0.069 |
| Hotspots | Fixed KM | +4.080 | [+3.615, +4.633] | 2.13e-14 |
| Hotspots | KM grid | +4.375 | [+3.859, +4.957] | 2.13e-14 |
| Hotspots minus uniform | Fixed KM | +7.388 | [+6.737, +8.051] | 2.13e-14 |
| Hotspots minus uniform | KM grid | +3.864 | [+3.255, +4.500] | 9.95e-14 |

The advantage over fixed-count KM on uniform layouts reverses on hotspots. The gap to the grid also increases on hotspots. On uniform layouts alone, the mean gap to KM grid is positive, and its unadjusted bootstrap interval excludes zero. The adjusted signed-rank probability is 0.069. The interval targets the mean of one contrast, while the test addresses symmetry after adjustment for multiple comparisons.

### What changes after insertion?

At 500 sensors, each cell below compares the indicated refit with KM grid on the same deployment, using the same insertion rule for both. Negative changes favor the refit. Reduction is one minus the ratio of the mean final gap to the mean initial gap. The adjusted probabilities refer to the additive change within the fifteen-test family. A comparison of reduction percentages between architectures is descriptive.

| Refit | Initial gap (kJ-eq) | Final gap | Change | 95% interval for change | Adjusted p | Reduction | Accepted edits |
|---|---:|---:|---:|---|---:|---:|---:|
| AeroGraph | 28.261 | 1.555 | -26.706 | [-27.667, -25.738] | 2.66e-14 | 94.50% | 29,339 |
| GAT-DRL | 30.977 | 1.110 | -29.867 | [-30.656, -29.060] | 2.66e-14 | 96.42% | 30,118 |
| Seq2Seq-RL | 27.962 | 2.029 | -25.933 | [-26.700, -25.165] | 2.66e-14 | 92.74% | 29,567 |

All three final mean costs remain above KM grid. For each policy the gap narrows on all 50 layouts after averaging within layout. Under the constant-rate model, full coverage can leave profitable additions for several architectures. The [setup delay analysis](stop_time.md) shows how fixed hover overhead changes the results for the original AeroGraph policies.

The refitted AeroGraph costs 3.515 kJ-eq more than the archived version before insertion (95% interval [2.646, 4.420], adjusted p = 1.01e−9). After insertion the difference is 0.059 kJ-eq (interval [−0.179, 0.302], adjusted p = 0.871). These tests concern each stage separately. The latter does not establish equivalence. The post-insertion ranking among neural models is sensitive to the test. The adjusted signed-rank probabilities against GAT-DRL and Seq2Seq-RL are 0.032 and 0.027, while both adjusted sign tests are inconclusive. Across all 505 paired contrasts, the corresponding study-wide adjusted signed-rank probabilities are 0.993 and 0.646. This evidence cannot support a firm ordering of the neural constructors after insertion.

The gap to KM grid is more stable. Removing any one of the five paired training and restart rows keeps the mean final gaps positive. The leave-one-out ranges are 1.250–1.789 kJ-eq for AeroGraph, 0.950–1.292 for GAT-DRL and 1.871–2.300 for Seq2Seq-RL. These ranges describe the effect of dropping one row. They are not confidence intervals over newly trained models.

### Rechecking the release

The [original study plan](https://github.com/TomHaoZi/wasa2027-uav-gnn/blob/ce2d99d7375ac6bf83bd17a83683560751fa8636/docs/refits.md) is preserved byte for byte above this section. The [complete results](https://github.com/TomHaoZi/wasa2027-uav-gnn/commit/d218d81f46365ece31fb872408e3bc1b760116ba) supersede the snapshots. No preliminary estimate was used for inference.

- `python run_refits.py --verify` checks the raw and refined orders, repeats the 750 insertion searches from their starting orders, and checks all 89,024 accepted additions and the terminal minimum for each search.
- `python checkpoint_refits.py --history` uses a full local clone. It reads the nine original snapshots from Git without switching branches. They contain 315, 450, 675, 900, 1,125, 1,350, 1,575, 1,800 and 2,025 cumulative evaluations. The command checks the original design and data paths, verifies the exact sequence of additions to the file and rescores every distinct observation against the completed data.
- `python paper_data.py` checks the measured costs, paired estimates, corrected probabilities, manuscript values and tables without a Git history. By default it checks saved edits and terminal moves. Use the first command to repeat each search in full.
