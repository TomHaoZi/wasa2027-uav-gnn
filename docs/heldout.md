# Independent layout check

The primary comparison and the design of the cluster-count grid used the original suites. To test their sensitivity to the choice of layouts, we fix the following analysis for a fresh batch of deployments. This is an internal replication protocol. There was no external preregistration. The policies, objectives and simulator are shared with the other experiments.

## Design

- Use 100 sensors, standard radio conditions, the default energy coefficients, no failures and the default 36/24/24 JPR edit limits.
- Generate 50 uniform layouts from seeds 160000 through 160049 and 50 hotspot layouts from 170000 through 170049. No training, validation, scaling, operator or parameter-sweep layout is repeated. Pair one uniform and one clustered layout by index before examining results. The two layouts in a pair are independent draws. Each index is an independent sampling unit.
- Freeze the original AeroGraph weights for seeds 0 through 4. For each method and seed, construct 16 proposals, then run full JPR once. The neural proposals use a greedy start and 15 samples as in the primary experiment. The K-means solvers use the fixed count and the same four-count grid as in the main study. Their initialization seeds coincide for corresponding starts. Neural rollout seeds use a disjoint stream. The problem is never used for selection across methods or checkpoints.
- Use the weighted objective in joule-equivalents, averaged across seeds on each layout. For each classical comparator form the difference AeroGraph minus comparator. A negative difference favors AeroGraph. For each comparator also subtract the uniform difference from the clustered difference at the same index to test how the relative cost changes with layout. A positive interaction implies a smaller advantage or a larger penalty on hotspots.
- The six contrasts (two methods by two layouts, plus two changes across layouts) form one Holm family. Use the same two-sided exact signed-rank, sign and paired bootstrap procedures as in the [main protocol](protocol.md). The statistical evidence conditions on the five supplied policies. It quantifies sampling variation over fresh layouts at one size.
- Preserve all observations, including losses. The primary paper can report a subset for space. The full comparison is in [the held-out results](../results/wasa_heldout.json). This check does not select a new model, grid or temperature schedule.

## Replication with disjoint generator seeds

A later audit compared generator seeds across sizes and distributions. Uniform deployment 160007 shares its random seed with a 30-sensor **clustered** training example for policy seed 1. The layouts differ. To eliminate dependence on this choice, the following additional design was fixed before running the second cohort.

Repeat all six comparisons without changing any policy, initialization rule, search budget, environment or test. The 50 uniform layouts now start at 10160000 and the 50 clustered layouts at 10170000. All deployment seeds exceed the training and validation generators' largest possible output of 9999999. Individual neural sampling seeds are 1000000 plus the deployment seed plus 1000 times the policy seed. K-means starts use the deployment seed plus 50 times the sum of 16 times the restart seed and the zero-based start index. There is no stopping or selection based on the sign of the effects.

The two cohorts remain separate in the report. The first cohort retains all its observations. For a sensitivity check on the first cohort we also omit the matching deployment and its partner for the interaction. The [second cohort](../results/wasa_disjoint.json) uses a separate six-test family. The study-wide correction includes both. The term disjoint refers to the generator seed ranges used for deployment, training and validation, with the same five fitted policies shared by design.

## Results

Differences are in kJ-eq. Intervals are pointwise 95% bootstrap intervals for mean differences. The last column gives the two-sided exact signed-rank probability after adjustment for the six contrasts in that cohort. Each entry uses the same five fitted networks.

| Cohort | Layout or change | Comparator | Difference | Interval | Adjusted p |
|---|---|---|---:|---:|---:|
| First | Uniform | Fixed KM | -3.454 | [-3.892, -3.030] | 1.07e-14 |
| First | Uniform | KM grid | +0.248 | [-0.157, +0.672] | 0.362 |
| First | Hotspots | Fixed KM | +3.404 | [+2.935, +3.882] | 1.07e-14 |
| First | Hotspots | KM grid | +3.614 | [+3.107, +4.141] | 1.07e-14 |
| First | Hotspots minus uniform | Fixed KM | +6.858 | [+6.200, +7.512] | 1.07e-14 |
| First | Hotspots minus uniform | KM grid | +3.365 | [+2.678, +4.074] | 1.53e-11 |
| Disjoint seeds | Uniform | Fixed KM | -3.536 | [-3.987, -3.084] | 1.07e-14 |
| Disjoint seeds | Uniform | KM grid | +0.282 | [-0.070, +0.640] | 0.116 |
| Disjoint seeds | Hotspots | Fixed KM | +4.026 | [+3.576, +4.529] | 1.07e-14 |
| Disjoint seeds | Hotspots | KM grid | +4.321 | [+3.818, +4.874] | 1.07e-14 |
| Disjoint seeds | Hotspots minus uniform | Fixed KM | +7.562 | [+6.866, +8.259] | 1.07e-14 |
| Disjoint seeds | Hotspots minus uniform | KM grid | +4.039 | [+3.424, +4.688] | 1.07e-14 |

In both cohorts the ranking against fixed-count KM reverses on hotspots. Against KM grid the intervals on uniform layouts extend to either side of zero. Neither comparison establishes equivalence. Across the two cohorts the hotspot penalty relative to the grid is consistently positive. The cohorts share policies and the same simulation model, so these results are conditional replications.
