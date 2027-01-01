# Submission audit

This review starts from [the v5 main branch](https://github.com/TomHaoZi/wasa2027-uav-gnn/tree/0cfb5a4c1085b76b24a97fb4398e7eb03dd294c9). The original aggregate files are retained. Their scope differs from that of the new paired experiments. A raw rerun cannot reconstruct historical wall time or recover the precise historical arrays from their means.

## Numerical checks

[The v5 table audit](../results/wasa_v5_table_audit.json) records 412 numerical entries from the five tables and 21 omitted cells. It identifies each reported value by source line, column, position within the cell and archive path. Of the 412 values, nine are outside half a unit of the last displayed place. In a clone with the original history, `python audit_v5_tables.py` repeats the comparison against the fixed v5 commit.

[The prose and annotation audit](../results/wasa_v5_claim_audit.json) compares 291 items, including repeated claims, paired win counts and manually positioned figure labels. Fifteen entries fail the printed precision or upper-bound check. `python audit_v5_claims.py` repeats it using the same v5 revision. The MLP-DQN and pruned DQN comparisons require `results/summary.json` and used three seeds. These comparisons are absent from the revised paper. The original lifetime discussion also used the head count from an independent single-flight benchmark as a proxy. That proxy cannot explain each round of a depletion trace.

| Original location | Finding and correction |
|---|---|
| Scaling, line 218 | The uniform-only policy at 100 sensors was listed at 115 ms. The archive has 114.469995 ms. The current scaling table uses a common full-JPR replay and omits this three-way comparison with different training and search protocols. |
| Lifetime, lines 260–267 | Seven round-30 fractions were taken from array index 30, the 31st completed round. Index 29 gives 18.45%, 19.35%, 33.35%, 43.94%, 46.85%, 48.25% and 48.55% in the original row order. The new scripts reconstruct endpoints independently from the traces. |
| Fleet, line 379 | The archived asymptotic makespan probability at 300 sensors and four aircraft is 1.825371456361214e−6. The old table printed 2.0e−6. The current tests use paired observations and an explicit correction family. |
| Scaling narrative, line 228 | Dividing the full-precision v4 means at 50 sensors gives a 4.20% cost gap and an ILS-to-PS time ratio of 81.9, versus the old 4.21% and 81.8. ILS is a heuristic. The exact N = 15 comparison and the full-JPR replay have separate labels. |
| Training, line 186 | The old text described 2,400 Adam batches with a single learning rate. The primary code uses 450 AdamW updates, 32 instances per update, cosine decay and model-specific learning rates. Seed initialization and checkpoint selection are documented in [the protocol](protocol.md). |
| Lifetime, line 247 | The lifetime worker explicitly sets the full cell to 50 J. The standard environment default is 100 J. Radio costs are debited without residual weighting. The optimizer sees a residual fraction floored at 0.01. |
| Abstract and scaling plots | GAT's original probability of 9.3470485852e−10 rounds to 9.3e−10 at two significant figures. In the v4-only time series, the ratio of Seq to AeroGraph at 500 sensors is 6.9493. The figure rounded this twice to 7.0. The old ILS annotations repeat the line 228 discrepancies. |
| Fleet narrative and captions | The maximum archived makespan probability is 2.2372707e−6, exceeding the written bound of 2.2e−6. The smallest ratio of the reference sector time proxy to the AeroGraph proxy is 1.406 for GAT, 200 nodes and four aircraft. The text gave 1.6. |
| Physical constants | Evaluating the rotary-wing model gives 168.49 W in hover and 138.55 W at 15 m/s. The merged v4 archive agrees with both parts, the configured range, speed, weight and power calculation. Each reported energy uses kJ-equivalent for the combined objective. |

[The replay audit](../results/wasa_archive_checks.json) checks the archived paired summaries, compares like-for-like quantities under the frozen policies, and lists discrepancies at publication precision. It compares the normal approximation to the same normal approximation so the change in statistical estimator is visible separately. The numerical build uses [the derived evidence](../results/paper_metrics.json), including source checksums. All figures read measurement files. The only conceptual figure is the algorithm schematic.

The audit re-evaluates 171 archived paired summaries. All 822 like-for-like comparisons agree at their display precision. Among the energy results, the largest absolute change is 5.68e−14 kJ-eq. Historical CPU and wall timings are outside this check. The two independent evaluation jobs also cross-check every full AeroGraph score on the nine main scaling cases (2,250 layout–seed combinations). The scaling replay includes 14,000 neural evaluations across the one- and 16-proposal settings and the additional four- and eight-proposal checks at 50 sensors.

The revised single-start K-means, greedy, ant colony and ILS rows use five fresh runs per applicable layout. Seed zero reproduces the retained single-run references. The displayed round-30 K-means survival fraction now averages five streams, so it can differ from the corrected historical value of 33.35%. The original and new figures of merit are separated in the [statistical results](../results/wasa_statistics.json).

## Figure provenance in v5

We reran the historical plotting script from the fixed revision in a separate directory with the original three result files. After whitespace removal the extracted PDF labels agreed for all five figures. Rasterizations differ slightly across the original Matplotlib 3.11.2 and the current 3.10.8.

| Original figure | Check and disposition |
|---|---|
| 1 | The algorithm schematic has no empirical series. Its replacement shows the single winner entering refinement and both tour polishes. |
| 2 | The 500-sensor energy curve substitutes the v5 merge result, but the timing panel uses only v4 PS. The new panels use one replay of full JPR at every size. |
| 3 | The original timing curve at 50 sensors and the repeated-flight traces use v4. The revised figure separates the successive edits from a one-proposal lifetime control and labels the round index explicitly. |
| 4 | The original architecture comparison mixes seed counts and changes the training schedule along with the pooling. Its replacement uses matched training across all eight pooling combinations. A second panel measures first-message error against a numerical population target. |
| 5 | The urban and fleet observations are from v5. The new urban panel uses joint paths and paired observations. The fleet panel displays simulated flight time, independent of CPU scheduling. |

## Checkpoint identification

The historical training records are split between `summary.json` and `train_v4_log.json`. Replaying all 48 validation cases per policy reproduces the saved best float32 validation average exactly for all 15 primary checkpoints. Paths in those historical records are provenance strings. The verification code reads the weights from the repository by model and seed. The archived records do not capture every initial tensor.

### Repeating training with explicit initialization

[The refit log](../results/wasa_refit_training.json) includes 15 trained policies and 135 intermediate validation means, with 48 per-instance costs for each selected checkpoint. The three architectures use the same 240 validation inputs, giving 720 selected costs. All 15 selected parameter sets differ from every historical set of the same architecture, as checked by the named-tensor digests in the `refit_provenance` section of [the evidence record](../results/paper_metrics.json). The five refitted AeroGraph networks reproduce the corresponding all-mean factorial networks exactly. They reuse those state dictionaries and do not add another five independent models to the pooling analysis. The other ten state dictionaries are stored in `results/checkpoints_refit/`.

The [evaluation of these refits](refits.md#results) preserves the reversal against fixed-count K-means between uniform layouts and hotspots at 100 sensors. At 500 sensors the refitted AeroGraph costs 3.515 kJ-eq more than the archived model under JPR. The corresponding difference after insertion is 0.059 kJ-eq. All three refits reduce their mean gap to KM grid by over 92% with the same insertion rule. The evidence supports a common limitation of coverage-based stopping. It does not show general superiority of the learned constructors. The nine interim Git snapshots contain only nested records and contribute no additional observations to inference.

## Algorithm, theory and claims

- **Encoder.** The historical label “scale-invariant” went beyond the proof. The input includes the logarithm of the number of active nodes, and learned features can depend on common neighbors. The revised result separates a convex-combination bound from a conditional mean-square estimate. A fixed positive expected link weight and bounded transformed features give a root mean squared rate for a fixed receiver. For the actual initial features a [separate derivation](message_bound.md) handles the shared sample maximum, conditional mean distances and growing size coordinate. The bound makes no assertion about an entire tour or a distribution shift.
- **Normalization.** The original SumAgg, no-G2G and no-scale variants had three seeds. SumAgg also changed both global pools and used a different learning rate and update count. The new experiment trains eight configurations with five seeds each, keeping initial tensors, data and schedule paired. A separate diagnostic measures the local and aircraft terms before the first nonlinearity.
- **Search.** The v5 pseudocode named three shortlisted tours. The implementation refines the single cheapest proposal. Head edits require strict improvement, while the final score guard permits an equal-cost 2-opt output. The refined order need not be locally optimal. The score-call cap includes separate initial and polished-tour evaluations. Screening, decoding and tour-length calculations are accounted for separately.
- **Version boundary.** v4 PS starts with the raw winner and uses pruning, swapping and a final polish. v5 also polishes before editing and tests pair merges. Importing the new default from a legacy driver silently changed the old method. The v4 entry points now select PS explicitly. The previous scaling figure mixed v4 and v5 settings. The new comparison uses the same full search across all reported sizes.
- **Statistics.** A non-significant signed-rank result supplies no equivalence margin. Each topology is counted once after averaging the five seeds. The new files retain seed differences, paired confidence intervals, exact signed-rank probabilities, within-family and study-wide Holm corrections, a sign-test sensitivity check and all leave-one-seed-out means. The release never treats 250 seed–layout cells as 250 independent deployments.
- **Stress tests.** Comparing methods after each had executed its own prefix confounded replanning with residual demand. A common executed prefix and shared failures isolate the remaining mission. The burst scenario is a mixture of per-sensor loads. A fixed multiplier for every payload would describe a different distribution.
- **Urban and fleet models.** Independent single-circle excess lengths have no joint shortest-path guarantee. The new evaluator uses a visibility graph of common tangents and circular arcs for disjoint disks. Link offsets remain a channel approximation. The old maximum per-sector planning time was a serially computed proxy. The revised paper reports simulated flight makespan and total cost and does not present the proxy as parallel execution.
- **Lifetime.** In the archived single-proposal comparison, the PS policy chose heads with charge below 35% on 22.95% of selections in the first 20 rounds versus 19.88% for K-means. A longer time to network loss alone does not prove systematic avoidance of depleted heads. Matched full JPR and scorer-only controls address this distinction.

## What the stronger controls change

- Changing every sum at once obscures the role of the pointer. The factorial experiment independently retrains the local, aircraft and pointer variants. At 200 sensors the one-factor changes from the all-mean model are +1.65%, −1.33% and +77.76%, respectively. [The frozen diagnostic](../results/wasa_message_probe.json) shows how replacing the final mean by a sum affects score saturation before retraining.
- A restart budget alone does not specify a classical comparator. For 100 uniform sensors, changing the cluster count removes the clear advantage found at a fixed count. [The independent layout check](heldout.md) also finds a larger penalty on hotspots. At 500 sensors all 250 launches of the four-count grid select the largest available count. This is evidence of a binding choice of grid, with no claim that it finds the optimal count.
- In [16-start repeated flights](../results/wasa_survival_grid.json), the mean times to 25% loss are 14.13 rounds for fixed-count K-means, 18.42 for AeroGraph and 24.09 for KM grid. All three procedures get the same full JPR. None of the endpoint times are right-censored at 40 rounds.
- With a variable cluster count and equal starts, the [condition tests](../results/wasa_grid_transfer.json) give AeroGraph a 2.18% saving at 180 m range and a 4.72% penalty at 260 m. Urban wins fall from 49 of 50 against the fixed count to 24 of 50 against the grid. At eight starts per sector, fleet makespan falls by 4.2% to 12.7% and total cost rises by 7.8% to 13.6% relative to the grid. Pairing and correction are separate for the ten single-aircraft contrasts and the twelve fleet contrasts.
- The [ordered-extension study](extensions.md) applies exactly the same insertion rule to all 1,500 small-instance tours. It separates the effects of greedy additions, keeping the visit order and retaining the original heads. In the hotspot comparison with fixed KM, the remaining post-insertion advantage depends on the choice of paired test. The change in that advantage has a consistent direction on all 50 layouts.
- [The additional insertion analysis](insertion.md) addresses the inability of the three JPR head edits to add a stop. Its layouts, inference family and computational work are separate from the main results.
- [The setup-time experiment](stop_time.md) charges every visited head an extra hover cost after fixing the initial JPR orders. All 2,500 independently optimized trajectories agree with the predicted prefixes. At zero, two and five extra seconds per head, the fraction of the original gap removed is 93.96%, 76.90% and 48.12%, respectively. In absolute terms the reduction initially grows at half a second. At five seconds it is 6.662 kJ-eq smaller than at zero. The delays are hypothetical.

### Exact gaps on 15-sensor layouts

The [constrained optima](exact_gaps.md) separate visit order, head placement at a given count and the final count. The verifier recovers the earlier matched orders, checks the grid orders and rescales each difference by the corresponding layout optimum. Optimizing order and placement together while keeping the final AeroGraph count leaves a mean gap of 2.00% on uniform networks and 3.35% in hotspots. At entry to JPR the winning AeroGraph proposal already has too few stops to reach any global optimum without insertion in 247 of 250 hotspot runs. The initial count cap implies a mean gap of at least 3.00%. Exhaustive small tests independently check each term. The larger insertion study below changes one site at a time and cannot certify global optimality.

### What the insertion diagnostic measures

The [insertion observations](../results/wasa_insertion.json) come from 50 new uniform layouts with 500 sensors. Each row averages five seeds on those layouts. The component columns are aircraft energy in kJ and battery-weighted radio cost, including the preference weight, in kJ-eq. The total column gives mean and sample SD across seed means. Displayed components can differ from the total by rounding.

| Method | Stage | Heads | Aircraft | Radio | Total (kJ-eq) |
|---|---|---:|---:|---:|---:|
| AeroGraph | initial | 70.0 | 87.99 | 96.29 | 184.28 ± 2.70 |
| AeroGraph | final | 185.8 | 105.82 | 37.23 | 143.05 ± 0.46 |
| KM grid | initial | 58.4 | 99.99 | 59.55 | 159.54 ± 0.17 |
| KM grid | final | 184.7 | 106.88 | 34.68 | 141.56 ± 0.12 |

The change in the gap (AeroGraph minus KM grid) is -23.25 kJ-eq, with a paired 95% interval of [-24.05, -22.43] and Holm-adjusted p = 5.33e-15. The gap narrows on every layout after seed averaging. The final cost still favors the grid on 47 of 50 layouts. AeroGraph already used more stops before this diagnostic, so stop count alone cannot explain the difference. The reported 60,539 accepted moves across the two methods use additional work beyond the three JPR edit budgets. No time for acceleration, turning or establishing each new link enters the constant-rate flight model.

### Shared inputs and inference

The [split audit](../results/wasa_splits.json) replays 72,000 training draws and 240 validation cases across the five seed streams. None of the 800 main test layouts repeats the same combination of size, distribution and generator seed. Checking generator seeds alone reveals eight distinct matches, with eleven uses across deployment and condition streams. Four of the matches reproduce some coordinates in a uniform deployment or message cloud.

| Input stream | Zero-based indices excluded | Treatment |
|---|---|---|
| Uniform, 100 sensors | 30, 39 | Drop both from all corresponding tests, including diagnostics and operators |
| Hotspots, 200 sensors | 2, 20 | Drop both |
| First additional uniform cohort | 7 | Drop the partner as well for the uniform-to-clustered difference |
| Repeated flights | 2 | Drop every round of the deployment |
| Pre-flight failures | 16 | Drop the layout |
| Original message clouds | 42 | Drop pair 21 |
| Urban scenes | 2, 20 | Combine with the two uniform-layout exclusions |
| Mid-flight mask | 28 | Combine with the two uniform-layout exclusions |

The second [layout replication](heldout.md) and the second [message study](message_bound.md) use separate ranges outside the training and validation generators' support. The original runs remain available. Reusing a fixed seed for another purpose does not by itself imply duplicated data. Excluding all such input matches tests sensitivity to even this possibility. The [protocol](protocol.md) specifies which streams are checked and where the full and restricted inferences are stored.

### Changes after omitting shared input seeds

In the [split sensitivity report](split_sensitivity.md), the only change of a within-family signed-rank decision at 5% is time to 25% loss with a single greedy proposal and no refinement. AeroGraph's mean advantage over GAT-DRL is 0.78 rounds on 20 layouts and 0.69 on the 19 retained layouts. The adjusted probability changes from 0.040 to 0.078. The direction of the mean changes for the first death against one-start KM with JPR and for time to 10% loss against greedy Seq2Seq-RL. Both are small differences with inconclusive tests. The two within-family sign decisions that change concern unrefined survival at round 20 against GAT-DRL and round 30 against Seq2Seq-RL.

### Joint geometry versus adding separate detours

Across all 50 urban scenes, the [geometry audit](../results/wasa_urban_geometry.json) compares 252,500 unordered legs. Additive and joint distances differ by more than a centimeter on 19,273 legs. The largest discrepancy is 29.68 m. The largest triangle-inequality violation is 23.57 m with separate detours and below 1e−6 m with joint routing. Rescoring the 250 stored proxy-selected AeroGraph tours under joint distances changes total length by at most 0.332 mm. This last finding concerns the selected tours only. The broader test explains why the implementation uses joint routing even though many short legs are unaffected. The earlier one-start K-means run reused one order across policy seeds. The revised urban study runs all five restart streams and checks their orders against the first proposals in the classical suite.

## Editorial and release controls

The release compares the author and institute block, the class and the bibliography style with their v5 digests. Every empirical decimal and multi-digit count outside the generated tables has a source label in `paper_metrics.json`. The topology audit now covers 800 distinct deployment draws and 1,100 layout–radius checks. The original and revised coverage predicates agreed on all 1,100 checks. Boundary-specific unit tests exercise the difference at distances much closer to the radio threshold.

The title, abstract and conclusion distinguish message magnitude, solution cost and the role of the search budget. The original author and affiliation block is unchanged. The [bibliography audit](references.md) lists the publication records. The ZIP contains only the manuscript source, cited bibliography, unmodified Springer class and style, and five vector figures. Older unused plots live outside the Overleaf project.

The release tool verifies the archive against the tracked sources, compiles in an empty directory and checks for unresolved citations, reference warnings, box diagnostics, missing glyphs, unembedded fonts and raster graphics. The expected first-pass citation messages clear when BibTeX and the two final passes finish. Rendered proofs are build artifacts, separate from the vector PDFs intended for publication.

Before writing a ZIP or a PDF, the standalone builder also checks the marked values, their source positions and every generated table row against the numerical report. The [figure record](../results/wasa_figure_render.json) binds the bytes of the numerical plot data and plotting program to the five PDFs. The plotter collects a complete set in memory before writing any file, so skipping a figure cannot pass off an existing figure as a new one. These checks catch stale or mixed files. The full numerical rebuild separately derives each plotted series from the simulation records.

A separate [retrospective check](relative_effects.md) recomputes the percentage effects from paired observations. It checks the numerator against the original differences by seed and by layout. For gap closure it also checks the initial and final gaps independently. All 12 percentages agree with the point estimates derived for the paper. No bootstrap sample has a nonpositive denominator. The reported 95% intervals describe layout variation at the fitted weights. The interval at five seconds includes 50%, so the data do not establish that less than half the gap is closed.

## Independent training replay

The [source-only check](retraining.md) matched the 40 factorial fits and 15 refits, including all recorded scores. Their selected states have 50 distinct digests. A refitted AeroGraph and the corresponding all-mean pooling model use identical settings and produce identical tensors at each seed. The five interim and final Git records are consistent. The historical primary networks are covered by the separate validation audit. Their missing initialization records still limit claims about reproducing the original training process.
