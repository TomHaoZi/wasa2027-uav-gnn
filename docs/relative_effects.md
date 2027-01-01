# Uncertainty in the relative effects

The study reports absolute cost differences with paired tests. Several conclusions also express effects as percentages. This retrospective analysis estimates the sampling variation in those percentages on the same observations. The point estimates and absolute differences were available when the analysis was designed. It adds no new hypotheses, trials or independent observations.

## Quantities and units

For a cost comparison, let $X$ be the cost of the named policy and $Y$ the reference cost. Report $100\,\overline{(X-Y)}/\bar Y$. A negative result means lower cost than the reference. Include the four direct comparisons in the abstract.

- With 200 sensors, compare the policy trained with a sum only at the final pointer to its all-mean counterpart. Both use greedy decoding.
- With 100 sensors, compare the archived AeroGraph policy to fixed-count K-means on both uniform layouts and hotspots, using 16 proposals and JPR.
- With 500 sensors, compare that policy to varied-count K-means on the uniform scaling layouts at the same proposal and refinement budgets.

For the [insertion analysis](insertion.md), let $D_b$ and $D_a$ be policy cost minus KM grid cost before and after inserting additional stops in **both** tours. Estimate $100\,\overline{(D_b-D_a)}/\overline{D_b}$. This measures the fraction of the initial mean gap closed. Use the separate 500-sensor deployments for this calculation. Include all [setup times](stop_time.md) for the archived AeroGraph policy and the zero-delay results for all three [refitted architectures](refits.md). Do not cap the percentage at 100 or average the ratios of individual layouts.

## Pairing and interpretation

Each row uses five paired seeds and 50 layouts. Average over seeds **within** layout. Draw 10,000 samples of 50 layout indices with replacement using NumPy's default generator initialized with 1771, as in the [absolute comparisons](protocol.md#paired-inference). Carry every policy, reference, stage and seed at a sampled layout together. Compute the ratio from the two resampled means, then take its 2.5th and 97.5th percentiles with linear interpolation. Report the smallest denominator among the draws. A nonpositive observed denominator makes the percentage undefined. If a resampled denominator is nonpositive, withhold the interval and report the count. Do not discard or redraw problematic samples.

The intervals are marginal and conditional on the supplied policies. As a separate stability check, remove each seed row once from both terms, keep all layouts and recompute the percentage. Give the range only if all five denominators remain positive. This check describes sensitivity to the fitted policies and restart streams. It does not quantify uncertainty over future training runs.

Keep the original exact two-sided signed-rank tests and Holm families for the additive differences and changes in gap. A test of symmetry in those differences and a percentile interval for a ratio of means answer different questions. The intervals do not imply family-wise error control. The analysis includes the original cohorts, with the [exclusion analysis](split_sensitivity.md) reported separately for the additive comparisons.

## Results

All effects and interval endpoints below are percentages. The denominator columns give the observed mean and smallest resampled mean in kJ-eq. The last column reports the within-family adjusted probability for the original **additive** contrast. The [JSON record](../results/wasa_relative_effects.json) retains both terms by layout, the five omission results and the numbers of nonpositive denominators.

### Cost relative to the reference

| Comparison | Effect | 95% interval | Omit one seed | Mean denominator | Draw minimum | Invalid draws | Additive Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pointer sum vs. mean, 200 | 77.76 | [74.63, 80.92] | [77.09, 78.42] | 110.185 | 108.510 | 0 | 7.82e-14 |
| AeroGraph vs. fixed KM, 100 uniform | -4.82 | [-5.25, -4.37] | [-4.86, -4.73] | 72.116 | 70.855 | 0 | 1.95e-14 |
| AeroGraph vs. fixed KM, 100 hotspots | 8.92 | [7.68, 10.14] | [8.76, 9.10] | 46.314 | 44.363 | 0 | 7.11e-14 |
| AeroGraph vs. KM grid, 500 uniform | 14.94 | [14.46, 15.41] | [14.34, 15.42] | 158.960 | 158.168 | 0 | 3.91e-14 |

### Gap closed after insertion on the 500-sensor cohort

| Comparison | Effect | 95% interval | Omit one seed | Mean denominator | Draw minimum | Invalid draws | Additive Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| AeroGraph, 0 s | 93.96 | [92.86, 95.07] | [93.18, 94.59] | 24.746 | 22.847 | 0 | 5.33e-15 |
| AeroGraph, 0.5 s | 91.88 | [90.64, 93.11] | [90.81, 92.79] | 25.719 | 23.946 | 0 | 2.84e-14 |
| AeroGraph, 1 s | 87.50 | [86.14, 88.85] | [86.04, 88.66] | 26.692 | 25.037 | 0 | 2.84e-14 |
| AeroGraph, 2 s | 76.90 | [75.28, 78.51] | [74.79, 78.49] | 28.638 | 27.050 | 0 | 2.84e-14 |
| AeroGraph, 5 s | 48.12 | [46.18, 50.09] | [45.36, 49.94] | 34.475 | 31.513 | 0 | 2.84e-14 |
| Refitted AeroGraph, 0 s | 94.50 | [93.65, 95.32] | [93.22, 95.83] | 28.261 | 26.427 | 0 | 2.66e-14 |
| Refitted GAT-DRL, 0 s | 96.42 | [95.50, 97.35] | [95.61, 97.05] | 30.977 | 29.473 | 0 | 2.66e-14 |
| Refitted Seq2Seq-RL, 0 s | 92.74 | [91.59, 93.84] | [91.44, 93.82] | 27.962 | 26.584 | 0 | 2.66e-14 |
