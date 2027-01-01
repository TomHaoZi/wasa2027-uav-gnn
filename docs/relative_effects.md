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
