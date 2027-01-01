# How much can inserting stops recover?

This is an exploratory follow-up to the [count bound](exact_gaps.md) and the [large-instance insertion experiment](insertion.md). Those results motivated this question. This plan fixes the added comparisons before running them, using existing tours and deployments. The study has no external registration.

## Question and sample

When a proposal has too few stops to attain the optimum, adding stops may help. Even the best sequence of additions must keep the existing heads in their original relative order. We measure the price of this restriction separately from the performance of the greedy insertion rule.

Use every returned JPR tour in [the exact small-instance data](../results/wasa_exact_gaps.json). There are 50 uniform and 50 clustered deployments of 15 sensors. Each deployment has three methods (AeroGraph, fixed-count K-means and KM grid) with training or restart seeds 0 through 4, giving 1,500 ordered tours. Keep the original 16 proposals, scoring, radio range and JPR edits. Apply identical [best-improvement insertion](insertion.md) to every returned tour. Keep every outcome, including unchanged tours and exact ties.

## Four reference costs

For a given JPR tour $T$ let $H$ be its stop set. Calculate the following quantities in the constant-rate model.

- $G$ is the cost after greedy insertion to exhaustion, keeping the visit order of all existing stops.
- $A$ is the minimum over tours containing $T$ as a subsequence. The tour may contain any subset of the remaining sensors in any gaps. It may equal $T$.
- $B$ is the minimum over all tours containing $H$, allowing arbitrary reordering.
- $E^*$ is the unrestricted optimal cost.

By feasible set inclusion, $E(T)\ge G\ge A\ge B\ge E^*$. The residual gap after greedy insertion is the sum of three nonnegative terms, measured in percentage points relative to the optimum on the same layout.

$$
100\frac{G-E^*}{E^*}
=100\frac{G-A}{E^*}+100\frac{A-B}{E^*}+100\frac{B-E^*}{E^*}.
$$

The terms respectively measure the cost of the greedy rule relative to the best ordered extension, of keeping the relative order, and of retaining all original heads. An optimal extension may need a temporary increase in cost. It bounds the best possible solution if arbitrary additions are permitted, including nonmonotone sequences. This decomposition depends on the specified order of relaxations. The optimum with fixed original heads can select additional heads, unlike the fixed-set reference in the earlier decomposition.

## Computation and checks

Use the same sensor assignments and check for distance ties before optimizing visit order. Compute $B$ by minimizing over all supersets in the existing unconstrained subset dynamic program. Compute $A$ by requiring that the mandatory stops visited in every prefix are a prefix of $T$. Retain an attaining order and rescore it independently in the simulator for each optimum. Check the Bellman bounds and verify on small instances by enumerating permutations. Store the initial order, the accepted insertion trajectory, its terminal marginal cost, both optimal extensions and the gaps for every run. Use the original insertion acceptance threshold of $10^{-6}$ J-eq, with $10^{-7}$ J-eq for numerical equality of exact costs.

## Comparisons

Use the excess over the unrestricted optimum in percentage points, before rounding. For each layout type and each of the two classical comparators, compare AeroGraph minus the comparator on (i) the gap after greedy insertion and (ii) the change of this between-method difference from JPR to insertion. These eight contrasts form one Holm family and also enter the study-wide adjustments. Follow the [paired analysis](protocol.md) with seed averaging within each layout, exact signed-rank and sign tests, paired bootstrap intervals and omission of each individual seed. Treat the mechanically nonnegative components and one-method improvements as descriptive quantities only. The small instances have exact optima. They cannot establish an optimality gap at 500 sensors.
