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

## Ordered subset recurrence

Let $m$ be the length of $T$ and let $U$ contain the $r=N-m$ optional heads. A state $(p,S,j)$ records a path starting at the depot, visiting exactly the first $p$ heads of $T$ in their prescribed relative order and the optional set $S\subseteq U$, and ending at $j$. The only legal endpoints are members of $S$ and, for $p>0$, the last mandatory head $T_p$. The depot is an endpoint only for the empty path. Initialize that path at zero and every other path at infinity. For each state of finite length $D(p,S,j)$, allow exactly two kinds of transition.

1. For each $x\in U\setminus S$, extend to $(p,S\cup\{x\},x)$ by adding $d_{jx}$.
2. If $p<m$, extend to $(p+1,S,T_{p+1})$ by adding $d_{j,T_{p+1}}$.

Take the minimum over incoming edges. Both transitions increase $p+|S|$ by one. Removing the last stop from any admissible prefix gives one of the two predecessor types, so induction gives the shortest length for every state. At $p=m$ add the edge to the depot and minimize over endpoints separately for every optional subset. Since $T$ already covers the layout, every such superset covers it too. Distinct sensor distances make the ground term independent of the order. Replacing the unconstrained cruise cost in the subset table by the ordered cruise cost and taking the minimum over subsets gives $A$. Skipping this replacement gives $B$. With the unrestricted table available, the ordered program takes $O((m+1)(r+1)^2 2^r)$ work and $O((m+1)(r+1)2^r)$ space per original tour.

The solver uses incoming minima. An independent check enumerates the outgoing transitions above and verifies that each successor value is at most its predecessor value plus edge length, to tolerance. These inequalities make the computed values lower bounds on all corresponding paths. A feasible order attaining the best closed cost certifies the minimum up to numerical tolerance. The simulator then recomputes the order, load and energy checks using the original positions and battery fractions. The [enumeration tests](../tests/test_extensions.py) use all nonempty ordered subsets of five nodes as mandatory subsequences, checking both constrained minima by full enumeration for each. The test suite includes a singleton and intentionally perturbed state values.

## Measured outcomes

The [observation file](../results/wasa_extensions.json) retains all 1,500 trajectories, including unchanged tours. The exhaustive check made 294,111 independent calls to score candidate additions across all steps, including the final scans. The largest excess in an ordered Bellman inequality was below 4.55e−13 m. The `candidate_gaps_including_terminal` field counts all candidate and position pairs scanned.

Entries are means in percentage points relative to the unrestricted optimum. In the last three cost columns, the unrounded terms add to the post-insertion gap. The last column counts post-insertion optimum hits out of 250 policy or restart runs. Inference uses the 50 layouts for each type.

| Layout | Constructor | Before | After | Greedy choices | Fixed order | Retained heads | Hits |
|---|---|---:|---:|---:|---:|---:|---:|
| Uniform | AeroGraph | 3.100 | 0.497 | 0.012 | 0.147 | 0.337 | 155 |
| Uniform | Fixed KM | 2.448 | 0.556 | 0.004 | 0.251 | 0.300 | 158 |
| Uniform | KM grid | 2.105 | 0.574 | 0.003 | 0.218 | 0.353 | 169 |
| Hotspots | AeroGraph | 4.930 | 0.373 | 0.057 | 0.083 | 0.233 | 112 |
| Hotspots | Fixed KM | 1.714 | 0.775 | 0.003 | 0.050 | 0.722 | 88 |
| Hotspots | KM grid | 2.682 | 0.577 | 0.010 | 0.057 | 0.510 | 92 |

On hotspots, allowing insertions changes the difference between AeroGraph and fixed KM by −3.618 percentage points (95% paired interval [−4.449, −2.859], family-adjusted signed-rank p = 1.42e−14). The corresponding change against KM grid is −2.453 points [−3.296, −1.668], adjusted p = 2.17e−7. Both comparisons favor the change in the relative performance of AeroGraph. They do not by themselves determine which starting method is better after insertion.

The remaining difference against fixed KM on hotspots is −0.402 points [−0.671, −0.148]. The within-family signed-rank result (p = 0.023) is sensitive to the choice of test. AeroGraph has a smaller gap on 31 layouts, a larger gap on 17 and a tie on two. The adjusted two-sided sign test gives p = 0.238. Against KM grid the difference is −0.204 points [−0.394, −0.016], with adjusted signed-rank p = 0.220. The interval is pointwise for the mean. It need not agree with a multiplicity-adjusted test of symmetry. Both post-insertion comparisons on uniform deployments are inconclusive. The [paired results](paired_results.md) include the full eight-test family, sign tests and study-wide adjustments.

The largest residual term for all six rows is the constraint on the original head set. For AeroGraph on hotspots, the total residual is 0.373 points. Keeping the original set costs 0.233 points even with free reordering and any number of additional stops. Requiring the original order adds 0.083 and choosing insertions greedily adds 0.057. These estimates apply only to the small instances and the specified nesting of the constraints.
