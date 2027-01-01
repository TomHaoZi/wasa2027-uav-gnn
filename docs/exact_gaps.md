# Locating the optimality gap

This is a diagnostic on the two existing 15-sensor suites, designed after observing the aggregate optimality gaps. It uses all 50 layouts of each type and all five seeds, with 16 proposals and JPR for each constructor. It does not select or retrain policies. We recover and store the refined tours of AeroGraph and fixed-count K-means by repeating the original decoding calls, then verify their costs, stop counts and flight lengths against the [matched search results](../results/wasa_search_control.json). The [variable-count runs](../results/wasa_count_control.json) already retain every tour.

## Three constrained optima

Let $H$ be the set of stops of a returned order $\pi$ and let $m=|H|$. Write $F(H)$ for the cheapest ordering of $H$, $C(m)$ for the cheapest feasible plan with exactly $m$ stops and $E^*$ for the unrestricted optimum. The same constant-rate objective and nearest-head assignment apply throughout. The three nested relaxations give the identity

$$
\frac{100(E(\pi)-E^*)}{E^*}
= \frac{100(E(\pi)-F(H))}{E^*}
+ \frac{100(F(H)-C(m))}{E^*}
+ \frac{100(C(m)-E^*)}{E^*}.
$$

The terms measure the cost of **order**, **placement given the count**, and **count after optimizing placement and order**, respectively, in percentage points of the optimality gap. All are nonnegative. The count is the final number of heads, which can differ from the initial number of clusters used by K-means. Conditioning on count allows the choice of sites to change the best order too. This decomposition follows the stated sequence of relaxations. Its components are not independent causal effects. It describes these small instances only.

## Verification and analysis

[The verifier](../run_exact_gaps.py) calculates closed tour lengths for all subsets by extending depot paths one stop at a time. Every distance to a potential serving head must be distinct for each sensor. For each covering mask, it aggregates the assigned loads by head and adds reception, transmission, hover and cruise costs. It checks all Bellman inequalities, coverage counts and the optimum against the original solver. A witness order for each feasible count and each returned head set is scored again by the simulator. A Bellman inequality bounds a state value above by the cost of every extension into it. Together with the depot base cases these inequalities make the computed value a lower bound on every path by induction. A feasible witness attaining the bound proves optimality up to the floating-point tolerances in the verifier. Differences below $10^{-7}$ J-eq are treated as numerical zero.

We calculate each component per layout before averaging. Each layout contributes one mean difference over the five seeds. Compare AeroGraph with fixed-count K-means and KM grid separately on each type of layout, for the total gap and all three components. These 16 comparisons form one Holm family. The [paired report](paired_results.md) also gives exact sign tests, leave-one-seed-out sensitivity and a pooled Holm adjustment. The [raw record](../results/wasa_exact_gaps.json) retains the ordered witnesses, costs, feasible counts, decomposition, seed means and intervals.

## What a refinement without insertions can reach

After inspecting the distribution of the final head counts we added a second, exploratory diagnostic. It uses the same complete suites and parameters. For an input with $m$ stops, define $L(m)=\min_{j\le m} C(j)$, treating infeasible counts as having infinite cost. A procedure that never adds a stop must end at some count $j\le m$. Its cost is at least $C(j)\ge L(m)$. Thus $100(L(m)-E^*)/E^*$ is an unavoidable gap even for a perfect optimizer with this count limit. This is a lower bound, not a guarantee that a local edit will realize it.

Record the winning proposal before JPR and the returned plan. Check the initial scores against the original proposal logs. Compute the lower bound separately at both counts. The first bound applies to the original refinement and the second to any further refinement without insertions. The second bound cannot be smaller than the first. Both can be smaller than the fixed-count component above. We compare AeroGraph to both baselines at both stages in each layout type. The eight paired comparisons form a separate family and also enter the pooled adjustment. These measurements diagnose a restriction of the move set. They do not establish that changing the number of heads alone would produce the unrestricted optimum.

## Findings

Each cell gives the mean in percentage points and the sample standard deviation across the five means over layouts. The terms add before rounding.

| Layout | Constructor | Order | Placement | Count | Total |
|---|---|---:|---:|---:|---:|
| Uniform | AeroGraph | 0.095 ± 0.070 | 1.009 ± 0.264 | 1.996 ± 0.072 | 3.100 ± 0.377 |
| Uniform | Fixed KM | 0.167 ± 0.068 | 0.938 ± 0.193 | 1.343 ± 0.216 | 2.448 ± 0.236 |
| Uniform | KM grid | 0.182 ± 0.033 | 0.715 ± 0.130 | 1.208 ± 0.187 | 2.105 ± 0.124 |
| Hotspots | AeroGraph | 0.003 ± 0.004 | 1.574 ± 0.272 | 3.354 ± 0.174 | 4.930 ± 0.300 |
| Hotspots | Fixed KM | 0.018 ± 0.018 | 1.290 ± 0.200 | 0.406 ± 0.057 | 1.714 ± 0.149 |
| Hotspots | KM grid | 0.010 ± 0.011 | 1.301 ± 0.143 | 1.371 ± 0.254 | 2.682 ± 0.158 |

The verification covers 1,500 returned tours and 1,391,296 feasible sets across the 100 layouts. The largest positive excess in any Bellman inequality is 2.27e-13 m, consistent with floating-point rounding.

On hotspots the mean count component of AeroGraph exceeds that of fixed KM by 2.948 percentage points (95% interval [2.297, 3.682], within-family adjusted p = 1.14e-13). This difference concerns the best plan achievable at the final count. It is distinct from the test of the actual cost difference in Table 2, which uses absolute costs and the matched-search family. The count component is also the largest term of AeroGraph on uniform layouts. These small-instance optima do not bound the cost of larger deployments.

### Reachability before and after JPR

The percentages are mean excess costs of the best plan under the indicated cap, relative to the optimum on the same layout. The counts give runs that rule out every global optimum. Each column of counts includes five runs on each of 50 layouts. The paired tests use the 50 layouts.

| Layout | Constructor | Proposal cap | Excluded | Returned cap | Excluded |
|---|---|---:|---:|---:|---:|
| Uniform | AeroGraph | 1.455% | 213/250 | 1.996% | 235/250 |
| Uniform | Fixed KM | 0.585% | 162/250 | 1.342% | 228/250 |
| Uniform | KM grid | 0.846% | 112/250 | 1.182% | 173/250 |
| Hotspots | AeroGraph | 3.005% | 247/250 | 3.354% | 247/250 |
| Hotspots | Fixed KM | 0.042% | 41/250 | 0.386% | 178/250 |
| Hotspots | KM grid | 0.951% | 179/250 | 1.369% | 230/250 |

For the winning proposals on hotspots the mean excess under the AeroGraph cap is 2.963 percentage points higher than under the fixed KM cap (95% interval [2.312, 3.713], adjusted p = 1.42e-14). A better score after pruning can coincide with a higher lower bound on any further search without insertions. A local improvement and a restriction on later choices are different effects.
