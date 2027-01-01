# Does a fixed delay at each stop change the benefit of adding heads?

At constant upload rate, distributing the same traffic over more stops leaves aggregate upload time unchanged. The [insertion study](insertion.md) found a large reduction in the cost gap under this assumption. In a deployment, each stop might have a setup delay that cannot overlap with data transfer. This test isolates that assumption. It reuses the earlier simulated layouts and their published zero-delay results. The positive-delay protocol below was fixed before measuring the new outcomes. It is an internal sensitivity analysis.

## Design

- Use all 50 uniform deployments of 500 sensors from generator seeds 180000 through 180049, all five policy or restart seeds 0 through 4 and both constructors, AeroGraph and KM grid. Start from their recorded 16-proposal JPR orders. Freeze proposal selection, JPR, loads, rates and battery fractions. The comparison asks what happens to subsequent insertions when a fixed delay is charged to **every** head. A constructor trained or run with the delay in its objective might produce different starting orders.
- Define $E_\tau(\pi)=E(\pi)+P(0)\tau|\pi|$ in J-eq. Simulate 0.5, 1, 2 and 5 seconds of additional hover per head. The depot incurs no delay. These values bracket short and long setup times for sensitivity analysis. They are scenario settings without empirical calibration. Zero seconds is a consistency check against the earlier experiment.
- For each setting run the best-improving single-stop insertion rule with the same strict threshold of $10^{-6}$ J-eq, candidate set and tie order. Rescore each selected tour in the simulator. Record the number of accepted edits, initial and final costs, terminal best change and the original order and edits by reference to the earlier observation file. Check the stopping decisions independently using the full zero-delay trajectory.
- Let $D_\tau^b$ and $D_\tau^a$ denote AeroGraph minus KM grid before and after insertion. For each positive delay test both differences, the gap change $C_\tau=D_\tau^a-D_\tau^b$ and the interaction $C_\tau-C_0$. A positive interaction means the relative gain for AeroGraph is smaller than at zero delay. Average the five paired differences within each layout. Use the [same two-sided tests and intervals](protocol.md) as in the main study with a single 16-test Holm family, retaining all outcomes in the study-wide correction. The primary zero-delay comparisons stay in their original family.
- Describe the fraction of the mean starting gap removed as $-\overline{C}_\tau/\overline{D}^b_\tau$ when the denominator is positive. This is a ratio of means. Use the additive change and interaction for inference. Within-method savings are nonnegative by construction.

## Why a prefix suffices

For a given tour every insertion adds exactly one head. Thus the cost change of each candidate increases by the same $P(0)\tau$. The ranking of candidate and gap pairs is unchanged, including ties. By induction the trajectory with a nonnegative delay follows the same sequence until its first rejection. If the next unpenalized saving is at most $P(0)\tau+10^{-6}$ J-eq, the delayed search terminates. A search that stops cannot access later moves even if one would have had a larger saving.

The prefixes are nested as the delay grows. This argument does not require monotone marginal savings. Testing a subsequence of individually profitable edits or minimizing the cost over all prefixes can give a different answer. The rule certifies termination against single insertions alone. It says nothing about exchanging heads, changing the order or rerunning the initial constructors.

## Measured results

The [observations](../results/wasa_stop_time.json) cover all 2,500 runs, counting the zero-delay check. Each of the 500 original JPR tours is the starting point for each of five delay settings. Every independently optimized order and accepted move agrees with the predicted prefix, including its stopping point. The file stores the number of edits to take from the [reference trajectory](../results/wasa_insertion.json) for each seed, layout and planner. The reference file's SHA-256 digest is recorded with the observations. The simulator checks all accepted moves and each terminal minimum.

The cost columns give AeroGraph minus KM grid, in kJ-eq. Head counts are averages at the end of insertion. The final column measures the fraction of the mean starting gap removed at that setting.

| Extra seconds per head | AeroGraph heads | Grid heads | Initial gap | Final gap | Gap removed |
|---:|---:|---:|---:|---:|---:|
| 0 | 185.82 | 184.70 | 24.746 | 1.496 | 93.96% |
| 0.5 | 126.14 | 114.08 | 25.719 | 2.088 | 91.88% |
| 1 | 108.19 | 91.26 | 26.692 | 3.336 | 87.50% |
| 2 | 94.27 | 72.74 | 28.638 | 6.616 | 76.90% |
| 5 | 81.87 | 60.22 | 34.475 | 17.886 | 48.12% |

The interaction below subtracts the gap change at zero delay from that at the specified delay. Intervals are marginal 95% paired bootstrap intervals for the mean interaction over 50 layouts. The last column uses a two-sided exact signed-rank test adjusted over all 16 contrasts.

| Extra seconds per head | Gap change (kJ-eq) | Interaction (kJ-eq) | Interval (kJ-eq) | Adjusted p |
|---:|---:|---:|---:|---:|
| 0.5 | −23.632 | −0.381 | [−0.473, −0.292] | 6.27e−10 |
| 1 | −23.356 | −0.105 | [−0.255, +0.041] | 0.261 |
| 2 | −22.022 | +1.229 | [+0.983, +1.467] | 1.27e−11 |
| 5 | −16.589 | +6.662 | [+6.229, +7.084] | 2.84e−14 |

The fraction removed decreases at each tested setting. The absolute gap reduction need not follow the same pattern. At half a second it grows by 0.381 kJ-eq while the fraction falls. AeroGraph starts with 11.548 more heads on average, so the delay increases the starting gap as well. At five seconds the absolute reduction falls by 6.662 kJ-eq relative to zero delay. KM grid has the lower final mean at every setting. All comparisons apply to the same starting orders, constant upload rate and assumed hover power. Changing the flight dynamics or selecting the starting tours under the penalized objective could change these results.
