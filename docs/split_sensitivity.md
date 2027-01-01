# Sensitivity to shared input seeds

Of 454 contrasts, 124 lose observations when excluding 8 generator seeds also found in training or validation. The [split audit](audit.md) gives the indices. The [protocol](protocol.md) describes the paired exclusions. The primary estimates are in [the complete tables](paired_results.md).

The decision threshold is p < 0.05. The first row below compares directions regardless of significance. Other rows identify threshold crossings after each type of multiplicity adjustment. A changed p-value may affect other contrasts in the same Holm procedure.

| Check | Changes | Affected contrasts |
|---|---:|---|
| Mean direction | 2 | `life_matched/km_fnd`, `life_single/Seq2Seq-RL_tnd10` |
| Signed rank, family | 1 | `life_single/GAT-DRL_tnd25` |
| Signed rank, study | 0 | None |
| Sign, family | 2 | `life_single/GAT-DRL_alive_r20`, `life_single/Seq2Seq-RL_alive_r30` |
| Sign, study | 1 | `grid_transfer/pre` |

The table includes every contrast with omitted units and any further changes listed above. Columns show full → restricted values. Rank and sign probabilities use within-family Holm adjustment. The [JSON](../results/wasa_split_sensitivity.json) also includes all remaining sample sizes, intervals and study-wide probabilities. The [independent check](../inference_audit.py) regenerates the inferences from layout differences.

| Family | Contrast | Unit | Pairs | Mean | Rank Holm | Sign Holm |
|---|---|---|---:|---:|---:|---:|
| `control` | `clustered200` | kJ-eq | 50 → 48 | 7.841 → 7.955 | 1.95e-14 → 7.11e-14 | 1.95e-14 → 7.11e-14 |
| `control` | `uniform100` | kJ-eq | 50 → 48 | -3.475 → -3.467 | 1.95e-14 → 7.11e-14 | 1.95e-14 → 7.11e-14 |
| `count_grid` | `clustered200_aero` | kJ-eq | 50 → 48 | 9.148 → 9.253 | 3.91e-14 → 1.07e-13 | 3.91e-14 → 1.21e-13 |
| `count_grid` | `clustered200_fixed` | kJ-eq | 50 → 48 | 1.306 → 1.297 | 4.39e-13 → 1.76e-12 | 4.82e-10 → 1.58e-09 |
| `count_grid` | `uniform100_aero` | kJ-eq | 50 → 48 | 0.2157 → 0.2321 | 0.7 → 0.7 | 1 → 1 |
| `count_grid` | `uniform100_fixed` | kJ-eq | 50 → 48 | 3.691 → 3.699 | 3.91e-14 → 1.07e-13 | 3.91e-14 → 1.21e-13 |
| `heldout` | `interaction_fixed` | kJ-eq | 50 → 49 | 6.858 → 6.847 | 1.07e-14 → 1.42e-14 | 1.07e-14 → 1.42e-14 |
| `heldout` | `interaction_grid` | kJ-eq | 50 → 49 | 3.365 → 3.342 | 1.53e-11 → 3.06e-11 | 7.42e-11 → 1.4e-10 |
| `heldout` | `uniform_fixed` | kJ-eq | 50 → 49 | -3.454 → -3.477 | 1.07e-14 → 1.42e-14 | 1.07e-14 → 1.42e-14 |
| `heldout` | `uniform_grid` | kJ-eq | 50 → 49 | 0.2485 → 0.2402 | 0.362 → 0.418 | 0.672 → 0.775 |
| `expanded` | `clustered200` | kJ-eq | 50 → 48 | 8.466 → 8.59 | 1.95e-14 → 4.97e-14 | 1.95e-14 → 7.82e-14 |
| `expanded` | `uniform100` | kJ-eq | 50 → 48 | -2.092 → -2.075 | 3.95e-12 → 1.58e-11 | 2.22e-10 → 7.88e-10 |
| `components` | `clustered200_flight` | kJ-eq | 50 → 48 | -3.248 → -3.258 | 6.39e-14 → 2.13e-13 | 1.63e-12 → 5.22e-12 |
| `components` | `clustered200_ground` | kJ-eq | 50 → 48 | 11.09 → 11.21 | 5.86e-14 → 1.35e-13 | 5.86e-14 → 1.49e-13 |
| `components` | `clustered200_heads` | heads | 50 → 48 | 2.32 → 2.088 | 0.000182 → 0.000554 | 0.00329 → 0.00762 |
| `components` | `uniform100_flight` | kJ-eq | 50 → 48 | 2.7 → 2.731 | 1.74e-13 → 6.96e-13 | 3.17e-11 → 9.2e-11 |
| `components` | `uniform100_ground` | kJ-eq | 50 → 48 | -6.176 → -6.197 | 5.86e-14 → 1.35e-13 | 5.86e-14 → 1.49e-13 |
| `components` | `uniform100_heads` | heads | 50 → 48 | 11.66 → 11.62 | 5.86e-14 → 1.35e-13 | 5.86e-14 → 1.49e-13 |
| `control_stages` | `clustered200_change` | kJ-eq | 50 → 48 | -1.513 → -1.514 | 3.91e-14 → 1.21e-13 | 3.91e-14 → 1.35e-13 |
| `control_stages` | `clustered200_proposal` | kJ-eq | 50 → 48 | 9.355 → 9.469 | 3.91e-14 → 1.21e-13 | 3.91e-14 → 1.35e-13 |
| `control_stages` | `uniform100_change` | kJ-eq | 50 → 48 | -0.9765 → -1.029 | 1.62e-09 → 5.16e-10 | 3.57e-07 → 1.5e-07 |
| `control_stages` | `uniform100_proposal` | kJ-eq | 50 → 48 | -2.499 → -2.438 | 8.57e-12 → 3.16e-11 | 4.82e-10 → 1.71e-09 |
| `scaling` | `clustered200_GAT-DRL` | kJ-eq | 50 → 48 | -0.6033 → -0.6262 | 0.0223 → 0.0236 | 0.0052 → 0.00378 |
| `scaling` | `clustered200_Seq2Seq-RL` | kJ-eq | 50 → 48 | -1.037 → -1.049 | 0.00429 → 0.00575 | 0.014 → 0.0108 |
| `scaling` | `clustered200_km` | kJ-eq | 50 → 48 | 4.767 → 4.839 | 7.82e-14 → 2.98e-13 | 1.99e-12 → 7.31e-12 |
| `scaling` | `uniform100_GAT-DRL` | kJ-eq | 50 → 48 | -0.157 → -0.1588 | 1 → 1 | 1 → 1 |
| `scaling` | `uniform100_Seq2Seq-RL` | kJ-eq | 50 → 48 | -0.3349 → -0.3461 | 0.207 → 0.192 | 0.714 → 0.654 |
| `scaling` | `uniform100_km` | kJ-eq | 50 → 48 | -9.444 → -9.345 | 4.8e-14 → 1.63e-13 | 4.8e-14 → 1.63e-13 |
| `single` | `clustered200_GAT-DRL` | kJ-eq | 50 → 48 | -1.256 → -1.295 | 0.356 → 0.365 | 1 → 1 |
| `single` | `clustered200_Seq2Seq-RL` | kJ-eq | 50 → 48 | -4.607 → -4.48 | 2.84e-11 → 9.75e-11 | 9.27e-10 → 2.63e-09 |
| `single` | `clustered200_km` | kJ-eq | 50 → 48 | 12.49 → 12.65 | 4.8e-14 → 1.92e-13 | 4.8e-14 → 1.92e-13 |
| `single` | `uniform100_GAT-DRL` | kJ-eq | 50 → 48 | 0.108 → 0.09075 | 1 → 1 | 1 → 1 |
| `single` | `uniform100_Seq2Seq-RL` | kJ-eq | 50 → 48 | -1.907 → -1.876 | 6.26e-06 → 1.56e-05 | 0.000992 → 0.002 |
| `single` | `uniform100_km` | kJ-eq | 50 → 48 | -3.548 → -3.418 | 7.59e-11 → 2.87e-10 | 7.58e-08 → 2.46e-07 |
| `classical` | `clustered200_aco_joint` | kJ-eq | 50 → 48 | -12.7 → -12.6 | 3.55e-14 → 3.55e-14 | 3.55e-14 → 3.55e-14 |
| `classical` | `clustered200_greedy_tsp` | kJ-eq | 50 → 48 | -34.66 → -34.3 | 3.55e-14 → 3.55e-14 | 3.55e-14 → 3.55e-14 |
| `classical` | `uniform100_aco_joint` | kJ-eq | 50 → 48 | -16.84 → -16.91 | 3.55e-14 → 3.55e-14 | 3.55e-14 → 3.55e-14 |
| `classical` | `uniform100_greedy_tsp` | kJ-eq | 50 → 48 | -26.61 → -26.53 | 3.55e-14 → 3.55e-14 | 3.55e-14 → 3.55e-14 |
| `grid_neural` | `uniform100_GAT-DRL` | kJ-eq | 50 → 48 | 0.3727 → 0.3909 | 0.211 → 0.192 | 0.405 → 0.387 |
| `grid_neural` | `uniform100_Seq2Seq-RL` | kJ-eq | 50 → 48 | 0.5506 → 0.5782 | 0.0708 → 0.0666 | 0.26 → 0.238 |
| `full_vs_ps` | `clustered200` | kJ-eq | 50 → 48 | -0.1912 → -0.1909 | 1.28e-05 → 3.32e-05 | 5.82e-06 → 1.65e-05 |
| `full_vs_ps` | `uniform100` | kJ-eq | 50 → 48 | -0.2274 → -0.2274 | 3.11e-08 → 7.34e-08 | 5.82e-06 → 1.65e-05 |
| `operators` | `uniform_plus_2opt` | kJ-eq | 50 → 48 | -0.6561 → -0.6499 | 1.78e-14 → 5.68e-14 | 1.78e-14 → 5.68e-14 |
| `operators` | `uniform_plus_merge` | kJ-eq | 50 → 48 | -0.7387 → -0.7531 | 1.78e-14 → 5.68e-14 | 1.78e-14 → 5.68e-14 |
| `operators` | `uniform_plus_prune` | kJ-eq | 50 → 48 | -0.8435 → -0.8408 | 1.78e-14 → 5.68e-14 | 1.78e-14 → 5.68e-14 |
| `operators` | `uniform_plus_swap` | kJ-eq | 50 → 48 | -1.399 → -1.415 | 1.78e-14 → 5.68e-14 | 1.78e-14 → 5.68e-14 |
| `operators` | `uniform_s16_jpr` | kJ-eq | 50 → 48 | -2.176 → -2.169 | 1.78e-14 → 5.68e-14 | 1.78e-14 → 5.68e-14 |
| `merge_control` | `uniform` | kJ-eq | 50 → 48 | -0.1845 → -0.18 | 0.0512 → 0.0513 | 0.0372 → 0.0372 |
| `factorial` | `100_all` | kJ-eq | 50 → 48 | 58.12 → 58.07 | 7.82e-14 → 2.06e-13 | 7.82e-14 → 2.13e-13 |
| `factorial` | `100_interaction_local_pointer` | kJ-eq | 50 → 48 | -2.146 → -2.155 | 0.000316 → 0.00067 | 0.0112 → 0.0251 |
| `factorial` | `100_interaction_local_uav` | kJ-eq | 50 → 48 | 9.129 → 9.242 | 7.82e-14 → 2.06e-13 | 7.82e-14 → 2.13e-13 |
| `factorial` | `100_interaction_local_uav_pointer` | kJ-eq | 50 → 48 | 15.8 → 15.77 | 9.24e-14 → 3.55e-13 | 2.36e-12 → 8.7e-12 |
| `factorial` | `100_interaction_uav_pointer` | kJ-eq | 50 → 48 | -3.685 → -3.552 | 2.61e-11 → 1.05e-10 | 2.36e-12 → 8.7e-12 |
| `factorial` | `100_local` | kJ-eq | 50 → 48 | 0.5194 → 0.4505 | 0.686 → 0.975 | 0.584 → 0.891 |
| `factorial` | `100_marginal_local` | kJ-eq | 50 → 48 | 0.06023 → 0.05171 | 1 → 1 | 1 → 1 |
| `factorial` | `100_marginal_pointer` | kJ-eq | 50 → 48 | 55.52 → 55.45 | 7.82e-14 → 2.06e-13 | 7.82e-14 → 2.13e-13 |
| `factorial` | `100_marginal_uav` | kJ-eq | 50 → 48 | -1.407 → -1.381 | 1.07e-09 → 3.77e-09 | 9.26e-08 → 2.74e-07 |
| `factorial` | `100_pointer` | kJ-eq | 50 → 48 | 62.39 → 62.25 | 7.82e-14 → 2.06e-13 | 7.82e-14 → 2.13e-13 |
| `factorial` | `100_uav` | kJ-eq | 50 → 48 | -0.1781 → -0.2838 | 1 → 1 | 1 → 1 |
| `messages` | `100` | unitless | 50 → 48 | 1.895 → 1.893 | 1.07e-14 → 1.07e-14 | 1.07e-14 → 1.07e-14 |
| `slope` | `100` | unitless | 50 → 48 | -0.3273 → -0.3274 | 1.07e-14 → 1.07e-14 | 1.07e-14 → 1.07e-14 |
| `concentration` | `center` | unitless | 50 → 49 | -0.004003 → -0.004056 | 1.78e-14 → 3.55e-14 | 2.27e-12 → 4.36e-12 |
| `concentration` | `corner` | unitless | 50 → 49 | -0.1743 → -0.1776 | 7.11e-15 → 1.42e-14 | 1.81e-13 → 3.55e-13 |
| `population` | `center` | unitless | 50 → 49 | -0.01575 → -0.01576 | 5.33e-15 → 1.07e-14 | 9.06e-14 → 1.78e-13 |
| `population` | `corner` | unitless | 50 → 49 | -0.1797 → -0.183 | 3.55e-15 → 7.11e-15 | 3.55e-15 → 7.11e-15 |
| `lifetime` | `alive_r20` | pp | 20 → 19 | 16.27 → 16.38 | 9.54e-06 → 1.91e-05 | 9.54e-06 → 1.91e-05 |
| `lifetime` | `fnd` | rounds | 20 → 19 | 0.4 → 0.3053 | 0.122 → 0.214 | 0.332 → 0.454 |
| `lifetime` | `low_bat_ch_rate_pct` | pp | 20 → 19 | 2.419 → 2.096 | 0.117 → 0.208 | 0.0828 → 0.127 |
| `lifetime` | `tnd10` | rounds | 20 → 19 | 1.36 → 1.4 | 0.000252 → 0.000366 | 0.000229 → 0.000435 |
| `lifetime` | `tnd25` | rounds | 20 → 19 | 3.85 → 3.926 | 9.54e-06 → 1.91e-05 | 9.54e-06 → 1.91e-05 |
| `life_single` | `GAT-DRL_alive_r20` | pp | 20 → 19 | 2.26 → 2.211 | 0.000458 → 0.000916 | 0.0309 → 0.0531 |
| `life_single` | `GAT-DRL_alive_r30` | pp | 20 → 19 | 1.4 → 1.442 | 0.118 → 0.13 | 0.414 → 0.636 |
| `life_single` | `GAT-DRL_fnd` | rounds | 20 → 19 | 0.3 → 0.2421 | 0.469 → 0.748 | 1 → 1 |
| `life_single` | `GAT-DRL_tnd10` | rounds | 20 → 19 | 0.28 → 0.1895 | 0.706 → 1 | 1 → 1 |
| `life_single` | `GAT-DRL_tnd25` | rounds | 20 → 19 | 0.78 → 0.6947 | 0.0399 → 0.0783 | 0.572 → 0.866 |
| `life_single` | `K-means-Repair+2opt_alive_r20` | pp | 20 → 19 | 15.08 → 15.26 | 2.86e-05 → 5.72e-05 | 2.86e-05 → 5.72e-05 |
| `life_single` | `K-means-Repair+2opt_alive_r30` | pp | 20 → 19 | 15.89 → 15.77 | 2.86e-05 → 5.72e-05 | 2.86e-05 → 5.72e-05 |
| `life_single` | `K-means-Repair+2opt_fnd` | rounds | 20 → 19 | -0.11 → -0.1895 | 1 → 1 | 1 → 1 |
| `life_single` | `K-means-Repair+2opt_tnd10` | rounds | 20 → 19 | 0.5 → 0.5368 | 0.469 → 0.41 | 1 → 1 |
| `life_single` | `K-means-Repair+2opt_tnd25` | rounds | 20 → 19 | 3.12 → 3.253 | 4.96e-05 → 9.92e-05 | 0.000521 → 0.000992 |
| `life_single` | `Seq2Seq-RL_alive_r20` | pp | 20 → 19 | 2.8 → 2.726 | 0.118 → 0.213 | 0.923 → 1 |
| `life_single` | `Seq2Seq-RL_alive_r30` | pp | 20 → 19 | 4.31 → 4.389 | 0.0127 → 0.0213 | 0.0309 → 0.0531 |
| `life_single` | `Seq2Seq-RL_fnd` | rounds | 20 → 19 | 0.11 → 0.05263 | 1 → 1 | 1 → 1 |
| `life_single` | `Seq2Seq-RL_tnd10` | rounds | 20 → 19 | 0.02 → -0.05263 | 1 → 1 | 1 → 1 |
| `life_single` | `Seq2Seq-RL_tnd25` | rounds | 20 → 19 | 0.62 → 0.5579 | 0.632 → 0.923 | 1 → 1 |
| `life_matched` | `aero_raw_score_alive_r20` | pp | 20 → 19 | 8.64 → 8.621 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_matched` | `aero_raw_score_fnd` | rounds | 20 → 19 | 0.67 → 0.6421 | 0.000122 → 0.000244 | 0.000153 → 0.000305 |
| `life_matched` | `aero_raw_score_low_bat_ch_rate_pct` | pp | 20 → 19 | 3.188 → 3.199 | 4.77e-05 → 9.54e-05 | 0.00016 → 0.000305 |
| `life_matched` | `aero_raw_score_tnd10` | rounds | 20 → 19 | 1.7 → 1.737 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_matched` | `aero_raw_score_tnd25` | rounds | 20 → 19 | 2.63 → 2.6 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_matched` | `km_alive_r20` | pp | 20 → 19 | 19.98 → 20.06 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_matched` | `km_fnd` | rounds | 20 → 19 | 0.06 → -0.07368 | 0.962 → 0.729 | 1 → 1 |
| `life_matched` | `km_low_bat_ch_rate_pct` | pp | 20 → 19 | -4.501 → -4.968 | 0.0214 → 0.00916 | 0.526 → 0.334 |
| `life_matched` | `km_tnd10` | rounds | 20 → 19 | 1.25 → 1.284 | 0.000172 → 0.000275 | 0.000229 → 0.000435 |
| `life_matched` | `km_tnd25` | rounds | 20 → 19 | 3.95 → 4 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_grid` | `fixed_alive_r20` | pp | 20 → 19 | 16.87 → 16.93 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_grid` | `fixed_alive_r30` | pp | 20 → 19 | 14.09 → 14.07 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_grid` | `fixed_fnd` | rounds | 20 → 19 | 0.88 → 0.8105 | 0.00609 → 0.0116 | 0.0828 → 0.127 |
| `life_grid` | `fixed_tnd10` | rounds | 20 → 19 | 2.96 → 2.989 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_grid` | `fixed_tnd25` | rounds | 20 → 19 | 4.29 → 4.379 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_grid` | `grid_alive_r20` | pp | 20 → 19 | -12.15 → -12.03 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_grid` | `grid_alive_r30` | pp | 20 → 19 | -17.98 → -18.01 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_grid` | `grid_fnd` | rounds | 20 → 19 | -1.74 → -1.768 | 0.00609 → 0.00815 | 0.0828 → 0.127 |
| `life_grid` | `grid_tnd10` | rounds | 20 → 19 | -3.06 → -2.989 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `life_grid` | `grid_tnd25` | rounds | 20 → 19 | -5.67 → -5.526 | 1.91e-05 → 3.81e-05 | 1.91e-05 → 3.81e-05 |
| `shifts` | `burst` | kJ-eq | 50 → 48 | -4.513 → -4.522 | 1.78e-14 → 4.97e-14 | 1.78e-14 → 4.97e-14 |
| `shifts` | `mid` | kJ-eq | 50 → 47 | -0.7482 → -0.6994 | 0.00732 → 0.0182 | 0.00281 → 0.00926 |
| `shifts` | `pre` | kJ-eq | 50 → 49 | -3.616 → -3.613 | 1.78e-14 → 4.97e-14 | 4.53e-13 → 8.88e-13 |
| `shifts` | `wind` | kJ-eq | 50 → 48 | -2.8 → -2.8 | 1.78e-14 → 4.97e-14 | 1.78e-14 → 4.97e-14 |
| `grid_transfer` | `burst` | kJ-eq | 50 → 48 | -1.509 → -1.555 | 2.47e-07 → 3.45e-07 | 6.98e-06 → 3.74e-06 |
| `grid_transfer` | `pre` | kJ-eq | 50 → 49 | -0.5917 → -0.5671 | 0.000248 → 0.000441 | 0.00122 → 0.00188 |
| `grid_transfer` | `urban` | kJ-eq | 50 → 46 | 0.1399 → 0.1875 | 1 → 1 | 0.967 → 1 |
| `grid_transfer` | `wind` | kJ-eq | 50 → 48 | 0.0262 → 0.04263 | 1 → 1 | 0.967 → 1 |
| `urban` | `km16_joint_J` | kJ-eq | 50 → 46 | -3.442 → -3.338 | 1.78e-14 → 2.84e-13 | 9.06e-14 → 1.34e-12 |
| `urban` | `km_joint_J` | kJ-eq | 50 → 46 | -9.581 → -9.4 | 3.55e-15 → 5.68e-14 | 3.55e-15 → 5.68e-14 |
| `cpu` | `clustered200_GAT-DRL` | ms | 50 → 48 | -3177 → -3152 | 3.2e-14 → 3.2e-14 | 3.2e-14 → 4.26e-14 |
| `cpu` | `clustered200_Seq2Seq-RL` | ms | 50 → 48 | -2953 → -2941 | 3.2e-14 → 3.2e-14 | 3.2e-14 → 4.26e-14 |
| `cpu` | `uniform100_GAT-DRL` | ms | 50 → 48 | -924.5 → -924.4 | 3.2e-14 → 3.2e-14 | 3.2e-14 → 4.26e-14 |
| `cpu` | `uniform100_Seq2Seq-RL` | ms | 50 → 48 | -1427 → -1436 | 3.2e-14 → 3.2e-14 | 3.2e-14 → 4.26e-14 |
| `control_cpu` | `clustered200` | ms | 50 → 48 | 1098 → 1076 | 1.95e-14 → 4.97e-14 | 1.95e-14 → 4.97e-14 |
| `control_cpu` | `uniform100` | ms | 50 → 48 | 707.5 → 707.9 | 1.95e-14 → 4.97e-14 | 1.95e-14 → 4.97e-14 |
| `grid_cpu` | `uniform100_AeroGraph` | ms | 50 → 48 | -112.1 → -108.3 | 0.00994 → 0.0189 | 0.357 → 0.58 |
| `grid_cpu` | `uniform100_GAT-DRL` | ms | 50 → 48 | 812.4 → 816.2 | 3.2e-14 → 5.68e-14 | 3.2e-14 → 5.68e-14 |
| `grid_cpu` | `uniform100_Seq2Seq-RL` | ms | 50 → 48 | 1315 → 1328 | 3.2e-14 → 5.68e-14 | 3.2e-14 → 5.68e-14 |
