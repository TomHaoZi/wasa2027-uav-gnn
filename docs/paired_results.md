# Paired results

All 505 paired contrasts in 41 families are listed below. The [experimental protocol](protocol.md) defines the comparison units. The [full precision JSON](../results/wasa_statistics.json) records the five seed means and exact probabilities.

Each row averages differences over seeds within each layout before inference. The three counts are negative, tied and positive layout differences in that order. Lower cost and time are preferable. Larger survival times and alive fractions are preferable. The unit pp means percentage points.

The mean has a marginal 95% paired bootstrap interval. Rank p is the two-sided exact signed-rank probability. Rank Holm and Sign Holm adjust the signed-rank and exact sign tests separately within a family. Rank all repeats the signed-rank correction across every contrast in this report. A corresponding global adjustment for the sign test is in the JSON. The last column gives the range of mean differences after omitting one seed at a time. It is a sensitivity check. These comparisons condition on the supplied policies. Families may reuse layouts. The [split sensitivity results](../results/wasa_split_sensitivity.json) repeat the tests after removing generator draws shared with training or validation.

The tables follow the research questions. Expand a heading to inspect its complete family.

<details>
<summary>Matched starts (11)</summary>

AeroGraph minus fixed-count K-means. Each method has 16 starts and one JPR call.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered15` | kJ-eq | 5 / 0 / 45 | 0.709 | [0.5375, 0.8963] | 5.71e-12 | 2.28e-11 | 1.47e-09 | 1.68e-08 | [0.694, 0.7465] |
| `clustered50` | kJ-eq | 2 / 0 / 48 | 2.043 | [1.667, 2.453] | 1.24e-13 | 7.46e-13 | 3.49e-11 | 1.81e-11 | [1.979, 2.116] |
| `clustered100` | kJ-eq | 2 / 0 / 48 | 4.129 | [3.58, 4.665] | 8.88e-15 | 7.11e-14 | 2.69e-12 | 1.81e-11 | [4.058, 4.215] |
| `clustered200` | kJ-eq | 0 / 0 / 50 | 7.841 | [7.17, 8.539] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [7.635, 7.993] |
| `uniform15` | kJ-eq | 16 / 1 / 33 | 0.2025 | [0.002691, 0.3914] | 0.0175 | 0.0175 | 1 | 0.0213 | [0.1429, 0.2522] |
| `uniform30` | kJ-eq | 44 / 0 / 6 | -0.9449 | [-1.247, -0.6589] | 1.74e-07 | 5.22e-07 | 3.22e-05 | 9.73e-08 | [-0.9759, -0.9269] |
| `uniform50` | kJ-eq | 47 / 0 / 3 | -2.184 | [-2.506, -1.851] | 4.44e-14 | 3.11e-13 | 1.27e-11 | 2.22e-10 | [-2.237, -2.124] |
| `uniform100` | kJ-eq | 50 / 0 / 0 | -3.475 | [-3.804, -3.136] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [-3.509, -3.411] |
| `uniform200` | kJ-eq | 50 / 0 / 0 | -6.3 | [-6.763, -5.829] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [-6.555, -6.103] |
| `uniform300` | kJ-eq | 47 / 0 / 3 | -3.621 | [-4.342, -2.934] | 2.63e-12 | 1.32e-11 | 7.09e-10 | 2.22e-10 | [-3.977, -3.295] |
| `uniform500` | kJ-eq | 14 / 0 / 36 | 1.703 | [0.8359, 2.593] | 0.000415 | 0.000831 | 0.0511 | 0.0052 | [0.8227, 2.307] |

</details>

<details>
<summary>Exact optimality gaps at 15 sensors (16)</summary>

AeroGraph minus the named K-means method in percentage points of the optimum. Total is the sum of visit order, placement given the count, and final head count given the best placement and order.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered15_grid_count` | pp | 10 / 0 / 40 | 1.983 | [1.239, 2.781] | 1.06e-06 | 1.38e-05 | 0.000184 | 0.000334 | [1.944, 2.03] |
| `clustered15_grid_order` | pp | 5 / 44 / 1 | -0.007296 | [-0.02015, 0.001833] | 0.219 | 1 | 1 | 1 | [-0.01009, -0.003507] |
| `clustered15_grid_placement` | pp | 24 / 1 / 25 | 0.2729 | [-0.1996, 0.8089] | 0.43 | 1 | 1 | 1 | [0.1897, 0.3553] |
| `clustered15_grid_total` | pp | 10 / 0 / 40 | 2.249 | [1.426, 3.136] | 8.78e-07 | 1.23e-05 | 0.000153 | 0.000334 | [2.151, 2.352] |
| `clustered15_kmeans_count` | pp | 1 / 1 / 48 | 2.948 | [2.297, 3.682] | 7.11e-15 | 1.14e-13 | 2.18e-12 | 2.84e-12 | [2.894, 2.987] |
| `clustered15_kmeans_order` | pp | 6 / 42 / 2 | -0.01523 | [-0.04328, 0.002294] | 0.25 | 1 | 1 | 1 | [-0.02001, -0.008146] |
| `clustered15_kmeans_placement` | pp | 24 / 1 / 25 | 0.2833 | [-0.1597, 0.819] | 0.805 | 1 | 1 | 1 | [0.1941, 0.4183] |
| `clustered15_kmeans_total` | pp | 5 / 0 / 45 | 3.216 | [2.404, 4.094] | 8.84e-12 | 1.33e-10 | 2.25e-09 | 6.31e-08 | [3.132, 3.383] |
| `uniform15_grid_count` | pp | 15 / 3 / 32 | 0.7878 | [0.2565, 1.374] | 0.00218 | 0.0262 | 0.24 | 0.205 | [0.7153, 0.8454] |
| `uniform15_grid_order` | pp | 7 / 38 / 5 | -0.08726 | [-0.2674, 0.06917] | 0.519 | 1 | 1 | 1 | [-0.1068, -0.05953] |
| `uniform15_grid_placement` | pp | 16 / 6 / 28 | 0.2943 | [-0.009014, 0.5984] | 0.0657 | 0.526 | 1 | 0.865 | [0.2053, 0.3398] |
| `uniform15_grid_total` | pp | 15 / 1 / 34 | 0.9949 | [0.3566, 1.644] | 0.00356 | 0.0391 | 0.372 | 0.113 | [0.8138, 1.117] |
| `uniform15_kmeans_count` | pp | 18 / 2 / 30 | 0.6526 | [0.1785, 1.121] | 0.00482 | 0.0482 | 0.482 | 0.891 | [0.557, 0.7277] |
| `uniform15_kmeans_order` | pp | 8 / 36 / 6 | -0.07212 | [-0.2513, 0.08601] | 0.715 | 1 | 1 | 1 | [-0.115, -0.04393] |
| `uniform15_kmeans_placement` | pp | 24 / 3 / 23 | 0.07167 | [-0.2348, 0.3884] | 0.741 | 1 | 1 | 1 | [-0.02833, 0.1433] |
| `uniform15_kmeans_total` | pp | 16 / 1 / 33 | 0.6522 | [0.03352, 1.235] | 0.0165 | 0.148 | 1 | 0.213 | [0.4798, 0.806] |

</details>

<details>
<summary>Limits of refinement without insertions (8)</summary>

AeroGraph minus the named K-means method in percentage points. Each term measures the gap from optimum of the best cover with at most the number of stops in the selected proposal or returned tour.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered15_grid_proposal_bound` | pp | 11 / 0 / 39 | 2.053 | [1.326, 2.858] | 1.05e-07 | 6.29e-07 | 1.96e-05 | 0.000361 | [2.001, 2.145] |
| `clustered15_grid_returned_bound` | pp | 10 / 0 / 40 | 1.985 | [1.242, 2.783] | 1.06e-06 | 5.32e-06 | 0.000184 | 0.000143 | [1.946, 2.032] |
| `clustered15_kmeans_proposal_bound` | pp | 0 / 0 / 50 | 2.963 | [2.312, 3.713] | 1.78e-15 | 1.42e-14 | 8.97e-13 | 1.42e-14 | [2.93, 3.027] |
| `clustered15_kmeans_returned_bound` | pp | 1 / 1 / 48 | 2.968 | [2.317, 3.704] | 7.11e-15 | 4.97e-14 | 2.18e-12 | 1.24e-12 | [2.917, 3.004] |
| `uniform15_grid_proposal_bound` | pp | 12 / 5 / 33 | 0.6092 | [0.07755, 1.187] | 0.00376 | 0.00752 | 0.383 | 0.00738 | [0.5069, 0.6726] |
| `uniform15_grid_returned_bound` | pp | 15 / 3 / 32 | 0.8142 | [0.2763, 1.401] | 0.0018 | 0.00539 | 0.201 | 0.0372 | [0.7441, 0.8763] |
| `uniform15_kmeans_proposal_bound` | pp | 8 / 6 / 36 | 0.8702 | [0.4968, 1.281] | 1.23e-06 | 5.32e-06 | 0.000211 | 0.000143 | [0.8312, 0.9576] |
| `uniform15_kmeans_returned_bound` | pp | 18 / 2 / 30 | 0.6539 | [0.1811, 1.123] | 0.00482 | 0.00752 | 0.482 | 0.111 | [0.5578, 0.7293] |

</details>

<details>
<summary>Allowing additional stops on the exact instances (8)</summary>

AeroGraph minus the named K-means method in percentage points above the unrestricted optimum. After uses identical insertion descent. Change subtracts the corresponding JPR difference before insertion.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered15_grid_after` | pp | 31 / 2 / 17 | -0.2038 | [-0.3939, -0.01589] | 0.0733 | 0.22 | 1 | 0.238 | [-0.2315, -0.1693] |
| `clustered15_grid_change` | pp | 43 / 0 / 7 | -2.453 | [-3.296, -1.668] | 3.09e-08 | 2.17e-07 | 6.03e-06 | 1.47e-06 | [-2.568, -2.355] |
| `clustered15_kmeans_after` | pp | 31 / 2 / 17 | -0.4023 | [-0.6707, -0.1476] | 0.00571 | 0.0228 | 0.56 | 0.238 | [-0.4506, -0.3491] |
| `clustered15_kmeans_change` | pp | 50 / 0 / 0 | -3.618 | [-4.449, -2.859] | 1.78e-15 | 1.42e-14 | 8.97e-13 | 1.42e-14 | [-3.733, -3.544] |
| `uniform15_grid_after` | pp | 17 / 14 / 19 | -0.077 | [-0.3971, 0.2113] | 0.957 | 1 | 1 | 1 | [-0.1633, 0.002148] |
| `uniform15_grid_change` | pp | 35 / 1 / 14 | -1.072 | [-1.741, -0.4313] | 0.00168 | 0.0101 | 0.193 | 0.0228 | [-1.115, -0.977] |
| `uniform15_kmeans_after` | pp | 20 / 12 / 18 | -0.05886 | [-0.3709, 0.226] | 0.92 | 1 | 1 | 1 | [-0.1598, 0.01255] |
| `uniform15_kmeans_change` | pp | 35 / 1 / 14 | -0.711 | [-1.268, -0.1425] | 0.00168 | 0.0101 | 0.193 | 0.0228 | [-0.7934, -0.6396] |

</details>

<details>
<summary>Varying the cluster count (22)</summary>

Each named constructor minus KM grid. All methods have 16 starts. The fixed count follows the size rule.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered15_aero` | kJ-eq | 10 / 0 / 40 | 0.5032 | [0.3303, 0.691] | 3.73e-07 | 2.98e-06 | 6.79e-05 | 0.000191 | [0.4845, 0.5269] |
| `clustered15_fixed` | kJ-eq | 44 / 0 / 6 | -0.2058 | [-0.2538, -0.1572] | 2.02e-10 | 2.02e-09 | 4.9e-08 | 3.24e-07 | [-0.2196, -0.1831] |
| `clustered50_aero` | kJ-eq | 3 / 0 / 47 | 1.995 | [1.596, 2.434] | 5.45e-13 | 6.54e-12 | 1.52e-10 | 4.82e-10 | [1.938, 2.086] |
| `clustered50_fixed` | kJ-eq | 28 / 0 / 22 | -0.04781 | [-0.1666, 0.08403] | 0.175 | 0.7 | 1 | 1 | [-0.07509, -0.02302] |
| `clustered100_aero` | kJ-eq | 1 / 0 / 49 | 4.265 | [3.695, 4.829] | 3.55e-15 | 5.33e-14 | 1.18e-12 | 1.36e-12 | [4.195, 4.338] |
| `clustered100_fixed` | kJ-eq | 24 / 0 / 26 | 0.1354 | [-0.01204, 0.2849] | 0.191 | 0.7 | 1 | 1 | [0.0743, 0.1885] |
| `clustered200_aero` | kJ-eq | 0 / 0 / 50 | 9.148 | [8.422, 9.884] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [8.97, 9.258] |
| `clustered200_fixed` | kJ-eq | 3 / 0 / 47 | 1.306 | [1.089, 1.533] | 3.38e-14 | 4.39e-13 | 9.72e-12 | 4.82e-10 | [1.265, 1.335] |
| `uniform15_aero` | kJ-eq | 15 / 1 / 34 | 0.3228 | [0.1199, 0.5294] | 0.00344 | 0.0172 | 0.364 | 0.047 | [0.2639, 0.3585] |
| `uniform15_fixed` | kJ-eq | 20 / 4 / 26 | 0.1203 | [-0.04349, 0.2942] | 0.199 | 0.7 | 1 | 1 | [0.1017, 0.1426] |
| `uniform30_aero` | kJ-eq | 35 / 0 / 15 | -0.4177 | [-0.6923, -0.1433] | 0.00154 | 0.00924 | 0.18 | 0.0396 | [-0.4444, -0.3996] |
| `uniform30_fixed` | kJ-eq | 14 / 0 / 36 | 0.5273 | [0.3283, 0.7286] | 9.9e-06 | 6.93e-05 | 0.00145 | 0.0182 | [0.4829, 0.5591] |
| `uniform50_aero` | kJ-eq | 42 / 0 / 8 | -1.054 | [-1.366, -0.739] | 7.8e-08 | 7.02e-07 | 1.48e-05 | 1.05e-05 | [-1.099, -0.9576] |
| `uniform50_fixed` | kJ-eq | 4 / 0 / 46 | 1.13 | [0.8866, 1.384] | 2.63e-12 | 2.9e-11 | 7.09e-10 | 4.91e-09 | [1.089, 1.167] |
| `uniform100_aero` | kJ-eq | 25 / 0 / 25 | 0.2157 | [-0.1268, 0.5789] | 0.521 | 0.7 | 1 | 1 | [0.1586, 0.2824] |
| `uniform100_fixed` | kJ-eq | 0 / 0 / 50 | 3.691 | [3.348, 4.047] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [3.65, 3.746] |
| `uniform200_aero` | kJ-eq | 1 / 0 / 49 | 4.046 | [3.56, 4.547] | 3.55e-15 | 5.33e-14 | 1.18e-12 | 1.36e-12 | [3.802, 4.265] |
| `uniform200_fixed` | kJ-eq | 0 / 0 / 50 | 10.35 | [9.992, 10.69] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [10.25, 10.43] |
| `uniform300_aero` | kJ-eq | 0 / 0 / 50 | 11.04 | [10.32, 11.73] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [10.71, 11.19] |
| `uniform300_fixed` | kJ-eq | 0 / 0 / 50 | 14.66 | [14.23, 15.07] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [14.48, 14.78] |
| `uniform500_aero` | kJ-eq | 0 / 0 / 50 | 23.75 | [22.99, 24.49] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [22.8, 24.5] |
| `uniform500_fixed` | kJ-eq | 0 / 0 / 50 | 22.04 | [21.55, 22.51] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [21.95, 22.19] |

</details>

<details>
<summary>Fresh layouts (6)</summary>

AeroGraph minus the named comparator on new 100-sensor layouts. The interaction subtracts the uniform difference from the clustered difference, pairing draws by index.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered_fixed` | kJ-eq | 0 / 0 / 50 | 3.404 | [2.935, 3.882] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [3.336, 3.451] |
| `clustered_grid` | kJ-eq | 0 / 0 / 50 | 3.614 | [3.107, 4.141] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [3.558, 3.656] |
| `interaction_fixed` | kJ-eq | 0 / 0 / 50 | 6.858 | [6.2, 7.512] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [6.714, 6.914] |
| `interaction_grid` | kJ-eq | 3 / 0 / 47 | 3.365 | [2.678, 4.074] | 7.66e-12 | 1.53e-11 | 1.96e-09 | 7.42e-11 | [3.261, 3.487] |
| `uniform_fixed` | kJ-eq | 50 / 0 / 0 | -3.454 | [-3.892, -3.03] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [-3.546, -3.378] |
| `uniform_grid` | kJ-eq | 23 / 0 / 27 | 0.2485 | [-0.1565, 0.6719] | 0.362 | 0.362 | 1 | 0.672 | [0.1393, 0.3957] |

</details>

<details>
<summary>Layouts outside the training seed range (6)</summary>

Same comparisons and interactions as for the first fresh cohort. The two new streams have generator seeds above the training and validation range.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered_fixed` | kJ-eq | 0 / 0 / 50 | 4.026 | [3.576, 4.529] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [3.905, 4.102] |
| `clustered_grid` | kJ-eq | 0 / 0 / 50 | 4.321 | [3.818, 4.874] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [4.23, 4.387] |
| `interaction_fixed` | kJ-eq | 0 / 0 / 50 | 7.562 | [6.866, 8.259] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [7.438, 7.668] |
| `interaction_grid` | kJ-eq | 1 / 0 / 49 | 4.039 | [3.424, 4.688] | 5.33e-15 | 1.07e-14 | 1.68e-12 | 1.81e-13 | [3.957, 4.128] |
| `uniform_fixed` | kJ-eq | 50 / 0 / 0 | -3.536 | [-3.987, -3.084] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [-3.6, -3.468] |
| `uniform_grid` | kJ-eq | 21 / 0 / 29 | 0.2824 | [-0.07036, 0.64] | 0.116 | 0.116 | 1 | 0.322 | [0.2074, 0.3304] |

</details>

<details>
<summary>Adding stops after refinement (3)</summary>

AeroGraph minus KM grid at 500 sensors on fresh layouts, before and after identical insertion searches. Change is the final difference minus the initial one.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `change` | kJ-eq | 50 / 0 / 0 | -23.25 | [-24.05, -22.43] | 1.78e-15 | 5.33e-15 | 8.97e-13 | 5.33e-15 | [-24, -22.14] |
| `final` | kJ-eq | 3 / 0 / 47 | 1.496 | [1.211, 1.781] | 4.91e-12 | 4.91e-12 | 1.28e-09 | 3.71e-11 | [1.361, 1.62] |
| `initial` | kJ-eq | 0 / 0 / 50 | 24.75 | [23.87, 25.58] | 1.78e-15 | 5.33e-15 | 8.97e-13 | 5.33e-15 | [23.76, 25.51] |

</details>

<details>
<summary>Training from a known initialization at 100 sensors (12)</summary>

Refitted AeroGraph minus each named comparator on the second replication layouts. Original denotes the archived AeroGraph network. The GAT and Transformer use refitted weights. Interaction is clustered minus uniform.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered_GAT-DRL` | kJ-eq | 35 / 0 / 15 | -0.2891 | [-0.5291, -0.05131] | 0.0181 | 0.0903 | 1 | 0.0396 | [-0.4992, -0.07904] |
| `clustered_Seq2Seq-RL` | kJ-eq | 38 / 0 / 12 | -0.7216 | [-1.041, -0.415] | 9.9e-06 | 6.93e-05 | 0.00145 | 0.00214 | [-0.9261, -0.5785] |
| `clustered_fixed` | kJ-eq | 0 / 0 / 50 | 4.08 | [3.615, 4.633] | 1.78e-15 | 2.13e-14 | 8.97e-13 | 2.13e-14 | [4.016, 4.293] |
| `clustered_grid` | kJ-eq | 0 / 0 / 50 | 4.375 | [3.859, 4.957] | 1.78e-15 | 2.13e-14 | 8.97e-13 | 2.13e-14 | [4.299, 4.558] |
| `clustered_original` | kJ-eq | 26 / 0 / 24 | 0.05408 | [-0.161, 0.2677] | 0.559 | 0.559 | 1 | 0.888 | [-0.05618, 0.1913] |
| `interaction_fixed` | kJ-eq | 0 / 0 / 50 | 7.388 | [6.737, 8.051] | 1.78e-15 | 2.13e-14 | 8.97e-13 | 2.13e-14 | [7.254, 7.649] |
| `interaction_grid` | kJ-eq | 2 / 0 / 48 | 3.864 | [3.255, 4.5] | 1.24e-14 | 9.95e-14 | 3.71e-12 | 1.81e-11 | [3.78, 4.108] |
| `uniform_GAT-DRL` | kJ-eq | 31 / 0 / 19 | -0.301 | [-0.5842, -0.01146] | 0.0381 | 0.152 | 1 | 0.357 | [-0.4281, -0.232] |
| `uniform_Seq2Seq-RL` | kJ-eq | 32 / 0 / 18 | -0.2053 | [-0.5235, 0.1183] | 0.123 | 0.342 | 1 | 0.26 | [-0.3317, -0.09177] |
| `uniform_fixed` | kJ-eq | 49 / 0 / 1 | -3.307 | [-3.774, -2.849] | 5.33e-15 | 4.8e-14 | 1.68e-12 | 8.15e-13 | [-3.356, -3.238] |
| `uniform_grid` | kJ-eq | 16 / 0 / 34 | 0.5113 | [0.1443, 0.8811] | 0.0115 | 0.0692 | 1 | 0.0767 | [0.4498, 0.5622] |
| `uniform_original` | kJ-eq | 21 / 0 / 29 | 0.2289 | [-0.0242, 0.4914] | 0.114 | 0.342 | 1 | 0.644 | [0.1581, 0.2988] |

</details>

<details>
<summary>Training from a known initialization at 500 sensors (15)</summary>

First method minus second, with refitted neural policies except where the archived AeroGraph is labeled original. Initial and final denote JPR and subsequent insertion, respectively. Change is the final gap minus the initial one.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `AeroGraph_vs_GAT-DRL_final` | kJ-eq | 22 / 0 / 28 | 0.445 | [0.1465, 0.7398] | 0.0106 | 0.0317 | 0.993 | 1 | [0.2015, 0.5993] |
| `AeroGraph_vs_GAT-DRL_initial` | kJ-eq | 37 / 0 / 13 | -2.716 | [-3.605, -1.769] | 2.1e-06 | 1.05e-05 | 0.000324 | 0.00468 | [-3.74, -1.151] |
| `AeroGraph_vs_Seq2Seq-RL_final` | kJ-eq | 29 / 0 / 21 | -0.4737 | [-0.7589, -0.2092] | 0.00673 | 0.0269 | 0.646 | 1 | [-0.6925, -0.1852] |
| `AeroGraph_vs_Seq2Seq-RL_initial` | kJ-eq | 21 / 0 / 29 | 0.2988 | [-0.7179, 1.252] | 0.357 | 0.714 | 1 | 1 | [-2.088, 2.682] |
| `AeroGraph_vs_grid_change` | kJ-eq | 50 / 0 / 0 | -26.71 | [-27.67, -25.74] | 1.78e-15 | 2.66e-14 | 8.97e-13 | 2.66e-14 | [-28.74, -24.62] |
| `AeroGraph_vs_grid_final` | kJ-eq | 2 / 0 / 48 | 1.555 | [1.317, 1.793] | 8.88e-15 | 7.11e-14 | 2.69e-12 | 1.81e-11 | [1.25, 1.789] |
| `AeroGraph_vs_grid_initial` | kJ-eq | 0 / 0 / 50 | 28.26 | [27.29, 29.25] | 1.78e-15 | 2.66e-14 | 8.97e-13 | 2.66e-14 | [26.41, 29.99] |
| `AeroGraph_vs_original_final` | kJ-eq | 28 / 0 / 22 | 0.0594 | [-0.1787, 0.3022] | 0.871 | 0.871 | 1 | 1 | [-0.2883, 0.428] |
| `AeroGraph_vs_original_initial` | kJ-eq | 7 / 0 / 43 | 3.515 | [2.646, 4.42] | 1.44e-10 | 1.01e-09 | 3.52e-08 | 1.26e-06 | [1.223, 5.365] |
| `GAT-DRL_vs_grid_change` | kJ-eq | 50 / 0 / 0 | -29.87 | [-30.66, -29.06] | 1.78e-15 | 2.66e-14 | 8.97e-13 | 2.66e-14 | [-31.23, -28.12] |
| `GAT-DRL_vs_grid_final` | kJ-eq | 5 / 0 / 45 | 1.11 | [0.8185, 1.401] | 1.08e-09 | 6.48e-09 | 2.55e-07 | 2.95e-08 | [0.9496, 1.292] |
| `GAT-DRL_vs_grid_initial` | kJ-eq | 0 / 0 / 50 | 30.98 | [30.17, 31.78] | 1.78e-15 | 2.66e-14 | 8.97e-13 | 2.66e-14 | [29.41, 32.18] |
| `Seq2Seq-RL_vs_grid_change` | kJ-eq | 50 / 0 / 0 | -25.93 | [-26.7, -25.17] | 1.78e-15 | 2.66e-14 | 8.97e-13 | 2.66e-14 | [-28.43, -24.57] |
| `Seq2Seq-RL_vs_grid_final` | kJ-eq | 0 / 0 / 50 | 2.029 | [1.721, 2.361] | 1.78e-15 | 2.66e-14 | 8.97e-13 | 2.66e-14 | [1.871, 2.3] |
| `Seq2Seq-RL_vs_grid_initial` | kJ-eq | 0 / 0 / 50 | 27.96 | [27.21, 28.7] | 1.78e-15 | 2.66e-14 | 8.97e-13 | 2.66e-14 | [26.87, 30.3] |

</details>

<details>
<summary>Additional hover at every stop (16)</summary>

On the 500-sensor insertion layouts, charge all heads the stated setup time. Starting orders are fixed. Initial and final denote AeroGraph minus KM grid before and after insertion. Change is final minus initial. Interaction subtracts the change at zero delay.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `0.5s_change` | kJ-eq | 50 / 0 / 0 | -23.63 | [-24.4, -22.86] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [-24.33, -22.65] |
| `0.5s_final` | kJ-eq | 1 / 0 / 49 | 2.088 | [1.76, 2.418] | 7.64e-14 | 3.06e-13 | 2.18e-11 | 4.53e-13 | [1.878, 2.291] |
| `0.5s_initial` | kJ-eq | 0 / 0 / 50 | 25.72 | [24.91, 26.49] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [24.94, 26.4] |
| `0.5s_interaction` | kJ-eq | 43 / 0 / 7 | -0.3811 | [-0.4727, -0.2921] | 3.13e-10 | 6.27e-10 | 7.55e-08 | 4.2e-07 | [-0.5087, -0.3277] |
| `1s_change` | kJ-eq | 50 / 0 / 0 | -23.36 | [-24.08, -22.63] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [-24, -22.47] |
| `1s_final` | kJ-eq | 1 / 0 / 49 | 3.336 | [2.957, 3.714] | 3.55e-15 | 2.84e-14 | 1.18e-12 | 4.53e-13 | [3.05, 3.647] |
| `1s_initial` | kJ-eq | 0 / 0 / 50 | 26.69 | [25.94, 27.41] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [26.12, 27.28] |
| `1s_interaction` | kJ-eq | 29 / 0 / 21 | -0.1054 | [-0.2553, 0.04124] | 0.261 | 0.261 | 1 | 0.322 | [-0.3323, -0.004772] |
| `2s_change` | kJ-eq | 50 / 0 / 0 | -22.02 | [-22.68, -21.37] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [-22.59, -21.3] |
| `2s_final` | kJ-eq | 0 / 0 / 50 | 6.616 | [6.083, 7.136] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [6.154, 7.181] |
| `2s_initial` | kJ-eq | 0 / 0 / 50 | 28.64 | [27.89, 29.35] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [28.24, 29.04] |
| `2s_interaction` | kJ-eq | 2 / 0 / 48 | 1.229 | [0.9831, 1.467] | 4.22e-12 | 1.27e-11 | 1.11e-09 | 6.8e-12 | [0.8418, 1.412] |
| `5s_change` | kJ-eq | 50 / 0 / 0 | -16.59 | [-17.13, -16.05] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [-17.05, -16.13] |
| `5s_final` | kJ-eq | 0 / 0 / 50 | 17.89 | [16.7, 19.04] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [16.9, 19.43] |
| `5s_initial` | kJ-eq | 0 / 0 / 50 | 34.48 | [33.26, 35.64] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [33.64, 35.56] |
| `5s_interaction` | kJ-eq | 0 / 0 / 50 | 6.662 | [6.229, 7.084] | 1.78e-15 | 2.84e-14 | 8.97e-13 | 2.84e-14 | [6.013, 6.968] |

</details>

<details>
<summary>Additional restarts (11)</summary>

AeroGraph with 16 starts minus the best of five fixed-count K-means runs on each layout. Omitting one policy keeps the 80-start reference fixed.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered15` | kJ-eq | 1 / 0 / 49 | 0.8583 | [0.6866, 1.04] | 3.55e-15 | 3.55e-14 | 1.18e-12 | 9.06e-13 | [0.8416, 0.8817] |
| `clustered50` | kJ-eq | 1 / 0 / 49 | 2.436 | [2.062, 2.842] | 5.33e-15 | 4.26e-14 | 1.68e-12 | 9.06e-13 | [2.383, 2.513] |
| `clustered100` | kJ-eq | 1 / 0 / 49 | 4.706 | [4.159, 5.239] | 3.55e-15 | 3.55e-14 | 1.18e-12 | 9.06e-13 | [4.638, 4.799] |
| `clustered200` | kJ-eq | 0 / 0 / 50 | 8.466 | [7.806, 9.153] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [8.266, 8.59] |
| `uniform15` | kJ-eq | 9 / 2 / 39 | 0.5032 | [0.3121, 0.6907] | 5.44e-06 | 1.63e-05 | 0.000811 | 4.57e-05 | [0.4554, 0.5448] |
| `uniform30` | kJ-eq | 28 / 0 / 22 | -0.2112 | [-0.4916, 0.06485] | 0.141 | 0.141 | 1 | 0.48 | [-0.2315, -0.1938] |
| `uniform50` | kJ-eq | 42 / 0 / 8 | -1.242 | [-1.569, -0.9117] | 1.93e-09 | 9.66e-09 | 4.34e-07 | 4.65e-06 | [-1.273, -1.182] |
| `uniform100` | kJ-eq | 47 / 0 / 3 | -2.092 | [-2.421, -1.742] | 6.59e-13 | 3.95e-12 | 1.83e-10 | 2.22e-10 | [-2.134, -2.069] |
| `uniform200` | kJ-eq | 49 / 0 / 1 | -4.621 | [-5.132, -4.111] | 5.33e-15 | 4.26e-14 | 1.68e-12 | 9.06e-13 | [-4.887, -4.404] |
| `uniform300` | kJ-eq | 38 / 0 / 12 | -1.828 | [-2.535, -1.133] | 9.37e-06 | 1.87e-05 | 0.00139 | 0.000612 | [-2.122, -1.614] |
| `uniform500` | kJ-eq | 6 / 0 / 44 | 3.284 | [2.39, 4.197] | 1.93e-09 | 9.66e-09 | 4.34e-07 | 1.62e-07 | [2.382, 3.935] |

</details>

<details>
<summary>Flight, ground and head counts (33)</summary>

AeroGraph minus fixed-count K-means at 16 starts. The ground difference includes the preference weight. The head contrast counts stops.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered15_flight` | kJ-eq | 48 / 0 / 2 | -0.7685 | [-0.972, -0.5842] | 3.68e-13 | 4.41e-12 | 1.03e-10 | 3.17e-11 | [-0.8089, -0.7487] |
| `clustered15_ground` | kJ-eq | 0 / 0 / 50 | 1.477 | [1.214, 1.772] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [1.443, 1.515] |
| `clustered15_heads` | heads | 48 / 1 / 1 | -2.164 | [-2.448, -1.88] | 7.11e-15 | 1.07e-13 | 2.18e-12 | 2.66e-12 | [-2.195, -2.145] |
| `clustered50_flight` | kJ-eq | 49 / 0 / 1 | -1.346 | [-1.593, -1.109] | 5.33e-15 | 8.53e-14 | 1.68e-12 | 1.63e-12 | [-1.401, -1.267] |
| `clustered50_ground` | kJ-eq | 0 / 0 / 50 | 3.389 | [2.935, 3.865] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [3.296, 3.517] |
| `clustered50_heads` | heads | 43 / 1 / 6 | -1.984 | [-2.46, -1.512] | 9.2e-10 | 9.2e-09 | 2.18e-07 | 5.15e-07 | [-2.11, -1.875] |
| `clustered100_flight` | kJ-eq | 50 / 0 / 0 | -2.299 | [-2.549, -2.049] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [-2.327, -2.279] |
| `clustered100_ground` | kJ-eq | 0 / 0 / 50 | 6.428 | [5.762, 7.072] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [6.337, 6.501] |
| `clustered100_heads` | heads | 35 / 3 / 12 | -1.112 | [-1.732, -0.452] | 0.00126 | 0.00639 | 0.149 | 0.00653 | [-1.295, -0.94] |
| `clustered200_flight` | kJ-eq | 49 / 0 / 1 | -3.248 | [-3.548, -2.938] | 3.55e-15 | 6.39e-14 | 1.18e-12 | 1.63e-12 | [-3.37, -3.14] |
| `clustered200_ground` | kJ-eq | 0 / 0 / 50 | 11.09 | [10.3, 11.9] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [10.84, 11.29] |
| `clustered200_heads` | heads | 12 / 1 / 37 | 2.32 | [1.292, 3.328] | 2.61e-05 | 0.000182 | 0.00368 | 0.00329 | [2.015, 2.825] |
| `uniform15_flight` | kJ-eq | 26 / 1 / 23 | -0.1087 | [-0.2936, 0.07124] | 0.379 | 0.379 | 1 | 0.775 | [-0.1503, -0.06928] |
| `uniform15_ground` | kJ-eq | 19 / 1 / 30 | 0.3112 | [0.06074, 0.5584] | 0.0218 | 0.0654 | 1 | 0.385 | [0.2664, 0.3515] |
| `uniform15_heads` | heads | 28 / 6 / 16 | -0.26 | [-0.488, -0.028] | 0.031 | 0.0654 | 1 | 0.385 | [-0.285, -0.21] |
| `uniform30_flight` | kJ-eq | 19 / 0 / 31 | 0.4711 | [0.2251, 0.7386] | 0.00106 | 0.00639 | 0.128 | 0.385 | [0.4353, 0.5178] |
| `uniform30_ground` | kJ-eq | 44 / 0 / 6 | -1.416 | [-1.802, -1.036] | 4.86e-09 | 4.37e-08 | 9.76e-07 | 3.24e-07 | [-1.494, -1.384] |
| `uniform30_heads` | heads | 2 / 1 / 47 | 2.184 | [1.788, 2.576] | 2.84e-12 | 3.12e-11 | 7.58e-10 | 4.79e-11 | [2.15, 2.25] |
| `uniform50_flight` | kJ-eq | 12 / 0 / 38 | 1.289 | [0.8635, 1.733] | 6.35e-07 | 5.08e-06 | 0.000112 | 0.00245 | [1.243, 1.397] |
| `uniform50_ground` | kJ-eq | 48 / 0 / 2 | -3.473 | [-4.033, -2.91] | 7.64e-14 | 9.93e-13 | 2.18e-11 | 3.17e-11 | [-3.548, -3.394] |
| `uniform50_heads` | heads | 0 / 0 / 50 | 5.436 | [5.048, 5.8] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [5.415, 5.48] |
| `uniform100_flight` | kJ-eq | 2 / 0 / 48 | 2.7 | [2.339, 3.061] | 1.24e-14 | 1.74e-13 | 3.71e-12 | 3.17e-11 | [2.53, 2.81] |
| `uniform100_ground` | kJ-eq | 50 / 0 / 0 | -6.176 | [-6.613, -5.732] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [-6.302, -6.033] |
| `uniform100_heads` | heads | 0 / 0 / 50 | 11.66 | [11.19, 12.13] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [11.45, 11.76] |
| `uniform200_flight` | kJ-eq | 0 / 0 / 50 | 4.076 | [3.655, 4.5] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [3.934, 4.214] |
| `uniform200_ground` | kJ-eq | 50 / 0 / 0 | -10.38 | [-11.01, -9.72] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [-10.71, -10.04] |
| `uniform200_heads` | heads | 0 / 0 / 50 | 22.63 | [22, 23.27] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [22.18, 23.21] |
| `uniform300_flight` | kJ-eq | 1 / 0 / 49 | 3.874 | [3.443, 4.31] | 3.55e-15 | 6.39e-14 | 1.18e-12 | 1.63e-12 | [3.704, 3.977] |
| `uniform300_ground` | kJ-eq | 50 / 0 / 0 | -7.495 | [-8.37, -6.673] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [-7.955, -7.247] |
| `uniform300_heads` | heads | 0 / 0 / 50 | 29.17 | [28.11, 30.26] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [28.56, 29.76] |
| `uniform500_flight` | kJ-eq | 0 / 0 / 50 | 3.206 | [2.771, 3.652] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [2.948, 3.46] |
| `uniform500_ground` | kJ-eq | 32 / 0 / 18 | -1.502 | [-2.577, -0.4404] | 0.0126 | 0.0503 | 1 | 0.325 | [-2.384, -0.6412] |
| `uniform500_heads` | heads | 0 / 0 / 50 | 40.2 | [38.91, 41.46] | 1.78e-15 | 5.86e-14 | 8.97e-13 | 5.86e-14 | [38.65, 41.12] |

</details>

<details>
<summary>Construction and subsequent edits (22)</summary>

AeroGraph minus fixed-count K-means before JPR, and the change in this difference from applying JPR.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered15_change` | kJ-eq | 12 / 0 / 38 | 0.3848 | [0.2048, 0.5705] | 0.00013 | 0.000912 | 0.0167 | 0.00214 | [0.3785, 0.389] |
| `clustered15_proposal` | kJ-eq | 18 / 0 / 32 | 0.3242 | [0.03168, 0.6339] | 0.0991 | 0.396 | 1 | 0.26 | [0.3092, 0.3574] |
| `clustered50_change` | kJ-eq | 39 / 0 / 11 | -0.4738 | [-0.63, -0.3225] | 1.74e-07 | 1.57e-06 | 3.22e-05 | 0.000812 | [-0.5187, -0.4483] |
| `clustered50_proposal` | kJ-eq | 2 / 0 / 48 | 2.516 | [2.073, 2.991] | 2.49e-14 | 3.48e-13 | 7.26e-12 | 3.17e-11 | [2.493, 2.586] |
| `clustered100_change` | kJ-eq | 46 / 0 / 4 | -0.8747 | [-1.12, -0.6631] | 9.52e-13 | 1.14e-11 | 2.61e-10 | 5.35e-09 | [-0.9126, -0.7839] |
| `clustered100_proposal` | kJ-eq | 1 / 0 / 49 | 5.004 | [4.362, 5.652] | 3.55e-15 | 6.04e-14 | 1.18e-12 | 1.54e-12 | [4.842, 5.096] |
| `clustered200_change` | kJ-eq | 50 / 0 / 0 | -1.513 | [-1.74, -1.298] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [-1.571, -1.426] |
| `clustered200_proposal` | kJ-eq | 0 / 0 / 50 | 9.355 | [8.592, 10.15] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [9.144, 9.52] |
| `uniform15_change` | kJ-eq | 33 / 0 / 17 | -0.3671 | [-0.6617, -0.0804] | 0.0129 | 0.0647 | 1 | 0.164 | [-0.405, -0.2817] |
| `uniform15_proposal` | kJ-eq | 13 / 0 / 37 | 0.5695 | [0.1649, 0.969] | 0.00366 | 0.022 | 0.377 | 0.00562 | [0.5339, 0.6023] |
| `uniform30_change` | kJ-eq | 24 / 0 / 26 | 0.0985 | [-0.1955, 0.3987] | 0.619 | 0.619 | 1 | 0.96 | [0.08028, 0.1312] |
| `uniform30_proposal` | kJ-eq | 39 / 0 / 11 | -1.043 | [-1.514, -0.5686] | 4.21e-05 | 0.000337 | 0.00581 | 0.000812 | [-1.083, -1.023] |
| `uniform50_change` | kJ-eq | 31 / 0 / 19 | -0.1502 | [-0.4237, 0.1432] | 0.135 | 0.406 | 1 | 0.357 | [-0.1701, -0.1268] |
| `uniform50_proposal` | kJ-eq | 44 / 0 / 6 | -2.034 | [-2.519, -1.554] | 6.34e-11 | 6.97e-10 | 1.57e-08 | 3.57e-07 | [-2.095, -1.981] |
| `uniform100_change` | kJ-eq | 44 / 0 / 6 | -0.9765 | [-1.194, -0.7528] | 1.62e-10 | 1.62e-09 | 3.93e-08 | 3.57e-07 | [-1.045, -0.9051] |
| `uniform100_proposal` | kJ-eq | 47 / 0 / 3 | -2.499 | [-2.901, -2.082] | 6.59e-13 | 8.57e-12 | 1.83e-10 | 4.82e-10 | [-2.545, -2.455] |
| `uniform200_change` | kJ-eq | 50 / 0 / 0 | -2.089 | [-2.307, -1.873] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [-2.221, -1.939] |
| `uniform200_proposal` | kJ-eq | 49 / 0 / 1 | -4.211 | [-4.708, -3.708] | 3.55e-15 | 6.04e-14 | 1.18e-12 | 1.54e-12 | [-4.483, -4.024] |
| `uniform300_change` | kJ-eq | 50 / 0 / 0 | -2.958 | [-3.24, -2.68] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [-3.137, -2.726] |
| `uniform300_proposal` | kJ-eq | 28 / 0 / 22 | -0.6639 | [-1.457, 0.09107] | 0.152 | 0.406 | 1 | 0.96 | [-1.252, -0.1581] |
| `uniform500_change` | kJ-eq | 50 / 0 / 0 | -4.724 | [-5.113, -4.336] | 1.78e-15 | 3.91e-14 | 8.97e-13 | 3.91e-14 | [-5.195, -4.429] |
| `uniform500_proposal` | kJ-eq | 1 / 0 / 49 | 6.427 | [5.518, 7.323] | 8.88e-15 | 1.33e-13 | 2.69e-12 | 1.54e-12 | [5.252, 7.382] |

</details>

<details>
<summary>Scaling benchmarks (27)</summary>

Refined AeroGraph minus each comparator. The km entry here uses one K-means start without JPR. Neural policies use 16 starts with JPR.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered50_GAT-DRL` | kJ-eq | 31 / 0 / 19 | -0.09201 | [-0.2649, 0.08328] | 0.201 | 1 | 1 | 0.951 | [-0.1784, -0.005587] |
| `clustered50_Seq2Seq-RL` | kJ-eq | 38 / 0 / 12 | -0.4875 | [-0.694, -0.2817] | 7.86e-05 | 0.00126 | 0.0105 | 0.0052 | [-0.5541, -0.4122] |
| `clustered50_km` | kJ-eq | 30 / 0 / 20 | -0.07845 | [-0.5108, 0.3792] | 0.438 | 1 | 1 | 1 | [-0.1632, -0.01922] |
| `clustered100_GAT-DRL` | kJ-eq | 21 / 0 / 29 | 0.1169 | [-0.1753, 0.4056] | 0.295 | 1 | 1 | 1 | [-0.01707, 0.2593] |
| `clustered100_Seq2Seq-RL` | kJ-eq | 36 / 0 / 14 | -0.6286 | [-0.9499, -0.324] | 0.000415 | 0.00581 | 0.0511 | 0.0364 | [-0.7475, -0.5317] |
| `clustered100_km` | kJ-eq | 14 / 0 / 36 | 1.489 | [0.868, 2.089] | 2.43e-05 | 0.000413 | 0.00347 | 0.0364 | [1.411, 1.578] |
| `clustered200_GAT-DRL` | kJ-eq | 38 / 0 / 12 | -0.6033 | [-0.9788, -0.205] | 0.00172 | 0.0223 | 0.194 | 0.0052 | [-0.7692, -0.4798] |
| `clustered200_Seq2Seq-RL` | kJ-eq | 37 / 0 / 13 | -1.037 | [-1.554, -0.4983] | 0.000286 | 0.00429 | 0.0357 | 0.014 | [-1.293, -0.8827] |
| `clustered200_km` | kJ-eq | 1 / 0 / 49 | 4.767 | [4.057, 5.5] | 3.55e-15 | 7.82e-14 | 1.18e-12 | 1.99e-12 | [4.563, 4.939] |
| `uniform30_GAT-DRL` | kJ-eq | 25 / 0 / 25 | -0.04799 | [-0.194, 0.09122] | 0.752 | 1 | 1 | 1 | [-0.08629, 0.004889] |
| `uniform30_Seq2Seq-RL` | kJ-eq | 34 / 0 / 16 | -0.2177 | [-0.3788, -0.05123] | 0.00198 | 0.0237 | 0.22 | 0.184 | [-0.2607, -0.1644] |
| `uniform30_km` | kJ-eq | 50 / 0 / 0 | -4.834 | [-5.351, -4.34] | 1.78e-15 | 4.8e-14 | 8.97e-13 | 4.8e-14 | [-4.869, -4.788] |
| `uniform50_GAT-DRL` | kJ-eq | 32 / 0 / 18 | -0.1419 | [-0.3075, 0.0201] | 0.116 | 1 | 1 | 0.714 | [-0.1976, -0.08059] |
| `uniform50_Seq2Seq-RL` | kJ-eq | 32 / 0 / 18 | -0.3329 | [-0.5192, -0.1505] | 0.00354 | 0.039 | 0.372 | 0.714 | [-0.4184, -0.2607] |
| `uniform50_km` | kJ-eq | 50 / 0 / 0 | -7.175 | [-7.726, -6.604] | 1.78e-15 | 4.8e-14 | 8.97e-13 | 4.8e-14 | [-7.246, -7.124] |
| `uniform100_GAT-DRL` | kJ-eq | 28 / 0 / 22 | -0.157 | [-0.4418, 0.124] | 0.282 | 1 | 1 | 1 | [-0.2297, -0.08253] |
| `uniform100_Seq2Seq-RL` | kJ-eq | 32 / 0 / 18 | -0.3349 | [-0.6106, -0.06994] | 0.0207 | 0.207 | 1 | 0.714 | [-0.4177, -0.2808] |
| `uniform100_km` | kJ-eq | 50 / 0 / 0 | -9.444 | [-9.954, -8.922] | 1.78e-15 | 4.8e-14 | 8.97e-13 | 4.8e-14 | [-9.589, -9.308] |
| `uniform200_GAT-DRL` | kJ-eq | 41 / 0 / 9 | -1.445 | [-1.876, -1.022] | 2.86e-08 | 5.43e-07 | 5.6e-06 | 0.000107 | [-1.861, -1.152] |
| `uniform200_Seq2Seq-RL` | kJ-eq | 28 / 0 / 22 | -0.2689 | [-0.6101, 0.07291] | 0.157 | 1 | 1 | 1 | [-0.5048, -0.01241] |
| `uniform200_km` | kJ-eq | 50 / 0 / 0 | -12.25 | [-12.82, -11.69] | 1.78e-15 | 4.8e-14 | 8.97e-13 | 4.8e-14 | [-12.65, -11.97] |
| `uniform300_GAT-DRL` | kJ-eq | 40 / 0 / 10 | -2.294 | [-2.962, -1.636] | 7.8e-08 | 1.4e-06 | 1.48e-05 | 0.00043 | [-2.523, -2.056] |
| `uniform300_Seq2Seq-RL` | kJ-eq | 25 / 0 / 25 | 0.2306 | [-0.3233, 0.7681] | 0.605 | 1 | 1 | 1 | [-0.01697, 0.7813] |
| `uniform300_km` | kJ-eq | 50 / 0 / 0 | -9.681 | [-10.47, -8.883] | 1.78e-15 | 4.8e-14 | 8.97e-13 | 4.8e-14 | [-9.913, -9.322] |
| `uniform500_GAT-DRL` | kJ-eq | 49 / 0 / 1 | -6.228 | [-7.248, -5.238] | 8.88e-15 | 1.87e-13 | 2.69e-12 | 1.99e-12 | [-6.855, -5.213] |
| `uniform500_Seq2Seq-RL` | kJ-eq | 24 / 0 / 26 | 0.1164 | [-0.7889, 1.045] | 0.856 | 1 | 1 | 1 | [-0.551, 1.194] |
| `uniform500_km` | kJ-eq | 46 / 0 / 4 | -4.819 | [-5.696, -3.934] | 3.09e-12 | 6.18e-11 | 8.22e-10 | 8.92e-09 | [-5.773, -4.054] |

</details>

<details>
<summary>Single tours (27)</summary>

Greedy AeroGraph minus the named greedy policy or one repaired K-means start, without JPR.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered50_GAT-DRL` | kJ-eq | 28 / 0 / 22 | -0.3079 | [-0.7138, 0.08694] | 0.208 | 1 | 1 | 1 | [-0.408, -0.2604] |
| `clustered50_Seq2Seq-RL` | kJ-eq | 44 / 0 / 6 | -1.985 | [-2.48, -1.494] | 6.34e-11 | 1.01e-09 | 1.57e-08 | 5.51e-07 | [-2.089, -1.803] |
| `clustered50_km` | kJ-eq | 2 / 0 / 48 | 3.294 | [2.607, 4.057] | 1.78e-14 | 4.62e-13 | 5.24e-12 | 5.89e-11 | [3.181, 3.461] |
| `clustered100_GAT-DRL` | kJ-eq | 24 / 0 / 26 | -0.01878 | [-0.6667, 0.653] | 0.848 | 1 | 1 | 1 | [-0.3807, 0.2986] |
| `clustered100_Seq2Seq-RL` | kJ-eq | 40 / 0 / 10 | -2.126 | [-2.836, -1.43] | 4.27e-07 | 5.55e-06 | 7.73e-05 | 0.00031 | [-2.548, -1.698] |
| `clustered100_km` | kJ-eq | 3 / 0 / 47 | 6.901 | [5.947, 7.815] | 2.49e-14 | 6.22e-13 | 7.26e-12 | 9.27e-10 | [6.599, 7.127] |
| `clustered200_GAT-DRL` | kJ-eq | 30 / 0 / 20 | -1.256 | [-2.432, -0.08063] | 0.0594 | 0.356 | 1 | 1 | [-1.878, -0.6864] |
| `clustered200_Seq2Seq-RL` | kJ-eq | 47 / 0 / 3 | -4.607 | [-5.572, -3.672] | 1.35e-12 | 2.84e-11 | 3.65e-10 | 9.27e-10 | [-5.019, -4.161] |
| `clustered200_km` | kJ-eq | 0 / 0 / 50 | 12.49 | [11.28, 13.8] | 1.78e-15 | 4.8e-14 | 8.97e-13 | 4.8e-14 | [12.33, 12.88] |
| `uniform30_GAT-DRL` | kJ-eq | 21 / 0 / 29 | 0.008061 | [-0.4433, 0.4426] | 0.388 | 1 | 1 | 1 | [-0.133, 0.1487] |
| `uniform30_Seq2Seq-RL` | kJ-eq | 39 / 0 / 11 | -1.257 | [-1.692, -0.8379] | 5.57e-07 | 6.26e-06 | 9.97e-05 | 0.000992 | [-1.336, -1.177] |
| `uniform30_km` | kJ-eq | 40 / 0 / 10 | -1.803 | [-2.472, -1.15] | 6.35e-07 | 6.26e-06 | 0.000112 | 0.00031 | [-1.923, -1.751] |
| `uniform50_GAT-DRL` | kJ-eq | 27 / 0 / 23 | -0.1394 | [-0.5634, 0.2734] | 0.632 | 1 | 1 | 1 | [-0.2194, -0.01286] |
| `uniform50_Seq2Seq-RL` | kJ-eq | 39 / 0 / 11 | -1.534 | [-2.075, -1.01] | 5.22e-07 | 6.26e-06 | 9.39e-05 | 0.000992 | [-1.716, -1.371] |
| `uniform50_km` | kJ-eq | 46 / 0 / 4 | -3.158 | [-3.794, -2.52] | 3.09e-12 | 6.18e-11 | 8.22e-10 | 8.48e-09 | [-3.235, -3.037] |
| `uniform100_GAT-DRL` | kJ-eq | 24 / 0 / 26 | 0.108 | [-0.5195, 0.7055] | 0.421 | 1 | 1 | 1 | [0.005459, 0.3808] |
| `uniform100_Seq2Seq-RL` | kJ-eq | 39 / 0 / 11 | -1.907 | [-2.578, -1.262] | 5.95e-07 | 6.26e-06 | 0.000105 | 0.000992 | [-2.067, -1.652] |
| `uniform100_km` | kJ-eq | 45 / 0 / 5 | -3.548 | [-4.271, -2.83] | 4.22e-12 | 7.59e-11 | 1.11e-09 | 7.58e-08 | [-3.8, -3.342] |
| `uniform200_GAT-DRL` | kJ-eq | 35 / 0 / 15 | -2.255 | [-3.26, -1.262] | 7.86e-05 | 0.000629 | 0.0105 | 0.0528 | [-2.767, -1.559] |
| `uniform200_Seq2Seq-RL` | kJ-eq | 47 / 0 / 3 | -4.568 | [-5.46, -3.689] | 7.64e-14 | 1.76e-12 | 2.18e-11 | 9.27e-10 | [-5.005, -4.055] |
| `uniform200_km` | kJ-eq | 47 / 0 / 3 | -5.454 | [-6.351, -4.506] | 1.14e-12 | 2.5e-11 | 3.1e-10 | 9.27e-10 | [-5.89, -5.24] |
| `uniform300_GAT-DRL` | kJ-eq | 42 / 0 / 8 | -3.824 | [-5.064, -2.631] | 1.13e-07 | 1.58e-06 | 2.1e-05 | 1.63e-05 | [-4.661, -3.157] |
| `uniform300_Seq2Seq-RL` | kJ-eq | 47 / 0 / 3 | -5.753 | [-6.833, -4.633] | 4.91e-12 | 8.35e-11 | 1.28e-09 | 9.27e-10 | [-6.439, -4.907] |
| `uniform300_km` | kJ-eq | 34 / 0 / 16 | -1.591 | [-2.749, -0.4403] | 0.0106 | 0.074 | 0.993 | 0.107 | [-1.899, -1.143] |
| `uniform500_GAT-DRL` | kJ-eq | 44 / 0 / 6 | -8.658 | [-10.47, -6.882] | 3.09e-12 | 6.18e-11 | 8.22e-10 | 5.51e-07 | [-11.15, -7.048] |
| `uniform500_Seq2Seq-RL` | kJ-eq | 43 / 0 / 7 | -7.641 | [-9.45, -5.818] | 8.01e-10 | 1.2e-08 | 1.91e-07 | 3.15e-06 | [-8.479, -6.54] |
| `uniform500_km` | kJ-eq | 3 / 0 / 47 | 7.805 | [6.454, 9.144] | 2.49e-14 | 6.22e-13 | 7.26e-12 | 9.27e-10 | [6.806, 8.734] |

</details>

<details>
<summary>Classical search (20)</summary>

AeroGraph with 16 starts and JPR minus greedy set cover, ant colony optimization or offline ILS. Each classical solver retains its own internal search budget.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered50_aco_joint` | kJ-eq | 47 / 0 / 3 | -2.215 | [-2.646, -1.768] | 3.86e-11 | 3.86e-11 | 9.74e-09 | 3.71e-11 | [-2.298, -2.133] |
| `clustered50_greedy_tsp` | kJ-eq | 50 / 0 / 0 | -9.425 | [-10.47, -8.42] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-9.479, -9.349] |
| `clustered100_aco_joint` | kJ-eq | 50 / 0 / 0 | -6.573 | [-7.179, -5.963] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-6.778, -6.419] |
| `clustered100_greedy_tsp` | kJ-eq | 50 / 0 / 0 | -19.14 | [-21.06, -17.29] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-19.2, -19.04] |
| `clustered200_aco_joint` | kJ-eq | 50 / 0 / 0 | -12.7 | [-13.46, -11.95] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-12.81, -12.54] |
| `clustered200_greedy_tsp` | kJ-eq | 50 / 0 / 0 | -34.66 | [-37.78, -31.78] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-34.86, -34.53] |
| `uniform30_aco_joint` | kJ-eq | 50 / 0 / 0 | -4.498 | [-4.943, -4.064] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-4.556, -4.42] |
| `uniform30_greedy_tsp` | kJ-eq | 50 / 0 / 0 | -7.723 | [-8.414, -7.047] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-7.744, -7.706] |
| `uniform30_offline_ils` | kJ-eq | 0 / 0 / 50 | 1.676 | [1.475, 1.883] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [1.65, 1.694] |
| `uniform50_aco_joint` | kJ-eq | 50 / 0 / 0 | -8.738 | [-9.226, -8.245] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-8.88, -8.595] |
| `uniform50_greedy_tsp` | kJ-eq | 50 / 0 / 0 | -13.74 | [-14.65, -12.89] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-13.77, -13.68] |
| `uniform50_offline_ils` | kJ-eq | 0 / 0 / 50 | 1.871 | [1.656, 2.1] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [1.827, 1.951] |
| `uniform100_aco_joint` | kJ-eq | 50 / 0 / 0 | -16.84 | [-17.38, -16.3] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-17.07, -16.56] |
| `uniform100_greedy_tsp` | kJ-eq | 50 / 0 / 0 | -26.61 | [-28.04, -25.16] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-26.65, -26.59] |
| `uniform200_aco_joint` | kJ-eq | 50 / 0 / 0 | -31.69 | [-32.57, -30.82] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-32.29, -31.22] |
| `uniform200_greedy_tsp` | kJ-eq | 50 / 0 / 0 | -54.45 | [-56.5, -52.45] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-54.72, -54.23] |
| `uniform300_aco_joint` | kJ-eq | 50 / 0 / 0 | -44.97 | [-46.17, -43.75] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-45.23, -44.84] |
| `uniform300_greedy_tsp` | kJ-eq | 50 / 0 / 0 | -81.34 | [-84.39, -78.43] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-81.64, -81.13] |
| `uniform500_aco_joint` | kJ-eq | 50 / 0 / 0 | -73.93 | [-75.27, -72.6] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-74.84, -73.27] |
| `uniform500_greedy_tsp` | kJ-eq | 50 / 0 / 0 | -136.1 | [-140.7, -131.5] | 1.78e-15 | 3.55e-14 | 8.97e-13 | 3.55e-14 | [-137, -135.4] |

</details>

<details>
<summary>Other policies against KM grid (12)</summary>

The named neural constructor minus KM grid, with 16 starts and JPR.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `uniform30_GAT-DRL` | kJ-eq | 32 / 0 / 18 | -0.3697 | [-0.6486, -0.1015] | 0.0166 | 0.0666 | 1 | 0.26 | [-0.4216, -0.3134] |
| `uniform30_Seq2Seq-RL` | kJ-eq | 30 / 0 / 20 | -0.2 | [-0.4782, 0.07332] | 0.172 | 0.211 | 1 | 0.405 | [-0.28, -0.139] |
| `uniform50_GAT-DRL` | kJ-eq | 36 / 0 / 14 | -0.9123 | [-1.282, -0.5393] | 4.65e-05 | 0.000279 | 0.00637 | 0.013 | [-0.9631, -0.8686] |
| `uniform50_Seq2Seq-RL` | kJ-eq | 37 / 0 / 13 | -0.7213 | [-1.043, -0.4034] | 0.000119 | 0.000595 | 0.0155 | 0.00562 | [-0.776, -0.6805] |
| `uniform100_GAT-DRL` | kJ-eq | 20 / 0 / 30 | 0.3727 | [-0.04976, 0.794] | 0.105 | 0.211 | 1 | 0.405 | [0.319, 0.4251] |
| `uniform100_Seq2Seq-RL` | kJ-eq | 18 / 0 / 32 | 0.5506 | [0.1315, 0.9892] | 0.0236 | 0.0708 | 1 | 0.26 | [0.4819, 0.6248] |
| `uniform200_GAT-DRL` | kJ-eq | 0 / 0 / 50 | 5.492 | [4.877, 6.098] | 1.78e-15 | 2.13e-14 | 8.97e-13 | 2.13e-14 | [5.345, 5.717] |
| `uniform200_Seq2Seq-RL` | kJ-eq | 0 / 0 / 50 | 4.315 | [3.802, 4.843] | 1.78e-15 | 2.13e-14 | 8.97e-13 | 2.13e-14 | [4.198, 4.531] |
| `uniform300_GAT-DRL` | kJ-eq | 0 / 0 / 50 | 13.33 | [12.58, 14.1] | 1.78e-15 | 2.13e-14 | 8.97e-13 | 2.13e-14 | [12.92, 13.57] |
| `uniform300_Seq2Seq-RL` | kJ-eq | 0 / 0 / 50 | 10.81 | [10.15, 11.44] | 1.78e-15 | 2.13e-14 | 8.97e-13 | 2.13e-14 | [10.29, 11.13] |
| `uniform500_GAT-DRL` | kJ-eq | 0 / 0 / 50 | 29.97 | [28.93, 30.98] | 1.78e-15 | 2.13e-14 | 8.97e-13 | 2.13e-14 | [29.02, 30.5] |
| `uniform500_Seq2Seq-RL` | kJ-eq | 0 / 0 / 50 | 23.63 | [22.63, 24.61] | 1.78e-15 | 2.13e-14 | 8.97e-13 | 2.13e-14 | [22.27, 24.62] |

</details>

<details>
<summary>Full refinement and the earlier variant (9)</summary>

Full JPR minus prune and swap with a final polish, applied to the same winning AeroGraph proposal.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered50` | kJ-eq | 41 / 2 / 7 | -0.2158 | [-0.2873, -0.1508] | 4.75e-09 | 3.11e-08 | 9.59e-07 | 3.74e-06 | [-0.2362, -0.1917] |
| `clustered100` | kJ-eq | 36 / 0 / 14 | -0.09414 | [-0.1635, -0.01426] | 0.000383 | 0.000383 | 0.0474 | 0.0026 | [-0.1094, -0.06174] |
| `clustered200` | kJ-eq | 42 / 0 / 8 | -0.1912 | [-0.2814, -0.109] | 3.19e-06 | 1.28e-05 | 0.000485 | 5.82e-06 | [-0.2113, -0.162] |
| `uniform30` | kJ-eq | 36 / 6 / 8 | -0.122 | [-0.1912, -0.05929] | 0.000122 | 0.000244 | 0.0157 | 7.63e-05 | [-0.1416, -0.1082] |
| `uniform50` | kJ-eq | 36 / 2 / 12 | -0.151 | [-0.2207, -0.08723] | 5.72e-05 | 0.000172 | 0.00778 | 0.00143 | [-0.1718, -0.1311] |
| `uniform100` | kJ-eq | 42 / 0 / 8 | -0.2274 | [-0.2982, -0.1606] | 4.44e-09 | 3.11e-08 | 9.01e-07 | 5.82e-06 | [-0.2543, -0.2007] |
| `uniform200` | kJ-eq | 45 / 0 / 5 | -0.3576 | [-0.468, -0.2544] | 5.8e-09 | 3.11e-08 | 1.15e-06 | 3.37e-08 | [-0.3729, -0.34] |
| `uniform300` | kJ-eq | 46 / 0 / 4 | -0.4508 | [-0.5582, -0.3452] | 4.96e-11 | 4.46e-10 | 1.24e-08 | 4.02e-09 | [-0.5127, -0.4049] |
| `uniform500` | kJ-eq | 44 / 0 / 6 | -0.6068 | [-0.7676, -0.4475] | 1.29e-10 | 1.03e-09 | 3.15e-08 | 2.27e-07 | [-0.6983, -0.5072] |

</details>

<details>
<summary>Successive refinement stages (10)</summary>

Named stage minus its predecessor. The stages are the greedy tour, 2-opt, pruning, merging, swapping and finally the move to 16 starts.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered_plus_2opt` | kJ-eq | 46 / 4 / 0 | -0.4699 | [-0.6425, -0.3193] | 2.84e-14 | 2.84e-14 | 8.21e-12 | 2.84e-14 | [-0.5334, -0.4148] |
| `clustered_plus_merge` | kJ-eq | 47 / 3 / 0 | -0.8903 | [-1.191, -0.6284] | 1.42e-14 | 2.84e-14 | 4.21e-12 | 2.84e-14 | [-0.9506, -0.7795] |
| `clustered_plus_prune` | kJ-eq | 49 / 1 / 0 | -0.2803 | [-0.3464, -0.2188] | 3.55e-15 | 1.78e-14 | 1.18e-12 | 1.78e-14 | [-0.2884, -0.2715] |
| `clustered_plus_swap` | kJ-eq | 48 / 2 / 0 | -1.13 | [-1.374, -0.901] | 7.11e-15 | 2.13e-14 | 2.18e-12 | 2.13e-14 | [-1.181, -1.075] |
| `clustered_s16_jpr` | kJ-eq | 50 / 0 / 0 | -2.599 | [-2.954, -2.249] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-2.669, -2.419] |
| `uniform_plus_2opt` | kJ-eq | 50 / 0 / 0 | -0.6561 | [-0.9348, -0.4442] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-0.7021, -0.559] |
| `uniform_plus_merge` | kJ-eq | 49 / 1 / 0 | -0.7387 | [-0.9104, -0.5833] | 3.55e-15 | 1.78e-14 | 1.18e-12 | 1.78e-14 | [-0.7671, -0.7149] |
| `uniform_plus_prune` | kJ-eq | 50 / 0 / 0 | -0.8435 | [-0.9507, -0.7436] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-0.874, -0.8224] |
| `uniform_plus_swap` | kJ-eq | 50 / 0 / 0 | -1.399 | [-1.641, -1.176] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-1.576, -1.271] |
| `uniform_s16_jpr` | kJ-eq | 50 / 0 / 0 | -2.176 | [-2.501, -1.856] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-2.231, -2.099] |

</details>

<details>
<summary>Reallocating the merge allowance (2)</summary>

Full JPR minus a version that reallocates 24 merge trials to swaps. Both start from one greedy cover.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered` | kJ-eq | 32 / 3 / 15 | -0.1895 | [-0.3968, 0.006944] | 0.0629 | 0.0629 | 1 | 0.0372 | [-0.2349, -0.1707] |
| `uniform` | kJ-eq | 33 / 1 / 16 | -0.1845 | [-0.352, -0.02857] | 0.0256 | 0.0512 | 1 | 0.0372 | [-0.2305, -0.148] |

</details>

<details>
<summary>Pooling and interactions (44)</summary>

Sum minus mean for a single change from MMM, the joint change from MMM to SSS, or a marginal contrast. Interactions are successive differences, averaged over any unselected factors. The unit is greedy tour cost.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `50_all` | kJ-eq | 0 / 0 / 50 | 39.56 | [37.25, 41.93] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [37.73, 43.6] |
| `50_interaction_local_pointer` | kJ-eq | 26 / 0 / 24 | -0.5247 | [-1.262, 0.1957] | 0.352 | 1 | 1 | 1 | [-4.145, 4.944] |
| `50_interaction_local_uav` | kJ-eq | 0 / 0 / 50 | 5.68 | [4.951, 6.425] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [1.466, 8.405] |
| `50_interaction_local_uav_pointer` | kJ-eq | 0 / 0 / 50 | 11.12 | [9.676, 12.64] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [2.554, 16.33] |
| `50_interaction_uav_pointer` | kJ-eq | 45 / 0 / 5 | -3.333 | [-4.108, -2.562] | 4.91e-12 | 1.08e-10 | 1.28e-09 | 9.26e-08 | [-4.888, -0.9359] |
| `50_local` | kJ-eq | 25 / 0 / 25 | 0.05546 | [-0.3659, 0.462] | 0.598 | 1 | 1 | 1 | [-0.1434, 0.2125] |
| `50_marginal_local` | kJ-eq | 28 / 0 / 22 | -0.1473 | [-0.5059, 0.2052] | 0.579 | 1 | 1 | 1 | [-2.121, 2.731] |
| `50_marginal_pointer` | kJ-eq | 0 / 0 / 50 | 38.55 | [36.25, 40.9] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [37.49, 39.72] |
| `50_marginal_uav` | kJ-eq | 44 / 0 / 6 | -1.619 | [-1.96, -1.269] | 3.86e-11 | 8.11e-10 | 9.74e-09 | 6.16e-07 | [-2.388, -0.402] |
| `50_pointer` | kJ-eq | 0 / 0 / 50 | 43.26 | [40.4, 46.16] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [42.79, 44.72] |
| `50_uav` | kJ-eq | 25 / 0 / 25 | -0.01282 | [-0.3785, 0.3452] | 0.909 | 1 | 1 | 1 | [-0.2609, 0.1309] |
| `100_all` | kJ-eq | 0 / 0 / 50 | 58.12 | [55.44, 60.82] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [56.74, 62.36] |
| `100_interaction_local_pointer` | kJ-eq | 37 / 0 / 13 | -2.146 | [-3.032, -1.269] | 2.43e-05 | 0.000316 | 0.00347 | 0.0112 | [-7.032, 5.312] |
| `100_interaction_local_uav` | kJ-eq | 0 / 0 / 50 | 9.129 | [8.223, 10.06] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [3.759, 12.13] |
| `100_interaction_local_uav_pointer` | kJ-eq | 1 / 0 / 49 | 15.8 | [14.07, 17.5] | 3.55e-15 | 9.24e-14 | 1.18e-12 | 2.36e-12 | [5.405, 22.09] |
| `100_interaction_uav_pointer` | kJ-eq | 49 / 0 / 1 | -3.685 | [-4.366, -3.002] | 1.14e-12 | 2.61e-11 | 3.1e-10 | 2.36e-12 | [-6.709, 0.08094] |
| `100_local` | kJ-eq | 18 / 0 / 32 | 0.5194 | [-0.1658, 1.179] | 0.0858 | 0.686 | 1 | 0.584 | [0.3195, 0.827] |
| `100_marginal_local` | kJ-eq | 24 / 0 / 26 | 0.06023 | [-0.3464, 0.4825] | 0.909 | 1 | 1 | 1 | [-2.414, 3.948] |
| `100_marginal_pointer` | kJ-eq | 0 / 0 / 50 | 55.52 | [52.9, 58.11] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [53.87, 57.57] |
| `100_marginal_uav` | kJ-eq | 45 / 0 / 5 | -1.407 | [-1.716, -1.089] | 5.61e-11 | 1.07e-09 | 1.39e-08 | 9.26e-08 | [-2.949, 0.4621] |
| `100_pointer` | kJ-eq | 0 / 0 / 50 | 62.39 | [59.29, 65.48] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [62.06, 63.35] |
| `100_uav` | kJ-eq | 20 / 0 / 30 | -0.1781 | [-0.6598, 0.2793] | 0.745 | 1 | 1 | 1 | [-0.5672, 0.09887] |
| `200_all` | kJ-eq | 0 / 0 / 50 | 83.73 | [80.73, 86.77] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [82.78, 86.29] |
| `200_interaction_local_pointer` | kJ-eq | 44 / 0 / 6 | -4.067 | [-5.076, -3.062] | 4.79e-10 | 8.63e-09 | 1.15e-07 | 6.16e-07 | [-9.541, 3.746] |
| `200_interaction_local_uav` | kJ-eq | 0 / 0 / 50 | 13.99 | [12.67, 15.32] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [8.509, 17.84] |
| `200_interaction_local_uav_pointer` | kJ-eq | 0 / 0 / 50 | 17.73 | [15.82, 19.56] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [5.144, 25.26] |
| `200_interaction_uav_pointer` | kJ-eq | 41 / 0 / 9 | -3.35 | [-4.221, -2.508] | 1.19e-09 | 1.91e-08 | 2.79e-07 | 8.42e-05 | [-8.734, 1.763] |
| `200_local` | kJ-eq | 12 / 0 / 38 | 1.817 | [0.7695, 2.834] | 0.000252 | 0.00302 | 0.0319 | 0.00398 | [1.173, 2.142] |
| `200_marginal_local` | kJ-eq | 6 / 0 / 44 | 2.344 | [1.711, 2.965] | 4.06e-09 | 6.09e-08 | 8.32e-07 | 6.16e-07 | [-0.6294, 6.604] |
| `200_marginal_pointer` | kJ-eq | 0 / 0 / 50 | 77.54 | [74.58, 80.51] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [75.51, 80.3] |
| `200_marginal_uav` | kJ-eq | 32 / 0 / 18 | -0.5811 | [-1.105, -0.05104] | 0.0268 | 0.242 | 1 | 0.584 | [-3.183, 2.344] |
| `200_pointer` | kJ-eq | 0 / 0 / 50 | 85.68 | [82.32, 89.02] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [85.08, 86.51] |
| `200_uav` | kJ-eq | 34 / 0 / 16 | -1.467 | [-2.21, -0.7346] | 0.000551 | 0.00606 | 0.0667 | 0.153 | [-1.743, -1.296] |
| `300_all` | kJ-eq | 0 / 0 / 50 | 103.1 | [100.1, 106.1] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [101.8, 105.4] |
| `300_interaction_local_pointer` | kJ-eq | 45 / 0 / 5 | -7.327 | [-8.855, -5.803] | 3.86e-11 | 8.11e-10 | 9.74e-09 | 9.26e-08 | [-13.6, 1.495] |
| `300_interaction_local_uav` | kJ-eq | 0 / 0 / 50 | 15.98 | [14.52, 17.5] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [11.54, 19.29] |
| `300_interaction_local_uav_pointer` | kJ-eq | 2 / 0 / 48 | 14.55 | [11.96, 17.14] | 7.94e-13 | 1.91e-11 | 2.18e-10 | 5.21e-11 | [-0.4313, 21.9] |
| `300_interaction_uav_pointer` | kJ-eq | 42 / 0 / 8 | -5.749 | [-7.151, -4.317] | 1.08e-09 | 1.84e-08 | 2.55e-07 | 1.86e-05 | [-11.16, -0.7334] |
| `300_local` | kJ-eq | 9 / 0 / 41 | 4.382 | [3.075, 5.69] | 3.62e-08 | 5.07e-07 | 6.99e-06 | 8.42e-05 | [2.309, 5.593] |
| `300_marginal_local` | kJ-eq | 1 / 0 / 49 | 5.068 | [4.405, 5.715] | 5.33e-15 | 1.33e-13 | 1.68e-12 | 2.36e-12 | [1.387, 9.434] |
| `300_marginal_pointer` | kJ-eq | 0 / 0 / 50 | 94.8 | [92.17, 97.4] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [92.23, 98.09] |
| `300_marginal_uav` | kJ-eq | 31 / 0 / 19 | -0.4385 | [-0.9571, 0.08637] | 0.114 | 0.798 | 1 | 0.832 | [-3.476, 3.52] |
| `300_pointer` | kJ-eq | 0 / 0 / 50 | 105 | [101.9, 107.9] | 1.78e-15 | 7.82e-14 | 8.97e-13 | 7.82e-14 | [104.2, 105.7] |
| `300_uav` | kJ-eq | 36 / 0 / 14 | -1.914 | [-3.044, -0.7846] | 0.00154 | 0.0154 | 0.18 | 0.0286 | [-2.421, -1.356] |

</details>

<details>
<summary>First-layer magnitude (6)</summary>

Unnormalized minus normalized ground-to-air message norm ratio at the first decision.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `30` | unitless | 0 / 0 / 50 | 0.3132 | [0.2858, 0.3422] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [0.2986, 0.3245] |
| `50` | unitless | 0 / 0 / 50 | 0.78 | [0.7472, 0.8142] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [0.7454, 0.8069] |
| `100` | unitless | 0 / 0 / 50 | 1.895 | [1.859, 1.93] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [1.814, 1.958] |
| `200` | unitless | 0 / 0 / 50 | 4.139 | [4.093, 4.187] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [3.973, 4.273] |
| `300` | unitless | 0 / 0 / 50 | 6.405 | [6.354, 6.456] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [6.157, 6.609] |
| `500` | unitless | 0 / 0 / 50 | 11.05 | [10.99, 11.12] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [10.64, 11.4] |

</details>

<details>
<summary>Pointer saturation (6)</summary>

Sum minus mean pooling at the pointer input, measured by the average slope of tanh at the first decision.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `30` | unitless | 50 / 0 / 0 | -0.3225 | [-0.3279, -0.3172] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [-0.332, -0.3123] |
| `50` | unitless | 50 / 0 / 0 | -0.3243 | [-0.3299, -0.3186] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [-0.3357, -0.3115] |
| `100` | unitless | 50 / 0 / 0 | -0.3273 | [-0.3309, -0.3236] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [-0.3401, -0.3152] |
| `200` | unitless | 50 / 0 / 0 | -0.3297 | [-0.3315, -0.3278] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [-0.3437, -0.3178] |
| `300` | unitless | 50 / 0 / 0 | -0.3307 | [-0.3325, -0.3289] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [-0.3454, -0.3178] |
| `500` | unitless | 50 / 0 / 0 | -0.3308 | [-0.3325, -0.3289] | 1.78e-15 | 1.07e-14 | 8.97e-13 | 1.07e-14 | [-0.3459, -0.3161] |

</details>

<details>
<summary>Conditional message fluctuations (2)</summary>

Half squared message distance at 500 sensors minus that at 50 with shared prefixes. Each observation is a pair of independent clouds.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `center` | unitless | 48 / 0 / 2 | -0.004003 | [-0.004968, -0.003177] | 1.78e-14 | 1.78e-14 | 5.24e-12 | 2.27e-12 | [-0.004094, -0.003879] |
| `corner` | unitless | 49 / 0 / 1 | -0.1743 | [-0.2454, -0.1077] | 3.55e-15 | 7.11e-15 | 1.18e-12 | 1.81e-13 | [-0.1826, -0.1643] |

</details>

<details>
<summary>Error about the population target (2)</summary>

Mean squared first-message error at 500 sensors minus that at 50. Two independent clouds form a pair with shared prefixes across sizes. Each size uses its own quadrature reference.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `center` | unitless | 49 / 0 / 1 | -0.01575 | [-0.01877, -0.01298] | 5.33e-15 | 5.33e-15 | 1.68e-12 | 9.06e-14 | [-0.01645, -0.01518] |
| `corner` | unitless | 50 / 0 / 0 | -0.1797 | [-0.2503, -0.1113] | 1.78e-15 | 3.55e-15 | 8.97e-13 | 3.55e-15 | [-0.1873, -0.1681] |

</details>

<details>
<summary>Conditional fluctuations on independent clouds (2)</summary>

Same paired half squared distance comparison, using fresh clouds with generator seeds above the training and validation range.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `center` | unitless | 49 / 0 / 1 | -0.006618 | [-0.008388, -0.005029] | 8.88e-15 | 1.78e-14 | 2.69e-12 | 1.81e-13 | [-0.006849, -0.006285] |
| `corner` | unitless | 47 / 0 / 3 | -0.1419 | [-0.2096, -0.07756] | 7.64e-14 | 7.64e-14 | 2.18e-11 | 3.71e-11 | [-0.149, -0.1334] |

</details>

<details>
<summary>Population error on independent clouds (2)</summary>

Same mean squared error comparison against size-specific quadrature targets, on the new clouds outside the training and validation seed range.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `center` | unitless | 50 / 0 / 0 | -0.01892 | [-0.02225, -0.01589] | 1.78e-15 | 3.55e-15 | 8.97e-13 | 3.55e-15 | [-0.01994, -0.0183] |
| `corner` | unitless | 50 / 0 / 0 | -0.1762 | [-0.2572, -0.1052] | 1.78e-15 | 3.55e-15 | 8.97e-13 | 3.55e-15 | [-0.1835, -0.1642] |

</details>

<details>
<summary>Original lifetime comparator (5)</summary>

AeroGraph with prune and swap minus one-start K-means without JPR.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `alive_r20` | pp | 0 / 0 / 20 | 16.27 | [13.75, 18.63] | 1.91e-06 | 9.54e-06 | 0.000324 | 9.54e-06 | [15.86, 16.5] |
| `fnd` | rounds | 6 / 3 / 11 | 0.4 | [-0.05, 0.8702] | 0.122 | 0.122 | 1 | 0.332 | [0.3125, 0.475] |
| `low_bat_ch_rate_pct` | pp | 5 / 0 / 15 | 2.419 | [0.3921, 4.414] | 0.0583 | 0.117 | 1 | 0.0828 | [1.392, 3.579] |
| `tnd10` | rounds | 1 / 1 / 18 | 1.36 | [0.89, 1.81] | 8.39e-05 | 0.000252 | 0.011 | 0.000229 | [1.15, 1.55] |
| `tnd25` | rounds | 0 / 0 / 20 | 3.85 | [3.05, 4.66] | 1.91e-06 | 9.54e-06 | 0.000324 | 9.54e-06 | [3.625, 4.037] |

</details>

<details>
<summary>Single tours over repeated flights (15)</summary>

Greedy AeroGraph minus one K-means start or another greedy policy per round, without JPR.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `GAT-DRL_alive_r20` | pp | 3 / 0 / 17 | 2.26 | [1.51, 3.03] | 3.81e-05 | 0.000458 | 0.0053 | 0.0309 | [1.075, 2.95] |
| `GAT-DRL_alive_r30` | pp | 5 / 0 / 15 | 1.4 | [0.42, 2.36] | 0.0132 | 0.118 | 1 | 0.414 | [0.125, 1.962] |
| `GAT-DRL_fnd` | rounds | 5 / 3 / 12 | 0.3 | [0.04, 0.58] | 0.067 | 0.469 | 1 | 1 | [0.225, 0.375] |
| `GAT-DRL_tnd10` | rounds | 7 / 3 / 10 | 0.28 | [-0.15, 0.7] | 0.176 | 0.706 | 1 | 1 | [0.0625, 0.5] |
| `GAT-DRL_tnd25` | rounds | 5 / 1 / 14 | 0.78 | [0.28, 1.26] | 0.00399 | 0.0399 | 0.403 | 0.572 | [0.375, 1.05] |
| `K-means-Repair+2opt_alive_r20` | pp | 0 / 0 / 20 | 15.08 | [12.57, 17.55] | 1.91e-06 | 2.86e-05 | 0.000324 | 2.86e-05 | [14.89, 15.29] |
| `K-means-Repair+2opt_alive_r30` | pp | 0 / 0 / 20 | 15.89 | [13.76, 18.01] | 1.91e-06 | 2.86e-05 | 0.000324 | 2.86e-05 | [15.6, 16.5] |
| `K-means-Repair+2opt_fnd` | rounds | 10 / 5 / 5 | -0.11 | [-0.5, 0.3] | 0.589 | 1 | 1 | 1 | [-0.1875, 0] |
| `K-means-Repair+2opt_tnd10` | rounds | 8 / 0 / 12 | 0.5 | [0.03, 0.96] | 0.0703 | 0.469 | 1 | 1 | [0.2875, 0.6875] |
| `K-means-Repair+2opt_tnd25` | rounds | 1 / 0 / 19 | 3.12 | [2.33, 3.88] | 3.81e-06 | 4.96e-05 | 0.000576 | 0.000521 | [2.912, 3.2] |
| `Seq2Seq-RL_alive_r20` | pp | 6 / 0 / 14 | 2.8 | [0.97, 4.73] | 0.014 | 0.118 | 1 | 0.923 | [2.088, 3.5] |
| `Seq2Seq-RL_alive_r30` | pp | 3 / 0 / 17 | 4.31 | [2.34, 6.35] | 0.00116 | 0.0127 | 0.138 | 0.0309 | [3.837, 4.912] |
| `Seq2Seq-RL_fnd` | rounds | 9 / 2 / 9 | 0.11 | [-0.1302, 0.3602] | 0.473 | 1 | 1 | 1 | [0.0125, 0.275] |
| `Seq2Seq-RL_tnd10` | rounds | 9 / 1 / 10 | 0.02 | [-0.43, 0.46] | 0.992 | 1 | 1 | 1 | [-0.3125, 0.35] |
| `Seq2Seq-RL_tnd25` | rounds | 7 / 2 / 11 | 0.62 | [-0.1202, 1.35] | 0.126 | 0.632 | 1 | 1 | [0.175, 0.975] |

</details>

<details>
<summary>One proposal per round (10)</summary>

AeroGraph minus the indicated alternative, each with JPR. The raw score omits inverse-charge weighting at evaluation only.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `aero_raw_score_alive_r20` | pp | 0 / 0 / 20 | 8.64 | [7.6, 9.68] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [8.463, 9.075] |
| `aero_raw_score_fnd` | rounds | 0 / 4 / 16 | 0.67 | [0.46, 0.89] | 3.05e-05 | 0.000122 | 0.00427 | 0.000153 | [0.6, 0.7625] |
| `aero_raw_score_low_bat_ch_rate_pct` | pp | 1 / 0 / 19 | 3.188 | [2.154, 4.389] | 9.54e-06 | 4.77e-05 | 0.0014 | 0.00016 | [3.061, 3.319] |
| `aero_raw_score_tnd10` | rounds | 0 / 0 / 20 | 1.7 | [1.45, 1.95] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [1.625, 1.788] |
| `aero_raw_score_tnd25` | rounds | 0 / 0 / 20 | 2.63 | [2.27, 3.02] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [2.4, 2.787] |
| `km_alive_r20` | pp | 0 / 0 / 20 | 19.98 | [17.34, 22.69] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [19.81, 20.31] |
| `km_fnd` | rounds | 9 / 1 / 10 | 0.06 | [-0.32, 0.47] | 0.962 | 0.962 | 1 | 1 | [1.388e-17, 0.2625] |
| `km_low_bat_ch_rate_pct` | pp | 13 / 0 / 7 | -4.501 | [-7.132, -2.023] | 0.0107 | 0.0214 | 0.993 | 0.526 | [-5.517, -3.758] |
| `km_tnd10` | rounds | 1 / 1 / 18 | 1.25 | [0.84, 1.64] | 5.72e-05 | 0.000172 | 0.00778 | 0.000229 | [1, 1.413] |
| `km_tnd25` | rounds | 0 / 0 / 20 | 3.95 | [3.29, 4.65] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [3.75, 4.075] |

</details>

<details>
<summary>Sixteen proposals per round (10)</summary>

AeroGraph minus fixed-count K-means or KM grid. Each method applies full JPR once per round.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `fixed_alive_r20` | pp | 0 / 0 / 20 | 16.87 | [14.28, 19.49] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [16.45, 17.11] |
| `fixed_alive_r30` | pp | 0 / 0 / 20 | 14.09 | [11.71, 16.55] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [13.66, 14.51] |
| `fixed_fnd` | rounds | 5 / 1 / 14 | 0.88 | [0.35, 1.4] | 0.00594 | 0.00609 | 0.576 | 0.0828 | [0.725, 1.025] |
| `fixed_tnd10` | rounds | 0 / 0 / 20 | 2.96 | [2.59, 3.37] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [2.85, 3.038] |
| `fixed_tnd25` | rounds | 0 / 0 / 20 | 4.29 | [3.61, 5.03] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [4.088, 4.412] |
| `grid_alive_r20` | pp | 20 / 0 / 0 | -12.15 | [-14.12, -9.95] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [-12.47, -11.86] |
| `grid_alive_r30` | pp | 20 / 0 / 0 | -17.98 | [-20.32, -15.67] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [-18.54, -17.54] |
| `grid_fnd` | rounds | 15 / 0 / 5 | -1.74 | [-2.66, -0.78] | 0.00304 | 0.00609 | 0.329 | 0.0828 | [-1.862, -1.637] |
| `grid_tnd10` | rounds | 20 / 0 / 0 | -3.06 | [-3.72, -2.42] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [-3.238, -2.838] |
| `grid_tnd25` | rounds | 20 / 0 / 0 | -5.67 | [-6.85, -4.46] | 1.91e-06 | 1.91e-05 | 0.000324 | 1.91e-05 | [-5.9, -5.575] |

</details>

<details>
<summary>Parameters and operational changes (10)</summary>

AeroGraph minus fixed-count K-means. Mid-flight replanning uses one proposal and the same prefix. All other rows use 16 starts and JPR.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `R180` | kJ-eq | 50 / 0 / 0 | -3.674 | [-4.076, -3.283] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-3.712, -3.636] |
| `R260` | kJ-eq | 31 / 0 / 19 | -0.6607 | [-1.175, -0.1479] | 0.0153 | 0.0306 | 1 | 0.238 | [-0.7485, -0.5984] |
| `burst` | kJ-eq | 50 / 0 / 0 | -4.513 | [-4.946, -4.068] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-4.581, -4.411] |
| `mid` | kJ-eq | 37 / 0 / 13 | -0.7482 | [-1.199, -0.2575] | 0.00244 | 0.00732 | 0.266 | 0.00281 | [-1.027, -0.5481] |
| `pre` | kJ-eq | 49 / 0 / 1 | -3.616 | [-3.958, -3.251] | 3.55e-15 | 1.78e-14 | 1.18e-12 | 4.53e-13 | [-3.671, -3.528] |
| `w25` | kJ-eq | 29 / 0 / 21 | -0.07939 | [-0.2903, 0.1337] | 0.466 | 0.466 | 1 | 0.322 | [-0.1567, -0.01011] |
| `w50` | kJ-eq | 41 / 0 / 9 | -0.983 | [-1.283, -0.6805] | 2.31e-07 | 9.22e-07 | 4.22e-05 | 2.25e-05 | [-1.04, -0.9379] |
| `w100` | kJ-eq | 50 / 0 / 0 | -3.338 | [-3.797, -2.886] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-3.375, -3.27] |
| `w200` | kJ-eq | 50 / 0 / 0 | -9.915 | [-10.82, -9.005] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-10.06, -9.798] |
| `wind` | kJ-eq | 50 / 0 / 0 | -2.8 | [-3.24, -2.359] | 1.78e-15 | 1.78e-14 | 8.97e-13 | 1.78e-14 | [-2.843, -2.751] |

</details>

<details>
<summary>Cluster-count search across settings (10)</summary>

AeroGraph minus KM grid at 16 starts and one JPR pass each, including joint disk routing in the urban case.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `R180` | kJ-eq | 48 / 0 / 2 | -1.479 | [-1.786, -1.181] | 1.14e-12 | 9.09e-12 | 3.1e-10 | 2.04e-11 | [-1.531, -1.387] |
| `R260` | kJ-eq | 1 / 0 / 49 | 3.26 | [2.71, 3.834] | 3.55e-15 | 3.55e-14 | 1.18e-12 | 9.06e-13 | [3.153, 3.319] |
| `burst` | kJ-eq | 42 / 0 / 8 | -1.509 | [-1.964, -1.042] | 4.95e-08 | 2.47e-07 | 9.45e-06 | 6.98e-06 | [-1.589, -1.444] |
| `pre` | kJ-eq | 38 / 0 / 12 | -0.5917 | [-0.8391, -0.3237] | 6.21e-05 | 0.000248 | 0.00832 | 0.00122 | [-0.6989, -0.4977] |
| `urban` | kJ-eq | 24 / 0 / 26 | 0.1399 | [-0.269, 0.5802] | 0.931 | 1 | 1 | 0.967 | [0.08758, 0.189] |
| `w25` | kJ-eq | 40 / 0 / 10 | -0.8402 | [-1.074, -0.6022] | 3.62e-08 | 2.17e-07 | 6.99e-06 | 0.000119 | [-0.8985, -0.7048] |
| `w50` | kJ-eq | 43 / 0 / 7 | -1.262 | [-1.573, -0.9538] | 7.24e-10 | 5.07e-09 | 1.73e-07 | 1.47e-06 | [-1.339, -1.167] |
| `w100` | kJ-eq | 28 / 0 / 22 | -0.07553 | [-0.5187, 0.367] | 0.449 | 1 | 1 | 0.967 | [-0.1603, 0.05105] |
| `w200` | kJ-eq | 2 / 0 / 48 | 4.091 | [3.293, 4.922] | 3.68e-13 | 3.31e-12 | 1.03e-10 | 2.04e-11 | [3.948, 4.357] |
| `wind` | kJ-eq | 29 / 0 / 21 | 0.0262 | [-0.4316, 0.4995] | 0.848 | 1 | 1 | 0.967 | [-0.03752, 0.08774] |

</details>

<details>
<summary>Urban flights (2)</summary>

AeroGraph with joint routing minus K-means with one start or 16 starts. Both use the same obstacle geometry.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `km16_joint_J` | kJ-eq | 49 / 0 / 1 | -3.442 | [-3.867, -2.998] | 1.78e-14 | 1.78e-14 | 5.24e-12 | 9.06e-14 | [-3.502, -3.381] |
| `km_joint_J` | kJ-eq | 50 / 0 / 0 | -9.581 | [-10.13, -9.037] | 1.78e-15 | 3.55e-15 | 8.97e-13 | 3.55e-15 | [-9.736, -9.474] |

</details>

<details>
<summary>Fleet against one classical start (12)</summary>

Eight-start AeroGraph minus one-start K-means. The first two numbers give sensor and aircraft counts.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `200_2_makespan_s` | s | 30 / 0 / 0 | -21.54 | [-23.87, -19.26] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-21.93, -20.89] |
| `200_2_weighted_energy_J` | kJ-eq | 27 / 0 / 3 | -2.727 | [-3.45, -1.971] | 5.72e-07 | 1.72e-06 | 0.000102 | 2.53e-05 | [-2.812, -2.575] |
| `200_3_makespan_s` | s | 30 / 0 / 0 | -16.63 | [-18.43, -15] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-17.14, -16.01] |
| `200_3_weighted_energy_J` | kJ-eq | 11 / 0 / 19 | 0.4123 | [-0.3855, 1.223] | 0.237 | 0.237 | 1 | 0.2 | [0.1865, 0.6778] |
| `200_4_makespan_s` | s | 30 / 0 / 0 | -15.76 | [-17.49, -14.06] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-16.57, -15.35] |
| `200_4_weighted_energy_J` | kJ-eq | 9 / 0 / 21 | 1.598 | [0.4834, 2.673] | 0.00814 | 0.0163 | 0.774 | 0.0855 | [1.17, 1.988] |
| `300_2_makespan_s` | s | 30 / 0 / 0 | -21.52 | [-23.83, -19.26] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-22.57, -20.81] |
| `300_2_weighted_energy_J` | kJ-eq | 1 / 0 / 29 | 3.629 | [2.808, 4.478] | 1.3e-08 | 5.22e-08 | 2.58e-06 | 2.31e-07 | [3.414, 3.788] |
| `300_3_makespan_s` | s | 30 / 0 / 0 | -17.8 | [-19.95, -15.56] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-18.18, -17.47] |
| `300_3_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 8.522 | [7.232, 9.837] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [8.375, 8.722] |
| `300_4_makespan_s` | s | 30 / 0 / 0 | -16.39 | [-18.21, -14.7] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-16.71, -16.08] |
| `300_4_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 9.478 | [8.614, 10.29] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [8.968, 10.21] |

</details>

<details>
<summary>Fleet with matched restarts (12)</summary>

AeroGraph minus K-means with eight proposals and JPR per sector. The first two numbers give sensor and aircraft counts.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `200_2_makespan_s` | s | 25 / 0 / 5 | -6.049 | [-8.929, -3.234] | 0.000283 | 0.000283 | 0.0357 | 0.000325 | [-6.76, -5.551] |
| `200_2_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 3.313 | [2.765, 3.862] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [3.242, 3.367] |
| `200_3_makespan_s` | s | 26 / 0 / 4 | -4.407 | [-6.051, -2.842] | 4.42e-06 | 1.33e-05 | 0.000663 | 0.000238 | [-4.769, -4.211] |
| `200_3_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 7 | [6.382, 7.639] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [6.763, 7.239] |
| `200_4_makespan_s` | s | 26 / 0 / 4 | -5.102 | [-7.084, -3.152] | 1.06e-05 | 2.12e-05 | 0.00153 | 0.000238 | [-5.536, -4.466] |
| `200_4_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 8.624 | [7.769, 9.485] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [8.308, 8.958] |
| `300_2_makespan_s` | s | 26 / 0 / 4 | -10.18 | [-12.61, -7.77] | 1.02e-07 | 4.1e-07 | 1.93e-05 | 0.000238 | [-11.13, -9.199] |
| `300_2_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 9.202 | [8.466, 9.995] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [9.018, 9.451] |
| `300_3_makespan_s` | s | 28 / 0 / 2 | -7.928 | [-9.791, -6.179] | 1.86e-08 | 9.31e-08 | 3.67e-06 | 4.34e-06 | [-8.223, -7.583] |
| `300_3_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 14.2 | [13.06, 15.39] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [13.97, 14.48] |
| `300_4_makespan_s` | s | 30 / 0 / 0 | -7.911 | [-9.043, -6.776] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-8.47, -7.546] |
| `300_4_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 16.25 | [15.48, 16.98] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [15.89, 16.82] |

</details>

<details>
<summary>Fleet with cluster-count search (12)</summary>

AeroGraph minus KM grid at eight starts and one JPR pass per sector. Makespan is the longest sector time.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `200_2_makespan_s` | s | 29 / 0 / 1 | -24 | [-27.02, -20.89] | 3.73e-09 | 2.24e-08 | 7.67e-07 | 1.15e-07 | [-24.53, -23.39] |
| `200_2_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 8.174 | [7.621, 8.743] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [8.095, 8.353] |
| `200_3_makespan_s` | s | 30 / 0 / 0 | -10.84 | [-12.6, -9.114] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-11.6, -10.36] |
| `200_3_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 10.16 | [9.513, 10.83] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [9.972, 10.37] |
| `200_4_makespan_s` | s | 29 / 0 / 1 | -8.547 | [-10.35, -6.776] | 5.59e-09 | 2.24e-08 | 1.12e-06 | 1.15e-07 | [-8.914, -8.258] |
| `200_4_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 11.66 | [10.81, 12.53] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [11.35, 11.89] |
| `300_2_makespan_s` | s | 30 / 0 / 0 | -40.48 | [-43.42, -37.67] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-41.31, -38.95] |
| `300_2_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 15.88 | [15.05, 16.68] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [15.69, 16.23] |
| `300_3_makespan_s` | s | 30 / 0 / 0 | -17.05 | [-19.44, -14.73] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-17.73, -16.58] |
| `300_3_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 18.27 | [17.14, 19.47] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [18.07, 18.65] |
| `300_4_makespan_s` | s | 30 / 0 / 0 | -12.47 | [-14.13, -10.81] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [-12.85, -12.13] |
| `300_4_weighted_energy_J` | kJ-eq | 0 / 0 / 30 | 19.78 | [18.9, 20.64] | 1.86e-09 | 2.24e-08 | 4.34e-07 | 2.24e-08 | [19.44, 20.34] |

</details>

<details>
<summary>CPU time for neural policies (18)</summary>

AeroGraph minus the named policy, using 16 starts and JPR.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered50_GAT-DRL` | ms | 49 / 0 / 1 | -97.51 | [-114.1, -82.07] | 3.55e-15 | 3.2e-14 | 1.18e-12 | 1.81e-13 | [-102.6, -92.56] |
| `clustered50_Seq2Seq-RL` | ms | 50 / 0 / 0 | -219.7 | [-243.3, -198.1] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-231.2, -204.9] |
| `clustered100_GAT-DRL` | ms | 50 / 0 / 0 | -498.6 | [-550.3, -451.5] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-516.8, -489.7] |
| `clustered100_Seq2Seq-RL` | ms | 50 / 0 / 0 | -712 | [-771.3, -654.3] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-736.9, -675.6] |
| `clustered200_GAT-DRL` | ms | 50 / 0 / 0 | -3177 | [-3370, -2984] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-3319, -3065] |
| `clustered200_Seq2Seq-RL` | ms | 50 / 0 / 0 | -2953 | [-3143, -2766] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-3090, -2875] |
| `uniform30_GAT-DRL` | ms | 49 / 0 / 1 | -71.32 | [-81.04, -61.74] | 5.33e-15 | 3.2e-14 | 1.68e-12 | 1.81e-13 | [-73.79, -69.26] |
| `uniform30_Seq2Seq-RL` | ms | 50 / 0 / 0 | -197.2 | [-213.1, -181.3] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-202.1, -193.2] |
| `uniform50_GAT-DRL` | ms | 50 / 0 / 0 | -189.7 | [-210.3, -169.1] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-198, -175.8] |
| `uniform50_Seq2Seq-RL` | ms | 50 / 0 / 0 | -409.7 | [-445.9, -373.3] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-427.1, -399.3] |
| `uniform100_GAT-DRL` | ms | 50 / 0 / 0 | -924.5 | [-983.8, -866.1] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-963, -844.3] |
| `uniform100_Seq2Seq-RL` | ms | 50 / 0 / 0 | -1427 | [-1496, -1360] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-1496, -1363] |
| `uniform200_GAT-DRL` | ms | 50 / 0 / 0 | -6931 | [-7184, -6688] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-7119, -6845] |
| `uniform200_Seq2Seq-RL` | ms | 50 / 0 / 0 | -6667 | [-6915, -6432] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-6934, -6420] |
| `uniform300_GAT-DRL` | ms | 50 / 0 / 0 | -1.616e+04 | [-1.693e+04, -1.536e+04] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-1.661e+04, -1.581e+04] |
| `uniform300_Seq2Seq-RL` | ms | 50 / 0 / 0 | -1.458e+04 | [-1.53e+04, -1.381e+04] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-1.509e+04, -1.421e+04] |
| `uniform500_GAT-DRL` | ms | 50 / 0 / 0 | -8.283e+04 | [-8.582e+04, -7.984e+04] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-8.579e+04, -8.161e+04] |
| `uniform500_Seq2Seq-RL` | ms | 50 / 0 / 0 | -6.292e+04 | [-6.527e+04, -6.055e+04] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-6.499e+04, -6.084e+04] |

</details>

<details>
<summary>CPU time for matched starts (11)</summary>

AeroGraph minus fixed-count K-means. Both methods use 16 starts and JPR.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `clustered15` | ms | 50 / 0 / 0 | -112.7 | [-122, -103.1] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [-114.8, -110.6] |
| `clustered50` | ms | 41 / 0 / 9 | -111.1 | [-144.2, -79.01] | 3.09e-08 | 9.28e-08 | 6.03e-06 | 1.68e-05 | [-112.7, -108.5] |
| `clustered100` | ms | 30 / 0 / 20 | -21.83 | [-52.53, 9.033] | 0.194 | 0.389 | 1 | 0.405 | [-31.6, -10.73] |
| `clustered200` | ms | 0 / 0 / 50 | 1098 | [1005, 1193] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [1045, 1148] |
| `uniform15` | ms | 43 / 0 / 7 | -31.71 | [-39.54, -24.34] | 2.99e-11 | 1.5e-10 | 7.61e-09 | 8.39e-07 | [-35.62, -24.49] |
| `uniform30` | ms | 27 / 0 / 23 | 0.9023 | [-11.54, 13.97] | 0.789 | 0.789 | 1 | 0.672 | [-1.952, 2.982] |
| `uniform50` | ms | 6 / 0 / 44 | 105.7 | [82.65, 129.8] | 3.4e-11 | 1.5e-10 | 8.61e-09 | 1.62e-07 | [101.3, 110.2] |
| `uniform100` | ms | 0 / 0 / 50 | 707.5 | [670.1, 745.5] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [704.8, 712.1] |
| `uniform200` | ms | 0 / 0 / 50 | 3364 | [3225, 3503] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [3205, 3560] |
| `uniform300` | ms | 0 / 0 / 50 | 6139 | [5869, 6398] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [5877, 6283] |
| `uniform500` | ms | 0 / 0 / 50 | 1.877e+04 | [1.82e+04, 1.933e+04] | 1.78e-15 | 1.95e-14 | 8.97e-13 | 1.95e-14 | [1.824e+04, 1.949e+04] |

</details>

<details>
<summary>CPU time against KM grid (18)</summary>

Named policy minus KM grid. These measurements come from separate evaluation jobs on a shared host.

| Contrast | Unit | − / 0 / + | Mean | 95% CI | Rank p | Rank Holm | Rank all | Sign Holm | Omit one seed |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `uniform30_AeroGraph` | ms | 50 / 0 / 0 | -193.8 | [-221.6, -166.8] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-216.1, -171.5] |
| `uniform30_GAT-DRL` | ms | 41 / 0 / 9 | -122.5 | [-154.7, -90.99] | 4.06e-09 | 1.62e-08 | 8.32e-07 | 2.25e-05 | [-143.7, -97.67] |
| `uniform30_Seq2Seq-RL` | ms | 26 / 0 / 24 | 3.352 | [-34.82, 40.93] | 0.826 | 1 | 1 | 1 | [-20.75, 21.73] |
| `uniform50_AeroGraph` | ms | 50 / 0 / 0 | -401.7 | [-434.4, -368] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [-436.2, -362.5] |
| `uniform50_GAT-DRL` | ms | 46 / 0 / 4 | -212 | [-252.7, -170.7] | 6.62e-12 | 3.31e-11 | 1.7e-09 | 2.23e-09 | [-250.8, -164.5] |
| `uniform50_Seq2Seq-RL` | ms | 23 / 0 / 27 | 7.919 | [-46.11, 63.24] | 0.871 | 1 | 1 | 1 | [-31.63, 64.53] |
| `uniform100_AeroGraph` | ms | 31 / 0 / 19 | -112.1 | [-183.2, -41.86] | 0.00331 | 0.00994 | 0.355 | 0.357 | [-221.1, 24.43] |
| `uniform100_GAT-DRL` | ms | 0 / 0 / 50 | 812.4 | [703.5, 921.2] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [623.3, 970.9] |
| `uniform100_Seq2Seq-RL` | ms | 0 / 0 / 50 | 1315 | [1195, 1432] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [1176, 1464] |
| `uniform200_AeroGraph` | ms | 3 / 0 / 47 | 1147 | [981.4, 1312] | 4.44e-14 | 2.66e-13 | 1.27e-11 | 2.22e-10 | [956, 1327] |
| `uniform200_GAT-DRL` | ms | 0 / 0 / 50 | 8078 | [7743, 8414] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [7806, 8441] |
| `uniform200_Seq2Seq-RL` | ms | 0 / 0 / 50 | 7814 | [7480, 8153] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [7376, 8010] |
| `uniform300_AeroGraph` | ms | 0 / 0 / 50 | 3740 | [3427, 4044] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [3183, 4046] |
| `uniform300_GAT-DRL` | ms | 0 / 0 / 50 | 1.99e+04 | [1.896e+04, 2.083e+04] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [1.911e+04, 2.066e+04] |
| `uniform300_Seq2Seq-RL` | ms | 0 / 0 / 50 | 1.832e+04 | [1.737e+04, 1.922e+04] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [1.739e+04, 1.886e+04] |
| `uniform500_AeroGraph` | ms | 0 / 0 / 50 | 1.564e+04 | [1.459e+04, 1.667e+04] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [1.506e+04, 1.627e+04] |
| `uniform500_GAT-DRL` | ms | 0 / 0 / 50 | 9.848e+04 | [9.5e+04, 1.02e+05] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [9.667e+04, 1.021e+05] |
| `uniform500_Seq2Seq-RL` | ms | 0 / 0 / 50 | 7.856e+04 | [7.569e+04, 8.144e+04] | 1.78e-15 | 3.2e-14 | 8.97e-13 | 3.2e-14 | [7.711e+04, 8.024e+04] |

</details>
