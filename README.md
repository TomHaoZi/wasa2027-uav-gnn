# AeroGraph

**AeroGraph for Joint Cluster-Head Selection and UAV Routing in Sensor Networks**

Hao Zhong and Bo Xiao, Software Engineering Institute, East China Normal University. Research manuscript prepared in Springer LNCS format for WASA 2027.

[Read the paper](paper/main.pdf) · [Overleaf project](paper/WASA2027_AeroGraph_LNCS_Overleaf.zip) · [Audit notes](docs/audit.md) · [Experiment protocol](docs/protocol.md) · [Refitting study](docs/refits.md) · [Training replay](docs/retraining.md) · [Relative effects](docs/relative_effects.md) · [All paired tests](docs/paired_results.md) · [Split sensitivity](docs/split_sensitivity.md) · [Reference records](docs/references.md) · [First-message proof](docs/message_bound.md) · [Refinement rules](docs/refinement.md)

AeroGraph constructs a covering tour for a UAV collecting sensor readings. A common refinement routine can then delete, merge or replace cluster heads and reorder visits. The repository includes the trained policies, simulated observations, statistical analysis, plots and the manuscript. All flight results are simulations.

## What the comparisons show

- At 100 sensors with 16 proposals and the same refinement, AeroGraph costs 4.82% less than fixed-count K-means on uniform layouts and 8.92% more on Gaussian hotspots. Varying the number of clusters removes the clear uniform advantage. The [fresh-layout study](docs/heldout.md) repeats this pattern in both additional cohorts. In the cohort outside the training seed range the gap to the varied-count baseline rises from +0.28 kJ-eq on uniform layouts to +4.32 kJ-eq on hotspots.
- On 15-sensor hotspots, 247 of 250 winning AeroGraph proposals have fewer heads than any globally optimal tour. The [exact comparison](docs/exact_gaps.md) bounds what JPR can achieve when it cannot add a stop. [Allowing insertions](docs/extensions.md) lowers the AeroGraph gap from 4.93% to 0.37% on these layouts. The remaining comparison with fixed-count K-means depends on whether the test uses ranks or only signs.
- At 500 sensors the learned policy costs 14.94% more than the varied-count reference on the scaling suite. On a separate set of 50 new layouts, allowing both planners to add stops closes 93.96% of their mean cost gap (paired 95% interval 92.86%–95.07%). The remaining 1.50 kJ-equivalent difference favors the grid. These results assume no additional delay per head. Holding the initial tours fixed, the gap reduction falls to 76.90% with two extra seconds of hover at every stop and 48.12% with five (95% interval 46.18%–50.09%). The [delay experiment](docs/stop_time.md) reports all settings and the paired interactions. [The insertion analysis](docs/insertion.md) specifies which moves are allowed and how each is checked.
- In the [refitting study](docs/refits.md), separate seeded fits preserve the change in ranking against fixed-count KM at 100 sensors. At 500 sensors, refitted AeroGraph costs 3.51 kJ-eq more than its historical counterpart before insertion. After insertion this difference is 0.06 kJ-eq and inconclusive. All three refitted architectures still cost more on average than the varied-count reference after identical insertion search.
- In the [pooling experiment](results/wasa_statistics.json), replacing just the final mean by a sum raises greedy cost by 77.76% at 200 sensors. The smaller effects of summing in the sensor or UAV encoder have different signs. The policies were retrained for all eight combinations.

All percentage comparisons above use unrounded means. A lower score represents a smaller combined aircraft and battery-weighted radio cost. It need not imply a shorter mission or a longer sensor lifetime.

## Rebuild the paper

The tested environment uses Linux x86-64, Python 3.12.14, PyTorch 2.9.1+cpu, TeX Live, Latin Modern and Poppler. The [requirements](requirements.txt) pin NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and fontTools 4.61.1. The repository supplies `llncs.cls` and `splncs04.bst`. On Debian or Ubuntu the system packages include `texlive-latex-base`, `texlive-latex-recommended`, `texlive-latex-extra`, `texlive-fonts-recommended`, `lmodern` and `poppler-utils`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python -m pip install -r requirements.txt
python reproduce.py --render
```

The last command runs the tests, checks the completed training record, supplied observations and derived values, redraws all five vector figures, builds a source ZIP, extracts it to a fresh temporary directory and compiles that exact project. The build runs pdfLaTeX, BibTeX and two more pdfLaTeX passes. It checks the final log and bibliography, page count, figure bounds, font embedding and absence of raster images. Page and figure PNGs go to `build/proofs/` and final TeX logs to `build/tex/`. Omit `--render` to skip the PNGs. Scripts resolve repository paths from their own location.

For a read-only check before rebuilding, run `python build_paper.py --check` with the release toolchain. It verifies the exact ZIP bytes, compiles it separately, checks the PDF byte for byte and compares the release record with the source files, input hashes and derived reports. Before packaging, the builder also compares every marked value and table against the numerical report. It checks that the plotted data, plotter and five PDF files match the same rendering run. The check uses only the Python standard library, TeX and Poppler. Different TeX or compression library versions can change the bytes. Use the full numerical rebuild above to check a different toolchain.

The deliverables are [paper/main.pdf](paper/main.pdf) and [paper/WASA2027_AeroGraph_LNCS_Overleaf.zip](paper/WASA2027_AeroGraph_LNCS_Overleaf.zip). Only the following files belong to the Overleaf source project. They appear directly at the root of the ZIP and under its `figures/` subdirectory.

```text
main.tex
references.bib
llncs.cls
splncs04.bst
figures/fig1_framework.pdf
figures/fig2_scaling.pdf
figures/fig3_tts_lifetime.pdf
figures/fig4_ablation_sens.pdf
figures/fig5_realistic_multiuav.pdf
```

Use pdfLaTeX with `main.tex` as the root document. The TeX source contains ordinary printed values, so Overleaf needs neither Python nor any data file. The Git-tracked `paper/` directory is the source of record.

## Run the experiments

The default command above verifies the stored experiments. The following longer runs replace the corresponding results, measurements and generated files. Use a fresh checkout to retain the original release for comparison. A full replay can take many CPU hours.

| Command | Scope |
|---|---|
| `python reproduce.py --evaluate --workers 4` | Evaluate the original networks, all factorial configurations, the networks with known initializations and the classical solvers, then redo the analysis and release. |
| `python reproduce.py --retrain --workers 4` | Train all 40 factorial policies and refit the 15 networks with known initializations first, then run the evaluation and build. |
| `python reproduce.py --refresh` | Recalculate derived JSON and update tagged values in the manuscript after an experiment has changed. |
| `python audit_retraining.py` | Check the [completed replay](docs/retraining.md) against the training sources, 55 selected states and all recorded observations. Add `--history` to check the five published stages in a full Git clone. |
| `python audit_retraining.py --run --workers 2` | Retrain the eight factorial cells and three refit architectures in a fresh directory without copying any weights. Check every selected tensor and the full score arrays. |
| `python fit_controls.py` | Regenerate initial parameters and check selected tensors and validation costs for all refitted policies. |
| `python run_extensions.py --verify --exhaustive` | Verify every ordered extension and superset optimum. Score every candidate single insertion in the simulator at each step. |
| `python run_exact_gaps.py --verify` | Check Bellman inequalities and witness tours for all restricted optima and decompose the small-instance gaps. |
| `python checkpoint_refits.py --history` | Read the nine earlier snapshots from a full local Git clone, check the exact original plan and all 2,025 distinct observations against the 2,250 completed evaluations. |
| `python run_refits.py --verify` | Recheck stored ordered covers and repeat every insertion search in the training replication. |
| `python run_population.py --disjoint --verify` | Verify the message diagnostics for the new clouds used in Fig. 4. |
| `python run_population.py --verify` | Check the first-message errors, quadrature convergence diagnostic and independent cloud-pair identities. |
| `python audit_urban.py --verify` | Rescore the stored urban tours and compare every available flight leg with the additive detour estimate. |
| `python run_stop_time.py --verify` | Rerun every setup delay from the original JPR orders, rescore accepted edits and check the first rejection. |
| `python run_insertion.py --verify` | Repeat every insertion from the archived starting tours and check the best remaining change. |
| `python relative_effects.py` | Check the percentage effects, paired layout intervals, denominators and omission of each seed in turn. |
| `python inference_audit.py` | Recompute counts, effects, intervals and exact tests directly from the saved layout vectors, using NumPy alone. |
| `python paper_data.py` | Check numerical consistency, including the raw observation summaries and all marked TeX values, without modifying files. |
| `python -m unittest discover -s tests -v` | Check search invariants, exact optima, geometry, the estimator and statistical procedures. |

The [source-only replay](docs/retraining.md) reproduced all 40 pooling runs and 15 seeded refits. Five AeroGraph refits matched the corresponding all-mean weights, giving 50 distinct selected states. An ordinary build checks the record without rerunning training. If you deliberately change the training code or observations, use a fresh checkout, regenerate the pooling runs and refits, run `python audit_retraining.py --run --workers 2 --save` against them, then rebuild the evaluations and manuscript. The historical Git checks refer to this release only.

The primary benchmark is defined by the supplied checkpoints. Restore missing files from the release commit to reproduce the original validation checks. `train_v4_models.py` can train replacements from the documented recipe. It records them in `results/train_v4_recovery.json`, leaving the historical log intact. Historical initializations predate the seed-before-construction fix, so a newly trained file can differ from the archived weights. The controlled factorial runs seed initialization and sampling separately using identical settings across the eight variants. The [training replication](docs/refits.md) records initial tensor digests and all nine validation scores for each architecture and seed. Source hashes in [paper_metrics.json](results/paper_metrics.json) identify the inputs used for the release. Timing is machine dependent. After any new run, check effect directions, the interpretation in prose and the final layout. The updater changes marked numbers and table rows only.

### Resuming a long run

A fresh experiment starts with an empty cache for that suite. Add `--resume` to the individual script to reuse complete local shards. A restart checks the source files, checkpoints, versions, worker count and thread settings against the local cache header. Keep the worker count from the interrupted run. The number of workers in the following examples matches the release run.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python run_replication.py --workers 4 --resume
```

| Script | Cache below `build/` | Release workers |
|---|---|---|
| `run_replication.py` | `replication` | 4 |
| `run_classical.py` | `classical` | 4 |
| `run_search_control.py` | `control` | 4 |
| `run_count_control.py` | `count_control` | 2 |
| `run_heldout.py` | `heldout` | 1 |
| `run_heldout.py --cohort disjoint` | `disjoint` | 2 |
| `run_refits.py` | `refits` | 4 |
| `run_insertion.py` | `insertion` | 2 |
| `run_survival_grid.py` | `survival_grid` | 3 |
| `run_shifts.py` | `shifts` | 3 |
| `run_grid_transfer.py` | `grid_transfer` | 2 |

The [protocol](docs/protocol.md) gives the seed streams, controls, missing cells and exact test definitions. The default rebuild uses the tracked files and does not need a local cache.

## Evidence map

| Entry point | Measured output in `results/` |
|---|---|
| `audit_retraining.py` | `wasa_retraining.json` identifies the training code, library versions, parameters and full numerical results matched by each stage of the isolated replay. |
| `audit_checkpoints.py` | `wasa_validation.json` reports validation costs by seed, model and layout and compares the primary weights with the saved training logs. |
| `audit_splits.py` and `split_sensitivity.py` | `wasa_splits.json` records input overlaps across sizes and the geometry checks. `wasa_split_sensitivity.json` maps every contrast to its input streams and reports the paired analysis after removing shared seeds. |
| `fit_controls.py` and `run_refits.py` | `wasa_refit_training.json` has tensor digests, validation scores and selection steps. `wasa_refits.json` contains the winning orders, final scores and insertion histories on the independent cohorts. The weights live under `checkpoints_refit/` and `checkpoints_paired/`. |
| `audit_v5_tables.py` and `audit_v5_claims.py` | `wasa_v5_table_audit.json` and `wasa_v5_claim_audit.json` map the original tables, text and figure annotations to the historical measurements. These two audit commands use the original Git revision. |
| `run_replication.py` | `wasa_replication.json` contains single-start and full-search observations, timing, nested edits, survival traces and fleet outcomes. |
| `run_classical.py` and `classical_analysis.py` | `wasa_classical.json` retains five runs of each classical scaling reference per layout, all selected orders and the raw K-means depletion traces. The analysis checks coverage, scores and first-restart identity. |
| `run_search_control.py` and `exact_small.py` | `wasa_search_control.json` contains matched starts, costs before and after refinement and optimal tours for small instances. |
| `run_extensions.py` | `wasa_extensions.json` records all 1,500 insertion trajectories, [optimal ordered extensions](docs/extensions.md), best superset tours and eight paired contrasts. |
| `run_exact_gaps.py` | `wasa_exact_gaps.json` records the [exact decomposition](docs/exact_gaps.md) into order, placement and count losses, with restricted optimal tours. |
| `run_paired_ablation.py` with `--pooling` set to `mean`, `sum`, `uav` or `pointer` | `wasa_ablation.json`, `wasa_context_ablation.json`, `wasa_uav_ablation.json`, `wasa_pointer_ablation.json` and `checkpoints_paired/` cover all eight combinations of local, aircraft and pointer aggregation. |
| `run_concentration.py` with and without `--disjoint` | `wasa_concentration_disjoint.json` and `wasa_concentration.json` record first-message variation across independent deployments at a fixed center and corner. |
| `run_population.py` with and without `--disjoint` | `wasa_population_disjoint.json` and `wasa_population.json` contain the direct error against the population target, tensor quadrature at two resolutions and the underlying first-message observations. |
| `run_message_probe.py` | `wasa_message_probe.json` records first-layer norms and the effect of changing the final pointer pool at fixed weights. |
| `run_count_control.py` and `count_analysis.py` | `wasa_count_control.json` stores candidate scores, winning and refined tours for a variable cluster count. The analysis verifies both tours and separates flight and radio effects. |
| `run_heldout.py` with and without `--cohort disjoint` | `wasa_disjoint.json` and `wasa_heldout.json` repeat the fixed and varied count comparisons on two cohorts of 100 fresh layouts. The [analysis plan](docs/heldout.md) defines the six contrasts for each cohort. |
| `run_insertion.py` and `insertion.py` | `wasa_insertion.json` contains the [separate insertion diagnostic](docs/insertion.md) on new 500-sensor layouts, including starting tours, edit trails and terminal scores. |
| `run_lifetime_control.py` | `wasa_lifetime_control.json` contains matched-budget survival traces and a scoring ablation. |
| `run_survival_grid.py` | `wasa_survival_grid.json` preserves every round’s head order under a 16-start budget. Verification reconstructs the depletion process from the initial cells. |
| `run_shifts.py` | `wasa_shifts.json` covers weights, ranges, failures, common-prefix replanning, wind and burst traffic. |
| `run_merge_control.py` | `wasa_merge_control.json` reallocates the merge allowance to swaps at the same total cap and records actual edit evaluations. |
| `run_grid_transfer.py` | `wasa_grid_transfer.json` evaluates the four-count reference on six parameter settings, three stress scenarios, urban routes and all fleet configurations. |
| `run_fleet_control.py` | `wasa_fleet_control.json` provides per-sector evidence for eight-start K-means and checks the one-start reference. |
| `run_urban_validation.py`, `disk_routes.py` and `audit_urban.py` | `wasa_urban_validation.json` records orders and scores with additive and joint obstacle handling. `wasa_urban_geometry.json` checks the selected orders, available legs and triangle inequalities. |
| `paired_stats.py`, `analyze_replication.py`, `archive_audit.py`, `paired_report.py`, `paper_data.py` | `wasa_statistics.json`, `wasa_archive_checks.json` and `paper_metrics.json` contain paired tests, intervals, cross-checks, protocol values and TeX output. |
| `relative_effects.py` | `wasa_relative_effects.json` records [paired intervals for percentages](docs/relative_effects.md), including the fraction of the gap closed at each setup time. |
| `figure_data.py` and `plot_wasa_v5_figures.py` | `wasa_figure_data.json` supplies the data for the four empirical figures and identifies the conceptual schematic. `wasa_figure_render.json` links the series and plotting code to the five rendered PDFs. |
| `run_stop_time.py` | `wasa_stop_time.json` records paired costs, accepted counts, terminal changes and the digest of the original tour histories for the [setup delay analysis](docs/stop_time.md). |
| `publication_checks.py` and `build_paper.py` | `wasa_release.json` records the toolchain, final diagnostics and SHA-256 digests of the PDF, ZIP, each archived source and the numerical reports linked to the experiment inputs. |

The historical v4 and v5 summaries and all earlier checkpoints remain available. The current paper draws on the new replay and controls. For a historical rerun use a separate checkout. Direct calls to `run_wasa_v4_part1.py`, `run_wasa_v4_part2.py` or `run_wasa_v5.py` write to their original JSON paths. The new reproduction workflow reads those files without regenerating them. Legacy scripts write older publication plots under `archive/` to avoid overwriting publication figures. No credentials or network access are needed for an offline build after installing the dependencies.

## Changelog

### Submission audit and controlled replay

- Repeated 55 training runs from source in a clean directory. Verified exact agreement of the selected parameters, 8,000 greedy costs, 135 refit validation means and 720 selected validation costs. Added a check for all five published stages and protected completed records against interrupted replays.
- Clarified the sample SD across seed means and the still-air planning step in the wind evaluation. Kept short inequalities and paired test results together in the typeset manuscript.
- Added a retrospective paired analysis of the 12 relative effects in the abstract and insertion studies. The confidence intervals preserve pairing across policies and stages. The original additive tests and correction families are unchanged.
- Added direct checks for stale table rows, changed or omitted numerical tags and mismatches between the plotting run and the release files. All five plots must render successfully before any figure is replaced.
- Reconciled the older prune–swap and full JPR configurations, fixed coverage predicates and resolved repository paths relative to source files.
- Re-evaluated the primary policies with the same full refinement across sizes. Added paired restart controls, a four-count K-means grid, a fresh test of the layout interaction, exact small-instance optima, uniform and clustered operator contrasts, an eight-configuration pooling experiment, lifetime controls, common-prefix replanning and joint disk routing.
- Replaced unsupported policy-wide invariance and end-to-end linear-time claims with a conditional message bound, a finite-sample error bound and an explicit scoring budget. Proved the first-step rate for the actual shared neighborhood features under uniform sampling and measured both fluctuations and direct message errors at the center and a corner.
- Tested the same cluster-count search under changed conditions and repeated missions. Isolated the effect of allowing extra stops by applying the same insertion search to both constructors on independent 500-sensor deployments.
- Tested whether extra hover time changes the relative benefit of adding stops. Checked independently optimized trajectories against the first-rejection rule for every delay.
- Reran the classical references with five restart streams per layout, including ant colony optimization at 500 sensors. Matched the first proposal of each K-means search and retained separate historical checks against seed zero.
- Recovered and rescored the ordered covers of three planners on the two 15-sensor suites. Separated the effects of visit order, head placement and head count using optimal tours at each restriction.
- Measured how much of the remaining gap after insertion comes from preserving the old head set, keeping the old order or using greedy additions. Checked the dynamic program against all permutations on five-sensor examples.
- Added topology-level inference, two-sided exact signed-rank and sign tests, within-family and study-wide Holm adjustments, leave-one-seed-out summaries and paired bootstrap intervals.
- Audited generator seeds across sizes and deployment conditions. Repeated the layout and message studies with seeds beyond the training range and reran paired inference after removing every affected unit.
- Refit all three architectures from explicit initializations. Compared them on the second layout cohort and on the same 500-sensor layouts before and after insertion. Kept the primary checkpoints separate.
- Rechecked all nine interim Git snapshots against the complete 2,250 evaluations and repeated all 89,024 accepted insertions and the terminal scans on the 750 large refit tours.
- Added an isolated training replay and a read-only release check for the source ZIP, numerical input files, PDF links and exact PDF bytes.
- Archived the urban tour orders and checked all candidate legs in every urban scene. Added provenance checks, linked bibliography records, five vector figures and a clean Overleaf round trip.

### Retained archives

- [v5](https://github.com/TomHaoZi/wasa2027-uav-gnn/commit/0cfb5a4c1085b76b24a97fb4398e7eb03dd294c9) introduced merge trials, urban channels and angular fleet partitioning.
- [v4](https://github.com/TomHaoZi/wasa2027-uav-gnn/commit/588b1f3) supplied the original five-seed scaling and lifetime benchmarks.

## v6 Manuscript Update (WASA 2027 Springer LNCS)
- **Fused Narrative & Verified Audit Pipeline**: Combined Codex's verified data bindings (`paper_metrics.json`, 380 inline `\result{}` tags, 6 generated tables, layout-paired Holm-corrected `p_H`, 55 source-only refits, exact `N=15` Held--Karp optima, and `N=500` hover-delay analysis) with top-venue Springer LNCS positioning, explicit 3-bullet Contributions, Algorithm 1 (`JPR+`), strengthened Propositions 1--2, and 28 verified references (all cited, 19 DOIs).
- **Methodological Promotion**: Formalized marginal-cost Test-Time Stop Insertion inside **JPR+**, closing 93.96% (95% CI 92.86%--95.07%) of the `N=500` KM-grid gap and cutting the exact `N=15` hotspot optimality gap from 4.93% to 0.37%.
- **Upgraded Figures**: Restored and upgraded `paper/figures/fig1_framework.pdf` to a 4-stage Air--Ground GNN / Pointer Rollouts / Physics JPR+ (with Stop Insertion) / Exact Physics diagram; replaced `paper/figures/fig2_scaling.pdf` panel (a)'s hybrid symlog axis with a standard linear scale.
- **Verified Build**: Exact 12-page `paper/main.pdf` and `paper/WASA2027_AeroGraph_LNCS_Overleaf.zip` built via `python build_paper.py` (0 errors, 0 Overfull/Underfull boxes, 0 split words, 93/93 pytest tests passing).
