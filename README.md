# AeroGraph (WASA 2027)

**AeroGraph: Scale-Invariant Air-Ground Heterogeneous Graph Policies with Joint Test-Time Refinement for UAV-Assisted WSNs**

Official experimental code, 5-seed trained checkpoints, verified JSON results, publication-grade plotting scripts, and 12-page Springer LNCS LaTeX source for our WASA 2027 submission.

## Highlights

- **Compact Air-Ground Heterogeneous GNN (`56.6K` params, `234.3 KB`)**: Uses normalized distance-weighted G2G mean aggregation, dynamic 3-D A2G edges, and 16-D scale-/battery-aware features to maintain $O(1)$ bounded messages and a density-invariant limit under uniform spatial scaling.
- **Physics-Guided Joint CH-Set & Tour Test-Time Refinement (`S_K+JPR`)**: Combines (1) stratified-temperature parallel rollouts ($\tau \in \{0.5, 0.75, 1.0\}$), (2) coverage-preserving redundant-CH pruning and battery-aware local CH swaps under exact rotary-wing + WSN physics ($P_{\mathrm{hover}} = 168.49\text{ W}$, $P_{\mathrm{fly}} = 138.55\text{ W}$), and (3) exact 2-opt tour polish.
- **Verified 5-Seed Performance (50 held-out instances per scale)**:

| Method | $N=30$ | $N=50$ | $N=100$ | $N=200$ | $N=300$ | $N=500$ | $N=500$ CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline-ILS (Ref.) | 40.55 | 48.48 | --- | --- | --- | --- | --- |
| Greedy+2opt | 49.93 | 64.11 | 95.25 | 156.04 | 212.28 | 318.79 | 18.3 ms |
| K-means-Rep+2opt | 46.88 | 57.32 | 77.49 | 113.30 | 141.10 | 187.32 | 41.1 ms |
| Seq2Seq-RL ($K=1$) | 46.50 | 55.92 | 76.44 | 112.95 | 144.78 | 202.97 | 472.1 ms |
| GAT-DRL ($K=1$) | 45.23 | 54.52 | 74.43 | 110.64 | 142.85 | 203.99 | 586.8 ms |
| AeroGraph ($K=1$) | 45.24 | 54.38 | 74.54 | 108.39 | 139.03 | 195.33 | 501.8 ms |
| Seq2Seq-S16+JPR | 42.61 | 50.91 | 69.22 | 102.44 | 131.42 | 183.48 | 12.74 s |
| GAT-DRL-S16+JPR | 42.37 | 50.63 | 68.93 | 103.41 | 133.63 | 189.68 | 19.69 s |
| **AeroGraph-S16+JPR** | **42.33** | **50.52** | **68.87** | **101.95** | **131.39** | **183.31** | **1.83 s** |

- At $N=500$, **AeroGraph-S16+JPR** beats K-means-Repair+2opt on 44/50 instances ($p = 5.2 \times 10^{-8}$) and equal-budget GAT-DRL-S16+JPR on 48/50 instances ($p = 1.4 \times 10^{-9}$, **10.7x faster**), while matching Seq2Seq-S16+JPR ($p = 0.89$) at **7.0x lower CPU latency**.
- Over 40-round $N=100$ lifetime missions, **AeroGraph+JPR** achieves $\text{FND}=4.53$ and $\text{TND-25\%}=16.61$ (**+29.3%** vs. K-means, $p = 9.5 \times 10^{-5}$).
- Across all six zero-retrain sensitivity regimes ($w_{\mathrm{wsn}} \in \{25,50,100,200\}$, $R_{\mathrm{g2g}} \in \{180,260\}\text{ m}$), **AeroGraph-S16+JPR** automatically adapts CH count ($20.5 \to 31.4$) to outperform K-means by **8.2%--17.5%**.

## Repository Structure

```text
.
├── env.py                        # Rotary-wing UAV + first-order WSN physics simulator
├── model.py                      # AeroGraph, GAT-DRL, Seq2Seq-RL, and MLP-DQN architectures
├── jpr.py                        # Model-agnostic 3-stage S_K+JPR test-time refinement
├── baselines.py                  # Greedy+2opt, K-means-Repair+2opt, ACO-Joint, Offline-ILS
├── train_utils.py                # Domain-randomized REINFORCE training utilities
├── train_v4_models.py            # 5-seed training script (AeroGraph, GAT-DRL, Seq2Seq-RL, Uni)
├── run_wasa_v4_part1.py          # Exp 1 & 2: Uniform (N=30..500) & Clustered (N=50..200) scaling
├── run_wasa_v4_part2.py          # Exp 3-6: Lifetime, sensitivity, robustness, ablations
├── plot_wasa_v4_figures.py       # Publication-grade vector PDF figure generator
├── results/
│   ├── checkpoints_v3/           # 5-seed trained model checkpoints (.pt)
│   ├── wasa_v4_part1.json        # Complete Exp 1 & 2 verified JSON metrics
│   ├── wasa_v4_part2.json        # Complete Exp 3-6 verified JSON metrics
│   ├── wasa_v4_results.json      # Merged full v4 JSON results
│   └── summary.json              # Fixed-dim MLP-DQN / Pruned-DQN & physics metadata
└── paper/
    ├── main.tex                  # 12-page Springer LNCS camera-ready source
    ├── references.bib            # BibTeX bibliography
    ├── llncs.cls / splncs04.bst  # Springer LNCS class & style
    ├── figures/                  # 4 vector PDF figures (fig1..fig4)
    └── WASA2027_AeroGraph_LNCS_Overleaf.zip
```

## Quick Start & Reproduction

```bash
# 1. Create environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. (Optional) Retrain all 5-seed neural models on N in {30, 40, 50}
python train_v4_models.py

# 3. Reproduce full 5-seed evaluation (uses saved checkpoints in results/checkpoints_v3/)
python run_wasa_v4_part1.py
python run_wasa_v4_part2.py

# 4. Regenerate all 4 publication-grade vector PDF figures
python plot_wasa_v4_figures.py

# 5. Compile 12-page Springer LNCS PDF
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```


## v5 "Bulletproof WASA 2027" Upgrade (Zero-Retrain, 5 Seeds, 100% Real)

Re-using the exact 5-seed checkpoints in `results/checkpoints_v3/` (no retraining), `run_wasa_v5.py` saves all 195 parallel evaluation jobs to `results/wasa_v5_results.json`:

1. **Upgraded 3-Operator JPR (`jpr.py`: Prune + 2-to-1 CH Merge + Battery-Swap + 2-opt)**:
   - **Uniform $N=500$ (50 inst., 5 seeds)**: `AeroGraph-S16+JPR` reaches **182.71 ± 2.45 kJ-eq** (`-2.46%` vs. K-means `187.32`, 46/50 wins, $p = 1.38\times 10^{-8}$; `-3.30%` vs. equal-budget `GAT-DRL-S16+JPR` `188.93`, $p = 9.35\times 10^{-10}$, **9.9× faster**; matches `Seq2Seq-S16+JPR` `182.59` at **6.1× lower latency**).
   - **Clustered Hotspots ($N\in\{50,100,200\}$, 50 inst., 5 seeds)**: Beats K-means at $N=50$ (**36.25** vs. `36.31`), narrows gaps at $N=100$ (`50.44`) and $N=200$ (`76.36`), and outperforms both `GAT-DRL-S16+JPR` ($p=2.1\times 10^{-3}$) and `Seq2Seq-S16+JPR` ($p=4.4\times 10^{-4}$) at $N=200$.
   - **Operator-Wise Ablation ($N=100$, 50 inst., 5 seeds)**: Monotonic descent at every stage — Uniform: `74.54 → 73.88 (+2opt) → 73.04 (+Prune) → 72.30 (+Merge) → 70.90 (+Swap) → 68.72 (S16+JPR)`; Clustered: `55.85 → 55.38 → 55.10 → 54.21 → 53.08 → 50.48`.
2. **Realistic Extension A — Urban Probabilistic LoS/NLoS A2G (Al-Hourani et al., IEEE WCL 2014) + 3 Cylindrical NFZs ($r=90\text{ m}$, $N=100$, 50 inst., 5 seeds)**:
   - `realistic_env.py`: `AeroGraph-S16+JPR` achieves **65.93 ± 0.22 kJ-eq** (21.8 m avg. NFZ detour vs. 34.2 m for K-means), beating K-means (`74.84`) by **-11.90%** (49/50 wins, $p = 8.28\times 10^{-10}$) and `Seq2Seq-S16+JPR` ($p = 1.94\times 10^{-4}$, 2.3× faster) while matching `GAT-DRL-S16+JPR` (`65.97`) at 1.9× lower latency.
3. **Realistic Extension B — Cooperative Multi-UAV ($M\in\{2,3,4\}$ on $N=200,300$, 30 inst., 5 seeds)**:
   - Balanced angular demand partitioning + parallel `S8+JPR` cuts mission makespan $T_{\max}$ by **7.0%–7.8%** vs. K-means across all 6 regimes (all $p \le 2.24\times 10^{-6}$) in **30.4–128.5 ms** parallel latency, while beating K-means on both energy (`112.34` vs. `114.97 kJ-eq`, $p=0.029$) and makespan at $N=200, M=2$.

### Reproduce v5 Suite & Figures
```bash
python3 run_wasa_v5.py            # generates results/wasa_v5_results.json
python3 plot_wasa_v5_figures.py   # generates paper/figures/fig1..fig5.pdf
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
