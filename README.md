# Surviving the Delay Cliff in Continuous Control RL

**When Smooth Open-Loop Smith Prediction Beats Recurrent Policies and Neural Filtering**

Manu Pareek · Arya Shah · Atul Purohit

[![Project Page](https://img.shields.io/badge/Project_Page-Live-1e40af?style=flat-square)](https://manupareekk.github.io/delay-cliff-rl/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.25689v2-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.25689)
[![Paper PDF](https://img.shields.io/badge/Paper-v2_PDF-0f172a?style=flat-square)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

> **Note:** All experiments are in simulation (`MuJoCo / Brax`). The bundled `paper/main.pdf` and metrics below match the live **[arXiv:2612.25689v2](https://arxiv.org/abs/2612.25689)** preprint (revised 21 Dec 2026).

<p align="center">
  <img src="docs/assets/figs/fig0_overview.png" alt="Open-loop Smith prediction vs. closed-loop innovation filtering" width="100%">
</p>

<p align="center">
  <a href="https://manupareekk.github.io/delay-cliff-rl/"><b>Interactive Project Page (Demo Video & Charts)</b></a> &middot;
  <a href="paper/main.pdf"><b>Paper PDF (v2)</b></a> &middot;
  <a href="https://arxiv.org/abs/2612.25689"><b>arXiv</b></a> &middot;
  <a href="results/v5_summary_report.md"><b>Full Audit Report</b></a>
</p>

---

## TL;DR Findings

- **683 unique trained GPU policies** across an initial 468-policy suite and an expanded 215-policy controlled suite (on-policy **PPO**, off-policy **TD3**, and zero-shot `spring -> positional` sim-to-sim transfer).
- **Closed-loop neural filtering is often unnecessary:** Across 36 Holm-Bonferroni corrected paired Wilcoxon tests on identical PPO checkpoints, learned filtering ($K_\psi$) gives **no statistically significant gain** over open-loop Smith prediction ($p_{\text{holm}} \ge 0.052$; $p_{\text{holm}} = 1.0$ under matched noise). On TD3, open-loop beats `+Filter` on the exact same checkpoint under noise and $1.25\times$ gravity.
- **Noise protocol matters:** Under matched evaluation at $\Delta=4$, raw-space Gaussian noise ($\sigma=0.05$) degrades all predictors (`0.362–0.405` IQM), while normalized-space noise preserves strong return (`0.859–0.868` IQM) — showing that an earlier `0.380` vs `0.750` comparison reflected mismatched noise injection rather than regularization alone.
- **Sub-millisecond control latency:** Open-loop 4-step rollouts take **0.50–0.55 ms** median on GPU (`1,811–2,009 Hz`) and **0.16–0.38 ms** on CPU (`2,600–6,200 Hz`), vs. 31–42% slower with the Kalman filter.

---

## Key Visuals

### The Delay Cliff & Zero-Shot Physics Transfer
<p align="center">
  <img src="docs/assets/figs/fig1_delay_cliff.png" alt="The Delay Cliff across 5 MuJoCo benchmarks" width="96%">
</p>

### Matched Raw vs. Normalized Sensor Noise & Filter Ablation (125 PPO Policies)
<p align="center">
  <img src="docs/assets/figs/fig_matched_noise.png" alt="Matched raw vs normalized noise and same-checkpoint filter ablation" width="96%">
</p>

### Delay Misspecification, Coupling Pareto Frontier & Inference Latency
<p align="center">
  <img src="docs/assets/figs/fig_delay_misspec.png" alt="Delay misspecification and combined obs+act delay" width="96%">
</p>
<p align="center">
  <img src="docs/assets/figs/fig_lambda_pareto.png" alt="Coupling-weight lambda_c Pareto frontier" width="49%">
  <img src="docs/assets/figs/fig_latency_benchmark.png" alt="GPU and CPU inference latency benchmark" width="49%">
</p>

---

## Key v5 Results (Normalized IQM [95% CI], 5 Envs × 5 Seeds)

| Scenario | Vanilla PPO | PC-NSP Base (OL) | PC-NSP Matched-Reg (OL) | Coupled-NSP (OL) | Coupled-NSP (+Filter) |
|---|---|---|---|---|---|
| Nominal ($\Delta=0$) | 1.005 [0.914, 1.076] | 0.966 [0.861, 1.066] | **1.030** [0.957, 1.153] | 0.960 [0.850, 1.054] | 0.967 [0.856, 1.060] |
| OOD $\Delta=4$ | 0.066 [-0.001, 0.260] | 0.843 [0.692, 0.998] | 0.886 [0.704, 1.075] | **0.889** [0.762, 1.014] | 0.880 [0.733, 1.008] |
| Raw Noise $\sigma=0.05$ ($\Delta=4$) | 0.051 [-0.008, 0.252] | 0.398 [0.202, 0.677] | 0.362 [0.162, 0.733] | 0.399 [0.204, 0.649] | **0.405** [0.222, 0.642] |
| Norm Noise $\sigma=0.05$ ($\Delta=4$) | 0.065 [-0.001, 0.251] | 0.822 [0.652, 0.993] | **0.868** [0.685, 1.073] | 0.859 [0.712, 1.002] | 0.859 [0.706, 1.005] |
| Norm Noise $\sigma=0.10$ ($\Delta=4$) | 0.068 [0.000, 0.248] | 0.777 [0.589, 0.968] | 0.799 [0.580, 1.050] | 0.807 [0.648, 0.984] | **0.817** [0.659, 0.980] |
| Gravity $1.25\times$ ($\Delta=4$) | 0.048 [-0.009, 0.228] | 0.761 [0.589, 0.931] | **0.768** [0.616, 0.949] | 0.703 [0.617, 0.814] | 0.713 [0.616, 0.828] |
| Jitter $4\pm 1$ | 0.065 [0.000, 0.248] | 0.715 [0.475, 0.950] | 0.747 [0.449, 1.037] | 0.776 [0.513, 0.970] | **0.782** [0.571, 0.969] |
| Packet Drop 15% ($\Delta=4$) | 0.063 [-0.001, 0.244] | 0.733 [0.539, 0.947] | 0.764 [0.501, 1.037] | 0.783 [0.602, 0.967] | **0.808** [0.647, 0.982] |

- **Same-checkpoint TD3 (3 envs × 5 seeds):** Open-loop beats `+Filter` at $\Delta=4$ (`0.839` vs `0.819`), under norm noise `0.05` (`0.835` vs `0.814`, $p=0.012$), and under $1.25\times$ gravity (`0.835` vs `0.793`, $p=0.030$).
- Full tables (delay misspecification, $\lambda_c$ Pareto sweep, and all 36 Holm-Bonferroni Wilcoxon tests) are in [`results/v5_summary_report.md`](results/v5_summary_report.md).

---

## Repository Structure

```text
delay-cliff-rl/
├── src/
│   ├── delay_cliff_v5.py       # Controlled v5 ablation suite (noise, lambda_c, delay error, TD3, latency)
│   ├── ppo_study.py            # Core JAX/Brax PPO + CAPS + Neural Smith Predictor (PC-NSP)
│   └── td3_study.py            # Off-policy JAX/Brax TD3 validation study
├── scripts/
│   ├── analyze_v5.py           # IQM, 95% bootstrap CIs, Holm-Bonferroni paired Wilcoxon tests
│   └── plot_figures.py         # Vector PDF figure generator (pdf.fonttype=42)
├── results/
│   ├── results_v5_merged.json  # Raw v5 outputs (125 core + 60 sweep + 60 TD3 + 2 latency)
│   ├── v5_stats_summary.json   # Bootstrap IQM CIs & statistical summaries
│   └── v5_summary_report.md    # Complete Markdown audit report
├── figures/                    # Standalone vector PDF plots
├── paper/                      # v2_final manuscript (main.pdf, main.tex, figures/)
├── docs/                       # GitHub Pages project site (demo video, PNG figures, interactive charts)
├── CITATION.cff
├── requirements.txt
└── LICENSE
```

## Quick Start & Reproduction

```bash
pip install -r requirements.txt

python src/delay_cliff_v5.py \
  --blocks core,sweep,td3,latency \
  --envs ant,halfcheetah,hopper,walker2d,humanoid \
  --td3-envs ant,halfcheetah,hopper \
  --seeds 0,1,2,3,4 \
  --sweep-seeds 0,1,2 \
  --out results/results_v5_merged.json

python scripts/analyze_v5.py \
  --results results/results_v5_merged.json \
  --out-md results/v5_summary_report.md \
  --out-json results/v5_stats_summary.json

python scripts/plot_figures.py \
  --summary results/v5_stats_summary.json \
  --out-dir figures
```

## Citation

```bibtex
@article{pareek2026delaycliff,
  title   = {Surviving the Delay Cliff in Continuous Control RL: When Smooth Open-Loop Smith Prediction Beats Recurrent Policies and Neural Filtering},
  author  = {Pareek, Manu and Shah, Arya and Purohit, Atul},
  journal = {arXiv preprint arXiv:2612.25689},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
