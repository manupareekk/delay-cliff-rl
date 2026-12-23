"""
Generate publication-grade vector PDF figures (pdf.fonttype=42, 0 raster images)
from Delay Cliff v5 statistical summary JSON.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

COLORS = {
    "vanilla_ppo": "#7f7f7f",
    "pc_nsp_base": "#1f77b4",
    "pc_nsp_matched": "#17becf",
    "coupled_ol": "#2ca02c",
    "coupled_filter": "#d62728",
    "td3_pc_nsp_ol": "#1f77b4",
    "td3_pc_nsp_filter": "#ff7f0e",
    "td3_coupled_ol": "#2ca02c",
    "td3_coupled_filter": "#d62728",
}

LABELS = {
    "vanilla_ppo": "Vanilla PPO",
    "pc_nsp_base": "PC-NSP Base (OL)",
    "pc_nsp_matched": "PC-NSP Matched-Reg (OL)",
    "coupled_ol": "Coupled-NSP (OL)",
    "coupled_filter": "Coupled-NSP (+Filter)",
    "td3_pc_nsp_ol": "TD3 + PC-NSP (OL)",
    "td3_pc_nsp_filter": "TD3 + PC-NSP (+Filter)",
    "td3_coupled_ol": "TD3 + Coupled (OL)",
    "td3_coupled_filter": "TD3 + Coupled (+Filter)",
}


def plot_matched_noise(summary, out_dir):
    p1 = summary["p1_iqm"]
    scens = [
        ("d4", "Clean\n(d=4)"),
        ("raw_noise_0.05_d4", "Raw Noise\nσ=0.05"),
        ("raw_noise_0.10_d4", "Raw Noise\nσ=0.10"),
        ("norm_noise_0.05_d4", "Norm Noise\nσ=0.05"),
        ("norm_noise_0.10_d4", "Norm Noise\nσ=0.10"),
        ("g1.25_d4", "Gravity\n1.25x"),
        ("pkt_drop_15_d4", "Pkt Drop\n15%"),
    ]
    methods = [m for m in ["pc_nsp_base", "pc_nsp_matched", "coupled_ol", "coupled_filter"] if m in p1["d4"]]
    x = np.arange(len(scens))
    w = 0.8 / max(1, len(methods))

    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    for i, m in enumerate(methods):
        pts = [p1[s][m]["iqm"] for s, _ in scens]
        lo = [p1[s][m]["iqm"] - p1[s][m]["ci_lo"] for s, _ in scens]
        hi = [p1[s][m]["ci_hi"] - p1[s][m]["iqm"] for s, _ in scens]
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, pts, width=w * 0.92,
               yerr=[lo, hi], capsize=2.5, color=COLORS[m], label=LABELS[m], edgecolor="black", linewidth=0.4)

    ax.axhline(1.0, color="#444444", linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in scens])
    ax.set_ylabel("Normalized IQM Return (95% CI)")
    ax.set_title("Matched Raw-vs-Normalized Observation Noise & Same-Checkpoint Filter Ablation (Δ=4)")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_matched_noise.pdf"))
    plt.close(fig)


def plot_lambda_pareto(summary, out_dir):
    sw = summary["p5_sweep"]
    if not sw:
        return
    lams = sorted(float(k) for k in sw.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1))

    # Left: IQM vs lambda_c curves
    curves = [
        ("d0", "Nominal (Δ=0)", "#1f77b4", "o"),
        ("d4", "OOD (Δ=4)", "#2ca02c", "s"),
        ("g1.25_d4", "Gravity 1.25x (Δ=4)", "#ff7f0e", "^"),
        ("norm_noise_0.05_d4", "Norm Noise 0.05 (Δ=4)", "#d62728", "D"),
    ]
    for sc, lbl, col, mk in curves:
        ys = [sw[str(lc)][sc]["iqm"] for lc in lams]
        lo = [sw[str(lc)][sc]["ci_lo"] for lc in lams]
        hi = [sw[str(lc)][sc]["ci_hi"] for lc in lams]
        ax1.plot(lams, ys, marker=mk, color=col, label=lbl, linewidth=1.6, markersize=5)
        ax1.fill_between(lams, lo, hi, color=col, alpha=0.12)
    ax1.set_xlabel(r"Coupling Weight $\lambda_c$")
    ax1.set_ylabel("Normalized IQM Return")
    ax1.set_title(r"Sensitivity to Coupling Weight $\lambda_c$")
    ax1.legend(frameon=False, loc="best")

    # Right: Nominal vs OOD (d=4) Pareto frontier
    x_nom = [sw[str(lc)]["d0"]["iqm"] for lc in lams]
    y_ood = [sw[str(lc)]["d4"]["iqm"] for lc in lams]
    ax2.plot(x_nom, y_ood, "-o", color="#2ca02c", linewidth=1.6, markersize=6)
    for lc, xn, yo in zip(lams, x_nom, y_ood):
        ax2.annotate(f"λ={lc:g}", (xn, yo), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax2.set_xlabel("Nominal IQM Return (Δ=0)")
    ax2.set_ylabel("OOD IQM Return (Δ=4)")
    ax2.set_title("Nominal vs. OOD Delay Pareto Frontier")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_lambda_pareto.pdf"))
    plt.close(fig)


def plot_delay_misspec(summary, out_dir):
    p6 = summary["p6_iqm"]
    if not p6:
        return
    methods = [m for m in ["pc_nsp_base", "coupled_ol", "coupled_filter"] if m in p6.get("misspec_d4_hat4", {})]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1))

    hats = [2, 3, 4, 5, 6]
    for m in methods:
        ys = [p6[f"misspec_d4_hat{h}"][m]["iqm"] for h in hats]
        lo = [p6[f"misspec_d4_hat{h}"][m]["ci_lo"] for h in hats]
        hi = [p6[f"misspec_d4_hat{h}"][m]["ci_hi"] for h in hats]
        ax1.plot(hats, ys, marker="o", color=COLORS[m], label=LABELS[m], linewidth=1.6)
        ax1.fill_between(hats, lo, hi, color=COLORS[m], alpha=0.12)
    ax1.axvline(4, color="#444444", linestyle=":", linewidth=0.9)
    ax1.set_xticks(hats)
    ax1.set_xlabel(r"Assumed Delay $\hat{\Delta}$ (True $\Delta=4$)")
    ax1.set_ylabel("Normalized IQM Return")
    ax1.set_title("Delay Estimation Error Stress Test")
    ax1.legend(frameon=False, loc="best")

    bar_scens = [
        ("unobs_var_d2to6_hat4", "Unobs Var\nΔ~U{2..6}"),
        ("comb_obs2_act2", "Combined\n(2 obs, 2 act)"),
        ("comb_obs0_act4", "Pure Act\n(0 obs, 4 act)"),
    ]
    xb = np.arange(len(bar_scens))
    w = 0.8 / max(1, len(methods))
    for i, m in enumerate(methods):
        pts = [p6[s][m]["iqm"] for s, _ in bar_scens]
        lo = [p6[s][m]["iqm"] - p6[s][m]["ci_lo"] for s, _ in bar_scens]
        hi = [p6[s][m]["ci_hi"] - p6[s][m]["iqm"] for s, _ in bar_scens]
        ax2.bar(xb + (i - (len(methods) - 1) / 2) * w, pts, width=w * 0.92,
                yerr=[lo, hi], capsize=2.5, color=COLORS[m], label=LABELS[m], edgecolor="black", linewidth=0.4)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in bar_scens])
    ax2.set_ylabel("Normalized IQM Return")
    ax2.set_title("Variable Latency & Combined Obs+Act Delay")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_delay_misspec.pdf"))
    plt.close(fig)


def plot_td3_ablation(summary, out_dir):
    td3 = summary.get("td3_ablation", {})
    if not td3:
        return
    scens = [
        ("d0", "Nominal\n(Δ=0)"),
        ("d4", "OOD\n(Δ=4)"),
        ("raw_noise_0.05_d4", "Raw Noise\nσ=0.05"),
        ("norm_noise_0.05_d4", "Norm Noise\nσ=0.05"),
        ("g1.25_d4", "Gravity\n1.25x"),
    ]
    methods = [m for m in ["td3_pc_nsp_ol", "td3_pc_nsp_filter", "td3_coupled_ol", "td3_coupled_filter"] if m in td3.get("d4", {})]
    if not methods:
        return
    x = np.arange(len(scens))
    w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    for i, m in enumerate(methods):
        pts = [td3[s][m]["iqm"] for s, _ in scens]
        lo = [td3[s][m]["iqm"] - td3[s][m]["ci_lo"] for s, _ in scens]
        hi = [td3[s][m]["ci_hi"] - td3[s][m]["iqm"] for s, _ in scens]
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, pts, width=w * 0.92,
               yerr=[lo, hi], capsize=2.5, color=COLORS[m], label=LABELS[m], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in scens])
    ax.set_ylabel("Normalized IQM Return (95% CI)")
    ax.set_title("Same-Checkpoint TD3 Open-Loop vs. +Filter Confounding Ablation (3 Envs × 5 Seeds)")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_td3_ablation.pdf"))
    plt.close(fig)


def plot_latency(summary, out_dir):
    bms = summary.get("latency", [])
    if not bms:
        return
    fig, axes = plt.subplots(1, len(bms), figsize=(7.6, 3.0), sharey=True)
    if len(bms) == 1:
        axes = [axes]
    for ax, bm in zip(axes, bms):
        gpu_d = bm["devices"].get("gpu", {})
        cpu_d = bm["devices"].get("cpu", {})
        archs = list(gpu_d.keys()) if gpu_d else list(cpu_d.keys())
        y = np.arange(len(archs))
        h = 0.36
        if gpu_d:
            ax.barh(y - h / 2, [gpu_d[a]["p50_ms"] for a in archs], height=h, label="T4 GPU p50", color="#1f77b4")
        if cpu_d:
            ax.barh(y + h / 2, [cpu_d[a]["p50_ms"] for a in archs], height=h, label="CPU p50", color="#ff7f0e")
        ax.set_yticks(y)
        ax.set_yticklabels(archs)
        ax.set_xlabel("Per-Step Inference Latency p50 (ms)")
        ax.set_title(f"{bm['env_label'].title()} (obs={bm['obs_dim']}, act={bm['act_dim']})")
        ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_latency_benchmark.pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    summary = json.load(open(args.summary))
    plot_matched_noise(summary, args.out_dir)
    plot_lambda_pareto(summary, args.out_dir)
    plot_delay_misspec(summary, args.out_dir)
    plot_td3_ablation(summary, args.out_dir)
    plot_latency(summary, args.out_dir)
    print(f"Saved vector PDFs to {args.out_dir}")


if __name__ == "__main__":
    main()
