"""
Statistical analysis for Delay Cliff v5 results (arXiv:2612.25689).

Computes:
  - Interquartile Mean (IQM) normalized by Vanilla PPO nominal (d=0) per env
  - 95% stratified bootstrap confidence intervals (10,000 resamples)
  - Paired Wilcoxon signed-rank tests with Holm-Bonferroni multiplicity adjustment
  - Summary Markdown report (v5_summary_report.md) and structured JSON summary.
"""

import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon


def iqm(vals: np.ndarray) -> float:
    x = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(x)
    if n == 0:
        return float("nan")
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    if hi <= lo:
        return float(np.mean(x))
    return float(np.mean(x[lo:hi]))


def bootstrap_iqm_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float]:
    x = np.asarray(vals, dtype=np.float64)
    point = iqm(x)
    if len(x) < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    samples = np.sort(x[idx], axis=1)
    lo_i = int(np.floor(0.25 * len(x)))
    hi_i = int(np.ceil(0.75 * len(x)))
    boots = np.mean(samples[:, lo_i:hi_i], axis=1) if hi_i > lo_i else np.mean(samples, axis=1)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(ci_lo), float(ci_hi)


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(v) for v in adj]


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.all(np.abs(diff) < 1e-12):
        return 0.0, 1.0
    stat, p = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return float(stat), float(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--out-md", type=str, default="v5_summary_report.md")
    parser.add_argument("--out-json", type=str, default="v5_stats_summary.json")
    args = parser.parse_args()

    data = json.load(open(args.results))
    core_runs = data.get("core_runs", [])
    sweep_runs = data.get("sweep_runs", [])
    td3_runs = data.get("td3_runs", [])
    lat_bms = data.get("latency_benchmarks", [])

    # Compute Vanilla PPO d=0 nominal anchor per env
    anchor: Dict[str, float] = {}
    by_env_anchor = defaultdict(list)
    for r in core_runs:
        if r["method"] == "vanilla_ppo":
            by_env_anchor[r["env"]].append(r["eval"]["d0"]["mean_return"])
    for env, vals in by_env_anchor.items():
        anchor[env] = max(float(np.mean(vals)), 1.0)

    # Index core runs: (method, env, seed) -> eval dict
    core_idx: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    envs = sorted({r["env"] for r in core_runs})
    methods = ["vanilla_ppo", "pc_nsp_base", "pc_nsp_matched", "coupled_ol", "coupled_filter"]
    methods = [m for m in methods if any(r["method"] == m for r in core_runs)]
    seeds = sorted({r["seed"] for r in core_runs})

    for r in core_runs:
        core_idx[(r["method"], r["env"], r["seed"])] = r["eval"]

    scenarios_p1 = [
        ("d0", "Nominal (d=0)"),
        ("d3", "OOD d=3"),
        ("d4", "OOD d=4"),
        ("d5", "OOD d=5"),
        ("raw_noise_0.05_d4", "Raw Noise 0.05 (d=4)"),
        ("raw_noise_0.10_d4", "Raw Noise 0.10 (d=4)"),
        ("norm_noise_0.05_d4", "Norm Noise 0.05 (d=4)"),
        ("norm_noise_0.10_d4", "Norm Noise 0.10 (d=4)"),
        ("g1.25_d4", "Gravity 1.25x (d=4)"),
        ("jitter_d4", "Jitter 4+-1"),
        ("laplace_0.05_d4", "Laplace 0.05 (d=4)"),
        ("ar1_drift_d4", "AR(1) Drift (d=4)"),
        ("pkt_drop_15_d4", "Packet Drop 15% (d=4)"),
    ]

    scenarios_p6 = [
        ("misspec_d4_hat2", "True d=4, Hat=2 (-2)"),
        ("misspec_d4_hat3", "True d=4, Hat=3 (-1)"),
        ("misspec_d4_hat4", "True d=4, Hat=4 (0)"),
        ("misspec_d4_hat5", "True d=4, Hat=5 (+1)"),
        ("misspec_d4_hat6", "True d=4, Hat=6 (+2)"),
        ("unobs_var_d2to6_hat4", "Unobs Var d~U{2..6}, Hat=4"),
        ("comb_obs2_act2", "Combined d_obs=2, d_act=2"),
        ("comb_obs0_act4", "Combined d_obs=0, d_act=4"),
    ]

    def get_norm_vec(method: str, scen: str) -> np.ndarray:
        vals = []
        for e in envs:
            for s in seeds:
                ev = core_idx.get((method, e, s))
                if ev and scen in ev:
                    vals.append(ev[scen]["mean_return"] / anchor[e])
        return np.array(vals, dtype=np.float64)

    summary: Dict[str, Any] = {
        "anchor_vanilla_d0": anchor,
        "p1_iqm": {},
        "p1_wilcoxon": [],
        "p5_sweep": {},
        "p6_iqm": {},
        "td3_ablation": {},
        "latency": lat_bms,
    }

    md = []
    md.append("# Delay Cliff v5 — Experimental Results & Reviewer-Gap Audit\n")
    md.append(f"- **Environments ({len(envs)})**: {', '.join(envs)}")
    md.append(f"- **Seeds**: {seeds} (total core entries: {len(core_runs)}, sweep: {len(sweep_runs)}, TD3: {len(td3_runs)})")
    md.append(f"- **Nominal anchors (Vanilla PPO d=0 mean)**: " + ", ".join(f"{e}={anchor[e]:.1f}" for e in envs) + "\n")

    # Priority #1 table
    md.append("## 1. Priority #1 — Matched Raw-vs-Normalized Observation Noise & Compound Stress Tests (Normalized IQM [95% CI])\n")
    header = "| Scenario | " + " | ".join(methods) + " |"
    sep = "|---|" + "|".join(["---"] * len(methods)) + "|"
    md.append(header)
    md.append(sep)
    for sc_key, sc_label in scenarios_p1:
        summary["p1_iqm"][sc_key] = {}
        row = [sc_label]
        for m in methods:
            vec = get_norm_vec(m, sc_key)
            pt, lo, hi = bootstrap_iqm_ci(vec)
            summary["p1_iqm"][sc_key][m] = {"iqm": pt, "ci_lo": lo, "ci_hi": hi, "n": int(len(vec))}
            row.append(f"{pt:.3f} [{lo:.3f}, {hi:.3f}]")
        md.append("| " + " | ".join(row) + " |")
    md.append("")

    # Paired Wilcoxon tests with Holm-Bonferroni
    comparisons = [
        ("coupled_ol", "coupled_filter", "Same-Checkpoint OL vs +Filter"),
        ("coupled_ol", "pc_nsp_base", "Coupled (OL) vs PC-NSP Base (OL)"),
        ("coupled_ol", "pc_nsp_matched", "Coupled (OL) vs PC-NSP Matched-Reg (OL)"),
        ("pc_nsp_base", "pc_nsp_matched", "PC-NSP Base vs Matched-Reg (OL)"),
    ]
    key_scens = ["d0", "d4", "raw_noise_0.05_d4", "raw_noise_0.10_d4", "norm_noise_0.05_d4", "norm_noise_0.10_d4", "g1.25_d4", "jitter_d4", "pkt_drop_15_d4"]
    raw_tests = []
    for m1, m2, label in comparisons:
        if m1 not in methods or m2 not in methods:
            continue
        for sc in key_scens:
            a, b = get_norm_vec(m1, sc), get_norm_vec(m2, sc)
            if len(a) == len(b) and len(a) > 0:
                stat, p = paired_wilcoxon(a, b)
                raw_tests.append({
                    "comparison": label, "m1": m1, "m2": m2, "scenario": sc,
                    "iqm_m1": iqm(a), "iqm_m2": iqm(b), "delta_iqm": iqm(a) - iqm(b),
                    "wilcoxon_stat": stat, "p_raw": p,
                })
    adj_ps = holm_bonferroni([t["p_raw"] for t in raw_tests])
    for t, pa in zip(raw_tests, adj_ps):
        t["p_holm"] = pa
    summary["p1_wilcoxon"] = raw_tests

    md.append("### Holm-Bonferroni Adjusted Paired Wilcoxon Signed-Rank Tests\n")
    md.append("| Comparison | Scenario | IQM(A) | IQM(B) | Delta | p_raw | p_holm |")
    md.append("|---|---|---|---|---|---|---|")
    for t in raw_tests:
        sig = " *" if t["p_holm"] < 0.05 else ""
        md.append(f"| {t['comparison']} | {t['scenario']} | {t['iqm_m1']:.3f} | {t['iqm_m2']:.3f} | {t['delta_iqm']:+.3f} | {t['p_raw']:.4g} | {t['p_holm']:.4g}{sig} |")
    md.append("")

    # Priority #5: lambda_c sweep (combining core_runs lambda_c in {0.0, 0.20} + sweep_runs)
    sweep_seeds = sorted({r["seed"] for r in sweep_runs}) if sweep_runs else [0, 1, 2]
    lam_map = defaultdict(list)
    for r in core_runs:
        if r["method"] in ("pc_nsp_base", "coupled_ol") and r["seed"] in sweep_seeds:
            lam_map[round(float(r["lambda_c"]), 4)].append(r)
    for r in sweep_runs:
        lam_map[round(float(r["lambda_c"]), 4)].append(r)

    md.append("## 2. Priority #5 — Coupling-Weight lambda_c Pareto Frontier (Matched Seeds " + str(sweep_seeds) + ")\n")
    md.append("| lambda_c | Nominal d=0 | OOD d=4 | Gravity 1.25x (d=4) | Raw Noise 0.05 (d=4) | Norm Noise 0.05 (d=4) | Jitter 4+-1 |")
    md.append("|---|---|---|---|---|---|---|")
    for lc in sorted(lam_map.keys()):
        runs_lc = lam_map[lc]
        summary["p5_sweep"][str(lc)] = {}
        row = [f"{lc:.3f}"]
        for sc in ["d0", "d4", "g1.25_d4", "raw_noise_0.05_d4", "norm_noise_0.05_d4", "jitter_d4"]:
            vals = [r["eval"][sc]["mean_return"] / anchor[r["env"]] for r in runs_lc if sc in r["eval"] and r["env"] in anchor]
            pt, lo, hi = bootstrap_iqm_ci(np.array(vals))
            summary["p5_sweep"][str(lc)][sc] = {"iqm": pt, "ci_lo": lo, "ci_hi": hi, "n": len(vals)}
            row.append(f"{pt:.3f} [{lo:.3f}, {hi:.3f}]")
        md.append("| " + " | ".join(row) + " |")
    md.append("")

    # Priority #6: Delay Estimation Error / Unknown Delay Stress Tests
    md.append("## 3. Priority #6 — Delay Estimation Error & Unknown Delay Stress Tests (Normalized IQM [95% CI])\n")
    md.append("| Scenario | " + " | ".join(methods) + " |")
    md.append("|---|" + "|".join(["---"] * len(methods)) + "|")
    for sc_key, sc_label in scenarios_p6:
        summary["p6_iqm"][sc_key] = {}
        row = [sc_label]
        for m in methods:
            vec = get_norm_vec(m, sc_key)
            pt, lo, hi = bootstrap_iqm_ci(vec)
            summary["p6_iqm"][sc_key][m] = {"iqm": pt, "ci_lo": lo, "ci_hi": hi, "n": int(len(vec))}
            row.append(f"{pt:.3f} [{lo:.3f}, {hi:.3f}]")
        md.append("| " + " | ".join(row) + " |")
    md.append("")

    # Block 3: Same-Checkpoint TD3 Confounding Ablation
    if td3_runs:
        td3_envs = sorted({r["env"] for r in td3_runs})
        td3_methods = ["td3_pc_nsp_ol", "td3_pc_nsp_filter", "td3_coupled_ol", "td3_coupled_filter"]
        td3_methods = [m for m in td3_methods if any(r["method"] == m for r in td3_runs)]
        td3_idx = {(r["method"], r["env"], r["seed"]): r["eval"] for r in td3_runs}
        td3_seeds = sorted({r["seed"] for r in td3_runs})

        # Normalize TD3 by td3_pc_nsp_ol d=0 per env (or raw return per env + normalized IQM)
        td3_anchor = {}
        for e in td3_envs:
            v = [td3_idx[("td3_pc_nsp_ol", e, s)]["d0"]["mean_return"] for s in td3_seeds if ("td3_pc_nsp_ol", e, s) in td3_idx]
            td3_anchor[e] = max(float(np.mean(v)), 1.0) if v else 1.0

        md.append("## 4. Same-Checkpoint TD3 Confounding Ablation (Normalized IQM [95% CI])\n")
        md.append("| Scenario | " + " | ".join(td3_methods) + " |")
        md.append("|---|" + "|".join(["---"] * len(td3_methods)) + "|")
        for sc_key, sc_label in scenarios_p1[:10]:
            summary["td3_ablation"][sc_key] = {}
            row = [sc_label]
            for m in td3_methods:
                vals = [td3_idx[(m, e, s)][sc_key]["mean_return"] / td3_anchor[e]
                        for e in td3_envs for s in td3_seeds if (m, e, s) in td3_idx and sc_key in td3_idx[(m, e, s)]]
                pt, lo, hi = bootstrap_iqm_ci(np.array(vals))
                summary["td3_ablation"][sc_key][m] = {"iqm": pt, "ci_lo": lo, "ci_hi": hi, "n": len(vals)}
                row.append(f"{pt:.3f} [{lo:.3f}, {hi:.3f}]")
            md.append("| " + " | ".join(row) + " |")
        md.append("")

        # Paired Wilcoxon for TD3 same-checkpoint OL vs +Filter
        md.append("### TD3 Same-Checkpoint OL vs +Filter Paired Wilcoxon\n")
        md.append("| Checkpoint | Scenario | OL IQM | +Filter IQM | Delta | p_raw |")
        md.append("|---|---|---|---|---|---|")
        for base_m in ["td3_pc_nsp", "td3_coupled"]:
            for sc in ["d4", "raw_noise_0.05_d4", "norm_noise_0.05_d4", "norm_noise_0.10_d4", "g1.25_d4"]:
                a = np.array([td3_idx[(f"{base_m}_ol", e, s)][sc]["mean_return"] / td3_anchor[e]
                              for e in td3_envs for s in td3_seeds if (f"{base_m}_ol", e, s) in td3_idx])
                b = np.array([td3_idx[(f"{base_m}_filter", e, s)][sc]["mean_return"] / td3_anchor[e]
                              for e in td3_envs for s in td3_seeds if (f"{base_m}_filter", e, s) in td3_idx])
                if len(a) == len(b) and len(a) > 0:
                    _, p = paired_wilcoxon(a, b)
                    md.append(f"| {base_m} | {sc} | {iqm(a):.3f} | {iqm(b):.3f} | {iqm(a)-iqm(b):+.3f} | {p:.4g} |")
        md.append("")

    # Block 4: Latency benchmark
    if lat_bms:
        md.append("## 5. Priority #7 — Inference Latency, Memory & Control Frequency\n")
        for bm in lat_bms:
            md.append(f"### {bm['env_label']} (obs={bm['obs_dim']}, act={bm['act_dim']})\n")
            for dev_label, dev_res in bm["devices"].items():
                md.append(f"**Device: {dev_label.upper()}**\n")
                md.append("| Architecture | p50 (ms) | p95 (ms) | p99 (ms) | Max Freq (Hz) | Params | Param MB |")
                md.append("|---|---|---|---|---|---|---|")
                for arch, st in dev_res.items():
                    md.append(f"| {arch} | {st['p50_ms']:.3f} | {st['p95_ms']:.3f} | {st['p99_ms']:.3f} | {st['max_hz']:.0f} | {st['params']:,} | {st['param_mb']:.2f} |")
                md.append("")

    with open(args.out_md, "w") as f:
        f.write("\n".join(md))
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
