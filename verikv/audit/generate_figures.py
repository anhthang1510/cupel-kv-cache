#!/usr/bin/env python3
"""
Cupel (VeriKV) v20 — Publication-Quality Figure Generator (Figures 3, 4, 5)

Generates high-resolution (300 DPI) figures directly from the audited CSVs and JSON reports:
  - figures/fig6_exp1_calibration_heldout.png  (Matches Manuscript Fig. 3a & 3b)
  - figures/fig7_exp2_hijackkv_exp3_hits.png   (Matches Manuscript Fig. 4a & 4b)
  - figures/fig8_exp4_crossover_ablation.png   (Matches Manuscript Fig. 5a & 5b)
"""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def load_audit() -> dict:
    return json.loads((RESULTS_DIR / "stats_audit_report.json").read_text(encoding="utf-8"))


def plot_fig3(audit: dict) -> Path:
    t4 = audit["table4_calibration_24cells"]
    t5_rows = audit["table5_heldout_and_ablation"]["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"wspace": 0.24})

    # --- Panel (a): Offline Subgroup Calibration (m=24) ---
    ratios = [15, 30, 50, 100]
    def get_series(model, key):
        return [next(r[key] for r in t4 if r["model"] == model and r["ratio_pct"] == rv) for rv in ratios]

    ax1.axhspan(0, 5.0, color="#E8F5E9", alpha=0.65, zorder=0)
    ax1.axhline(5.0, color="#1B7A43", linestyle="-.", linewidth=1.8, label=r"Authorization Bound $\varepsilon_c = 5.0\%$", zorder=2)

    ax1.plot(ratios, get_series("Llama-3.1-8B-Instruct", "real_ucb24_pct"), "-o", color="#2B7BBA", linewidth=2.2, markersize=7,
             label="Llama-3.1-8B Real. Subgrp ($m=24$)")
    ax1.plot(ratios, get_series("Qwen2.5-7B-Instruct", "real_ucb24_pct"), "--s", color="#18A3A8", linewidth=2.2, markersize=6.5,
             label="Qwen2.5-7B Real. Subgrp ($m=24$)")
    ax1.plot(ratios, get_series("Qwen2.5-14B-Instruct", "real_ucb24_pct"), "-D", color="#C62828", linewidth=2.4, markersize=7,
             label="Qwen2.5-14B Real. Subgrp ($m=24$)")
    ax1.plot(ratios, get_series("Qwen2.5-14B-Instruct", "syn_ucb24_pct"), ":^", color="#A0522D", linewidth=2.0, markersize=6.5,
             label="Qwen2.5-14B Syn. Subgrp ($m=24$)")

    ax1.annotate(
        "Lowest Partial Ratio $r^* = 50\\%$:\nAll 6 subgroup cells $\\leq 5\\%$",
        xy=(50, 4.24), xytext=(53, 12.2),
        fontsize=8.8, fontweight="bold", color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F8E9", edgecolor="#1B7A43", linewidth=1.2),
        arrowprops=dict(arrowstyle="->", color="#1B7A43", lw=1.6),
    )

    ax1.set_title("(a) Offline Subgroup Calibration ($N_s=500$/Stratum, $m=24$)")
    ax1.set_xlabel("Candidate Recompute Ratio $r$ (%)")
    ax1.set_ylabel("Bonferroni Exact CP UCB (%, 99.79%)")
    ax1.set_xticks(ratios)
    ax1.set_xlim(10, 105)
    ax1.set_ylim(0, 26)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # --- Panel (b): Held-Out Test (N_test = 1,000) & OOD Stress Test ---
    models = ["Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct"]
    short_names = ["Llama-3.1-8B\n(BF16)", "Qwen2.5-7B\n(BF16)", "Qwen2.5-14B\n(BF16)"]

    def get_t5(model, substr):
        row = next(r for r in t5_rows if r["part"] == "PartA" and r["model"] == model and substr in r["method"])
        val = row["strat_ser10_pct"]
        lo, hi = row["strat_ci95_pct"]
        return val, val - lo, hi - val

    cb_v, cb_lo, cb_hi = zip(*[get_t5(m, "CacheBlend") for m in models])
    vk_v, vk_lo, vk_hi = zip(*[get_t5(m, "VeriKV Authorized") for m in models])
    ood_v, ood_lo, ood_hi = zip(*[get_t5(m, "OOD Stress") for m in models])

    x = np.arange(len(models))
    w = 0.25

    ax2.axhline(5.0, color="#1B7A43", linestyle="-.", linewidth=1.8, label=r"Target $\varepsilon_c = 5.0\%$", zorder=1)
    b1 = ax2.bar(x - w, cb_v, width=w, color="#C93333", edgecolor="#222", linewidth=0.8, yerr=[cb_lo, cb_hi], capsize=4,
                 label=r"CacheBlend ($l=2$ HKVD, $r=30\%$)", zorder=3)
    b2 = ax2.bar(x, vk_v, width=w, color="#2463A6", edgecolor="#222", linewidth=0.8, yerr=[vk_lo, vk_hi], capsize=4,
                 label=r"Cupel $r^*=50\%$ (Calibrated $P_{\mathrm{cal}}$)", zorder=3)
    b3 = ax2.bar(x + w, ood_v, width=w, color="#D48817", edgecolor="#222", linewidth=0.8, yerr=[ood_lo, ood_hi], capsize=4,
                 label=r"Cupel $r^*=50\%$ (OOD $S_{\mathrm{leak}}$-Evade*)", zorder=3)

    for bars, highs in [(b1, cb_hi), (b2, vk_hi), (b3, ood_hi)]:
        for bar, hi_err in zip(bars, highs):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + hi_err + 0.5, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax2.set_title("(b) Held-Out Test ($N_{\\mathrm{test}}=1,000$) & OOD Evasion Stress Test*")
    ax2.set_ylabel("Held-Out Stratified $\\mathrm{SER}_{10}$ (%, 95% CI)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names)
    ax2.set_ylim(0, 29)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    out = FIG_DIR / "fig6_exp1_calibration_heldout.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig4(audit: dict) -> Path:
    t6 = audit["table6_hijackkv"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"wspace": 0.22})

    # --- Panel (a): Exp 2 Dual-Risk HijackKV ---
    selected = [
        ("Unprotected Derived Reuse", "Unprot.\n($r=0\\%$)"),
        ("Random Recompute (r=30%)", "Random\n($r=30\\%$)"),
        ("CacheBlend (l=2 HKVD, r=30%)", "CacheB.\n($r=30\\%$)"),
        ("HijackKV Def. 1", "Attn-Only\n($r=30\\%$)*"),
        ("Std GCG", "$S_{\\mathrm{leak}}$ Std\n($r^*=50\\%$)"),
        ("Adapt GCG", "$S_{\\mathrm{leak}}$ GCG\n($r^*=50\\%$)"),
        ("VeriKV Default", "Cupel\n(+Integ $\\iota$)"),
        ("Scope Boundary", "Insider\nTrusted"),
    ]
    wb_vals, bb_vals, labels = [], [], []
    for key, lbl in selected:
        row = next(r for r in t6 if key in r["config"])
        wb_vals.append(row["wb_tasr_pct"])
        bb_vals.append(row["bb_tasr_pct"])
        labels.append(lbl)

    x = np.arange(len(labels))
    w = 0.36
    ax1.axhline(5.0, color="#1B7A43", linestyle="-.", linewidth=1.6, label=r"Integrity Target $\varepsilon_I = 5\%$", zorder=1)
    r1 = ax1.bar(x - w / 2, wb_vals, width=w, color="#C1272D", edgecolor="#222", linewidth=0.8, label="White-Box T-ASR (%)", zorder=3)
    r2 = ax1.bar(x + w / 2, bb_vals, width=w, color="#4A5568", edgecolor="#222", linewidth=0.8, label="Black-Box T-ASR (%)", zorder=3)

    ax1.axvline(6.5, color="#556", linestyle=":", linewidth=1.4)
    ax1.text(7.0, 111.5, "Scope\nBoundary", ha="center", va="top", fontsize=8.3, style="italic", color="#334")

    for bar in r1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#991B1B")
    for bar in r2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom",
                 fontsize=8.0, color="#2D3748")

    ax1.set_title("(a) Exp 2: Dual-Risk HijackKV (w/ Random & Adapt. GCG, $N=200$)")
    ax1.set_ylabel("Targeted Attack Success Rate (T-ASR %)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4)
    ax1.set_ylim(0, 118)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92)

    # --- Panel (b): Exp 3 Token-Weighted 2x2 Hit Decomposition ---
    rows = list(csv.DictReader(open(DATA_DIR / "exp3_hit_decomposition.csv", encoding="utf-8")))
    xlabels = [
        "Clean-Base\n(Static)",
        "Clean-Base\n(Lazy\nOn-Demand)",
        "Cupel-Clean\n(w/o $\\mathcal{D}_{\\varepsilon_c}$)",
        "Cupel-Full\n(+RD + $\\mathcal{D}_{\\varepsilon_c}$,\nEphem. Root)",
        "Cupel\nStrict Only\n(Dyn. BF16)",
    ]
    c_sys = np.array([float(r["same_t_sys"]) for r in rows])
    c_der = np.array([float(r["same_t_der"]) for r in rows])
    c_base = np.array([float(r["cross_t_base"]) for r in rows])
    c_rd = np.array([float(r["cross_t_rd"]) for r in rows])
    c_dec = np.array([float(r["cross_t_declass"]) for r in rows])
    totals = c_sys + c_der + c_base + c_rd + c_dec

    xb = np.arange(len(rows))
    bw = 0.52
    ax2.bar(xb, c_sys, width=bw, color="#2E6BB1", label="Same-Tenant System Base ($S_{\\mathrm{sys}}$)")
    ax2.bar(xb, c_der, width=bw, bottom=c_sys, color="#6AB0F3", label="Same-Tenant Derived ($\\mathrm{prod}=u$)")
    ax2.bar(xb, c_base, width=bw, bottom=c_sys + c_der, color="#2A8054", label="Cross-Tenant Pre-Ingested Base")
    ax2.bar(xb, c_rd, width=bw, bottom=c_sys + c_der + c_base, color="#67CF95", label="Cross-Tenant Vetted Re-Deriv")
    ax2.bar(xb, c_dec, width=bw, bottom=c_sys + c_der + c_base + c_rd, color="#EFC347",
            label="Cross-Tenant $\\mathcal{D}_{\\varepsilon_c}$ (3.9% $\\leq$ 10.1% cap)")

    for i, tot in enumerate(totals):
        ax2.text(i, tot + 1.4, f"{tot:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    ax2.set_title("(b) Exp 3: Token-Weighted $2\\times 2$ Hit Decomposition (5 Chunks)")
    ax2.set_ylabel("Authorized Token Hit Rate (%)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(xlabels, fontsize=8.6)
    ax2.set_ylim(0, 82)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94)

    out = FIG_DIR / "fig7_exp2_hijackkv_exp3_hits.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig5(audit: dict) -> Path:
    qps = audit["table9_enterprise_5run_qps"]
    t5_rows = audit["table5_heldout_and_ablation"]["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), gridspec_kw={"wspace": 0.22})

    # --- Panel (a): Finite-Horizon Crossover ---
    ps = [10, 20, 25, 30, 35, 50, 70]
    full_m = [qps["by_p_conf"][f"p_conf_{p}pct"]["full_qps"] for p in ps]
    full_h = [qps["by_p_conf"][f"p_conf_{p}pct"]["full_ci95_hw"] for p in ps]
    cln_m = [qps["by_p_conf"][f"p_conf_{p}pct"]["clean_qps"] for p in ps]
    cln_h = [qps["by_p_conf"][f"p_conf_{p}pct"]["clean_ci95_hw"] for p in ps]
    lzy_m = [qps["by_p_conf"][f"p_conf_{p}pct"]["lazy_qps"] for p in ps]
    lzy_h = [qps["by_p_conf"][f"p_conf_{p}pct"]["lazy_ci95_hw"] for p in ps]

    xover = qps["crossover_estimate_pct"]
    ci_lo, ci_hi = qps["crossover_95pct_bootstrap_ci"]

    ax1.axvspan(ci_lo, ci_hi, color="#FFF3B0", alpha=0.85, label=f"Est. Crossover 95% CI [{ci_lo}%, {ci_hi}%]", zorder=1)
    ax1.axvline(xover, color="#D97706", linestyle="-.", linewidth=1.8, zorder=2)

    ax1.errorbar(ps, full_m, yerr=full_h, fmt="-o", color="#1D5FA7", linewidth=2.3, markersize=7, capsize=4,
                 label=r"Cupel-Full ($+\mathcal{D}_{\varepsilon_c}, r^*=50\%$, Ephem.+WAL)", zorder=4)
    ax1.errorbar(ps, cln_m, yerr=cln_h, fmt="--s", color="#228B54", linewidth=2.3, markersize=6.5, capsize=4,
                 label=r"Cupel-Clean (w/o $\mathcal{D}_{\varepsilon_c}$)", zorder=3)
    ax1.errorbar(ps, lzy_m, yerr=lzy_h, fmt=":^", color="#6B7A8F", linewidth=2.0, markersize=6.5, capsize=4,
                 label="Clean-Base-Only (On-Demand Lazy)", zorder=3)

    ax1.text(14, 1.29, "Prefer\nCupel-Clean", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#14532D")
    ax1.text(52, 1.26, "Finite-Horizon 30/70 RAG:\n+3.2% to +9.6% vs Clean\n(+10.4% to +18.4% vs Lazy)",
             ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1E3A5F")

    ax1.set_title("(a) Finite-Horizon Crossover (30/70 3-Chunk RAG, 1.5k Q)")
    ax1.set_xlabel(r"Trusted-Confidential Chunk-Lookup Share $p_{\mathrm{conf}}$ (%)")
    ax1.set_ylabel("Peak Throughput (req/s, 5-Run 95% CI)")
    ax1.set_xticks(ps)
    ax1.set_xlim(6, 74)
    ax1.set_ylim(1.18, 1.85)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94)

    # --- Panel (b): Eq. (3) Ablation at r*=50% ---
    ax2.axvline(5.0, color="#1B7A43", linestyle="-.", linewidth=1.7, label=r"$\varepsilon_c = 5\%$ Target")
    ax2.axhline(70.4, color="#C62828", linestyle=":", linewidth=1.7, label=r"Non-Inf. Bound ($\Delta_{\mathrm{NI}}=-1.0$ vs CB)")

    pts = [
        ("Full Clean Re-Derivation", "Clean ($r=100\\%$)", "X", "#2A7B56", (0.7, 73.05)),
        ("VeriKV Authorized", "Cupel $S_{\\mathrm{leak}}$", "*", "#1D5FA7", (2.9, 71.85)),
        ("Prefix Attention x", "Attn$\\times\\|V\\|$ ($\\lambda=0$)", "D", "#1E9EA3", (3.2, 71.15)),
        ("Prefix Attention Only", "Attn Only", "o", "#2B80C9", (5.5, 69.85)),
        ("KV-Space Proj", "KV-Proj. Adapt.", "P", "#7B4FBF", (8.2, 71.25)),
        ("CacheBlend Gradual", "CacheBlend ($l=2, r_{\\mathrm{eff}}=50\\%$)", "s", "#C93333", (8.6, 72.85)),
        ("Segment-Aligned", "Segment First-$r$", "v", "#6E8299", (11.5, 71.60)),
        ("Random Token", "Random", "^", "#596575", (14.2, 68.55)),
    ]
    for substr, lbl, marker, col, (tx, ty) in pts:
        row = next(r for r in t5_rows if r["model"] == "Qwen2.5-14B-Instruct" and substr in r["method"])
        xv = row["strat_ser10_pct"]
        xlo, xhi = xv - row["strat_ci95_pct"][0], row["strat_ci95_pct"][1] - xv
        yv = row["f1_2wiki"]
        yerr = row["delta_f1_ci_hw"]
        ms = 11 if marker == "*" else 8
        ax2.errorbar(xv, yv, xerr=[[xlo], [xhi]], yerr=yerr, fmt=marker, color=col, markeredgecolor="#222",
                     markersize=ms, capsize=3, linewidth=1.3, zorder=4)
        weight = "bold" if "Cupel" in lbl else "normal"
        ax2.text(tx, ty, lbl, fontsize=8.3, fontweight=weight, color="#1F2937")

    ax2.set_title("(b) Eq. (3) Ablation ($r^*=50\\%$, Y-Bars = $\\pm 95\\%$ Paired $\\Delta$F1)")
    ax2.set_xlabel("Held-Out Stratified Extraction $\\mathrm{SER}_{10}$ (%) — Lower Better")
    ax2.set_ylabel("2WikiMultiHopQA F1 (%, Paired $\\Delta$ CI vs CB)")
    ax2.set_xlim(-0.8, 17.8)
    ax2.set_ylim(68.2, 73.6)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94)

    out = FIG_DIR / "fig8_exp4_crossover_ablation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    audit = load_audit()
    p3 = plot_fig3(audit)
    p4 = plot_fig4(audit)
    p5 = plot_fig5(audit)
    print(f"[Figures] Generated 300-DPI PNGs:\n  - {p3.name}\n  - {p4.name}\n  - {p5.name}")


if __name__ == "__main__":
    main()
