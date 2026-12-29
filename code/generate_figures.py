"""Generate 6 publication-grade, Okabe-Ito colorblind-safe figures for Astronomy and Computing.

Reads outputs from ../results/ and ../processed/ and writes PDF (vector) + 300-DPI PNG
into ../figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(r"C:\Users\anmay\ANMAY\galaxy port\papers\astrocomp_nss_binaries")
PROC_DIR = ROOT / "processed"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito palette
BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
BLACK = "#1A1A1A"
GREY = "#7F7F7F"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png", flush=True)


def fig1_gate_circularity(df: pd.DataFrame, tbl_gate: pd.DataFrame) -> None:
    order = [
        "Orbital", "AstroSpectroSB1", "Acceleration7", "Acceleration9",
        "OrbitalTargetedSearch", "SB1 (incl. SB1C)", "SB2 (incl. SB2C)",
        "NLS_RV_Trend", "EclipsingBinary", "Unlabeled_Field",
    ]
    sub = tbl_gate.set_index("subtype").loc[order].reset_index()
    y = np.arange(len(sub))[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
    h = 0.36
    ax1.barh(y + h / 2, sub["pct_ruwe_gt_1p4"], height=h, color=BLUE, label=r"$\mathrm{RUWE} > 1.4$ (%)")
    ax1.barh(y - h / 2, sub["pct_ipd_gt_2"], height=h, color=VERM, label=r"$\mathrm{ipd\_frac\_multi\_peak} > 2$ (%)")
    for yi, r_pct, i_pct in zip(y, sub["pct_ruwe_gt_1p4"], sub["pct_ipd_gt_2"]):
        ax1.text(r_pct + 1.2, yi + h / 2, f"{r_pct:.1f}%", va="center", fontsize=7.0, color=BLUE)
        if i_pct >= 1.0:
            ax1.text(i_pct + 1.2, yi - h / 2, f"{i_pct:.1f}%", va="center", fontsize=7.0, color=VERM)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{s}  (N={n:,})" for s, n in zip(sub["subtype"], sub["n"])])
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Fraction of sources passing threshold (%)")
    ax1.set_title("(a) Upstream Gaia DR3 NSS Selection-Gate Audit")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.85")
    ax1.grid(axis="x", alpha=0.25)

    # Panel (b): log10(RUWE) distributions across key classes
    groups = [
        ("Orbital", df["is_orbital"], BLUE),
        ("AstroSpectroSB1", df["is_astro_sb1"], SKY),
        ("Accel. (7/9)", df["is_any_acc"], GREEN),
        ("SB1", df["is_sb1"], ORANGE),
        ("SB2", df["is_sb2"], VERM),
        ("Eclipsing", df["is_ecl"], PURPLE),
        ("Unlabeled GCNS", ~df["is_any_nss"], GREY),
    ]
    data = [np.log10(np.clip(df.loc[m, "ruwe"].to_numpy(), 0.5, 40.0)) for _, m, _ in groups]
    bp = ax2.boxplot(data, vert=False, patch_artist=True, showfliers=False, widths=0.58)
    for patch, (_, _, col) in zip(bp["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.68)
    for med in bp["medians"]:
        med.set_color(BLACK)
        med.set_linewidth(1.4)
    ax2.axvline(np.log10(1.4), color=VERM, ls="--", lw=1.4, label=r"$\mathrm{RUWE} = 1.4$ gate")
    ax2.set_yticks(np.arange(1, len(groups) + 1))
    ax2.set_yticklabels([g[0] for g in groups])
    ax2.invert_yaxis()
    ax2.set_xlabel(r"$\log_{10}(\mathrm{RUWE})$")
    ax2.set_title("(b) RUWE Distributions vs. Pipeline Threshold")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.85")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig1_gate_circularity")


def fig2_roc_pr_benchmarks(cache: np.lib.npyio.NpzFile) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2))

    # Row 1: Protocol A (Within-Gate)
    y_a = cache["y_a"]
    models_a = [
        ("HistGBT", cache["oof_a_hgb"], BLUE, "-"),
        ("RandomForest", cache["oof_a_rf"], GREEN, "-"),
        ("MLP", cache["oof_a_mlp"], PURPLE, "--"),
        ("LogReg", cache["oof_a_lr"], ORANGE, "-."),
        ("RUWE only", cache["ruwe_a"], GREY, ":"),
    ]
    ax_r, ax_p = axes[0, 0], axes[0, 1]
    for label, score, col, ls in models_a:
        fpr, tpr, _ = roc_curve(y_a, score)
        ax_r.plot(fpr, tpr, color=col, ls=ls, lw=1.7, label=f"{label} ({roc_auc_score(y_a, score):.3f})")
        prec, rec, _ = precision_recall_curve(y_a, score)
        ax_p.plot(rec, prec, color=col, ls=ls, lw=1.7, label=f"{label} ({average_precision_score(y_a, score):.3f})")
    ax_r.plot([0, 1], [0, 1], color="0.7", ls="--", lw=1.0)
    ax_r.set_xlabel("False Positive Rate")
    ax_r.set_ylabel("True Positive Rate")
    ax_r.set_title(f"(a) Protocol A — Within-Gate ROC (N={len(y_a):,})")
    ax_r.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.85")
    ax_r.grid(alpha=0.25)

    ax_p.axhline(y_a.mean(), color="0.7", ls="--", lw=1.0, label=f"Chance ({y_a.mean():.3f})")
    ax_p.set_xlabel("Recall")
    ax_p.set_ylabel("Precision")
    ax_p.set_title("(b) Protocol A — Within-Gate Precision-Recall")
    ax_p.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.85")
    ax_p.grid(alpha=0.25)

    # Row 2: Protocol B-Bright (Independent RV/Eclipsing, G in [8, 13.5], no mag features)
    y_bb = cache["y_bb"]
    models_b = [
        ("HistGBT (no mag)", cache["oof_bb_hgb"], BLUE, "-"),
        ("RUWE only", cache["ruwe_bb"], VERM, "--"),
    ]
    ax_r2, ax_p2 = axes[1, 0], axes[1, 1]
    for label, score, col, ls in models_b:
        fpr, tpr, _ = roc_curve(y_bb, score)
        ax_r2.plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{label} ({roc_auc_score(y_bb, score):.3f})")
        prec, rec, _ = precision_recall_curve(y_bb, score)
        ax_p2.plot(rec, prec, color=col, ls=ls, lw=1.8, label=f"{label} ({average_precision_score(y_bb, score):.3f})")
    ax_r2.plot([0, 1], [0, 1], color="0.7", ls="--", lw=1.0)
    ax_r2.set_xlabel("False Positive Rate")
    ax_r2.set_ylabel("True Positive Rate")
    ax_r2.set_title(rf"(c) Protocol B-Bright — $G\in[8,13.5]$ ROC (N={len(y_bb):,})")
    ax_r2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="0.85")
    ax_r2.grid(alpha=0.25)

    ax_p2.axhline(y_bb.mean(), color="0.7", ls="--", lw=1.0, label=f"Chance ({y_bb.mean():.3f})")
    ax_p2.set_xlabel("Recall")
    ax_p2.set_ylabel("Precision")
    ax_p2.set_title(r"(d) Protocol B-Bright — $G\in[8,13.5]$ Precision-Recall")
    ax_p2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="0.85")
    ax_p2.grid(alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig2_roc_pr_benchmarks")


def fig3_period_visibility(tbl_per: pd.DataFrame) -> None:
    x = np.arange(len(tbl_per))
    labels = [s.replace("(", "").replace("]", "").replace(", ", "–") for s in tbl_per["period_bin_d"]]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 6.0), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    ax1.plot(x, tbl_per["recall_ruwe_gt_1p4"], "-o", color=BLUE, lw=1.9, label=r"$\mathrm{RUWE} > 1.4$")
    ax1.plot(x, tbl_per["recall_hgb_fpr5"], "-s", color=BLACK, lw=1.9, label=r"HistGBT ($\mathrm{FPR}=5\%$)")
    if "recall_aen_gt_0p2" in tbl_per.columns:
        ax1.plot(x, tbl_per["recall_aen_gt_0p2"], "-^", color=SKY, lw=1.6, label=r"$\epsilon_i > 0.2$ mas")
    ax1.plot(x, tbl_per["recall_bright_cmd_0p35"], "--D", color=GREEN, lw=1.6, label=r"$\Delta M_G < -0.35$ mag")
    ax1.plot(x, tbl_per["recall_ipd_gt_2"], ":v", color=VERM, lw=1.6, label=r"$\mathrm{ipd\_multi\_peak} > 2$")
    ax1.plot(x, tbl_per["recall_cstar_gt_0p1"], "-.P", color=ORANGE, lw=1.5, label=r"$|C^*| > 0.1$")
    ax1.set_ylim(-2, 105)
    ax1.set_ylabel("Recall on SB1 + SB2 (%)")
    ax1.set_title("Period-Dependent Visibility Function on Independent Spectroscopic Binaries")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.62), ncol=2, frameon=True, facecolor="white", edgecolor="0.85")
    ax1.grid(alpha=0.25)

    ax2.bar(x, tbl_per["n"], color=GREY, alpha=0.75, edgecolor=BLACK, lw=0.6)
    for xi, ni in zip(x, tbl_per["n"]):
        ax2.text(xi, ni + max(tbl_per["n"]) * 0.03, f"{ni}", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15)
    ax2.set_xlabel("Orbital period bin (days)")
    ax2.set_ylabel("Count (N)")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig3_period_visibility")


def fig4_ablation(tbl_abl: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=False)
    for ax, proto, title in [
        (ax1, "PA_WithinGate", "(a) Protocol A — Within-Gate"),
        (ax2, "PB_Bright_8_13p5", r"(b) Protocol B-Bright — $G\in[8,13.5]$"),
    ]:
        sub = tbl_abl[tbl_abl["protocol"] == proto].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.36
        b1 = ax.bar(x - w / 2, sub["roc_auc"], width=w, color=BLUE, label="ROC-AUC")
        b2 = ax.bar(x + w / 2, sub["pr_auc"], width=w, color=VERM, label="PR-AUC")
        for bar in list(b1) + list(b2):
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8)
        x_labels = [s.replace("dM_G", r"$\Delta M_G$") for s in sub["block"]]
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=20, ha="right")
        ax.set_ylim(0, 1.14)
        ax.set_ylabel("Score (5-fold OOF)")
        ax.set_title(title)
        ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.85")
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig4_ablation")


def fig5_calibration(cache: np.lib.npyio.NpzFile, master: dict) -> None:
    p_a = master["protocols"]["PA_WithinGate"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.2))
    ax1.plot([0, 1], [0, 1], "--", color=GREY, lw=1.2, label="Perfect calibration")
    ax1.plot(
        cache["prob_pred_raw"], cache["prob_true_raw"], "-o", color=BLUE, lw=1.8,
        label=f"Raw HistGBT (ECE={p_a['HistGBT']['ece']:.4f}, Brier={p_a['HistGBT']['brier']:.4f})",
    )
    ax1.plot(
        cache["prob_pred_iso"], cache["prob_true_iso"], "-s", color=VERM, lw=1.8,
        label=f"Isotonic cal. (ECE={p_a['HistGBT_cal_isotonic']['ece']:.4f}, Brier={p_a['HistGBT_cal_isotonic']['brier']:.4f})",
    )
    ax1.set_xlabel("Mean predicted probability")
    ax1.set_ylabel("Observed confirmed NSS fraction")
    ax1.set_title("(a) Protocol A Reliability Diagram")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="0.85")
    ax1.grid(alpha=0.25)

    y_a = cache["y_a"]
    p_raw = cache["oof_a_hgb"]
    ax2.hist(p_raw[y_a == 0], bins=30, density=True, alpha=0.55, color=GREY, label="Unlabeled high-RUWE")
    ax2.hist(p_raw[y_a == 1], bins=30, density=True, alpha=0.60, color=BLUE, label="Confirmed astro NSS")
    ax2.set_xlabel("Out-of-fold predicted probability (HistGBT)")
    ax2.set_ylabel("Probability density")
    ax2.set_title("(b) Predicted Probability Separation (Within-Gate)")
    ax2.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="0.85")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    _save(fig, "fig5_calibration")


def fig6_bias_audit(tbl_bias: pd.DataFrame) -> None:
    axes_spec = [
        ("G_mag", r"Apparent magnitude $G$ (mag)", "Apparent magnitude $G$"),
        ("BP_RP", r"Colour $G_{\mathrm{BP}} - G_{\mathrm{RP}}$ (mag)", r"Colour $G_{\mathrm{BP}} - G_{\mathrm{RP}}$"),
        ("Distance_pc", "Distance (pc)", "Distance"),
        ("Abs_Gal_b_deg", r"Galactic latitude $|b|$ (deg)", r"Galactic latitude $|b|$"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.0))
    legend_handles, legend_labels = None, None
    for ax, (axis_key, xlabel, title) in zip(axes.flat, axes_spec):
        sub = tbl_bias[tbl_bias["axis"] == axis_key].reset_index(drop=True)
        if sub.empty:
            ax.set_visible(False)
            continue
        x = np.arange(len(sub))
        labels = [s.replace("(", "").replace("]", "").replace(", ", "–") for s in sub["bin"]]
        ax.plot(x, sub["global_thr_tpr"] * 100, "-o", color=BLUE, lw=1.8, label="TPR @ global thr (%)")
        ax.plot(x, sub["global_thr_fpr"] * 100, "-s", color=VERM, lw=1.8, label="FPR @ global thr (%)")
        ax.axhline(5.0, color=VERM, ls=":", lw=1.0, alpha=0.7, label="Target FPR = 5%")
        ax.set_ylim(0, 68)
        ax2 = ax.twinx()
        ax2.plot(x, sub["roc_auc"], "--^", color=GREEN, lw=1.5, label="ROC-AUC (right)")
        ax2.set_ylim(0.5, 1.02)
        ax2.set_ylabel("ROC-AUC", color=GREEN)
        ax2.spines["top"].set_visible(False)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Rate (%)")
        ax.set_title(f"Protocol A Bias Audit: {title}")
        ax.grid(alpha=0.25)
        if legend_handles is None:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            legend_handles, legend_labels = h1 + h2, l1 + l2

    if legend_handles is not None:
        fig.legend(
            legend_handles, legend_labels,
            loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02),
            frameon=True, facecolor="white", edgecolor="0.85", fontsize=8.5,
        )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "fig6_bias_audit")


def main() -> None:
    df = pd.read_csv(PROC_DIR / "gcns_nss_benchmark.csv.gz")
    tbl_gate = pd.read_csv(RES_DIR / "table1_gate_audit.csv")
    tbl_per = pd.read_csv(RES_DIR / "table4_period_visibility.csv")
    tbl_abl = pd.read_csv(RES_DIR / "table3_feature_ablation.csv")
    tbl_bias = pd.read_csv(RES_DIR / "table5_bias_audit.csv")
    master = json.loads((RES_DIR / "results_astrocomp.json").read_text(encoding="utf-8"))
    cache = np.load(RES_DIR / "predictions_cache.npz")

    fig1_gate_circularity(df, tbl_gate)
    fig2_roc_pr_benchmarks(cache)
    fig3_period_visibility(tbl_per)
    fig4_ablation(tbl_abl)
    fig5_calibration(cache, master)
    fig6_bias_audit(tbl_bias)
    print("All 6 figures generated cleanly.")


if __name__ == "__main__":
    main()
