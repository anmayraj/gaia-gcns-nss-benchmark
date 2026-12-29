"""Reproducible revision checks: Protocol B label-independence audit, exact 1:10 0.25-mag
matched controls (SMD verification), strictly disjoint RV/eclipsing benchmark, and exact
FPR drift ratios from results/table5_bias_audit.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

ROOT = Path(r"C:\Users\anmay\ANMAY\galaxy port\papers\astrocomp_nss_binaries")
PROC_DIR = ROOT / "processed"
RES_DIR = ROOT / "results"
SEED = 20261229


def _match_1to10(df_sub: pd.DataFrame, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    bins = np.arange(8.0, 13.51, 0.25)
    gbin = pd.cut(df_sub["phot_g_mean_mag"], bins=bins, include_lowest=True)
    picks = []
    for _, grp in df_sub.groupby(gbin, observed=True):
        pi = grp.index[y[grp.index] == 1].to_numpy()
        ni = grp.index[y[grp.index] == 0].to_numpy()
        if len(pi) == 0 or len(ni) == 0:
            continue
        picks.append(pi)
        picks.append(rng.choice(ni, size=min(len(ni), 10 * len(pi)), replace=False))
    return np.sort(np.concatenate(picks))


def _eval_hgb(X: np.ndarray, y: np.ndarray, skf: StratifiedKFold) -> tuple[float, float, float]:
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y):
        clf = HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=6,
            learning_rate=0.06,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=SEED,
        ).fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    fpr, tpr, _ = roc_curve(y, oof)
    rec5 = float(tpr[np.where(fpr <= 0.05)[0][-1]])
    return float(roc_auc_score(y, oof)), float(average_precision_score(y, oof)), rec5


def main() -> None:
    df = pd.read_csv(PROC_DIR / "gcns_nss_benchmark.csv.gz")
    indep_pos = (df["is_sb1"] | df["is_sb2"] | df["is_ecl"] | df["is_nls"]).to_numpy(dtype=bool)
    astro_nss = df["is_astro_nss"].to_numpy(dtype=bool)
    feats_no_mag = [
        "ruwe", "rel_plx_err", "pm_tot_masyr", "pm_snr",
        "astrometric_excess_noise", "visibility_periods_used",
        "bp_rp", "c_star", "phot_bp_rp_excess_factor",
        "M_G", "delta_mg", "distance_pc", "abs_gal_b_deg", "ipd_frac_multi_peak",
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)

    # Protocol B-Bright (unmatched vs 1:10 exact 0.25-mag matched)
    keep_b = ~(astro_nss & (~indep_pos))
    db = df.loc[keep_b].reset_index(drop=True)
    yb = indep_pos[keep_b].astype(int)
    br = (db["phot_g_mean_mag"] >= 8.0) & (db["phot_g_mean_mag"] <= 13.5)
    dbb = db.loc[br].reset_index(drop=True)
    ybb = yb[br.to_numpy()]
    g_p, g_n = dbb.loc[ybb == 1, "phot_g_mean_mag"], dbb.loc[ybb == 0, "phot_g_mean_mag"]
    smd_un = float((g_p.mean() - g_n.mean()) / np.sqrt(0.5 * (g_p.var() + g_n.var())))

    midx = _match_1to10(dbb, ybb, rng)
    dm, ym = dbb.loc[midx].reset_index(drop=True), ybb[midx]
    gm_p, gm_n = dm.loc[ym == 1, "phot_g_mean_mag"], dm.loc[ym == 0, "phot_g_mean_mag"]
    smd_m = float((gm_p.mean() - gm_n.mean()) / np.sqrt(0.5 * (gm_p.var() + gm_n.var())))
    auc_rm, pr_rm = float(roc_auc_score(ym, dm["ruwe"])), float(average_precision_score(ym, dm["ruwe"]))
    auc_hm, pr_hm, rec5_hm = _eval_hgb(dm[feats_no_mag].to_numpy(dtype=np.float64), ym, skf)

    # Strictly disjoint Protocol B (no is_astro_nss in either positives or negatives)
    disj_pos = indep_pos & (~astro_nss)
    keep_d = ~astro_nss
    dd = df.loc[keep_d].reset_index(drop=True)
    yd = disj_pos[keep_d].astype(int)
    brd = (dd["phot_g_mean_mag"] >= 8.0) & (dd["phot_g_mean_mag"] <= 13.5)
    ddb = dd.loc[brd].reset_index(drop=True)
    ydb = yd[brd.to_numpy()]
    didx = _match_1to10(ddb, ydb, rng)
    ddm, ydm = ddb.loc[didx].reset_index(drop=True), ydb[didx]

    out = {
        "indep_breakdown": {
            "total": int(indep_pos.sum()),
            "overlap_astro": int((indep_pos & astro_nss).sum()),
            "disjoint": int(disj_pos.sum()),
        },
        "bright_g_stats": {
            "pos_mean": float(g_p.mean()),
            "pos_std": float(g_p.std()),
            "pos_med": float(np.median(g_p)),
            "neg_mean": float(g_n.mean()),
            "neg_std": float(g_n.std()),
            "neg_med": float(np.median(g_n)),
            "smd_unmatched": smd_un,
            "matched_pos_mean": float(gm_p.mean()),
            "matched_neg_mean": float(gm_n.mean()),
            "smd_matched": smd_m,
        },
        "matched_B_1to10": {
            "n": int(len(dm)),
            "pos": int(ym.sum()),
            "ruwe_auc": auc_rm,
            "ruwe_pr": pr_rm,
            "hgb_auc": auc_hm,
            "hgb_pr": pr_hm,
            "hgb_rec5": rec5_hm,
        },
        "disjoint_B_unmatched": {
            "n": int(len(ddb)),
            "pos": int(ydb.sum()),
            "ruwe_auc": float(roc_auc_score(ydb, ddb["ruwe"])),
            "ruwe_pr": float(average_precision_score(ydb, ddb["ruwe"])),
            "hgb_auc": _eval_hgb(ddb[feats_no_mag].to_numpy(dtype=np.float64), ydb, skf)[0],
            "hgb_pr": _eval_hgb(ddb[feats_no_mag].to_numpy(dtype=np.float64), ydb, skf)[1],
            "hgb_rec5": _eval_hgb(ddb[feats_no_mag].to_numpy(dtype=np.float64), ydb, skf)[2],
        },
        "disjoint_B_1to10": {
            "n": int(len(ddm)),
            "pos": int(ydm.sum()),
            "ruwe_auc": float(roc_auc_score(ydm, ddm["ruwe"])),
            "ruwe_pr": float(average_precision_score(ydm, ddm["ruwe"])),
            "hgb_auc": _eval_hgb(ddm[feats_no_mag].to_numpy(dtype=np.float64), ydm, skf)[0],
            "hgb_pr": _eval_hgb(ddm[feats_no_mag].to_numpy(dtype=np.float64), ydm, skf)[1],
            "hgb_rec5": _eval_hgb(ddm[feats_no_mag].to_numpy(dtype=np.float64), ydm, skf)[2],
        },
    }
    (RES_DIR / "revision_checks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
