"""Zero-leakage benchmarking pipeline for Gaia DR3 NSS binary detection in GCNS (100 pc).

Target journal: Astronomy and Computing (Elsevier).
Outputs (saved under ../results/):
  - results_astrocomp.json
  - table1_gate_audit.csv
  - table2_protocol_benchmarks.csv
  - table3_feature_ablation.csv
  - table4_period_visibility.csv
  - table5_bias_audit.csv
  - predictions_cache.npz (out-of-fold probabilities for figure generation)
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.covariance import EmpiricalCovariance
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

ROOT = Path(r"C:\Users\anmay\ANMAY\galaxy port\papers\astrocomp_nss_binaries")
PROC_DIR = ROOT / "processed"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261229


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error (quantile-free equal-width bins)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            m = (y_prob >= lo) & (y_prob <= hi)
        else:
            m = (y_prob >= lo) & (y_prob < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> tuple[float, float]:
    """Return (TPR, threshold) at the highest threshold with FPR <= target_fpr."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return 0.0, float("inf")
    k = int(idx[-1])
    return float(tpr[k]), float(thr[k])


def bootstrap_metrics_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 400,
    seed: int = SEED,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rocs, prs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        ys = y_score[idx]
        rocs.append(roc_auc_score(yt, ys))
        prs.append(average_precision_score(yt, ys))
    return {
        "roc_auc_ci95": [float(np.percentile(rocs, 2.5)), float(np.percentile(rocs, 97.5))],
        "pr_auc_ci95": [float(np.percentile(prs, 2.5)), float(np.percentile(prs, 97.5))],
    }


def eval_scores(y_true: np.ndarray, y_prob: np.ndarray, is_prob: bool = True, boot: bool = False) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    rec1, thr1 = recall_at_fpr(y_true, y_prob, 0.01)
    rec5, thr5 = recall_at_fpr(y_true, y_prob, 0.05)
    out = {
        "n_total": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "recall_at_fpr_1pct": rec1,
        "thr_at_fpr_1pct": thr1,
        "recall_at_fpr_5pct": rec5,
        "thr_at_fpr_5pct": thr5,
    }
    if is_prob:
        p = np.clip(y_prob, 0.0, 1.0)
        out["brier"] = float(brier_score_loss(y_true, p))
        out["ece"] = ece_score(y_true, p)
    if boot:
        out.update(bootstrap_metrics_ci(y_true, y_prob, n_boot=400))
    return out


def make_spatial_groups(gal_l_deg: np.ndarray, gal_b_deg: np.ndarray) -> np.ndarray:
    """Create 6 equal-area-ish sky blocks: 3 longitude sectors x 2 Galactic hemispheres."""
    l_bin = np.floor(np.mod(gal_l_deg, 360.0) / 120.0).astype(int)
    b_bin = (gal_b_deg >= 0.0).astype(int)
    return l_bin + 3 * b_bin


def build_models(seed: int = SEED) -> dict[str, object]:
    return {
        "LogReg": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=seed)),
        ]),
        "RandomForest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=14, min_samples_leaf=10,
                n_jobs=-1, random_state=seed,
            )),
        ]),
        "HistGBT": HistGradientBoostingClassifier(
            max_iter=250, max_depth=6, learning_rate=0.06,
            min_samples_leaf=30, l2_regularization=1.0,
            random_state=seed,
        ),
        "MLP": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=60,
                early_stopping=True, alpha=1e-3, random_state=seed,
            )),
        ]),
    }


def cv_predict_proba(
    X: np.ndarray,
    y: np.ndarray,
    model_factory,
    splitter,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    oof = np.zeros(len(y), dtype=np.float64)
    t0 = time.perf_counter()
    split_iter = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for tr, va in split_iter:
        clf = model_factory()
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    return oof, float(time.perf_counter() - t0)


def unsupervised_scores(X: np.ndarray, seed: int = SEED) -> dict[str, np.ndarray]:
    imp = SimpleImputer(strategy="median")
    sc = RobustScaler()
    Xs = sc.fit_transform(imp.fit_transform(X))
    # Cap extreme tails only for Mahalanobis stability (winsorize 0.1%-99.9%)
    lo, hi = np.percentile(Xs, [0.1, 99.9], axis=0)
    Xw = np.clip(Xs, lo, hi)
    mah = EmpiricalCovariance().fit(Xw).mahalanobis(Xw)
    iso = IsolationForest(n_estimators=200, contamination="auto", n_jobs=-1, random_state=seed).fit(Xs)
    iso_score = -iso.score_samples(Xs)  # higher = more anomalous
    return {"Mahalanobis": mah, "IsolationForest": iso_score}


def gate_audit_table(df: pd.DataFrame) -> pd.DataFrame:
    subtypes = [
        ("Orbital", df["is_orbital"]),
        ("AstroSpectroSB1", df["is_astro_sb1"]),
        ("Acceleration7", df["is_acc7"]),
        ("Acceleration9", df["is_acc9"]),
        ("OrbitalTargetedSearch", df["is_orbital_targeted"]),
        ("SB1 (incl. SB1C)", df["is_sb1"]),
        ("SB2 (incl. SB2C)", df["is_sb2"]),
        ("EclipsingBinary", df["is_ecl"]),
        ("NLS_RV_Trend", df["is_nls"]),
        ("Any_NSS", df["is_any_nss"]),
        ("Unlabeled_Field", ~df["is_any_nss"]),
    ]
    rows = []
    for name, mask in subtypes:
        sub = df.loc[mask]
        r = sub["ruwe"]
        ipd = sub["ipd_frac_multi_peak"]
        row = {
            "subtype": name,
            "n": int(len(sub)),
            "ruwe_min": float(r.min()),
            "ruwe_p05": float(r.quantile(0.05)),
            "ruwe_median": float(r.median()),
            "pct_ruwe_gt_1p4": float(100.0 * (r > 1.4).mean()),
            "pct_ipd_gt_2": float(100.0 * (ipd > 2).mean()),
            "pct_ruwe_gt_1p4_and_ipd_le_2": float(100.0 * ((r > 1.4) & (ipd <= 2)).mean()),
            "median_g_mag": float(sub["phot_g_mean_mag"].median()),
            "median_abs_c_star": float(sub["c_star"].abs().median()),
        }
        if "astrometric_excess_noise" in sub.columns:
            aen = sub["astrometric_excess_noise"].dropna()
            row["pct_aen_gt_0"] = float(100.0 * (aen > 0).mean()) if len(aen) else float("nan")
            row["median_aen_mas"] = float(aen.median()) if len(aen) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def period_visibility_table(df: pd.DataFrame, hgb_oof_b: np.ndarray, thr_5pct: float) -> pd.DataFrame:
    sb_mask = (df["is_sb1"] | df["is_sb2"]) & df["sb_period_d"].notna()
    sub = df.loc[sb_mask].copy()
    sub["hgb_score"] = hgb_oof_b[sb_mask.to_numpy()]
    bins = [0, 3, 10, 30, 100, 300, 1000, 10000]
    sub["pbin"] = pd.cut(sub["sb_period_d"], bins=bins)
    rows = []
    for pb, g in sub.groupby("pbin", observed=True):
        row = {
            "period_bin_d": str(pb),
            "n": int(len(g)),
            "median_ruwe": float(g["ruwe"].median()),
            "recall_ruwe_gt_1p4": float(100.0 * (g["ruwe"] > 1.4).mean()),
            "recall_ipd_gt_2": float(100.0 * (g["ipd_frac_multi_peak"] > 2).mean()),
            "recall_cstar_gt_0p1": float(100.0 * (g["c_star"].abs() > 0.1).mean()),
            "recall_bright_cmd_0p35": float(100.0 * (g["delta_mg"] < -0.35).mean()),
            "recall_hgb_fpr5": float(100.0 * (g["hgb_score"] >= thr_5pct).mean()),
        }
        if "astrometric_excess_noise" in g.columns:
            row["recall_aen_gt_0p2"] = float(100.0 * (g["astrometric_excess_noise"] > 0.2).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def bias_audit_table(df_sub: pd.DataFrame, y: np.ndarray, p_cal: np.ndarray, thr_global: float) -> pd.DataFrame:
    work = df_sub[["phot_g_mean_mag", "bp_rp", "distance_pc", "abs_gal_b_deg"]].copy()
    work["y"] = y
    work["p"] = p_cal
    if "visibility_periods_used" in df_sub.columns:
        work["vis"] = df_sub["visibility_periods_used"]

    specs = [
        ("G_mag", "phot_g_mean_mag", [0, 10, 12, 14, 16, 22]),
        ("BP_RP", "bp_rp", [0.0, 1.0, 1.8, 2.5, 3.2, 6.0]),
        ("Distance_pc", "distance_pc", [0, 30, 50, 70, 85, 105]),
        ("Abs_Gal_b_deg", "abs_gal_b_deg", [0, 10, 20, 40, 60, 91]),
    ]
    if "vis" in work.columns:
        specs.append(("Visibility_periods", "vis", [0, 12, 16, 20, 25, 40]))

    rows = []
    for axis_name, col, edges in specs:
        work["_bin"] = pd.cut(work[col], bins=edges)
        for b, g in work.groupby("_bin", observed=True):
            if len(g) < 100 or g["y"].sum() < 15 or (1 - g["y"]).sum() < 15:
                continue
            yt = g["y"].to_numpy(dtype=int)
            yp = g["p"].to_numpy(dtype=np.float64)
            r5, thr_local = recall_at_fpr(yt, yp, 0.05)
            # Global threshold realized FPR & TPR in this bin
            pred_gl = yp >= thr_global
            fpr_gl = float(pred_gl[yt == 0].mean())
            tpr_gl = float(pred_gl[yt == 1].mean())
            rows.append({
                "axis": axis_name,
                "bin": str(b),
                "n": int(len(g)),
                "n_pos": int(yt.sum()),
                "prevalence": float(yt.mean()),
                "roc_auc": float(roc_auc_score(yt, yp)),
                "pr_auc": float(average_precision_score(yt, yp)),
                "ece": ece_score(yt, yp),
                "global_thr_fpr": fpr_gl,
                "global_thr_tpr": tpr_gl,
                "local_fpr5_tpr": r5,
                "local_fpr5_thr": thr_local,
            })
    return pd.DataFrame(rows)


def main() -> None:
    t_start = time.perf_counter()
    df = pd.read_csv(PROC_DIR / "gcns_nss_benchmark.csv.gz")
    print(f"Loaded benchmark table: {len(df):,} rows, {len(df.columns)} cols", flush=True)
    has_dr3 = "astrometric_excess_noise" in df.columns and df["astrometric_excess_noise"].notna().sum() > 100000
    print(f"DR3 extra features present: {has_dr3}", flush=True)

    # 1. Exact upstream pipeline gate audit (Table 1)
    tbl_gate = gate_audit_table(df)
    tbl_gate.to_csv(RES_DIR / "table1_gate_audit.csv", index=False)
    print("\n[Table 1] Selection-gate audit saved.", flush=True)

    # Feature groups (strictly astrophysical / survey quality — NO NSS columns!)
    f_ruwe = ["ruwe"]
    f_astro_base = ["ruwe", "rel_plx_err", "pm_tot_masyr", "pm_snr"]
    if has_dr3:
        f_astro_base += ["astrometric_excess_noise", "visibility_periods_used"]
    f_phot = ["phot_g_mean_mag", "bp_rp", "c_star", "phot_bp_rp_excess_factor", "log_g_snr", "log_bp_snr", "log_rp_snr"]
    f_cmd = ["M_G", "delta_mg"]
    f_ctx = ["distance_pc", "abs_gal_b_deg", "ipd_frac_multi_peak"]
    f_full_no_rv = f_astro_base + f_phot + f_cmd + f_ctx
    f_full_no_gate = [c for c in f_full_no_rv if c not in ("ruwe", "ipd_frac_multi_peak", "astrometric_excess_noise")]
    # Magnitude-safe features (test excluding G mag / S/N)
    f_rv = ["dr3_rv_error"] if has_dr3 else ["adoptedrv_error"]

    # Check finite DR3-matched stats
    if has_dr3:
        print(f"  DR3 matched: {df['astrometric_excess_noise'].notna().sum():,} / {len(df):,}, DR3 RV valid: {df['dr3_rv_error'].notna().sum():,}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    gkf = GroupKFold(n_splits=6)

    proto_rows = []
    master = {
        "metadata": {
            "seed": SEED,
            "n_gcns": int(len(df)),
            "has_dr3_extra": bool(has_dr3),
            "features_full_no_rv": f_full_no_rv,
            "features_no_gate": f_full_no_gate,
            "overlaps": {
                "tbo_and_acc": int((df["is_any_tbo"] & df["is_any_acc"]).sum()),
                "tbo_and_nls": int((df["is_any_tbo"] & df["is_nls"]).sum()),
                "acc_and_nls": int((df["is_any_acc"] & df["is_nls"]).sum()),
            },
        },
        "protocols": {},
    }

    # --- PROTOCOL 0: Naive Circular Benchmark (EXPOSES the trap!) ---
    print("\n[Protocol 0] Naive circular full-sample benchmark (exposing RUWE+IPD gate leakage)...", flush=True)
    y0 = df["is_astro_nss"].to_numpy(dtype=int)
    p0_res = {}
    for label, feats in [
        ("RUWE_only", f_ruwe),
        ("Full_incl_RUWE_IPD", f_full_no_rv),
        ("Without_RUWE_IPD_AEN", f_full_no_gate),
    ]:
        X0 = df[feats].to_numpy(dtype=np.float64)
        oof, rt = cv_predict_proba(X0, y0, lambda: build_models()["HistGBT"], skf)
        m = eval_scores(y0, oof, is_prob=True, boot=False)
        m["runtime_s"] = rt
        p0_res[label] = m
        proto_rows.append({"protocol": "P0_Naive_Circular", "model": f"HistGBT_{label}", "cv": "Stratified5F", **m})
        print(f"  {label:24s}: ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  Rec@FPR5%={m['recall_at_fpr_5pct']:.4f}", flush=True)
    master["protocols"]["P0_Naive_Circular"] = p0_res

    # --- PROTOCOL A: Leak-Free Within-Gate Benchmark (RUWE > 1.4 & ipd_frac_multi_peak <= 2) ---
    print("\n[Protocol A] Within-gate astrometric discrimination (RUWE>1.4 & ipd<=2)...", flush=True)
    gate_mask = (df["ruwe"] > 1.4) & (df["ipd_frac_multi_peak"] <= 2)
    df_a = df.loc[gate_mask].reset_index(drop=True)
    y_a = df_a["is_astro_nss"].to_numpy(dtype=int)
    f_a = [c for c in f_full_no_rv if c != "ipd_frac_multi_peak"]  # constant-ish <= 2 inside gate
    X_a = df_a[f_a].to_numpy(dtype=np.float64)
    sky_a = make_spatial_groups(df_a["gal_l_deg"].to_numpy(), df_a["gal_b_deg"].to_numpy())
    print(f"  Pool N={len(df_a):,}, Pos (astro NSS)={int(y_a.sum()):,} ({100*y_a.mean():.2f}%)", flush=True)

    p_a_res = {}
    # Heuristics inside gate
    for hname, hcol, hsign in [
        ("Heuristic_RUWE", "ruwe", 1.0),
        ("Heuristic_abs_Cstar", "c_star", 1.0),
        ("Heuristic_bright_dMG", "delta_mg", -1.0),
    ]:
        raw = df_a[hcol].to_numpy(dtype=np.float64)
        if hname == "Heuristic_abs_Cstar":
            raw = np.abs(raw)
        vals = hsign * np.where(np.isfinite(raw), raw, np.nanmedian(raw))
        m = eval_scores(y_a, vals, is_prob=False, boot=False)
        p_a_res[hname] = m
        proto_rows.append({"protocol": "PA_WithinGate", "model": hname, "cv": "None", **m})
    if has_dr3:
        aen_v = df_a["astrometric_excess_noise"].to_numpy(dtype=np.float64)
        aen_v = np.where(np.isfinite(aen_v), aen_v, 0.0)
        m = eval_scores(y_a, aen_v, is_prob=False, boot=False)
        p_a_res["Heuristic_AEN"] = m
        proto_rows.append({"protocol": "PA_WithinGate", "model": "Heuristic_AEN", "cv": "None", **m})

    # Unsupervised anomaly detectors inside gate
    for uname, uscore in unsupervised_scores(X_a).items():
        m = eval_scores(y_a, uscore, is_prob=False, boot=False)
        p_a_res[f"Unsup_{uname}"] = m
        proto_rows.append({"protocol": "PA_WithinGate", "model": f"Unsup_{uname}", "cv": "Unsupervised", **m})
        print(f"  Unsup_{uname:18s}: ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}", flush=True)

    # Supervised models: Stratified 5-Fold + Spatial-Block 6-Fold CV
    oofs_a = {}
    for mname in ("LogReg", "RandomForest", "HistGBT", "MLP"):
        oof, rt = cv_predict_proba(X_a, y_a, lambda mn=mname: build_models()[mn], skf)
        oofs_a[mname] = oof
        m = eval_scores(y_a, oof, is_prob=True, boot=(mname == "HistGBT"))
        m["runtime_s"] = rt
        p_a_res[mname] = m
        proto_rows.append({"protocol": "PA_WithinGate", "model": mname, "cv": "Stratified5F", **m})
        print(f"  {mname:18s} (5F): ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  ECE={m['ece']:.4f}  Rec@FPR5%={m['recall_at_fpr_5pct']:.4f}  ({rt:.1f}s)", flush=True)

    # Spatial-block CV check on HistGBT
    oof_a_sp, rt_sp = cv_predict_proba(X_a, y_a, lambda: build_models()["HistGBT"], gkf, groups=sky_a)
    m_sp = eval_scores(y_a, oof_a_sp, is_prob=True, boot=False)
    m_sp["runtime_s"] = rt_sp
    p_a_res["HistGBT_Spatial6F"] = m_sp
    proto_rows.append({"protocol": "PA_WithinGate", "model": "HistGBT", "cv": "Spatial6F", **m_sp})
    print(f"  HistGBT (Spatial6F)    : ROC-AUC={m_sp['roc_auc']:.4f}  PR-AUC={m_sp['pr_auc']:.4f}  ECE={m_sp['ece']:.4f}", flush=True)

    # Platt (sigmoid) & Isotonic calibration check on HistGBT inside gate (via 5-fold CV)
    for cal_method in ("sigmoid", "isotonic"):
        oof_cal, rt_c = cv_predict_proba(
            X_a, y_a,
            lambda cm=cal_method: CalibratedClassifierCV(build_models()["HistGBT"], method=cm, cv=3),
            skf,
        )
        mc = eval_scores(y_a, oof_cal, is_prob=True, boot=False)
        mc["runtime_s"] = rt_c
        p_a_res[f"HistGBT_cal_{cal_method}"] = mc
        proto_rows.append({"protocol": "PA_WithinGate", "model": f"HistGBT_{cal_method}", "cv": "Stratified5F", **mc})
        if cal_method == "isotonic":
            oofs_a["HistGBT_isotonic"] = oof_cal
        print(f"  HistGBT_{cal_method:11s} (5F): ROC-AUC={mc['roc_auc']:.4f}  PR-AUC={mc['pr_auc']:.4f}  Brier={mc['brier']:.4f}  ECE={mc['ece']:.4f}", flush=True)

    # Within-gate RV-complete sensitivity check (do RV errors help?)
    rv_col = "dr3_rv_error" if has_dr3 else "adoptedrv_error"
    rv_mask_a = df_a[rv_col].notna().to_numpy(dtype=bool)
    X_a_rv_no = df_a.loc[rv_mask_a, f_a].to_numpy(dtype=np.float64)
    X_a_rv_yes = df_a.loc[rv_mask_a, f_a + [rv_col]].to_numpy(dtype=np.float64)
    y_a_rv = y_a[rv_mask_a]
    oof_no, _ = cv_predict_proba(X_a_rv_no, y_a_rv, lambda: build_models()["HistGBT"], skf)
    oof_yes, _ = cv_predict_proba(X_a_rv_yes, y_a_rv, lambda: build_models()["HistGBT"], skf)
    p_a_res["RV_subset_no_rverr"] = eval_scores(y_a_rv, oof_no, is_prob=True)
    p_a_res["RV_subset_with_rverr"] = eval_scores(y_a_rv, oof_yes, is_prob=True)
    print(f"  RV subset (N={len(y_a_rv):,}): w/o rv_err AUC={p_a_res['RV_subset_no_rverr']['roc_auc']:.4f} -> w/ rv_err AUC={p_a_res['RV_subset_with_rverr']['roc_auc']:.4f}", flush=True)
    master["protocols"]["PA_WithinGate"] = p_a_res

    # --- PROTOCOL B: Independent Non-Astrometric Ground Truth (SB1 + SB2 + SB2C + NLS + ECL) ---
    print("\n[Protocol B] Independent RV/eclipsing ground truth (SB1+SB2+ECL+NLS, full GCNS)...", flush=True)
    # Exclude pure astrometric-only positives from negatives so labels aren't polluted by Astro NSS!
    indep_pos = (df["is_sb1"] | df["is_sb2"] | df["is_ecl"] | df["is_nls"]).to_numpy(dtype=bool)
    astro_only = df["is_astro_nss"].to_numpy(dtype=bool) & (~indep_pos)
    keep_b = ~astro_only
    df_b = df.loc[keep_b].reset_index(drop=True)
    y_b = indep_pos[keep_b].astype(int)
    X_b = df_b[f_full_no_rv].to_numpy(dtype=np.float64)
    sky_b = make_spatial_groups(df_b["gal_l_deg"].to_numpy(), df_b["gal_b_deg"].to_numpy())
    print(f"  Pool N={len(df_b):,}, Pos (SB1/SB2/ECL/NLS)={int(y_b.sum()):,} ({100*y_b.mean():.2f}%)", flush=True)

    p_b_res = {}
    for hname, hcol, hsign in [
        ("Heuristic_RUWE", "ruwe", 1.0),
        ("Heuristic_IPD", "ipd_frac_multi_peak", 1.0),
        ("Heuristic_abs_Cstar", "c_star", 1.0),
        ("Heuristic_bright_dMG", "delta_mg", -1.0),
    ]:
        raw = df_b[hcol].to_numpy(dtype=np.float64)
        if hname == "Heuristic_abs_Cstar":
            raw = np.abs(raw)
        vals = hsign * np.where(np.isfinite(raw), raw, np.nanmedian(raw))
        m = eval_scores(y_b, vals, is_prob=False, boot=False)
        p_b_res[hname] = m
        proto_rows.append({"protocol": "PB_Independent_RV_ECL", "model": hname, "cv": "None", **m})
        print(f"  {hname:22s}: ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  Rec@FPR5%={m['recall_at_fpr_5pct']:.4f}", flush=True)

    oofs_b = {}
    for mname in ("LogReg", "RandomForest", "HistGBT"):
        oof, rt = cv_predict_proba(X_b, y_b, lambda mn=mname: build_models()[mn], skf)
        oofs_b[mname] = oof
        m = eval_scores(y_b, oof, is_prob=True, boot=(mname == "HistGBT"))
        m["runtime_s"] = rt
        p_b_res[mname] = m
        proto_rows.append({"protocol": "PB_Independent_RV_ECL", "model": mname, "cv": "Stratified5F", **m})
        print(f"  {mname:18s} (5F): ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  Rec@FPR5%={m['recall_at_fpr_5pct']:.4f}  ({rt:.1f}s)", flush=True)

    # CRITICAL BRIGHTNESS-MATCHED CONTROL (G in [8, 13.5] where Gaia RVS actually observes!)
    print("\n  [Protocol B-Bright] RVS magnitude-matched control (G in [8.0, 13.5])...", flush=True)
    br_mask = (df_b["phot_g_mean_mag"] >= 8.0) & (df_b["phot_g_mean_mag"] <= 13.5)
    df_bb = df_b.loc[br_mask].reset_index(drop=True)
    y_bb = y_b[br_mask.to_numpy()]
    f_no_mag = [c for c in f_full_no_rv if c not in ("phot_g_mean_mag", "log_g_snr", "log_bp_snr", "log_rp_snr")]
    X_bb = df_bb[f_no_mag].to_numpy(dtype=np.float64)
    oof_bb_ruwe = df_bb["ruwe"].to_numpy(dtype=np.float64)
    oof_bb_hgb, _ = cv_predict_proba(X_bb, y_bb, lambda: build_models()["HistGBT"], skf)
    m_bb_ruwe = eval_scores(y_bb, oof_bb_ruwe, is_prob=False)
    m_bb_hgb = eval_scores(y_bb, oof_bb_hgb, is_prob=True, boot=True)
    p_b_res["Bright_8_13p5_RUWE_only"] = m_bb_ruwe
    p_b_res["Bright_8_13p5_HistGBT_noMag"] = m_bb_hgb
    proto_rows.append({"protocol": "PB_Bright_8_13p5", "model": "Heuristic_RUWE", "cv": "None", **m_bb_ruwe})
    proto_rows.append({"protocol": "PB_Bright_8_13p5", "model": "HistGBT_noMag", "cv": "Stratified5F", **m_bb_hgb})
    print(f"  Bright N={len(df_bb):,}, Pos={int(y_bb.sum()):,} ({100*y_bb.mean():.2f}%) | RUWE AUC={m_bb_ruwe['roc_auc']:.4f} PR={m_bb_ruwe['pr_auc']:.4f} | HGB AUC={m_bb_hgb['roc_auc']:.4f} PR={m_bb_hgb['pr_auc']:.4f}", flush=True)

    # Also evaluate full-sample HGB predictions on pure SB1/SB2 (including those in astrometric NSS for period visibility)
    X_all_b = df[f_full_no_rv].to_numpy(dtype=np.float64)
    clf_b_full = build_models()["HistGBT"].fit(X_b, y_b)
    # Build safe OOF array aligned to full df for period visibility (avoiding leakage on SB-only stars)
    oof_b_aligned = clf_b_full.predict_proba(X_all_b)[:, 1]
    oof_b_aligned[keep_b] = oofs_b["HistGBT"]
    master["protocols"]["PB_Independent_RV_ECL"] = p_b_res

    pd.DataFrame(proto_rows).to_csv(RES_DIR / "table2_protocol_benchmarks.csv", index=False)

    # --- TABLE 3: Progressive Feature Ablation (Protocol A & Protocol B-Bright) ---
    print("\n[Table 3] Progressive feature ablation...", flush=True)
    ablation_blocks = [
        ("RUWE only", ["ruwe"]),
        ("+ Astrometry", f_astro_base),
        ("+ Photometry & C*", f_astro_base + f_phot),
        ("+ CMD (M_G, dM_G)", f_astro_base + f_phot + f_cmd),
        ("+ Spatial & IPD", f_full_no_rv),
    ]
    abl_rows = []
    for bname, feats in ablation_blocks:
        fa_use = [c for c in feats if c != "ipd_frac_multi_peak"]
        Xa = df_a[fa_use].to_numpy(dtype=np.float64)
        oa, _ = cv_predict_proba(Xa, y_a, lambda: build_models()["HistGBT"], skf)
        ma = eval_scores(y_a, oa, is_prob=True)
        abl_rows.append({"protocol": "PA_WithinGate", "block": bname, "n_features": len(fa_use), **ma})

        fb_use = [c for c in feats if c not in ("phot_g_mean_mag", "log_g_snr", "log_bp_snr", "log_rp_snr")]
        Xbb = df_bb[fb_use].to_numpy(dtype=np.float64)
        ob, _ = cv_predict_proba(Xbb, y_bb, lambda: build_models()["HistGBT"], skf)
        mb = eval_scores(y_bb, ob, is_prob=True)
        abl_rows.append({"protocol": "PB_Bright_8_13p5", "block": bname, "n_features": len(fb_use), **mb})
        print(f"  {bname:20s} | PA AUC={ma['roc_auc']:.4f} PR={ma['pr_auc']:.4f} | PB-Bright AUC={mb['roc_auc']:.4f} PR={mb['pr_auc']:.4f}", flush=True)
    pd.DataFrame(abl_rows).to_csv(RES_DIR / "table3_feature_ablation.csv", index=False)

    # --- TABLE 4: Period Visibility Function (SB1 + SB2) ---
    thr_b5 = p_b_res["HistGBT"]["thr_at_fpr_5pct"]
    tbl_per = period_visibility_table(df, oof_b_aligned, thr_b5)
    tbl_per.to_csv(RES_DIR / "table4_period_visibility.csv", index=False)
    print("\n[Table 4] Period visibility function saved.", flush=True)
    print(tbl_per.to_string(index=False), flush=True)

    # --- TABLE 5: Fairness, Crowding & Calibration Bias Audit (Protocol A, HistGBT) ---
    thr_a5 = p_a_res["HistGBT"]["thr_at_fpr_5pct"]
    tbl_bias = bias_audit_table(df_a, y_a, oofs_a["HistGBT"], thr_a5)
    tbl_bias.to_csv(RES_DIR / "table5_bias_audit.csv", index=False)
    print(f"\n[Table 5] Bias audit saved ({len(tbl_bias)} bins).", flush=True)

    # Save calibration curve arrays & OOF probabilities for clean publication figures
    prob_true_raw, prob_pred_raw = calibration_curve(y_a, oofs_a["HistGBT"], n_bins=12, strategy="quantile")
    prob_true_iso, prob_pred_iso = calibration_curve(y_a, oofs_a["HistGBT_isotonic"], n_bins=12, strategy="quantile")
    np.savez_compressed(
        RES_DIR / "predictions_cache.npz",
        y_a=y_a,
        oof_a_hgb=oofs_a["HistGBT"],
        oof_a_rf=oofs_a["RandomForest"],
        oof_a_lr=oofs_a["LogReg"],
        oof_a_mlp=oofs_a["MLP"],
        oof_a_iso=oofs_a["HistGBT_isotonic"],
        ruwe_a=df_a["ruwe"].to_numpy(dtype=np.float64),
        y_b=y_b,
        oof_b_hgb=oofs_b["HistGBT"],
        ruwe_b=df_b["ruwe"].to_numpy(dtype=np.float64),
        y_bb=y_bb,
        oof_bb_hgb=oof_bb_hgb,
        ruwe_bb=oof_bb_ruwe,
        prob_true_raw=prob_true_raw,
        prob_pred_raw=prob_pred_raw,
        prob_true_iso=prob_true_iso,
        prob_pred_iso=prob_pred_iso,
    )

    master["total_runtime_s"] = float(time.perf_counter() - t_start)
    (RES_DIR / "results_astrocomp.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\nDONE in {master['total_runtime_s']:.1f}s -> {RES_DIR}", flush=True)


if __name__ == "__main__":
    main()
