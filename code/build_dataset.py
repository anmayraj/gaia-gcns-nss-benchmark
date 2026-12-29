"""Build the reproducible, zero-leakage GCNS 100 pc x Gaia DR3 NSS benchmark table.

Inputs (all official public archives under ../data/):
  - gcns_main_100pc.csv (331,312 rows; GAVO gcns.main)
  - gaia_dr3_100pc_extra.csv (optional DR3 join: astrometric_excess_noise,
    visibility_periods_used, astrometric_params_solved, DR3 radial_velocity[_error])
  - NssTwoBodyOrbit_1.csv.gz (443,205 rows; ESA Gaia DR3 CDN)
  - NssAccelerationAstro_1.csv.gz (338,215 rows; ESA Gaia DR3 CDN)
  - NssNonLinearSpectro_1.csv.gz (56,808 rows; ESA Gaia DR3 CDN)

Outputs (under ../processed/):
  - gcns_nss_benchmark.parquet (or .csv.gz)
  - dataset_audit.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.interpolate import PchipInterpolator

ROOT = Path(r"C:\Users\anmay\ANMAY\galaxy port\papers\astrocomp_nss_binaries")
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def riello2021_c_star(bp_rp: np.ndarray, excess_factor: np.ndarray) -> np.ndarray:
    """Exact piecewise corrected BP/RP flux excess factor C* (Riello et al. 2021, A&A, 649, A3)."""
    c = np.asarray(bp_rp, dtype=np.float64)
    ef = np.asarray(excess_factor, dtype=np.float64)
    corr = np.full_like(ef, np.nan, dtype=np.float64)
    valid = np.isfinite(c) & np.isfinite(ef)

    m_blue = valid & (c < 0.5)
    m_mid = valid & (c >= 0.5) & (c < 4.0)
    m_red = valid & (c >= 4.0)

    corr[m_blue] = 1.154360 + 0.033772 * c[m_blue] + 0.032277 * c[m_blue] ** 2
    corr[m_mid] = (
        1.162004
        + 0.011464 * c[m_mid]
        + 0.049255 * c[m_mid] ** 2
        - 0.005879 * c[m_mid] ** 3
    )
    corr[m_red] = 1.057572 + 0.140537 * c[m_red]
    return ef - corr


def compute_cmd_offset(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Fit a clean single-star empirical main-sequence ridge M_G(BP-RP) and return Delta M_G.

    Fitted exclusively on high-purity non-NSS stars (RUWE < 1.25, ipd_frac_multi_peak == 0,
    no NSS entry, finite photometry, excluding white dwarfs and giants) to avoid binary
    self-contamination of the photometric reference.
    """
    c = df["bp_rp"].to_numpy(dtype=np.float64)
    mg = df["M_G"].to_numpy(dtype=np.float64)
    valid = np.isfinite(c) & np.isfinite(mg)
    is_wd = (mg > 10.5) & (c < 1.35)
    is_giant = (mg < 3.5) & (c > 1.0)
    clean_single = (
        valid
        & (~is_wd)
        & (~is_giant)
        & (c >= 0.30)
        & (c <= 4.00)
        & (df["ruwe"].to_numpy(dtype=np.float64) < 1.25)
        & (df["ipd_frac_multi_peak"].to_numpy(dtype=np.float64) == 0)
        & (~df["is_any_nss"].to_numpy(dtype=bool))
    )

    centers = np.arange(0.40, 3.91, 0.05)
    half_w = 0.08
    rx, ry = [], []
    for cen in centers:
        bm = clean_single & (c >= cen - half_w) & (c < cen + half_w)
        if int(bm.sum()) >= 50:
            rx.append(float(np.median(c[bm])))
            ry.append(float(np.median(mg[bm])))

    ridge_x = np.asarray(rx, dtype=np.float64)
    ridge_y = np.asarray(ry, dtype=np.float64)
    order = np.argsort(ridge_x)
    ridge_x, ridge_y = ridge_x[order], ridge_y[order]
    keep = np.concatenate([[True], np.diff(ridge_x) > 1e-4])
    ridge_x, ridge_y = ridge_x[keep], ridge_y[keep]

    interp = PchipInterpolator(ridge_x, ridge_y, extrapolate=False)
    delta_mg = mg - interp(c)
    meta = {
        "n_ridge_pool": int(clean_single.sum()),
        "n_ridge_nodes": int(len(ridge_x)),
        "color_domain": [float(ridge_x[0]), float(ridge_x[-1])],
        "n_valid_delta_mg": int(np.isfinite(delta_mg).sum()),
    }
    return delta_mg, meta


def main() -> None:
    gcns_path = DATA_DIR / "gcns_main_100pc.csv"
    extra_path = DATA_DIR / "gaia_dr3_100pc_extra.csv"
    tbo_path = DATA_DIR / "NssTwoBodyOrbit_1.csv.gz"
    acc_path = DATA_DIR / "NssAccelerationAstro_1.csv.gz"
    nls_path = DATA_DIR / "NssNonLinearSpectro_1.csv.gz"

    df = pd.read_csv(gcns_path)
    df["source_id"] = df["source_id"].astype(np.int64)

    # Optional DR3 extra join (astrometric_excess_noise, visibility_periods_used, DR3 RV)
    has_extra = extra_path.exists()
    if has_extra:
        extra = pd.read_csv(extra_path)
        extra["source_id"] = extra["source_id"].astype(np.int64)
        extra = extra.rename(columns={
            "ruwe": "ruwe_dr3",
            "radial_velocity": "dr3_rv",
            "radial_velocity_error": "dr3_rv_error",
        })
        df = df.merge(extra, on="source_id", how="left")

    # Galactic coordinates for crowding/latitude bias auditing and spatial-block CV
    sc = SkyCoord(ra=df["ra"].to_numpy() * u.deg, dec=df["dec"].to_numpy() * u.deg, frame="icrs").galactic
    df["gal_l_deg"] = sc.l.deg.astype(np.float64)
    df["gal_b_deg"] = sc.b.deg.astype(np.float64)
    df["abs_gal_b_deg"] = np.abs(df["gal_b_deg"])

    # Derived astrophysical features
    df["distance_pc"] = 1000.0 / df["parallax"].to_numpy(dtype=np.float64)
    df["rel_plx_err"] = df["parallax_error"] / df["parallax"]
    df["pm_tot_masyr"] = np.hypot(df["pmra"], df["pmdec"])
    df["pm_err_tot_masyr"] = np.hypot(df["pmra_error"], df["pmdec_error"])
    df["pm_snr"] = df["pm_tot_masyr"] / np.clip(df["pm_err_tot_masyr"], 1e-6, None)
    df["bp_rp"] = df["phot_bp_mean_mag"] - df["phot_rp_mean_mag"]
    df["M_G"] = df["phot_g_mean_mag"] + 5.0 * np.log10(np.clip(df["parallax"], 1e-6, None) / 1000.0) + 5.0
    df["c_star"] = riello2021_c_star(df["bp_rp"].to_numpy(), df["phot_bp_rp_excess_factor"].to_numpy())
    df["log_g_snr"] = np.log10(np.clip(df["phot_g_mean_flux_over_error"], 1e-3, None))
    df["log_bp_snr"] = np.log10(np.clip(df["phot_bp_mean_flux_over_error"], 1e-3, None))
    df["log_rp_snr"] = np.log10(np.clip(df["phot_rp_mean_flux_over_error"], 1e-3, None))

    # Load all three official NSS archives
    tbo = pd.read_csv(
        tbo_path,
        comment="#",
        usecols=["source_id", "nss_solution_type", "period", "eccentricity", "significance", "goodness_of_fit"],
    )
    tbo["source_id"] = tbo["source_id"].astype(np.int64)
    acc = pd.read_csv(
        acc_path,
        comment="#",
        usecols=["source_id", "nss_solution_type", "significance", "goodness_of_fit"],
    )
    acc["source_id"] = acc["source_id"].astype(np.int64)
    nls = pd.read_csv(
        nls_path,
        comment="#",
        usecols=["source_id", "nss_solution_type", "goodness_of_fit"],
    )
    nls["source_id"] = nls["source_id"].astype(np.int64)

    gcns_ids = set(df["source_id"])
    tbo_m = tbo[tbo["source_id"].isin(gcns_ids)].copy()
    acc_m = acc[acc["source_id"].isin(gcns_ids)].copy()
    nls_m = nls[nls["source_id"].isin(gcns_ids)].copy()

    # Non-exclusive boolean flags for every physical channel
    def _has_type(sub: pd.DataFrame, types: set[str]) -> np.ndarray:
        sids = set(sub.loc[sub["nss_solution_type"].isin(types), "source_id"])
        return df["source_id"].isin(sids).to_numpy(dtype=bool)

    df["is_orbital"] = _has_type(tbo_m, {"Orbital", "OrbitalAlternative"})
    df["is_astro_sb1"] = _has_type(tbo_m, {"AstroSpectroSB1"})
    df["is_orbital_targeted"] = _has_type(tbo_m, {"OrbitalTargetedSearch", "OrbitalTargetedSearchValidated"})
    df["is_sb1"] = _has_type(tbo_m, {"SB1", "SB1C"})
    df["is_sb2"] = _has_type(tbo_m, {"SB2", "SB2C"})
    df["is_ecl"] = _has_type(tbo_m, {"EclipsingBinary", "EclipsingSpectro"})
    df["is_acc7"] = _has_type(acc_m, {"Acceleration7"})
    df["is_acc9"] = _has_type(acc_m, {"Acceleration9"})
    df["is_nls"] = _has_type(nls_m, {"FirstDegreeTrendSB1", "SecondDegreeTrendSB1"})

    df["is_any_tbo"] = df["source_id"].isin(set(tbo_m["source_id"])).to_numpy(dtype=bool)
    df["is_any_acc"] = df["is_acc7"] | df["is_acc9"]
    df["is_astro_nss"] = df["is_orbital"] | df["is_astro_sb1"] | df["is_any_acc"]
    df["is_spectro_only_source"] = (df["is_sb1"] | df["is_sb2"] | df["is_nls"]) & (~df["is_astro_nss"])
    df["is_any_nss"] = df["is_any_tbo"] | df["is_any_acc"] | df["is_nls"]

    # Attach best spectroscopic period (for independent SB1/SB2 period visibility analysis)
    sb_sub = tbo_m[tbo_m["nss_solution_type"].isin({"SB1", "SB1C", "SB2", "SB2C"})].sort_values("period")
    sb_per = sb_sub.drop_duplicates("source_id")[["source_id", "period", "eccentricity"]].rename(
        columns={"period": "sb_period_d", "eccentricity": "sb_eccentricity"}
    )
    df = df.merge(sb_per, on="source_id", how="left")

    # Attach primary orbital period (from Orbital/AstroSpectroSB1/Targeted)
    orb_sub = tbo_m[tbo_m["nss_solution_type"].isin({"Orbital", "AstroSpectroSB1", "OrbitalAlternative", "OrbitalTargetedSearch", "OrbitalTargetedSearchValidated"})].sort_values("significance", ascending=False)
    orb_per = orb_sub.drop_duplicates("source_id")[["source_id", "period", "eccentricity", "significance"]].rename(
        columns={"period": "orb_period_d", "eccentricity": "orb_eccentricity", "significance": "orb_significance"}
    )
    df = df.merge(orb_per, on="source_id", how="left")

    # Clean single-star empirical CMD offset Delta M_G
    delta_mg, cmd_meta = compute_cmd_offset(df)
    df["delta_mg"] = delta_mg

    # Save compact CSV.gz (fast & portable without requiring pyarrow!)
    out_csv = OUT_DIR / "gcns_nss_benchmark.csv.gz"
    df.to_csv(out_csv, index=False, compression="gzip")

    # Exact audit JSON
    audit = {
        "n_gcns": int(len(df)),
        "has_dr3_extra": bool(has_extra),
        "n_dr3_extra_matched": int(df["astrometric_excess_noise"].notna().sum()) if has_extra else 0,
        "n_dr3_rv_valid": int(df["dr3_rv_error"].notna().sum()) if has_extra else 0,
        "input_sha256": {
            "gcns_main_100pc.csv": sha256_file(gcns_path),
            "NssTwoBodyOrbit_1.csv.gz": sha256_file(tbo_path),
            "NssAccelerationAstro_1.csv.gz": sha256_file(acc_path),
            "NssNonLinearSpectro_1.csv.gz": sha256_file(nls_path),
        },
        "class_counts": {
            k: int(df[k].sum())
            for k in (
                "is_any_nss", "is_any_tbo", "is_astro_nss", "is_orbital",
                "is_astro_sb1", "is_orbital_targeted", "is_sb1", "is_sb2",
                "is_ecl", "is_acc7", "is_acc9", "is_nls", "is_spectro_only_source",
            )
        },
        "cmd_ridge": cmd_meta,
    }
    if has_extra:
        audit["input_sha256"]["gaia_dr3_100pc_extra.csv"] = sha256_file(extra_path)
    (OUT_DIR / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(f"Saved {out_csv} ({out_csv.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
