#!/usr/bin/env python3
"""
Feature extraction for the PhysioNet CVES dataset.

Extracts HRV, blood-pressure variability, and baroreflex sensitivity
features from 5-minute signal windows.  Results are saved to
data/processed/features.csv for use by the classifier.
"""

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy.signal import find_peaks
from scipy.stats import linregress

# Suppress noisy but harmless neurokit2 / scipy optimisation warnings
warnings.filterwarnings("ignore", message=".*Covariance.*")
warnings.filterwarnings("ignore", message=".*invalid value.*")
warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import load_subjects, list_records, load_wfdb_record

_ROOT         = Path(__file__).resolve().parents[1]
PROCESSED_DIR = _ROOT / "data" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ===========================================================================
# Feature name registry
# ===========================================================================

HRV_TIME_FEATURES = ["hrv_sdnn", "hrv_rmssd", "hrv_pnn50", "hrv_mean_hr"]
HRV_FREQ_FEATURES = ["hrv_lf_power", "hrv_hf_power", "hrv_lf_hf_ratio"]
HRV_NL_FEATURES   = ["hrv_sd1", "hrv_sd2", "hrv_sample_entropy"]
BP_FEATURES       = [
    "bp_mean_sbp", "bp_mean_dbp", "bp_pulse_pressure",
    "bp_sbp_std",  "bp_dbp_std",  "bp_map",
]
BRS_FEATURES = ["brs_sensitivity"]

ALL_FEATURES = (
    HRV_TIME_FEATURES + HRV_FREQ_FEATURES + HRV_NL_FEATURES
    + BP_FEATURES + BRS_FEATURES
)

META_COLS = ["patient_id", "label", "window_idx", "window_start_s"]


def _nans(keys: list) -> dict:
    return {k: np.nan for k in keys}


def _safe(df: pd.DataFrame, col: str) -> float:
    """Pull a scalar from a single-row DataFrame; return NaN if absent."""
    if col not in df.columns:
        return np.nan
    val = df[col].iloc[0]
    return float(val) if pd.notna(val) else np.nan


# ===========================================================================
# R-peak detection (shared by HRV and BRS)
# ===========================================================================

def _detect_r_peaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Clean ECG and return R-peak sample indices via neurokit2."""
    if ecg is None or len(ecg) == 0:
        raise ValueError("Empty ECG signal")
    cleaned = nk.ecg_clean(ecg, sampling_rate=int(fs))
    _, info = nk.ecg_peaks(cleaned, sampling_rate=int(fs))
    return info["ECG_R_Peaks"]


# ===========================================================================
# HRV features
# ===========================================================================

def extract_hrv_features(ecg: np.ndarray | None, fs: float) -> dict:
    """
    Extract time-domain, frequency-domain, and non-linear HRV indices.

    Requires at least 30 detected R-peaks (~0.5 min at 60 bpm).
    Each sub-domain (time / freq / nonlinear) is wrapped independently
    so a failure in one does not discard the others.
    """
    out = _nans(HRV_TIME_FEATURES + HRV_FREQ_FEATURES + HRV_NL_FEATURES)

    if ecg is None or np.isnan(ecg).mean() > 0.5:
        return out

    try:
        r_peaks = _detect_r_peaks(ecg, fs)
    except Exception as exc:
        log.debug(f"    R-peak detection failed: {exc}")
        return out

    if len(r_peaks) < 30:
        log.debug(f"    Only {len(r_peaks)} R-peaks — skipping HRV")
        return out

    # ── Time domain ──────────────────────────────────────────────────────────
    try:
        ht = nk.hrv_time(r_peaks, sampling_rate=int(fs), show=False)
        mean_nn = _safe(ht, "HRV_MeanNN")
        out["hrv_sdnn"]    = _safe(ht, "HRV_SDNN")
        out["hrv_rmssd"]   = _safe(ht, "HRV_RMSSD")
        out["hrv_pnn50"]   = _safe(ht, "HRV_pNN50")
        out["hrv_mean_hr"] = 60_000.0 / mean_nn if mean_nn > 0 else np.nan
    except Exception as exc:
        log.debug(f"    HRV time-domain failed: {exc}")

    # ── Frequency domain ─────────────────────────────────────────────────────
    try:
        hf = nk.hrv_frequency(r_peaks, sampling_rate=int(fs), show=False)
        out["hrv_lf_power"]    = _safe(hf, "HRV_LF")
        out["hrv_hf_power"]    = _safe(hf, "HRV_HF")
        out["hrv_lf_hf_ratio"] = _safe(hf, "HRV_LFHF")
    except Exception as exc:
        log.debug(f"    HRV frequency-domain failed: {exc}")

    # ── Non-linear ───────────────────────────────────────────────────────────
    try:
        hn = nk.hrv_nonlinear(r_peaks, sampling_rate=int(fs), show=False)
        out["hrv_sd1"]            = _safe(hn, "HRV_SD1")
        out["hrv_sd2"]            = _safe(hn, "HRV_SD2")
        out["hrv_sample_entropy"] = _safe(hn, "HRV_SampEn")
    except Exception as exc:
        log.debug(f"    HRV non-linear failed: {exc}")

    return out


# ===========================================================================
# Blood pressure features
# ===========================================================================

def extract_bp_features(abp: np.ndarray | None, fs: float) -> dict:
    """
    Extract beat-by-beat SBP, DBP, and MAP statistics from a continuous
    arterial blood pressure waveform.

    Systolic peaks and diastolic troughs are found with scipy find_peaks.
    Peaks outside physiological ranges are discarded before computing stats.
    MAP is the mean of the full pressure waveform (exact for continuous ABP,
    versus the 1/3 PP + DBP approximation used for cuff measurements).
    """
    out = _nans(BP_FEATURES)

    if abp is None:
        return out

    valid = abp[~np.isnan(abp)]
    if len(valid) < fs * 10:
        return out

    min_dist = int(0.3 * fs)    # 0.3 s ↔ 200 bpm upper limit

    try:
        sbp_idx, _ = find_peaks(valid,  distance=min_dist, prominence=3)
        dbp_idx, _ = find_peaks(-valid, distance=min_dist, prominence=3)

        if len(sbp_idx) < 5 or len(dbp_idx) < 5:
            log.debug(f"    Too few BP peaks: SBP={len(sbp_idx)} DBP={len(dbp_idx)}")
            return out

        sbp_vals = valid[sbp_idx]
        dbp_vals = valid[dbp_idx]

        # Physiological plausibility filter
        sbp_vals = sbp_vals[(sbp_vals >= 40)  & (sbp_vals <= 250)]
        dbp_vals = dbp_vals[(dbp_vals >= 20)  & (dbp_vals <= 130)]

        if len(sbp_vals) < 5 or len(dbp_vals) < 5:
            return out

        mean_sbp = float(np.mean(sbp_vals))
        mean_dbp = float(np.mean(dbp_vals))

        out["bp_mean_sbp"]       = mean_sbp
        out["bp_mean_dbp"]       = mean_dbp
        out["bp_pulse_pressure"] = mean_sbp - mean_dbp
        out["bp_sbp_std"]        = float(np.std(sbp_vals, ddof=1))
        out["bp_dbp_std"]        = float(np.std(dbp_vals, ddof=1))
        out["bp_map"]            = float(np.mean(valid))   # area under waveform / time

    except Exception as exc:
        log.debug(f"    BP extraction failed: {exc}")

    return out


# ===========================================================================
# Baroreflex sensitivity — sequence method
# ===========================================================================

def _beat_by_beat_sbp(abp: np.ndarray, r_peaks: np.ndarray) -> np.ndarray:
    """
    Return peak ABP in each inter-beat interval (= beat-by-beat SBP).
    Output length = len(r_peaks) - 1, aligned with np.diff(r_peaks).
    """
    sbp = np.full(len(r_peaks) - 1, np.nan)
    for i in range(len(r_peaks) - 1):
        seg  = abp[r_peaks[i]: r_peaks[i + 1]]
        good = seg[~np.isnan(seg)]
        if len(good):
            sbp[i] = float(good.max())
    return sbp


def _sequence_brs(sbp: np.ndarray, rr: np.ndarray,
                  min_len: int = 3, r2_min: float = 0.85) -> float:
    """
    Baroreflex sensitivity via the sequence method (Bertinieri et al. 1985).

    Finds runs of consecutive beats where ΔSBP and ΔRR have the same sign
    (both rise = "up-sequence"; both fall = "down-sequence").  Each run of
    ≥ min_len beats is fitted with linear regression of RR on SBP.  Runs
    with R² ≥ r2_min and a positive slope (the expected direction for a
    functioning baroreflex) contribute their slope to the mean BRS estimate.

    Returns mean slope in ms/mmHg, or NaN if no qualifying runs are found.
    """
    n = len(sbp)
    if n < min_len:
        return np.nan

    d_sbp = np.diff(sbp)
    d_rr  = np.diff(rr)

    valid = (~np.isnan(d_sbp)) & (~np.isnan(d_rr)) & (d_sbp != 0) & (d_rr != 0)
    same  = valid & (np.sign(d_sbp) == np.sign(d_rr))

    slopes: list[float] = []
    i = 0
    while i < len(same):
        if same[i]:
            j = i
            while j < len(same) and same[j]:
                j += 1
            # run covers beat indices i … j+1  (j-i+2 beats)
            if (j - i + 2) >= min_len:
                slope, _, r, _, _ = linregress(sbp[i: j + 2], rr[i: j + 2])
                if r ** 2 >= r2_min and slope > 0:
                    slopes.append(slope)
            i = j + 1
        else:
            i += 1

    return float(np.mean(slopes)) if slopes else np.nan


def extract_brs_features(ecg: np.ndarray | None,
                         abp: np.ndarray | None,
                         fs: float) -> dict:
    """
    Compute baroreflex sensitivity from simultaneous ECG + ABP.
    Returns NaN if either channel is missing or computation fails.
    """
    out = _nans(BRS_FEATURES)

    if ecg is None or abp is None:
        return out
    if np.isnan(ecg).mean() > 0.5 or np.isnan(abp).mean() > 0.5:
        return out

    try:
        r_peaks = _detect_r_peaks(ecg, fs)
        if len(r_peaks) < 20:
            return out

        rr  = np.diff(r_peaks).astype(float) / fs * 1_000.0   # ms
        sbp = _beat_by_beat_sbp(abp, r_peaks)

        n    = min(len(sbp), len(rr))
        sbp  = sbp[:n]
        rr   = rr[:n]
        mask = (
            ~np.isnan(sbp) & ~np.isnan(rr)
            & (sbp > 40)  & (sbp < 250)
            & (rr  > 300) & (rr  < 2_000)   # 30–200 bpm
        )
        sbp, rr = sbp[mask], rr[mask]

        if len(sbp) < 10:
            log.debug(f"    Too few valid beats for BRS: {len(sbp)}")
            return out

        out["brs_sensitivity"] = _sequence_brs(sbp, rr)

    except Exception as exc:
        log.debug(f"    BRS failed: {exc}")

    return out


# ===========================================================================
# Window-level dispatcher
# ===========================================================================

def extract_features_from_window(signals_dict: dict, fs: float) -> dict:
    """
    Extract all features from a single time window.

    Parameters
    ----------
    signals_dict : {channel_name: 1-D numpy array}
    fs           : sampling rate in Hz

    Returns
    -------
    Flat dict keyed by ALL_FEATURES names; missing channels → NaN.
    No exceptions propagate out of this function.
    """
    ecg = signals_dict.get("ecg")
    abp = signals_dict.get("abp")

    feats: dict = {}
    feats.update(extract_hrv_features(ecg, fs))
    feats.update(extract_bp_features(abp, fs))
    feats.update(extract_brs_features(ecg, abp, fs))
    return feats


# ===========================================================================
# Per-patient processing
# ===========================================================================

def process_patient(
    record_path: Path,
    patient_id: str,
    label: int,
    window_sec: int = 300,
) -> pd.DataFrame:
    """
    Load one patient's recording, split into non-overlapping windows,
    and extract features from each.  The final incomplete window is dropped.

    Returns a DataFrame with one row per window, or an empty DataFrame on
    load failure.
    """
    tag = "STROKE" if label else "CONTROL"
    log.info(f"  {patient_id} [{tag}] — loading ...")

    try:
        signals, fs, _ = load_wfdb_record(record_path)
    except Exception as exc:
        log.error(f"  {patient_id}: failed to load — {exc}")
        return pd.DataFrame()

    win_samples = int(window_sec * fs)
    n_total     = len(next(iter(signals.values())))
    n_windows   = n_total // win_samples

    if n_windows == 0:
        log.warning(
            f"  {patient_id}: recording too short "
            f"({n_total / fs:.0f}s < {window_sec}s)"
        )
        return pd.DataFrame()

    log.info(
        f"  {patient_id}: {n_total / fs:.0f}s  ->  "
        f"{n_windows} x {window_sec}s windows"
    )

    rows: list[dict] = []
    for w in range(n_windows):
        start = w * win_samples
        end   = start + win_samples
        win   = {ch: arr[start:end] for ch, arr in signals.items()}

        feats = extract_features_from_window(win, fs)
        feats["patient_id"]     = patient_id
        feats["label"]          = label
        feats["window_idx"]     = w
        feats["window_start_s"] = start / fs
        rows.append(feats)
        log.debug(f"    window {w + 1}/{n_windows} done")

    df  = pd.DataFrame(rows)
    n_ok = df[ALL_FEATURES].notna().any(axis=1).sum()
    log.info(f"  {patient_id}: {n_ok}/{n_windows} windows with at least one feature")
    return df


# ===========================================================================
# Full pipeline
# ===========================================================================

def process_all_patients(
    folder_name: str = "head-up-tilt",
    window_sec: int = 300,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """
    Run feature extraction over all downloaded records in *folder_name*.

    Steps
    -----
    1. Load subject labels from subjects.csv
    2. List .hea files in data/raw/data/{folder_name}/
    3. Call process_patient() for each; skip if no label found
    4. Concatenate results and save to data/processed/features.csv

    Returns the combined DataFrame (or empty DataFrame on total failure).
    """
    if out_path is None:
        out_path = PROCESSED_DIR / "features.csv"

    bar = "=" * 60
    log.info(bar)
    log.info("  CVES Feature Extraction Pipeline")
    log.info(f"  folder  : {folder_name}")
    log.info(f"  window  : {window_sec}s")
    log.info(f"  output  : {out_path}")
    log.info(bar)

    subjects  = load_subjects()
    label_map = dict(zip(subjects["patient_id"], subjects["label"]))
    records   = list_records(folder_name)

    if not records:
        log.error(f"No records found in '{folder_name}' — aborting")
        return pd.DataFrame()

    log.info(f"Processing {len(records)} patients ...\n")

    all_dfs: list[pd.DataFrame] = []
    n_ok = n_skip = 0

    for idx, (record_path, patient_id) in enumerate(records, 1):
        log.info(f"[{idx:>3}/{len(records)}] {patient_id}")
        label = label_map.get(patient_id)
        if label is None:
            log.warning(f"  {patient_id}: no label in subjects.csv — skipping")
            n_skip += 1
            continue

        df = process_patient(record_path, patient_id, int(label), window_sec)
        if df.empty:
            n_skip += 1
        else:
            all_dfs.append(df)
            n_ok += 1

    if not all_dfs:
        log.error("No features extracted from any patient.")
        return pd.DataFrame()

    result    = pd.concat(all_dfs, ignore_index=True)
    feat_cols = [c for c in ALL_FEATURES if c in result.columns]
    result    = result[META_COLS + feat_cols]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)

    nan_pct = result[feat_cols].isna().mean().mean() * 100
    log.info("")
    log.info(bar)
    log.info("  Extraction complete")
    log.info(f"  Patients OK / skipped : {n_ok} / {n_skip}")
    log.info(f"  Total windows         : {len(result)}")
    log.info(f"  Feature columns       : {len(feat_cols)}")
    log.info(f"  Overall NaN rate      : {nan_pct:.1f}%")
    log.info(f"  Saved                 : {out_path}")
    log.info(bar)

    return result


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    result = process_all_patients()

    if result.empty:
        sys.exit(1)

    print(f"\nFeature matrix : {result.shape[0]} rows x {result.shape[1]} cols")

    print("\nWindows per class:")
    vc = result["label"].value_counts().rename({0: "control", 1: "stroke"})
    print(vc.to_string())

    print("\nPer-patient window counts:")
    summary = (
        result.groupby(["patient_id", "label"])
        .size()
        .reset_index(name="windows")
        .sort_values(["label", "patient_id"])
    )
    print(summary.to_string(index=False))

    feat_cols = [c for c in ALL_FEATURES if c in result.columns]
    nan_rates = result[feat_cols].isna().mean().sort_values(ascending=False)
    noisy     = nan_rates[nan_rates > 0]
    print("\nNaN rate per feature (non-zero only):")
    print(noisy.to_string() if not noisy.empty else "  All features complete.")
