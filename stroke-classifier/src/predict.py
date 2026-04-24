#!/usr/bin/env python3
"""
Inference module for stroke classification from a WFDB record.

Entry point
-----------
    result = predict_from_wfdb(record_path, model_path)

The returned dict is JSON-serialisable and consumed directly by the web app.
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from feature_extractor import process_patient, ALL_FEATURES
from data_loader import load_subjects, list_records

FEATURE_COLS = ALL_FEATURES

DISPLAY = {
    "hrv_sdnn":           "SDNN (ms)",
    "hrv_rmssd":          "RMSSD (ms)",
    "hrv_pnn50":          "pNN50 (%)",
    "hrv_mean_hr":        "Mean HR (bpm)",
    "hrv_lf_power":       "LF Power (ms^2)",
    "hrv_hf_power":       "HF Power (ms^2)",
    "hrv_lf_hf_ratio":    "LF/HF Ratio",
    "hrv_sd1":            "SD1 (ms)",
    "hrv_sd2":            "SD2 (ms)",
    "hrv_sample_entropy": "Sample Entropy",
    "bp_mean_sbp":        "Mean SBP (mmHg)",
    "bp_mean_dbp":        "Mean DBP (mmHg)",
    "bp_pulse_pressure":  "Pulse Pressure (mmHg)",
    "bp_sbp_std":         "SBP Std (mmHg)",
    "bp_dbp_std":         "DBP Std (mmHg)",
    "bp_map":             "MAP (mmHg)",
    "brs_sensitivity":    "BRS (ms/mmHg)",
}


# ===========================================================================
# Population reference stats (loaded once, cached at module level)
# ===========================================================================

_POP_STATS: dict | None = None


def _get_pop_stats() -> dict:
    global _POP_STATS
    if _POP_STATS is not None:
        return _POP_STATS

    csv = _ROOT / "data" / "processed" / "features.csv"
    if not csv.exists():
        _POP_STATS = {}
        return _POP_STATS

    df = pd.read_csv(csv)
    _POP_STATS = {
        feat: {
            "mean":        float(df[feat].mean()),
            "std":         float(df[feat].std()),
            "ctrl_mean":   float(df[df["label"] == 0][feat].mean()),
            "stroke_mean": float(df[df["label"] == 1][feat].mean()),
        }
        for feat in FEATURE_COLS
        if feat in df.columns
    }
    return _POP_STATS


# ===========================================================================
# SHAP helper
# ===========================================================================

def _compute_shap(pipe, X_transformed: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Returns (shap_values_pos_class, base_value).
    Handles RF (3-D or list) and XGBoost (2-D) SHAP output formats.
    """
    clf       = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(clf)
    sv        = explainer.shap_values(X_transformed)
    ev        = np.atleast_1d(np.squeeze(explainer.expected_value))

    if isinstance(sv, list):        # old SHAP RF format
        sv_pos, base = sv[1], float(ev[1])
    elif sv.ndim == 3:              # new SHAP RF format (n, p, classes)
        sv_pos = sv[:, :, 1]
        base   = float(ev[1]) if len(ev) > 1 else float(ev[0])
    else:                           # XGBoost binary (n, p)
        sv_pos = sv
        base   = float(ev[0]) if len(ev) == 1 else float(ev[1])

    return sv_pos, base


# ===========================================================================
# Main inference function
# ===========================================================================

def predict_from_wfdb(
    record_path: str | Path,
    model_path:  str | Path = "models/xgboost.pkl",
    window_sec:  int = 300,
    threshold:   float = 0.5,
) -> dict:
    """
    Run end-to-end stroke classification on a single WFDB record.

    Parameters
    ----------
    record_path : path to the WFDB record stem (no .hea / .dat extension)
    model_path  : path to a joblib-dumped sklearn Pipeline (.pkl)
    window_sec  : window length in seconds (must match training — default 300)
    threshold   : probability threshold for binary decision

    Returns
    -------
    JSON-serialisable dict with keys:
        record               -- filename stem
        patient_id           -- uppercase patient identifier
        n_windows            -- number of 5-min windows extracted
        patient_prediction   -- "stroke" | "control"
        patient_probability  -- mean stroke probability across windows
        majority_vote        -- decision from window majority vote
        confidence           -- 0 (uncertain) .. 1 (certain)
        window_predictions   -- list of per-window dicts
        top5_shap_features   -- list of top-5 SHAP contributions
        feature_comparison   -- per-feature patient vs population stats
        error                -- None on success, error message string otherwise
    """
    record_path = Path(record_path)
    model_path  = Path(model_path)
    if not model_path.is_absolute():
        model_path = _ROOT / model_path

    # Derive a clean patient ID from the record stem
    # e.g. "s0064-head-up-tilt" -> "S0064"
    stem       = record_path.stem
    patient_id = stem.split("-")[0].upper()

    # ── 1-3. Feature extraction ───────────────────────────────────────────────
    # label=0 is a placeholder; it is not used for prediction
    windows_df = process_patient(
        record_path, patient_id, label=0, window_sec=window_sec
    )

    if windows_df is None or len(windows_df) == 0:
        return _error_result(
            record_path, patient_id,
            "No valid windows could be extracted from this record."
        )

    X_raw = windows_df[FEATURE_COLS].values

    # ── 4. Load model ─────────────────────────────────────────────────────────
    if not model_path.exists():
        return _error_result(
            record_path, patient_id,
            f"Model file not found: {model_path}"
        )
    pipe = joblib.load(model_path)

    # ── 5. Per-window predictions ─────────────────────────────────────────────
    proba_win = pipe.predict_proba(X_raw)[:, 1]   # P(stroke) per window
    pred_win  = (proba_win >= threshold).astype(int)

    # ── 6. Patient-level aggregation ──────────────────────────────────────────
    patient_prob  = float(proba_win.mean())
    patient_pred  = int(patient_prob >= threshold)
    majority_pred = int(pred_win.mean() >= 0.5)
    confidence    = float(abs(patient_prob - 0.5) * 2)   # 0=unsure, 1=certain

    window_results = [
        {
            "window":      int(i),
            "start_min":   float(windows_df["window_start_s"].iloc[i] / 60),
            "end_min":     float(
                (windows_df["window_start_s"].iloc[i] + window_sec) / 60
            ),
            "probability": float(proba_win[i]),
            "prediction":  "stroke" if pred_win[i] == 1 else "control",
        }
        for i in range(len(windows_df))
    ]

    # ── SHAP top-5 contributions ──────────────────────────────────────────────
    X_transformed = pipe[:-1].transform(X_raw)
    sv, _         = _compute_shap(pipe, X_transformed)

    mean_shap = sv.mean(axis=0)          # average across windows → patient-level
    top5_idx  = np.argsort(np.abs(mean_shap))[::-1][:5]

    top5_shap = [
        {
            "rank":         int(rank + 1),
            "feature":      FEATURE_COLS[i],
            "display_name": DISPLAY.get(FEATURE_COLS[i], FEATURE_COLS[i]),
            "shap_value":   round(float(mean_shap[i]), 5),
            "direction":    "toward stroke" if mean_shap[i] > 0 else "toward control",
        }
        for rank, i in enumerate(top5_idx)
    ]

    # ── Feature comparison vs population ──────────────────────────────────────
    pop    = _get_pop_stats()
    p_mean = windows_df[FEATURE_COLS].mean()

    feature_comparison = {}
    for feat in FEATURE_COLS:
        val = float(p_mean[feat]) if pd.notna(p_mean[feat]) else None
        ref = pop.get(feat, {})
        pmean = ref.get("mean")
        pstd  = ref.get("std")
        z = (
            (val - pmean) / pstd
            if val is not None and pmean is not None
            and pstd is not None and pstd > 0
            else None
        )
        feature_comparison[feat] = {
            "display_name":  DISPLAY.get(feat, feat),
            "patient_value": round(val, 4) if val is not None else None,
            "pop_mean":      round(pmean, 4) if pmean is not None else None,
            "pop_std":       round(pstd, 4) if pstd is not None else None,
            "ctrl_mean":     round(ref["ctrl_mean"], 4) if "ctrl_mean" in ref else None,
            "stroke_mean":   round(ref["stroke_mean"], 4) if "stroke_mean" in ref else None,
            "z_score":       round(z, 3) if z is not None else None,
        }

    return {
        "record":              stem,
        "patient_id":          patient_id,
        "n_windows":           int(len(windows_df)),
        "patient_prediction":  "stroke" if patient_pred == 1 else "control",
        "patient_probability": round(patient_prob, 4),
        "majority_vote":       "stroke" if majority_pred == 1 else "control",
        "confidence":          round(confidence, 4),
        "window_predictions":  window_results,
        "top5_shap_features":  top5_shap,
        "feature_comparison":  feature_comparison,
        "error":               None,
    }


def _error_result(record_path: Path, patient_id: str, message: str) -> dict:
    return {
        "record": record_path.stem, "patient_id": patient_id,
        "n_windows": 0,
        "patient_prediction": None, "patient_probability": None,
        "majority_vote": None,      "confidence": None,
        "window_predictions": [],   "top5_shap_features": [],
        "feature_comparison": {},   "error": message,
    }


# ===========================================================================
# Self-test
# ===========================================================================

def _print_result(result: dict) -> None:
    if result["error"]:
        print(f"  ERROR: {result['error']}")
        return

    label = result["patient_prediction"].upper()
    prob  = result["patient_probability"]
    conf  = result["confidence"]
    mv    = result["majority_vote"].upper()

    print(f"  Patient ID           : {result['patient_id']}")
    print(f"  Windows analysed     : {result['n_windows']}")
    print(f"  Prediction           : {label}  "
          f"(p={prob:.3f}, confidence={conf:.2f})")
    print(f"  Majority vote        : {mv}")

    print(f"\n  Per-window probabilities (P=stroke):")
    for w in result["window_predictions"]:
        filled = int(w["probability"] * 25)
        bar    = "#" * filled + "-" * (25 - filled)
        tag    = "STROKE " if w["prediction"] == "stroke" else "control"
        print(f"    Win {w['window']+1:02d} "
              f"[{w['start_min']:5.1f}-{w['end_min']:5.1f} min]  "
              f"[{bar}] {w['probability']:.3f}  {tag}")

    print(f"\n  Top-5 SHAP features (patient-level average):")
    for f in result["top5_shap_features"]:
        arrow = ">>>" if f["direction"] == "toward stroke" else "<<<"
        print(f"    {f['rank']}. {f['display_name']:<25} "
              f"SHAP={f['shap_value']:+.4f}  {arrow}")

    print(f"\n  Feature comparison vs population:")
    hdr = f"    {'Feature':<25} {'Patient':>9} {'Pop mean':>9} " \
          f"{'Ctrl':>8} {'Stroke':>8} {'Z':>6}"
    print(hdr)
    print(f"    {'-'*67}")
    for feat, v in result["feature_comparison"].items():
        def _fmt(x): return f"{x:.2f}" if x is not None else " nan"
        z_str = f"{v['z_score']:+.2f}" if v["z_score"] is not None else "  nan"
        print(f"    {v['display_name']:<25} "
              f"{_fmt(v['patient_value']):>9} "
              f"{_fmt(v['pop_mean']):>9} "
              f"{_fmt(v['ctrl_mean']):>8} "
              f"{_fmt(v['stroke_mean']):>8} "
              f"{z_str:>6}")


if __name__ == "__main__":
    MODEL = "models/random_forest.pkl"

    print("=" * 65)
    print("  predict.py -- self-test")
    print("=" * 65)

    subjects = load_subjects()
    records  = list_records("head-up-tilt")
    label_map = dict(zip(subjects["patient_id"], subjects["label"]))

    stroke_records  = [(p, pid) for p, pid in records
                       if label_map.get(pid) == 1]
    control_records = [(p, pid) for p, pid in records
                       if label_map.get(pid) == 0]

    if not stroke_records or not control_records:
        print("No records found. Download data and run feature_extractor.py first.")
        sys.exit(1)

    stroke_path,  stroke_pid  = stroke_records[0]
    control_path, control_pid = control_records[0]

    # Test 1: stroke patient
    print(f"\n[TEST 1] Known STROKE patient: {stroke_pid}")
    print("-" * 65)
    r1       = predict_from_wfdb(stroke_path, model_path=MODEL)
    correct1 = r1.get("patient_prediction") == "stroke"
    _print_result(r1)
    print(f"\n  Ground truth: STROKE  |  Predicted: "
          f"{str(r1.get('patient_prediction','')).upper()}  |  "
          f"Correct: {'YES' if correct1 else 'NO'}")

    # Test 2: control patient
    print(f"\n[TEST 2] Known CONTROL patient: {control_pid}")
    print("-" * 65)
    r2       = predict_from_wfdb(control_path, model_path=MODEL)
    correct2 = r2.get("patient_prediction") == "control"
    _print_result(r2)
    print(f"\n  Ground truth: CONTROL  |  Predicted: "
          f"{str(r2.get('patient_prediction','')).upper()}  |  "
          f"Correct: {'YES' if correct2 else 'NO'}")

    print(f"\n{'='*65}")
    print(f"  Self-test: {int(correct1)+int(correct2)}/2 correct")
    print(f"{'='*65}")