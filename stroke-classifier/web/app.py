#!/usr/bin/env python3
"""
Flask web application for stroke classification.

Endpoints
---------
GET  /                      Serve the single-page UI
POST /api/predict           Upload .hea + .dat -> classification result + signal preview
GET  /api/sample_patients   List available sample records from data/raw/
POST /api/predict_sample    Predict on a known sample patient (by patient_id)
GET  /api/models            List available models and CV metrics
"""

import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_WEB_DIR = Path(__file__).resolve().parent
_ROOT    = _WEB_DIR.parent
sys.path.insert(0, str(_ROOT / "src"))

from data_loader import load_subjects, list_records, load_wfdb_record
from predict     import predict_from_wfdb

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = Flask(
    __name__,
    template_folder=str(_WEB_DIR / "templates"),
    static_folder=str(_WEB_DIR / "static"),
)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024   # 150 MB
app.config["JSON_SORT_KEYS"]     = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PREVIEW_SECONDS    = 5      # seconds of raw signal returned for chart
PREVIEW_DOWNSAMPLE = 5      # 500 Hz -> 100 Hz (500 pts over 5 s)
DEFAULT_MODEL      = "random_forest"

# ---------------------------------------------------------------------------
# Model registry (loaded once at startup)
# ---------------------------------------------------------------------------
_MODEL_FILES = {
    "random_forest":       _ROOT / "models" / "random_forest.pkl",
    "xgboost":             _ROOT / "models" / "xgboost.pkl",
    "logistic_regression": _ROOT / "models" / "logistic_regression.pkl",
    "svm":                 _ROOT / "models" / "svm.pkl",
}

_CV_METRICS = {
    "random_forest":       {"accuracy": 0.74, "f1": 0.80, "auc": 0.69},
    "xgboost":             {"accuracy": 0.66, "f1": 0.73, "auc": 0.71},
    "logistic_regression": {"accuracy": 0.60, "f1": 0.66, "auc": 0.65},
    "svm":                 {"accuracy": 0.60, "f1": 0.64, "auc": 0.63},
}

MODELS: dict = {}


def _load_models() -> None:
    for name, path in _MODEL_FILES.items():
        if path.exists():
            MODELS[name] = joblib.load(path)
            log.info(f"Loaded model: {name}")
        else:
            log.warning(f"Model not found, skipping: {path}")


# ---------------------------------------------------------------------------
# Sample patient registry (built once at startup)
# ---------------------------------------------------------------------------
_SAMPLE_PATIENTS: list[dict] = []


def _build_sample_registry() -> None:
    try:
        subjects  = load_subjects()
        records   = list_records("head-up-tilt")
        label_map = dict(zip(subjects["patient_id"], subjects["label"]))
        age_map   = dict(zip(subjects["patient_id"], subjects["age"]))
        sex_map   = dict(zip(subjects["patient_id"], subjects["gender"]))

        for rec_path, pid in records:
            lbl = label_map.get(pid)
            _SAMPLE_PATIENTS.append({
                "patient_id":  pid,
                "record_path": str(rec_path),
                "label":       int(lbl) if lbl is not None else None,
                "group":       "stroke" if lbl == 1 else "control",
                "age":         age_map.get(pid),
                "gender":      sex_map.get(pid),
            })

        n_stroke  = sum(p["label"] == 1 for p in _SAMPLE_PATIENTS)
        n_control = sum(p["label"] == 0 for p in _SAMPLE_PATIENTS)
        log.info(
            f"Sample registry: {len(_SAMPLE_PATIENTS)} records "
            f"({n_stroke} stroke, {n_control} control)"
        )
    except Exception as exc:
        log.warning(f"Could not build sample registry: {exc}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _signal_preview(record_path: Path) -> dict:
    """
    Return the first PREVIEW_SECONDS of ECG and ABP as downsampled lists.
    Safe — never raises; returns empty lists on any failure.
    """
    try:
        # Two-pass: first to get fs, second to read exact sample count
        _, fs, _ = load_wfdb_record(record_path, sampfrom=0, sampto=1)
        n_preview = int(PREVIEW_SECONDS * fs)
        signals, fs, _ = load_wfdb_record(
            record_path, sampfrom=0, sampto=n_preview
        )

        step   = PREVIEW_DOWNSAMPLE
        eff_fs = fs / step

        def _to_list(arr: np.ndarray) -> list:
            v = arr[::step].astype(float)
            return [None if np.isnan(x) else round(float(x), 4) for x in v]

        def _ch(signals, *names):
            for name in names:
                v = signals.get(name)
                if v is not None:
                    return v
            return None

        ecg = _ch(signals, "ecg", "ECG", "II", "i")
        abp = _ch(signals, "abp", "ABP", "art", "ART")

        return {
            "ecg":        _to_list(ecg) if ecg is not None else [],
            "abp":        _to_list(abp) if abp is not None else [],
            "fs":         float(eff_fs),
            "duration_s": PREVIEW_SECONDS,
        }
    except Exception as exc:
        log.warning(f"Signal preview failed for {record_path}: {exc}")
        return {"ecg": [], "abp": [], "fs": 100.0, "duration_s": PREVIEW_SECONDS}


def _build_response(result: dict, preview: dict) -> tuple[dict, int]:
    """
    Merge predict_from_wfdb output with the signal preview into the
    wire format consumed by the frontend.
    """
    if result.get("error"):
        return {"error": result["error"]}, 500

    fc = result.get("feature_comparison", {})

    top_features = []
    for f in result.get("top5_shap_features", []):
        cmp = fc.get(f["feature"], {})
        top_features.append({
            "name":            f["display_name"],
            "feature":         f["feature"],
            "shap_value":      f["shap_value"],
            "direction":       f["direction"],
            "rank":            f["rank"],
            "patient_value":   cmp.get("patient_value"),
            "population_mean": cmp.get("pop_mean"),
            "ctrl_mean":       cmp.get("ctrl_mean"),
            "stroke_mean":     cmp.get("stroke_mean"),
            "z_score":         cmp.get("z_score"),
        })

    return {
        "prediction":         result["patient_prediction"],
        "probability":        result["patient_probability"],
        "confidence":         result["confidence"],
        "majority_vote":      result["majority_vote"],
        "n_windows":          result["n_windows"],
        "patient_id":         result["patient_id"],
        "window_predictions": result["window_predictions"],
        "top_features":       top_features,
        "feature_comparison": fc,
        "signal_preview":     preview,
        "error":              None,
    }, 200


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict_upload():
    """
    Accept .hea and .dat uploads, run inference, return JSON.

    Form fields: hea_file (required), dat_file (required), model (optional)
    """
    hea_file = request.files.get("hea_file")
    dat_file = request.files.get("dat_file")

    if not hea_file or not hea_file.filename:
        return jsonify({"error": "hea_file is required."}), 400
    if not dat_file or not dat_file.filename:
        return jsonify({"error": "dat_file is required."}), 400

    hea_name = Path(hea_file.filename)
    dat_name = Path(dat_file.filename)

    if hea_name.suffix.lower() != ".hea":
        return jsonify({"error": "hea_file must have a .hea extension."}), 400
    if dat_name.suffix.lower() != ".dat":
        return jsonify({"error": "dat_file must have a .dat extension."}), 400
    if hea_name.stem != dat_name.stem:
        return jsonify({
            "error": (
                f"File name mismatch: '{hea_name.stem}' vs '{dat_name.stem}'. "
                "Both files must share the same base name."
            )
        }), 400

    model_key = request.form.get("model", DEFAULT_MODEL)
    if model_key not in MODELS:
        model_key = DEFAULT_MODEL
    if not MODELS:
        return jsonify({"error": "No models are loaded. Check server logs."}), 503

    tmp_dir = tempfile.mkdtemp(prefix="stroke_clf_")
    try:
        hea_save = Path(tmp_dir) / hea_name.name
        dat_save = Path(tmp_dir) / dat_name.name
        hea_file.save(str(hea_save))
        dat_file.save(str(dat_save))

        record_path = Path(tmp_dir) / hea_name.stem
        model_path  = _MODEL_FILES[model_key]

        log.info(f"/api/predict  record={hea_name.stem}  model={model_key}")
        result  = predict_from_wfdb(record_path, model_path=model_path)
        preview = _signal_preview(record_path)

        resp, status = _build_response(result, preview)
        return jsonify(resp), status

    except Exception as exc:
        log.exception(f"Upload prediction failed: {exc}")
        return jsonify({"error": f"Prediction failed: {exc}"}), 500
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.route("/api/sample_patients", methods=["GET"])
def sample_patients():
    """Return the sample patient list (no record paths exposed)."""
    public = [
        {
            "patient_id": p["patient_id"],
            "group":      p["group"],
            "age":        p["age"],
            "gender":     p["gender"],
        }
        for p in _SAMPLE_PATIENTS
    ]
    return jsonify({"patients": public, "total": len(public)})


@app.route("/api/predict_sample", methods=["POST"])
def predict_sample():
    """
    Run prediction on a pre-loaded sample patient.

    Request JSON: { "patient_id": "S0064", "model": "random_forest" }
    """
    body = request.get_json(silent=True) or {}
    pid  = str(body.get("patient_id", "")).strip().upper()

    if not pid:
        return jsonify({"error": "patient_id is required."}), 400

    entry = next((p for p in _SAMPLE_PATIENTS if p["patient_id"] == pid), None)
    if entry is None:
        return jsonify({"error": f"Patient '{pid}' not in sample registry."}), 404

    model_key = str(body.get("model", DEFAULT_MODEL))
    if model_key not in MODELS:
        model_key = DEFAULT_MODEL

    record_path = Path(entry["record_path"])
    model_path  = _MODEL_FILES[model_key]

    log.info(f"/api/predict_sample  pid={pid}  model={model_key}")
    try:
        result  = predict_from_wfdb(record_path, model_path=model_path)
        preview = _signal_preview(record_path)

        resp, status = _build_response(result, preview)
        if status != 200:
            return jsonify(resp), status

        resp["ground_truth"] = entry["group"]
        resp["correct"]      = (resp["prediction"] == entry["group"])
        return jsonify(resp), 200

    except Exception as exc:
        log.exception(f"Sample prediction failed for {pid}: {exc}")
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@app.route("/api/models", methods=["GET"])
def list_models():
    """Return loaded models with CV metrics."""
    return jsonify({
        "models": [
            {
                "key":        k,
                "name":       {"random_forest": "Random Forest",
                              "xgboost": "XGBoost",
                              "logistic_regression": "Logistic Regression",
                              "svm": "SVM"}.get(k, k.replace("_", " ").title()),
                "loaded":     k in MODELS,
                "default":    k == DEFAULT_MODEL,
                "cv_metrics": _CV_METRICS.get(k, {}),
            }
            for k in _MODEL_FILES
        ]
    })


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def too_large(_):
    return jsonify({
        "error": "Upload too large. Maximum is 150 MB per request."
    }), 413


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Endpoint not found."}), 404


@app.errorhandler(500)
def server_error(exc):
    log.exception(exc)
    return jsonify({"error": "Internal server error."}), 500


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
_load_models()
_build_sample_registry()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info(f"Starting on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)