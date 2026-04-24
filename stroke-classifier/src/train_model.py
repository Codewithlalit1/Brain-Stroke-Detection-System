#!/usr/bin/env python3
"""
Train and evaluate stroke classifiers on CVES physiological features.

Design decisions
----------------
* Patient-level splits via StratifiedGroupKFold — windows from the same
  patient never span train and test, preventing data leakage.
* Imputation fitted on each training fold independently (no leakage).
* Patient-level evaluation — window probabilities averaged per patient
  before computing metrics; reported as the "real" performance.
* Four classifiers compared: LR, RF, XGBoost, SVM.
* Final models retrained on all data and saved as .pkl files.
"""

import logging
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix, roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import xgboost as xgb

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

_ROOT         = Path(__file__).resolve().parents[1]
PROCESSED_DIR = _ROOT / "data" / "processed"
MODELS_DIR    = _ROOT / "models"
FIG_DIR       = _ROOT / "reports" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

FEATURE_COLS = [
    "hrv_sdnn", "hrv_rmssd", "hrv_pnn50", "hrv_mean_hr",
    "hrv_lf_power", "hrv_hf_power", "hrv_lf_hf_ratio",
    "hrv_sd1", "hrv_sd2", "hrv_sample_entropy",
    "bp_mean_sbp", "bp_mean_dbp", "bp_pulse_pressure",
    "bp_sbp_std", "bp_dbp_std", "bp_map",
    "brs_sensitivity",
]

N_SPLITS     = 5
RANDOM_STATE = 42
NAN_ROW_THRESHOLD = 0.5   # drop row if >50% of features are NaN


# ===========================================================================
# Data loading and cleaning
# ===========================================================================

def load_features() -> pd.DataFrame:
    csv_path = PROCESSED_DIR / "features.csv"
    if not csv_path.exists():
        log.error(f"Features file not found: {csv_path}")
        log.error("Run  python src/feature_extractor.py  first.")
        sys.exit(1)

    df = pd.read_csv(csv_path)

    missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_cols:
        log.error(f"Missing feature columns: {missing_cols}")
        sys.exit(1)

    n_before = len(df)
    nan_frac = df[FEATURE_COLS].isna().mean(axis=1)
    df = df[nan_frac <= NAN_ROW_THRESHOLD].reset_index(drop=True)
    n_dropped = n_before - len(df)

    log.info(f"Loaded {len(df)} windows from {df['patient_id'].nunique()} patients "
             f"({n_dropped} rows dropped for >{NAN_ROW_THRESHOLD*100:.0f}% NaN)")
    log.info(
        f"Class balance — windows:   "
        f"control={(df['label']==0).sum()}  stroke={(df['label']==1).sum()}"
    )
    log.info(
        f"Class balance — patients:  "
        f"control={df[df['label']==0]['patient_id'].nunique()}  "
        f"stroke={df[df['label']==1]['patient_id'].nunique()}"
    )
    return df


# ===========================================================================
# Model definitions
# ===========================================================================

def make_models(spw: float) -> dict[str, Pipeline]:
    """
    Return one sklearn Pipeline per model.
    spw is the XGBoost scale_pos_weight; recomputed per fold from training labels.
    """
    return {
        "Logistic Regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale",  StandardScaler()),
            ("clf",    LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
                solver="lbfgs",
            )),
        ]),
        "Random Forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf",    RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "XGBoost": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf",    xgb.XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=spw,
                eval_metric="logloss",
                use_label_encoder=False,
                random_state=RANDOM_STATE,
                verbosity=0,
            )),
        ]),
        "SVM": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale",  StandardScaler()),
            ("clf",    SVC(
                kernel="rbf",
                class_weight="balanced",
                probability=True,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


# ===========================================================================
# Patient-level aggregation
# ===========================================================================

def patient_aggregate(
    patient_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average window probabilities per patient, then threshold."""
    uids = np.unique(patient_ids)
    true, prob, pred = [], [], []
    for pid in uids:
        mask = patient_ids == pid
        true.append(int(y_true[mask][0]))
        p = float(y_prob[mask].mean())
        prob.append(p)
        pred.append(int(p >= threshold))
    return np.array(true), np.array(prob), np.array(pred)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "auc":       roc_auc_score(y_true, y_prob),
    }


# ===========================================================================
# Cross-validation
# ===========================================================================

def run_cv(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    5-fold patient-level stratified CV across all four models.

    Returns
    -------
    cv_df    : DataFrame with one row per (model, fold)
    roc_data : dict model -> list of (fpr, tpr) arrays for ROC averaging
    """
    X      = df[FEATURE_COLS].values
    y      = df["label"].values
    groups = df["patient_id"].values

    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True,
                               random_state=RANDOM_STATE)

    rows: list[dict] = []
    # roc_data[model] = list of (fpr_arr, tpr_arr) from each fold
    roc_data: dict[str, list] = {m: [] for m in ["Logistic Regression",
                                                   "Random Forest",
                                                   "XGBoost", "SVM"]}
    # patient predictions pooled across folds for confusion matrix
    cm_data: dict[str, dict] = {m: {"true": [], "pred": []} for m in roc_data}

    log.info(f"\n{'='*60}")
    log.info(f"  {N_SPLITS}-fold patient-level cross-validation")
    log.info(f"{'='*60}")

    for fold, (tr_idx, te_idx) in enumerate(cv.split(X, y, groups), 1):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        g_te       = groups[te_idx]

        # Fold structure printout
        tr_pats = groups[tr_idx]
        te_pats = groups[te_idx]
        n_tr_ctrl   = len(set(tr_pats[y_tr == 0]))
        n_tr_stroke = len(set(tr_pats[y_tr == 1]))
        n_te_ctrl   = len(set(te_pats[y_te == 0]))
        n_te_stroke = len(set(te_pats[y_te == 1]))
        log.info(
            f"  Fold {fold}: "
            f"train={len(set(tr_pats))} patients "
            f"({n_tr_ctrl} ctrl, {n_tr_stroke} stroke), "
            f"test={len(set(te_pats))} patients "
            f"({n_te_ctrl} ctrl, {n_te_stroke} stroke)"
        )

        # XGBoost scale_pos_weight from this fold's training labels
        n_neg = (y_tr == 0).sum()
        n_pos = (y_tr == 1).sum()
        spw = float(n_neg) / float(n_pos) if n_pos > 0 else 1.0

        models = make_models(spw)

        for name, pipe in models.items():
            pipe.fit(X_tr, y_tr)
            prob_win = pipe.predict_proba(X_te)[:, 1]
            pred_win = (prob_win >= 0.5).astype(int)

            # Window-level metrics
            win_m = compute_metrics(y_te, prob_win, pred_win)

            # Patient-level metrics
            pt_true, pt_prob, pt_pred = patient_aggregate(g_te, y_te, prob_win)
            pt_m = compute_metrics(pt_true, pt_prob, pt_pred)

            # Store ROC curve data (interpolated to common FPR grid)
            fpr, tpr, _ = roc_curve(pt_true, pt_prob)
            roc_data[name].append((fpr, tpr))

            # Pool patient predictions for confusion matrix
            cm_data[name]["true"].extend(pt_true.tolist())
            cm_data[name]["pred"].extend(pt_pred.tolist())

            rows.append({
                "model": name, "fold": fold,
                "win_accuracy":  win_m["accuracy"],
                "win_precision": win_m["precision"],
                "win_recall":    win_m["recall"],
                "win_f1":        win_m["f1"],
                "win_auc":       win_m["auc"],
                "pt_accuracy":   pt_m["accuracy"],
                "pt_precision":  pt_m["precision"],
                "pt_recall":     pt_m["recall"],
                "pt_f1":         pt_m["f1"],
                "pt_auc":        pt_m["auc"],
            })

    cv_df = pd.DataFrame(rows)
    return cv_df, roc_data, cm_data


# ===========================================================================
# Summary table
# ===========================================================================

def build_summary(cv_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in cv_df.columns if c not in ("model", "fold")]
    summary_rows = []
    for model, grp in cv_df.groupby("model"):
        row = {"model": model}
        for col in metric_cols:
            row[f"{col}_mean"] = grp[col].mean()
            row[f"{col}_std"]  = grp[col].std()
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


# ===========================================================================
# ROC curve plot (mean +/- std band across folds)
# ===========================================================================

MODEL_COLORS = {
    "Logistic Regression": "#4C72B0",
    "Random Forest":       "#55A868",
    "XGBoost":             "#DD8452",
    "SVM":                 "#C44E52",
}

def plot_roc_curves(roc_data: dict, summary: pd.DataFrame) -> None:
    mean_fpr = np.linspace(0, 1, 200)
    fig, ax  = plt.subplots(figsize=(7, 6))

    for name, curves in roc_data.items():
        tprs = []
        for fpr, tpr in curves:
            tprs.append(np.interp(mean_fpr, fpr, tpr))
            tprs[-1][0] = 0.0

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs, axis=0)

        row = summary[summary["model"] == name].iloc[0]
        auc_mean = row["pt_auc_mean"]
        auc_std  = row["pt_auc_std"]
        color = MODEL_COLORS[name]

        ax.plot(mean_fpr, mean_tpr, color=color, lw=2,
                label=f"{name}  (AUC={auc_mean:.3f} ± {auc_std:.3f})")
        ax.fill_between(mean_fpr,
                        mean_tpr - std_tpr,
                        mean_tpr + std_tpr,
                        color=color, alpha=0.15)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Patient-level ROC Curves (5-fold CV, mean ± std)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = FIG_DIR / "roc_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  ROC curve saved -> {out}")


# ===========================================================================
# Confusion matrix plot (patient-level, pooled across folds)
# ===========================================================================

def plot_confusion_matrices(cm_data: dict) -> None:
    model_names = list(cm_data.keys())
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    axes = axes.flatten()

    for ax, name in zip(axes, model_names):
        true = np.array(cm_data[name]["true"])
        pred = np.array(cm_data[name]["pred"])
        cm   = confusion_matrix(true, pred)

        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted label", fontsize=10)
        ax.set_ylabel("True label", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Control", "Stroke"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Control", "Stroke"])

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}",
                        ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > thresh else "black")

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Patient-level Confusion Matrices (pooled 5-fold CV)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "confusion_matrices.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Confusion matrices saved -> {out}")


# ===========================================================================
# Final models — retrain on all data
# ===========================================================================

def train_final_models(df: pd.DataFrame) -> dict[str, Pipeline]:
    log.info(f"\n{'='*60}")
    log.info("  Retraining final models on all data")
    log.info(f"{'='*60}")

    X = df[FEATURE_COLS].values
    y = df["label"].values

    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    spw = float(n_neg) / float(n_pos) if n_pos > 0 else 1.0
    log.info(f"  scale_pos_weight (XGB) = {spw:.4f}  "
             f"(n_control={n_neg}  n_stroke={n_pos})")

    models = make_models(spw)
    file_names = {
        "Logistic Regression": "logistic_regression.pkl",
        "Random Forest":       "random_forest.pkl",
        "XGBoost":             "xgboost.pkl",
        "SVM":                 "svm.pkl",
    }

    for name, pipe in models.items():
        pipe.fit(X, y)
        out = MODELS_DIR / file_names[name]
        joblib.dump(pipe, out)
        log.info(f"  Saved {out.name}")

    return models


# ===========================================================================
# Final comparison table
# ===========================================================================

def print_comparison(summary: pd.DataFrame) -> str:
    header = (
        f"\n{'='*65}\n"
        f"  PATIENT-LEVEL 5-FOLD CROSS-VALIDATION RESULTS\n"
        f"{'='*65}\n"
        f"  {'Model':<22} {'Accuracy':>14} {'F1':>14} {'AUC-ROC':>14}\n"
        f"  {'-'*62}"
    )
    print(header)

    for _, row in summary.iterrows():
        acc = f"{row['pt_accuracy_mean']:.2f} +/- {row['pt_accuracy_std']:.2f}"
        f1  = f"{row['pt_f1_mean']:.2f} +/- {row['pt_f1_std']:.2f}"
        auc = f"{row['pt_auc_mean']:.2f} +/- {row['pt_auc_std']:.2f}"
        print(f"  {row['model']:<22} {acc:>14} {f1:>14} {auc:>14}")

    print(f"  {'='*62}")

    best_idx  = summary["pt_f1_mean"].idxmax()
    best_row  = summary.loc[best_idx]
    best_name = best_row["model"]
    print(f"\n  Best model by patient-level F1: {best_name} "
          f"(F1={best_row['pt_f1_mean']:.3f})")
    print(f"  -> This model will be used as the web app default.\n")
    return best_name


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    df = load_features()

    # Cross-validation
    cv_df, roc_data, cm_data = run_cv(df)

    # Save per-fold results
    cv_out = MODELS_DIR / "cv_results.csv"
    cv_df.to_csv(cv_out, index=False)
    log.info(f"\n  CV results saved -> {cv_out}")

    # Build and save summary
    summary = build_summary(cv_df)
    sum_out = MODELS_DIR / "summary.csv"
    summary.to_csv(sum_out, index=False)
    log.info(f"  Summary saved    -> {sum_out}")

    # Plots
    log.info("\n  Generating plots ...")
    plot_roc_curves(roc_data, summary)
    plot_confusion_matrices(cm_data)

    # Final comparison table
    best_model = print_comparison(summary)

    # Retrain on all data
    train_final_models(df)

    log.info(f"\n{'='*60}")
    log.info("  Done.")
    log.info(f"{'='*60}")