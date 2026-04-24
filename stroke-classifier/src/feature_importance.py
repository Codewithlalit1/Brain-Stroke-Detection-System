#!/usr/bin/env python3
"""
Feature importance analysis for the trained stroke classifiers.

Three complementary views:
  1. Built-in importance   — MDI (RF) / gain (XGB); fast but biased toward
                             high-cardinality features.
  2. Permutation importance — shuffle each feature, measure AUC drop; more
                             reliable, model-agnostic.
  3. SHAP values           — TreeExplainer; directional (which features push
                             toward stroke vs control) and locally exact.

Outputs saved to reports/figures/:
  feature_importance_builtin.png
  feature_importance_permutation.png
  shap_global_bar.png         — mean |SHAP| per feature (bar chart)
  shap_global_beeswarm.png    — value + direction for every window
  shap_local_control.png      — waterfall for a high-confidence control window
  shap_local_stroke.png       — waterfall for a high-confidence stroke window
  shap_local_uncertain.png    — waterfall for the most uncertain window
"""

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

_ROOT         = Path(__file__).resolve().parents[1]
MODELS_DIR    = _ROOT / "models"
PROCESSED_DIR = _ROOT / "data" / "processed"
FIG_DIR       = _ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "hrv_sdnn", "hrv_rmssd", "hrv_pnn50", "hrv_mean_hr",
    "hrv_lf_power", "hrv_hf_power", "hrv_lf_hf_ratio",
    "hrv_sd1", "hrv_sd2", "hrv_sample_entropy",
    "bp_mean_sbp", "bp_mean_dbp", "bp_pulse_pressure",
    "bp_sbp_std", "bp_dbp_std", "bp_map",
    "brs_sensitivity",
]

DISPLAY = {
    "hrv_sdnn":           "SDNN (ms)",
    "hrv_rmssd":          "RMSSD (ms)",
    "hrv_pnn50":          "pNN50 (%)",
    "hrv_mean_hr":        "Mean HR (bpm)",
    "hrv_lf_power":       "LF Power (ms²)",
    "hrv_hf_power":       "HF Power (ms²)",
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

DISPLAY_NAMES = [DISPLAY[f] for f in FEATURE_COLS]

MODEL_COLORS = {"Random Forest": "#55A868", "XGBoost": "#DD8452"}


# ===========================================================================
# Load
# ===========================================================================

def load_data() -> tuple[np.ndarray, np.ndarray]:
    csv = PROCESSED_DIR / "features.csv"
    if not csv.exists():
        print(f"ERROR: {csv} not found. Run src/feature_extractor.py first.")
        sys.exit(1)
    df = pd.read_csv(csv)
    X = df[FEATURE_COLS].values
    y = df["label"].values
    print(f"Data: {len(df)} windows, {df['patient_id'].nunique()} patients")
    return X, y


def load_models() -> dict:
    names = {
        "Random Forest": "random_forest.pkl",
        "XGBoost":       "xgboost.pkl",
    }
    pipes = {}
    for name, fname in names.items():
        path = MODELS_DIR / fname
        if not path.exists():
            print(f"ERROR: {path} not found. Run src/train_model.py first.")
            sys.exit(1)
        pipes[name] = joblib.load(path)
        print(f"Loaded {name} from {fname}")
    return pipes


def get_transformed_X(pipe, X_raw: np.ndarray) -> np.ndarray:
    """Apply all pipeline steps except the final classifier."""
    return pipe[:-1].transform(X_raw)


# ===========================================================================
# 1. Built-in feature importance
# ===========================================================================

def plot_builtin_importance(pipes: dict, X_raw: np.ndarray) -> dict[str, np.ndarray]:
    print("\n[1] Built-in feature importance")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    all_importances = {}

    for ax, (name, pipe) in zip(axes, pipes.items()):
        clf        = pipe.named_steps["clf"]
        importance = clf.feature_importances_
        all_importances[name] = importance

        order = np.argsort(importance)
        labels = [DISPLAY_NAMES[i] for i in order]

        bars = ax.barh(range(len(FEATURE_COLS)), importance[order],
                       color=MODEL_COLORS[name], alpha=0.85, edgecolor="white")
        ax.set_yticks(range(len(FEATURE_COLS)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Feature Importance", fontsize=10)
        ax.set_title(f"{name}\n(built-in importance)", fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Annotate top bar
        top_i = importance.argmax()
        ax.text(importance[order[-1]] + 0.002, len(FEATURE_COLS) - 1,
                f"{importance[order[-1]]:.3f}", va="center", fontsize=8)

    fig.suptitle("Built-in Feature Importance (RF: MDI  |  XGB: gain)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "feature_importance_builtin.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")
    return all_importances


# ===========================================================================
# 2. Permutation importance
# ===========================================================================

def plot_permutation_importance(pipes: dict,
                                X_raw: np.ndarray,
                                y: np.ndarray) -> dict[str, np.ndarray]:
    print("\n[2] Permutation importance (n_repeats=20, scoring=roc_auc)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    all_perm = {}

    for ax, (name, pipe) in zip(axes, pipes.items()):
        print(f"  Computing for {name} ...")
        result = permutation_importance(
            pipe, X_raw, y,
            scoring="roc_auc",
            n_repeats=20,
            random_state=42,
            n_jobs=-1,
        )

        means = result.importances_mean
        stds  = result.importances_std
        all_perm[name] = means

        order  = np.argsort(means)
        labels = [DISPLAY_NAMES[i] for i in order]
        y_pos  = np.arange(len(FEATURE_COLS))

        ax.barh(y_pos, means[order], xerr=stds[order],
                color=MODEL_COLORS[name], alpha=0.85,
                edgecolor="white", error_kw=dict(lw=1.2, capsize=3))
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Mean AUC drop when feature shuffled", fontsize=10)
        ax.set_title(f"{name}\n(permutation importance, train set)",
                     fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Permutation Feature Importance (error bars = ±1 std across 20 shuffles)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "feature_importance_permutation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")
    return all_perm


# ===========================================================================
# SHAP helpers
# ===========================================================================

def _get_shap_values(
    pipe, X_transformed: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    Returns (shap_values_pos_class, base_value_pos_class).
    Handles both RF (list output) and XGBoost (single array output).
    SHAP 0.4x–0.5x may return expected_value as scalar, 0-d array, or 1-d
    array depending on the model and version — np.squeeze normalises all cases.
    """
    clf       = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(clf)
    sv        = explainer.shap_values(X_transformed)
    ev        = np.atleast_1d(np.squeeze(explainer.expected_value))

    # SHAP API differs by version and model type:
    #   RF  (old SHAP)  → list of 2 arrays, shape (n, p) each
    #   RF  (SHAP 0.41+)→ ndarray shape (n, p, n_classes)
    #   XGB binary      → ndarray shape (n, p)
    if isinstance(sv, list):
        sv_pos   = sv[1]
        base_val = float(ev[1])
    elif sv.ndim == 3:
        # New RF format: take the positive-class slice
        sv_pos   = sv[:, :, 1]
        base_val = float(ev[1]) if len(ev) > 1 else float(ev[0])
    else:
        # XGBoost binary: single 2-D array already for positive class
        sv_pos   = sv
        base_val = float(ev[0]) if len(ev) == 1 else float(ev[1])

    return sv_pos, base_val


# ===========================================================================
# 3a. SHAP global bar plot
# ===========================================================================

def plot_shap_global_bar(pipes: dict, X_raw: np.ndarray) -> dict[str, np.ndarray]:
    print("\n[3a] SHAP global bar plot")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    all_shap = {}

    for ax, (name, pipe) in zip(axes, pipes.items()):
        print(f"  Computing SHAP for {name} ...")
        X_tr = get_transformed_X(pipe, X_raw)
        sv, _ = _get_shap_values(pipe, X_tr)

        mean_abs = np.abs(sv).mean(axis=0)
        all_shap[name] = sv
        order  = np.argsort(mean_abs)
        labels = [DISPLAY_NAMES[i] for i in order]

        ax.barh(range(len(FEATURE_COLS)), mean_abs[order],
                color=MODEL_COLORS[name], alpha=0.85, edgecolor="white")
        ax.set_yticks(range(len(FEATURE_COLS)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Mean |SHAP value|", fontsize=10)
        ax.set_title(f"{name}\n(global SHAP importance)", fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("SHAP Feature Importance — Mean |SHAP value| across all windows",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "shap_global_bar.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")
    return all_shap


# ===========================================================================
# 3b. SHAP global beeswarm
# ===========================================================================

def plot_shap_beeswarm(pipes: dict, X_raw: np.ndarray) -> None:
    print("\n[3b] SHAP beeswarm plots")

    for name, pipe in pipes.items():
        X_tr = get_transformed_X(pipe, X_raw)
        sv, _ = _get_shap_values(pipe, X_tr)

        plt.figure(figsize=(9, 6))
        shap.summary_plot(
            sv, X_tr,
            feature_names=DISPLAY_NAMES,
            show=False,
            plot_type="dot",
            plot_size=None,
            max_display=17,
        )
        plt.title(f"{name} — SHAP Beeswarm\n"
                  f"(red = high feature value, blue = low; right = toward stroke)",
                  fontsize=11, fontweight="bold")
        plt.tight_layout()
        slug = name.lower().replace(" ", "_")
        out  = FIG_DIR / f"shap_global_beeswarm_{slug}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved {out}")


# ===========================================================================
# 3c. SHAP local waterfall plots
# ===========================================================================

def plot_shap_local(pipes: dict, X_raw: np.ndarray, y: np.ndarray) -> None:
    print("\n[3c] SHAP local waterfall plots (3 representative windows)")

    # Use Random Forest for local explanations (highest F1)
    name = "Random Forest"
    pipe = pipes[name]
    X_tr = get_transformed_X(pipe, X_raw)
    sv, base_val = _get_shap_values(pipe, X_tr)

    proba = pipe.predict_proba(X_raw)[:, 1]

    # Pick 3 representative windows
    ctrl_windows   = np.where(y == 0)[0]
    stroke_windows = np.where(y == 1)[0]

    idx_ctrl     = ctrl_windows[proba[ctrl_windows].argmin()]     # most confident control
    idx_stroke   = stroke_windows[proba[stroke_windows].argmax()] # most confident stroke
    idx_uncertain = np.argmin(np.abs(proba - 0.5))                # most uncertain

    cases = [
        (idx_ctrl,      f"High-Confidence Control  (p={proba[idx_ctrl]:.2f})",
         "shap_local_control.png"),
        (idx_stroke,    f"High-Confidence Stroke   (p={proba[idx_stroke]:.2f})",
         "shap_local_stroke.png"),
        (idx_uncertain, f"Most Uncertain Window    (p={proba[idx_uncertain]:.2f})",
         "shap_local_uncertain.png"),
    ]

    for idx, title, fname in cases:
        explanation = shap.Explanation(
            values      = sv[idx],
            base_values = base_val,
            data        = X_tr[idx],
            feature_names = DISPLAY_NAMES,
        )
        shap.plots.waterfall(explanation, max_display=12, show=False)
        fig = plt.gcf()
        fig.suptitle(f"Random Forest — Local SHAP\n{title}",
                     fontsize=10, fontweight="bold", y=1.01)
        out = FIG_DIR / fname
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out}  [{title.strip()}]")


# ===========================================================================
# Top-5 interpretation
# ===========================================================================

INTERPRETATIONS = {
    "hrv_mean_hr": (
        "Mean HR (higher in stroke)",
        "Elevated resting heart rate reflects reduced parasympathetic "
        "withdrawal; stroke disrupts vagal outflow from the brainstem."
    ),
    "hrv_sd2": (
        "SD2 (lower in stroke)",
        "Long-term beat-to-beat variability is suppressed; indicates "
        "impaired sympathovagal balance from autonomic neuropathy post-infarction."
    ),
    "hrv_sdnn": (
        "SDNN (lower in stroke)",
        "Overall HRV reduction is a robust marker of autonomic dysfunction; "
        "ischemic damage diminishes the central autonomic network output."
    ),
    "brs_sensitivity": (
        "BRS (lower in stroke)",
        "Reduced baroreflex gain means blood-pressure fluctuations are not "
        "corrected as quickly; consistent with impaired nucleus tractus solitarius function."
    ),
    "bp_map": (
        "MAP (higher in stroke)",
        "Elevated mean arterial pressure is both a risk factor for stroke "
        "and a compensatory response to cerebral ischaemia (Cushing reflex)."
    ),
    "bp_mean_dbp": (
        "Mean DBP (higher in stroke)",
        "Diastolic hypertension increases cardiac afterload; chronically "
        "elevated DBP is strongly associated with small-vessel ischaemic disease."
    ),
    "hrv_sd1": (
        "SD1 (lower in stroke)",
        "Short-term HRV (Poincaré SD1) tracks parasympathetic tone; "
        "post-stroke vagal withdrawal reduces beat-to-beat randomness."
    ),
    "hrv_rmssd": (
        "RMSSD (lower in stroke)",
        "RMSSD is a pure vagal index; lower values confirm parasympathetic "
        "impairment independent of sympathetic activity."
    ),
    "hrv_pnn50": (
        "pNN50 (lower in stroke)",
        "The proportion of successive NN-interval differences >50 ms drops "
        "sharply when vagal modulation is lost; mirrors RMSSD findings."
    ),
    "bp_mean_sbp": (
        "Mean SBP (higher in stroke)",
        "Systolic hypertension accelerates atherosclerosis and increases the "
        "risk of haemorrhagic transformation in ischaemic lesions."
    ),
    "bp_sbp_std": (
        "SBP Std (higher in stroke)",
        "Increased beat-to-beat SBP variability indicates impaired vascular "
        "buffering; linked to lacunar infarcts and white-matter lesion burden."
    ),
}


def print_top5(builtin: dict, perm: dict, shap_vals: dict) -> None:
    print(f"\n{'='*65}")
    print("  TOP-5 MOST IMPORTANT FEATURES — CONSENSUS RANKING")
    print(f"{'='*65}")

    # Average normalised ranks across all three methods and both models
    scores: dict[str, float] = {}
    n = len(FEATURE_COLS)

    for imp_dict in (builtin, perm, shap_vals):
        for name, vals in imp_dict.items():
            if isinstance(vals, np.ndarray) and vals.ndim == 2:
                vals = np.abs(vals).mean(axis=0)  # SHAP: collapse windows
            ranks = np.argsort(np.argsort(vals))  # rank (0 = worst)
            for i, feat in enumerate(FEATURE_COLS):
                scores[feat] = scores.get(feat, 0.0) + ranks[i] / (n - 1)

    top5 = sorted(scores, key=scores.get, reverse=True)[:5]  # type: ignore[arg-type]

    for rank, feat in enumerate(top5, 1):
        label, detail = INTERPRETATIONS.get(
            feat,
            (DISPLAY.get(feat, feat), "No interpretation available."),
        )
        print(f"\n  {rank}. {label}")
        print(f"     {detail}")

    print(f"\n{'='*65}\n")


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("  Feature Importance Analysis")
    print("=" * 65)

    X_raw, y = load_data()
    pipes     = load_models()

    # 1. Built-in
    builtin_imp = plot_builtin_importance(pipes, X_raw)

    # 2. Permutation
    perm_imp = plot_permutation_importance(pipes, X_raw, y)

    # 3. SHAP
    shap_vals = plot_shap_global_bar(pipes, X_raw)
    plot_shap_beeswarm(pipes, X_raw)
    plot_shap_local(pipes, X_raw, y)

    # Summary
    print_top5(builtin_imp, perm_imp, shap_vals)

    print(f"All outputs saved to: {FIG_DIR}")