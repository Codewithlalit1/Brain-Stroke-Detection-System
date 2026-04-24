#!/usr/bin/env python3
"""
Exploratory analysis of extracted physiological features.

Produces five outputs saved to reports/figures/:
  1. summary_stats.csv      — mean / std / median per class
  2. boxplots.png           — one panel per feature, stroke vs control
  3. correlation_heatmap.png — Pearson correlation matrix
  4. ttest_results.csv      — t-test p-values ranked most → least significant
  5. pca_scatter.png        — 2-D PCA coloured by class

Run from the project root:
    python notebooks/01_explore_features.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT      = Path(__file__).resolve().parents[1]
FEAT_CSV  = ROOT / "data" / "processed" / "features.csv"
FIG_DIR   = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi":      150,
    "font.size":       10,
    "axes.titlesize":  11,
    "axes.labelsize":  10,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
})

CLASS_COLORS  = {0: "#4C72B0", 1: "#DD8452"}   # blue=control, orange=stroke
CLASS_LABELS  = {0: "Control", 1: "Stroke"}
ALPHA         = 0.80

FEATURE_COLS = [
    "hrv_sdnn", "hrv_rmssd", "hrv_pnn50", "hrv_mean_hr",
    "hrv_lf_power", "hrv_hf_power", "hrv_lf_hf_ratio",
    "hrv_sd1", "hrv_sd2", "hrv_sample_entropy",
    "bp_mean_sbp", "bp_mean_dbp", "bp_pulse_pressure",
    "bp_sbp_std", "bp_dbp_std", "bp_map",
    "brs_sensitivity",
]

# Nicer display names for axis labels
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


# ===========================================================================
# Load
# ===========================================================================

def load() -> pd.DataFrame:
    if not FEAT_CSV.exists():
        raise FileNotFoundError(
            f"{FEAT_CSV} not found.\n"
            "Run  python src/feature_extractor.py  first."
        )
    df = pd.read_csv(FEAT_CSV)
    print(f"Loaded {len(df)} windows from {df['patient_id'].nunique()} patients")
    print(f"  Control windows : {(df['label']==0).sum()}  "
          f"({df[df['label']==0]['patient_id'].nunique()} patients)")
    print(f"  Stroke  windows : {(df['label']==1).sum()}  "
          f"({df[df['label']==1]['patient_id'].nunique()} patients)")
    return df


# ===========================================================================
# 1. Summary statistics
# ===========================================================================

def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[1] Summary statistics")

    agg = (
        df.groupby("label")[FEATURE_COLS]
        .agg(["mean", "std", "median"])
    )
    # Flatten multi-level columns → feature_mean, feature_std, …
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.index   = agg.index.map(CLASS_LABELS)
    agg = agg.T                              # features as rows, classes as cols

    out = FIG_DIR / "summary_stats.csv"
    agg.to_csv(out)
    print(f"  Saved {out}")

    # Print a compact view
    ctrl_mean  = df[df["label"]==0][FEATURE_COLS].mean()
    stk_mean   = df[df["label"]==1][FEATURE_COLS].mean()
    ctrl_std   = df[df["label"]==0][FEATURE_COLS].std()
    stk_std    = df[df["label"]==1][FEATURE_COLS].std()

    print(f"\n  {'Feature':<25} {'Control mean±std':>20} {'Stroke mean±std':>20}")
    print(f"  {'-'*67}")
    for f in FEATURE_COLS:
        print(f"  {f:<25} "
              f"{ctrl_mean[f]:>8.2f} ± {ctrl_std[f]:<8.2f} "
              f"{stk_mean[f]:>8.2f} ± {stk_std[f]:<8.2f}")
    return agg


# ===========================================================================
# 2. Box plots
# ===========================================================================

def boxplots(df: pd.DataFrame) -> None:
    print("\n[2] Box plots")

    n_feat = len(FEATURE_COLS)
    ncols  = 3
    nrows  = (n_feat + ncols - 1) // ncols      # ceiling division

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(5 * ncols, 3.5 * nrows))
    axes = axes.flatten()

    for i, feat in enumerate(FEATURE_COLS):
        ax = axes[i]
        groups = [
            df[df["label"] == lbl][feat].dropna().values
            for lbl in [0, 1]
        ]
        bp = ax.boxplot(
            groups,
            patch_artist=True,
            medianprops=dict(color="black", linewidth=1.5),
            whiskerprops=dict(linewidth=1.2),
            capprops=dict(linewidth=1.2),
            flierprops=dict(marker="o", markersize=3, alpha=0.4),
            widths=0.5,
        )
        for patch, lbl in zip(bp["boxes"], [0, 1]):
            patch.set_facecolor(CLASS_COLORS[lbl])
            patch.set_alpha(ALPHA)

        ax.set_title(DISPLAY.get(feat, feat))
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Control", "Stroke"])
        ax.set_ylabel("")

    # Hide unused panels
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    # Shared legend
    handles = [
        mpatches.Patch(color=CLASS_COLORS[lbl], alpha=ALPHA, label=CLASS_LABELS[lbl])
        for lbl in [0, 1]
    ]
    fig.legend(handles=handles, loc="lower right",
               fontsize=11, frameon=True)

    fig.suptitle("Feature distributions: Control vs Stroke",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "boxplots.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ===========================================================================
# 3. Correlation heatmap
# ===========================================================================

def correlation_heatmap(df: pd.DataFrame) -> None:
    print("\n[3] Correlation heatmap")

    corr = df[FEATURE_COLS].corr()

    # Rename columns/index for readability
    short = {f: DISPLAY.get(f, f) for f in FEATURE_COLS}
    corr  = corr.rename(index=short, columns=short)

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # upper triangle only

    sns.heatmap(
        corr,
        mask=mask,
        annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.4,
        annot_kws={"size": 7},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Pearson)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0,  fontsize=8)

    plt.tight_layout()
    out = FIG_DIR / "correlation_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ===========================================================================
# 4. T-tests
# ===========================================================================

def ttests(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[4] Two-sample t-tests (stroke vs control)")

    ctrl = df[df["label"] == 0]
    stk  = df[df["label"] == 1]

    rows = []
    for feat in FEATURE_COLS:
        a = ctrl[feat].dropna().values
        b = stk[feat].dropna().values
        t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)  # Welch
        cohen_d = (b.mean() - a.mean()) / np.sqrt(
            ((len(a)-1)*a.std()**2 + (len(b)-1)*b.std()**2) / (len(a)+len(b)-2)
        )
        rows.append({
            "feature":       feat,
            "ctrl_mean":     a.mean(),
            "stroke_mean":   b.mean(),
            "delta":         b.mean() - a.mean(),
            "cohen_d":       cohen_d,
            "t_stat":        t_stat,
            "p_value":       p_val,
            "significant":   p_val < 0.05,
        })

    results = (
        pd.DataFrame(rows)
        .sort_values("p_value")
        .reset_index(drop=True)
    )

    out = FIG_DIR / "ttest_results.csv"
    results.to_csv(out, index=False)
    print(f"  Saved {out}\n")

    # Print ranked table
    sig_marker = lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    print(f"  {'Rank':<5} {'Feature':<25} {'Ctrl mean':>10} {'Stroke mean':>12} "
          f"{'d':>7} {'p-value':>12}  sig")
    print(f"  {'-'*80}")
    for rank, row in results.iterrows():
        print(
            f"  {rank+1:<5} {row['feature']:<25} "
            f"{row['ctrl_mean']:>10.3f} {row['stroke_mean']:>12.3f} "
            f"{row['cohen_d']:>7.3f} {row['p_value']:>12.4e}  "
            f"{sig_marker(row['p_value'])}"
        )

    return results


# ===========================================================================
# 5. PCA scatter
# ===========================================================================

def pca_scatter(df: pd.DataFrame) -> None:
    print("\n[5] PCA 2-D scatter")

    X = df[FEATURE_COLS].values
    y = df["label"].values

    # Impute then scale before PCA
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)

    pca    = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    var    = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(8, 6))

    for lbl in [0, 1]:
        mask = y == lbl
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=CLASS_COLORS[lbl], label=CLASS_LABELS[lbl],
            alpha=0.55, s=30, edgecolors="none",
        )

    # Draw convex-hull ellipses (1-std covariance ellipse per class)
    from matplotlib.patches import Ellipse
    import matplotlib.transforms as transforms

    def _cov_ellipse(ax, data, color, n_std=1.5):
        cov  = np.cov(data.T)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        w, h  = 2 * n_std * np.sqrt(vals)
        ell   = Ellipse(
            xy=data.mean(axis=0), width=w, height=h, angle=angle,
            edgecolor=color, facecolor=color, alpha=0.10, linewidth=1.5,
        )
        ax.add_patch(ell)

    for lbl in [0, 1]:
        _cov_ellipse(ax, coords[y == lbl], CLASS_COLORS[lbl])

    ax.set_xlabel(f"PC 1  ({var[0]:.1f}% variance)")
    ax.set_ylabel(f"PC 2  ({var[1]:.1f}% variance)")
    ax.set_title("PCA of physiological features (window-level)",
                 fontweight="bold")
    ax.legend(fontsize=11, frameon=True)

    # Annotate feature loadings (top 5 contributors to PC1)
    loadings  = pca.components_.T
    top5_idx  = np.argsort(np.abs(loadings[:, 0]))[::-1][:5]
    scale     = 0.35 * np.abs(coords).max()
    for i in top5_idx:
        ax.annotate(
            DISPLAY.get(FEATURE_COLS[i], FEATURE_COLS[i]),
            xy=(loadings[i, 0] * scale, loadings[i, 1] * scale),
            fontsize=7, color="dimgray",
            ha="center",
            arrowprops=dict(arrowstyle="-", color="lightgray", lw=0.8),
            xytext=(loadings[i, 0] * scale * 1.25,
                    loadings[i, 1] * scale * 1.25),
        )

    plt.tight_layout()
    out = FIG_DIR / "pca_scatter.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")

    # Log variance explained
    total = pca.explained_variance_ratio_.sum() * 100
    print(f"  PC1={var[0]:.1f}%  PC2={var[1]:.1f}%  "
          f"total={total:.1f}% (2 components)")

    # Top PC1 loadings
    print(f"\n  Top PC1 feature loadings:")
    for i in top5_idx:
        print(f"    {FEATURE_COLS[i]:<25}  loading={loadings[i,0]:+.3f}")


# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Feature Exploration — CVES Dataset")
    print("=" * 60)

    df = load()

    summary_stats(df)
    boxplots(df)
    correlation_heatmap(df)
    ttest_results = ttests(df)
    pca_scatter(df)

    print(f"\n{'='*60}")
    print(f"  All outputs saved to: {FIG_DIR}")
    print(f"{'='*60}")

    # Final highlight: features significant after Bonferroni correction
    alpha_bonf = 0.05 / len(FEATURE_COLS)
    bonf_sig   = ttest_results[ttest_results["p_value"] < alpha_bonf]
    print(f"\n  Bonferroni-corrected threshold: p < {alpha_bonf:.4f}")
    print(f"  Features surviving correction ({len(bonf_sig)}/{len(FEATURE_COLS)}):")
    for _, row in bonf_sig.iterrows():
        direction = "lower in stroke" if row["delta"] < 0 else "higher in stroke"
        print(f"    {row['feature']:<25}  p={row['p_value']:.2e}  "
              f"d={row['cohen_d']:+.2f}  ({direction})")