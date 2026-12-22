# -*- coding: utf-8 -*-
"""
Confidence-band representation of multi-threshold lesion counts and validation-induced
optimism in diabetic retinopathy sign classification (Diabetic Retinopathy Debrecen)
===========================================================================

Data : UCI Diabetic Retinopathy Debrecen (Messidor features), ARFF file
Run  : python dr_analysis.py
       (optional)  python dr_analysis.py --data <file.arff> --out <folder>

REQUIRED PACKAGES (Python >= 3.10)
----------------------------------
    pip install numpy pandas scipy scikit-learn xgboost lightgbm shap matplotlib joblib

Pipeline (all steps run automatically, no user interaction):
    1. Load ARFF  -> data checks (shape, missing, duplicates, class balance, dtypes)
    2. 5-fold stratified CV (identical folds for every model)
       RF, SVM, XGBoost, LightGBM  x  {all features, RFE-selected features}
       Imputation (only if needed), scaling and RFE are fitted INSIDE each
       training fold via sklearn Pipeline -> no data leakage.
    3. Best model chosen by mean rank of ROC-AUC, F1, sensitivity, specificity
    4. Confusion matrix, ROC curves, classification report
    5. SHAP explanation of the best model (train/test = CV fold 1)
    6. All tables (CSV), figures (PNG, 300 DPI), model (PKL) and summary (TXT)
"""

import argparse
import importlib.util
import re
import sys
import warnings
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. CONFIGURATION
# ---------------------------------------------------------------------------
DATA_PATH = Path(r"C:\diabetic\messidor_features.arff")
OUT_DIR = Path(r"C:\diabetic\DR_Results")

RANDOM_STATE = 42
N_SPLITS = 5            # outer stratified CV
RFE_INNER_SPLITS = 5    # inner CV used by RFECV to choose the number of features
RFE_MIN_FEATURES = 3
DPI = 300

# ---------------------------------------------------------------------------
# 1. DEPENDENCY CHECK
# ---------------------------------------------------------------------------
REQUIRED = {
    "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
    "sklearn": "scikit-learn", "xgboost": "xgboost", "lightgbm": "lightgbm",
    "shap": "shap", "matplotlib": "matplotlib", "joblib": "joblib",
}
_missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if _missing:
    print("Missing packages: " + ", ".join(_missing))
    print("Install with:\n    pip install " + " ".join(_missing))
    sys.exit(1)

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_selection import RFECV  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

warnings.filterwarnings("ignore", message=".*feature names.*")
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.labelsize": 10, "legend.fontsize": 8.5, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": DPI, "figure.dpi": 100,
})
MODEL_COLORS = {"Random Forest": "#2a6f97", "SVM": "#e07a1f",
                "XGBoost": "#3a8c4a", "LightGBM": "#9b4a9b"}
METRICS = ["Accuracy", "Precision", "Recall_Sensitivity", "Specificity", "F1", "ROC_AUC"]
METRIC_LABELS = {"Accuracy": "Accuracy", "Precision": "Precision",
                 "Recall_Sensitivity": "Sensitivity", "Specificity": "Specificity",
                 "F1": "F1-score", "ROC_AUC": "ROC-AUC"}
SELECTION_METRICS = ["ROC_AUC", "F1", "Recall_Sensitivity", "Specificity"]

# Attribute meanings as documented by the UCI repository (used only if the file
# contains exactly the documented 19 features + class label).
UCI_NAMES = (["quality", "pre_screening"]
             + [f"MA_a{a}" for a in ("0.5", "0.6", "0.7", "0.8", "0.9", "1.0")]
             + [f"EX_{i}" for i in range(1, 9)]
             + ["macula_OD_distance", "OD_diameter", "AMFM_result"])
SYSTEM_FEATURES = ["AMFM_result", "pre_screening"]  # outputs of the original screening system
UCI_DESC = (["Binary result of image quality assessment (0 = bad, 1 = sufficient)",
             "Binary result of pre-screening (1 = severe retinal abnormality)"]
            + [f"Number of microaneurysms detected at confidence level alpha = {a}"
               for a in ("0.5", "0.6", "0.7", "0.8", "0.9", "1.0")]
            + [f"Exudate detection result {i} (lesion count normalized by ROI diameter)"
               for i in range(1, 9)]
            + ["Euclidean distance between macula centre and optic disc centre (normalized by ROI diameter)",
               "Diameter of the optic disc",
               "Binary result of AM/FM-based classification"])


def log(msg: str = "") -> None:
    print(msg, flush=True)


def header(title: str) -> None:
    log("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def savefig(fig, path: Path) -> None:
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"  saved: {path.name}")


# ---------------------------------------------------------------------------
# 2. DATA LOADING
# ---------------------------------------------------------------------------
def _parse_arff_manually(path: Path) -> pd.DataFrame:
    names, rows, in_data = [], [], False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            low = s.lower()
            if not in_data and low.startswith("@attribute"):
                m = re.match(r"@attribute\s+('([^']*)'|\"([^\"]*)\"|(\S+))", s, re.I)
                names.append(m.group(2) or m.group(3) or m.group(4))
            elif low.startswith("@data"):
                in_data = True
            elif in_data:
                rows.append([v.strip().strip("'\"") for v in s.split(",")])
    return pd.DataFrame(rows, columns=names).replace("?", np.nan)


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        candidates = list(path.parent.glob("*.arff")) if path.parent.exists() else []
        if len(candidates) == 1:
            log(f"  '{path.name}' not found; using the only ARFF in folder: {candidates[0].name}")
            path = candidates[0]
        else:
            sys.exit(f"ERROR: data file not found: {path}\n"
                     f"ARFF files in folder: {[c.name for c in candidates]}")
    try:
        from scipy.io import arff
        raw, _ = arff.loadarff(str(path))
        df = pd.DataFrame(raw)
        log("  read with scipy.io.arff")
    except Exception as exc:  # malformed header, unusual types, etc.
        log(f"  scipy ARFF reader failed ({exc}); using manual parser")
        df = _parse_arff_manually(path)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
            df[c] = df[c].replace("?", np.nan)
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.columns = [str(c).strip() for c in df.columns]
    return df


# ---------------------------------------------------------------------------
# 3. MODELS / PIPELINES
# ---------------------------------------------------------------------------
class FoldWeightedXGB(XGBClassifier):
    """XGBoost whose scale_pos_weight is computed from the class counts of the data passed to fit,
    so that inside cross-validation it uses only the training fold (no test-fold information)."""

    def fit(self, X, y, **kw):
        y = np.asarray(y)
        self.set_params(scale_pos_weight=float((y == 0).sum()) / float((y == 1).sum()))
        return super().fit(X, y, **kw)


def base_models(scale_pos_weight: float) -> dict:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                   class_weight="balanced", random_state=RANDOM_STATE),
        "XGBoost": FoldWeightedXGB(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
    }


def make_rfe() -> RFECV:
    return RFECV(
        estimator=LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        step=1, min_features_to_select=RFE_MIN_FEATURES, scoring="roc_auc",
        cv=StratifiedKFold(RFE_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1)


def build_pipeline(model, use_rfe: bool, impute: bool) -> Pipeline:
    steps = []
    if impute:
        steps.append(("imputer", SimpleImputer(strategy="median")))
    steps.append(("scaler", StandardScaler()))
    if use_rfe:
        steps.append(("rfe", make_rfe()))
    steps.append(("clf", clone(model)))
    return Pipeline(steps)


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall_Sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def positive_class_shap(values) -> np.ndarray:
    """Return SHAP values for class 1 as (n_samples, n_features)."""
    if isinstance(values, list):
        return np.asarray(values[1] if len(values) == 2 else values[0])
    values = np.asarray(values)
    if values.ndim == 3:
        return values[:, :, 1]
    return values


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Explainable ML for DR detection")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--feature-set", choices=["17", "19"], default="17",
                    help="17 = without AMFM_result and pre_screening (primary analysis); 19 = all features")
    args = parser.parse_args()

    out_dir: Path = args.out / f"features_{args.feature_set}"
    fig_dir = out_dir / "figures"
    try:
        fig_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        sys.exit(f"ERROR: cannot create output folder {out_dir}: {exc}")
    summary: list[str] = []

    # ------------------------------------------------------------------ 1
    header("1. DATA LOADING AND INSPECTION")
    df = load_data(args.data)
    n_raw, n_cols = df.shape
    log(f"  raw shape: {n_raw} rows x {n_cols} columns")
    if n_raw == 0 or n_cols < 2:
        sys.exit("ERROR: the data file contains no usable rows/columns.")

    target_col = next((c for c in df.columns if c.lower() == "class"), df.columns[-1])
    feature_cols_raw = [c for c in df.columns if c != target_col]
    log(f"  target column: '{target_col}'  |  candidate features: {len(feature_cols_raw)}")

    if len(feature_cols_raw) == len(UCI_NAMES):
        rename = dict(zip(feature_cols_raw, UCI_NAMES))
        desc = dict(zip(UCI_NAMES, UCI_DESC))
        log("  column count matches UCI documentation -> descriptive names applied")
    else:
        rename = {c: f"F{c}" if c.isdigit() else c for c in feature_cols_raw}
        desc = {v: "Not documented (column count differs from UCI description)"
                for v in rename.values()}
        log("  WARNING: column count differs from UCI documentation -> original names kept")
    df = df.rename(columns={**rename, target_col: "Class"})
    features = [rename[c] for c in feature_cols_raw]
    if args.feature_set == "17":
        features = [f for f in features if f not in SYSTEM_FEATURES]
    log(f"  feature set: {len(features)} features" + (" (AMFM_result and pre_screening excluded)" if args.feature_set == "17" else ""))

    # target checks
    n_missing_target = int(df["Class"].isna().sum())
    if n_missing_target:
        log(f"  removing {n_missing_target} rows with missing class label")
        df = df.dropna(subset=["Class"])
    classes = sorted(df["Class"].unique())
    if len(classes) != 2:
        sys.exit(f"ERROR: target must be binary, found values {classes}")
    if classes != [0, 1]:
        log(f"  mapping class values {classes} -> [0, 1]")
        df["Class"] = (df["Class"] == classes[1]).astype(int)
    df["Class"] = df["Class"].astype(int)

    # missing values
    missing = df[features].isna().sum()
    n_missing_total = int(missing.sum())
    log(f"  missing values in features: {n_missing_total}")
    impute = n_missing_total > 0
    if impute:
        log("  -> median imputation will be applied inside each CV training fold")

    # duplicates
    n_dup_full = int(df.duplicated().sum())
    n_dup_x = int(df.duplicated(subset=features).sum())
    conflicting = df[df.duplicated(subset=features, keep=False)].groupby(features)["Class"].nunique()
    n_conflict = int((conflicting > 1).sum())
    log(f"  exact duplicate rows (features + class): {n_dup_full}")
    log(f"  duplicate feature vectors: {n_dup_x}  (with conflicting labels: {n_conflict} groups)")
    df = df.drop_duplicates().reset_index(drop=True)
    n_clean = len(df)
    log(f"  rows after removing exact duplicates: {n_clean}")

    X = df[features].astype(float)
    y = df["Class"].to_numpy()
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    ratio = min(n_pos, n_neg) / max(n_pos, n_neg)
    log(f"  class 0 (no DR signs): {n_neg} ({n_neg / n_clean:.1%})")
    log(f"  class 1 (DR signs)   : {n_pos} ({n_pos / n_clean:.1%})   minority/majority = {ratio:.3f}")

    binary_feats = [f for f in features if set(X[f].dropna().unique()) <= {0, 1}]
    n_low_quality = int((X["quality"] == 0).sum()) if "quality" in X else None

    # dataset_summary.csv : per-feature descriptive statistics
    desc_tbl = X.describe().T
    desc_tbl.insert(0, "dtype", [str(X[f].dtype) for f in features])
    desc_tbl.insert(1, "type", ["binary" if f in binary_feats else "continuous/count" for f in features])
    desc_tbl.insert(2, "missing", missing.values)
    desc_tbl["skewness"] = X.skew()
    desc_tbl["mean_class0"] = X[y == 0].mean()
    desc_tbl["mean_class1"] = X[y == 1].mean()
    desc_tbl["description"] = [desc[f] for f in features]
    desc_tbl.index.name = "feature"
    overview = pd.DataFrame({
        "item": ["raw_rows", "raw_columns", "n_features", "missing_values_total",
                 "exact_duplicates_removed", "duplicate_feature_vectors",
                 "conflicting_duplicate_groups", "rows_after_cleaning",
                 "class0_no_DR", "class1_DR", "minority_majority_ratio",
                 "images_with_quality_0"],
        "value": [n_raw, n_cols, len(features), n_missing_total, n_dup_full, n_dup_x,
                  n_conflict, n_clean, n_neg, n_pos, round(ratio, 4), n_low_quality],
    })
    with open(out_dir / "dataset_summary.csv", "w", encoding="utf-8-sig", newline="") as fh:
        fh.write("# DATASET OVERVIEW\n")
        overview.to_csv(fh, index=False)
        fh.write("\n# FEATURE STATISTICS\n")
        desc_tbl.round(5).to_csv(fh)
    log("  saved: dataset_summary.csv")

    # Fig 1: class distribution
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    bars = ax.bar(["No DR (0)", "DR (1)"], [n_neg, n_pos], color=["#8aa9c1", "#c0504d"], width=0.6)
    for b, v in zip(bars, [n_neg, n_pos]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / n_clean:.1%})",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution")
    ax.set_ylim(0, max(n_neg, n_pos) * 1.2)
    savefig(fig, fig_dir / "fig01_class_distribution.png")

    # Fig 2: correlation matrix
    corr = df[features + ["Class"]].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7.8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7.5)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                    color="white" if abs(v) > 0.6 else "black")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Pearson r")
    ax.set_title("Correlation matrix of retinal image features and class label")
    savefig(fig, fig_dir / "fig02_correlation_matrix.png")

    summary += [
        "1. DATASET",
        f"   Source file            : {args.data}",
        f"   Raw observations       : {n_raw}",
        f"   Raw columns            : {n_cols} ({len(features)} features + 1 class label)",
        f"   Missing values         : {n_missing_total}",
        f"   Exact duplicates       : {n_dup_full} (removed)",
        f"   Duplicate feature rows : {n_dup_x} (conflicting labels: {n_conflict} groups)",
        f"   Observations analysed  : {n_clean}",
        f"   Class 0 (no DR signs)  : {n_neg} ({n_neg / n_clean:.1%})",
        f"   Class 1 (DR signs)     : {n_pos} ({n_pos / n_clean:.1%})",
        f"   Binary features        : {', '.join(binary_feats)}",
        f"   Images with quality=0  : {n_low_quality}",
        "",
    ]

    # ------------------------------------------------------------------ 2
    header("2. CROSS-VALIDATION (5-fold stratified, identical folds for all models)")
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(X, y))
    spw = n_neg / n_pos
    models = base_models(spw)
    configs = [(m, fs) for fs in ("All features", "RFE") for m in models]

    fold_rows, oof, roc_store, rfe_fold_masks = [], {}, {}, []
    mean_fpr = np.linspace(0, 1, 201)
    for model_name, fs in configs:
        key = (model_name, fs)
        oof_prob = np.zeros(n_clean)
        oof_pred = np.zeros(n_clean, dtype=int)
        tprs = []
        for k, (tr, te) in enumerate(splits, 1):
            pipe = build_pipeline(models[model_name], fs == "RFE", impute)
            try:
                pipe.fit(X.iloc[tr], y[tr])
                prob = pipe.predict_proba(X.iloc[te])[:, 1]
                pred = pipe.predict(X.iloc[te]).astype(int)
            except Exception as exc:
                sys.exit(f"ERROR while fitting {model_name} ({fs}), fold {k}: {exc}")
            oof_prob[te], oof_pred[te] = prob, pred
            m = compute_metrics(y[te], pred, prob)
            n_sel = len(features)
            if fs == "RFE":
                mask = pipe.named_steps["rfe"].support_
                n_sel = int(mask.sum())
                if model_name == configs[0][0]:     # selector is model-independent
                    rfe_fold_masks.append(mask)
            fold_rows.append({"Model": model_name, "Feature_set": fs, "Fold": k,
                              "n_train": len(tr), "n_test": len(te), "n_features": n_sel, **m})
            fpr, tpr, _ = roc_curve(y[te], prob)
            t = np.interp(mean_fpr, fpr, tpr)
            t[0] = 0.0
            tprs.append(t)
        oof[key] = (oof_prob, oof_pred)
        roc_store[key] = np.array(tprs)
        cur = pd.DataFrame([r for r in fold_rows if r["Model"] == model_name and r["Feature_set"] == fs])
        log(f"  {model_name:<14} | {fs:<12} | AUC {cur.ROC_AUC.mean():.4f} ± {cur.ROC_AUC.std():.4f}"
            f" | F1 {cur.F1.mean():.4f} | Sens {cur.Recall_Sensitivity.mean():.4f}"
            f" | Spec {cur.Specificity.mean():.4f}")

    cv_df = pd.DataFrame(fold_rows)
    cv_df.round(6).to_csv(out_dir / "cross_validation_results.csv", index=False, encoding="utf-8-sig")
    log("  saved: cross_validation_results.csv")

    # ------------------------------------------------------------------ 3
    header("3. MODEL COMPARISON AND BEST-MODEL SELECTION")
    agg = cv_df.groupby(["Model", "Feature_set"], sort=False)
    comp = agg[METRICS].mean().add_suffix("_mean").join(agg[METRICS].std(ddof=1).add_suffix("_std"))
    comp["n_features_mean"] = agg["n_features"].mean()
    comp["n_features_min"] = agg["n_features"].min()
    comp["n_features_max"] = agg["n_features"].max()
    for mt in METRICS:
        comp[f"{mt} (mean ± SD)"] = [f"{a:.4f} ± {b:.4f}" for a, b in
                                     zip(comp[f"{mt}_mean"], comp[f"{mt}_std"])]
    ranks = pd.concat([comp[f"{mt}_mean"].rank(ascending=False, method="average")
                       for mt in SELECTION_METRICS], axis=1)
    comp["Mean_rank_AUC_F1_Sens_Spec"] = ranks.mean(axis=1)
    # RFE effect relative to the same model with all features
    for mt in METRICS:
        comp[f"Delta_{mt}_RFE_vs_All"] = np.nan
    rfe_effect = []
    for model_name in models:
        a = cv_df[(cv_df.Model == model_name) & (cv_df.Feature_set == "All features")].sort_values("Fold")
        r = cv_df[(cv_df.Model == model_name) & (cv_df.Feature_set == "RFE")].sort_values("Fold")
        row = {"Model": model_name}
        for mt in METRICS:
            d = r[mt].to_numpy() - a[mt].to_numpy()
            comp.loc[(model_name, "RFE"), f"Delta_{mt}_RFE_vs_All"] = d.mean()
            row[f"d_{mt}"] = d.mean()
            row[f"wins_{mt}"] = int((d > 0).sum())
        rfe_effect.append(row)
    rfe_effect = pd.DataFrame(rfe_effect)

    comp = comp.sort_values(["Mean_rank_AUC_F1_Sens_Spec", "ROC_AUC_mean", "F1_mean"],
                            ascending=[True, False, False])
    comp.insert(0, "Overall_rank", range(1, len(comp) + 1))
    comp.reset_index().round(6).to_csv(out_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")
    log("  saved: model_comparison.csv")
    best_model_name, best_fs = comp.index[0]
    best = comp.iloc[0]
    log(f"  BEST MODEL: {best_model_name} ({best_fs})  "
        f"[mean rank over AUC, F1, sensitivity, specificity = {best['Mean_rank_AUC_F1_Sens_Spec']:.2f}]")

    # Fig 3: performance comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    w = 0.2
    for ax, fs in zip(axes, ("All features", "RFE")):
        xs = np.arange(len(METRICS))
        for i, mname in enumerate(models):
            row = comp.loc[(mname, fs)]
            ax.bar(xs + (i - 1.5) * w, [row[f"{mt}_mean"] for mt in METRICS], w,
                   yerr=[row[f"{mt}_std"] for mt in METRICS], capsize=2,
                   color=MODEL_COLORS[mname], label=mname, error_kw={"lw": 0.8})
        ax.set_xticks(xs, [METRIC_LABELS[mt] for mt in METRICS], rotation=20)
        ax.set_title(f"All features (n = {len(features)})" if fs == "All features"
                     else "RFE-selected features (selection inside each CV fold)")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score (mean ± SD, 5-fold CV)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("Model performance comparison", y=1.01)
    savefig(fig, fig_dir / "fig03_model_performance_comparison.png")

    # Fig 4: ROC curves (all models) + 4b best model per fold
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    for ax, fs in zip(axes, ("All features", "RFE")):
        for mname in models:
            t = roc_store[(mname, fs)].mean(axis=0)
            t[-1] = 1.0
            r = comp.loc[(mname, fs)]
            isbest = (mname, fs) == (best_model_name, best_fs)
            ax.plot(mean_fpr, t, color=MODEL_COLORS[mname], lw=2.4 if isbest else 1.4,
                    label=f"{mname} (AUC = {r.ROC_AUC_mean:.3f} ± {r.ROC_AUC_std:.3f})"
                          + (" *" if isbest else ""))
        ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
        ax.set_xlabel("False positive rate (1 − specificity)")
        ax.set_title(fs)
        ax.legend(loc="lower right", frameon=False)
        ax.set_aspect("equal")
    axes[0].set_ylabel("True positive rate (sensitivity)")
    fig.suptitle("Mean ROC curves across 5 stratified folds (* best model)", y=0.98)
    savefig(fig, fig_dir / "fig04_roc_curves.png")

    fig, ax = plt.subplots(figsize=(5, 5))
    tprs = roc_store[(best_model_name, best_fs)]
    fold_aucs = cv_df[(cv_df.Model == best_model_name) & (cv_df.Feature_set == best_fs)].ROC_AUC.to_numpy()
    for k, (t, a) in enumerate(zip(tprs, fold_aucs), 1):
        ax.plot(mean_fpr, t, lw=0.8, alpha=0.5, label=f"Fold {k} (AUC = {a:.3f})")
    mt_, sd_ = tprs.mean(axis=0), tprs.std(axis=0)
    mt_[-1] = 1.0
    ax.plot(mean_fpr, mt_, color="black", lw=2,
            label=f"Mean (AUC = {fold_aucs.mean():.3f} ± {fold_aucs.std(ddof=1):.3f})")
    ax.fill_between(mean_fpr, np.clip(mt_ - sd_, 0, 1), np.clip(mt_ + sd_, 0, 1),
                    color="grey", alpha=0.2, label="± 1 SD")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(f"ROC curve – {best_model_name} ({best_fs})")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    ax.set_aspect("equal")
    savefig(fig, fig_dir / "fig04b_roc_best_model.png")

    # Fig 5: confusion matrix (pooled out-of-fold predictions)
    best_prob, best_pred = oof[(best_model_name, best_fs)]
    cm = confusion_matrix(y, best_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                    fontsize=10, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["No DR (0)", "DR (1)"])
    ax.set_yticks([0, 1], ["No DR (0)", "DR (1)"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.spines[:].set_visible(False)
    ax.set_title(f"Confusion matrix – {best_model_name} ({best_fs})\n"
                 "out-of-fold predictions, 5-fold CV", fontsize=9.5)
    savefig(fig, fig_dir / "fig05_confusion_matrix.png")

    # classification_report.csv (pooled OOF predictions of best model)
    rep = pd.DataFrame(classification_report(y, best_pred, labels=[0, 1],
                                             target_names=["No DR (0)", "DR (1)"],
                                             output_dict=True, zero_division=0)).T
    tn, fp, fn, tp = cm.ravel()
    rep.loc["Specificity (class 0 recall)"] = [tn / (tn + fp), np.nan, np.nan, tn + fp]
    rep.loc["ROC-AUC (pooled OOF)"] = [roc_auc_score(y, best_prob), np.nan, np.nan, len(y)]
    rep.index.name = f"{best_model_name} ({best_fs}) - pooled out-of-fold predictions"
    rep.round(4).to_csv(out_dir / "classification_report.csv", encoding="utf-8-sig")
    log("  saved: classification_report.csv")

    # ------------------------------------------------------------------ 4
    header("4. FEATURE SELECTION (RFE)")
    # Final RFE on the complete dataset: used ONLY for reporting the final feature
    # set and for the deployable model; performance estimates come from the CV above.
    pre_steps = [("imputer", SimpleImputer(strategy="median"))] if impute else []
    final_sel = Pipeline(pre_steps + [("scaler", StandardScaler()), ("rfe", make_rfe())]).fit(X, y)
    rfecv = final_sel.named_steps["rfe"]
    final_mask = rfecv.support_
    selected = [f for f, s in zip(features, final_mask) if s]
    fold_freq = np.vstack(rfe_fold_masks).sum(axis=0)
    fs_tbl = pd.DataFrame({
        "feature": features,
        "description": [desc[f] for f in features],
        "selected_final_RFE_full_data": final_mask,
        "RFE_rank_full_data": rfecv.ranking_,
        "times_selected_in_5_outer_folds": fold_freq,
        "selection_frequency": fold_freq / N_SPLITS,
    }).sort_values(["RFE_rank_full_data", "times_selected_in_5_outer_folds"], ascending=[True, False])
    fold_counts = [int(m.sum()) for m in rfe_fold_masks]
    with open(out_dir / "feature_selection.csv", "w", encoding="utf-8-sig", newline="") as fh:
        fh.write(f"# RFE estimator: LogisticRegression (L2) | RFECV inner {RFE_INNER_SPLITS}-fold CV, "
                 f"scoring = ROC-AUC, min_features = {RFE_MIN_FEATURES}\n")
        fh.write(f"# Number of features selected per outer CV fold: {fold_counts}\n")
        fh.write(f"# Final RFE (full data) selected {len(selected)} features\n")
        fs_tbl.to_csv(fh, index=False)
    log(f"  features selected per outer fold: {fold_counts}")
    log(f"  final RFE (full data): {len(selected)} features -> {', '.join(selected)}")
    log("  saved: feature_selection.csv")

    # Fig 6: RFE results
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    cvr = rfecv.cv_results_
    nfeat = np.arange(RFE_MIN_FEATURES, RFE_MIN_FEATURES + len(cvr["mean_test_score"]))
    axes[0].errorbar(nfeat, cvr["mean_test_score"], yerr=cvr["std_test_score"], fmt="-o",
                     ms=3, lw=1.2, capsize=2, color="#2a6f97")
    axes[0].axvline(len(selected), ls="--", color="#c0504d", lw=1,
                    label=f"selected = {len(selected)} features")
    axes[0].set_xlabel("Number of features")
    axes[0].set_ylabel(f"ROC-AUC (inner {RFE_INNER_SPLITS}-fold CV)")
    axes[0].set_title("(a) RFECV curve (full dataset)")
    axes[0].legend(frameon=False)
    order = fs_tbl.sort_values(["times_selected_in_5_outer_folds", "RFE_rank_full_data"],
                               ascending=[True, False])
    colors = ["#c0504d" if s else "#b8c4ce" for s in order.selected_final_RFE_full_data]
    axes[1].barh(order.feature, order.times_selected_in_5_outer_folds, color=colors)
    axes[1].set_xlabel(f"Times selected across {N_SPLITS} outer CV folds")
    axes[1].set_xticks(range(N_SPLITS + 1))
    axes[1].tick_params(axis="y", labelsize=8)
    for lbl, sel in zip(axes[1].get_yticklabels(), order.selected_final_RFE_full_data):
        if sel:
            lbl.set_color("#c0504d")
            lbl.set_fontweight("bold")
    axes[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[1].set_title("(b) Selection stability (red labels = final RFE feature set)")
    savefig(fig, fig_dir / "fig06_rfe_selected_features.png")

    # ------------------------------------------------------------------ 5
    header("5. FINAL MODEL")
    final_pipe = build_pipeline(models[best_model_name], best_fs == "RFE", impute).fit(X, y)
    final_feats = (list(np.array(features)[final_pipe.named_steps["rfe"].support_])
                   if best_fs == "RFE" else features)
    joblib.dump({
        "pipeline": final_pipe,
        "model": best_model_name, "feature_set": best_fs,
        "input_features_in_order": features, "original_column_names": feature_cols_raw,
        "features_used_by_classifier": final_feats,
        "cv_metrics_mean": {mt: float(best[f"{mt}_mean"]) for mt in METRICS},
        "note": "Pipeline trained on the complete cleaned dataset. Input = DataFrame with "
                "columns 'input_features_in_order'. predict_proba[:,1] = P(DR signs).",
    }, out_dir / "best_model.pkl")
    log(f"  {best_model_name} ({best_fs}) trained on all {n_clean} observations -> best_model.pkl")

    # ------------------------------------------------------------------ 6
    header("6. SHAP EXPLANATION OF THE BEST MODEL")
    tr, te = splits[0]
    shap_pipe = build_pipeline(models[best_model_name], best_fs == "RFE", impute).fit(X.iloc[tr], y[tr])
    pre = shap_pipe[:-1]
    clf = shap_pipe.named_steps["clf"]
    if best_fs == "RFE":
        mask = shap_pipe.named_steps["rfe"].support_
        shap_feats = list(np.array(features)[mask])
    else:
        shap_feats = features
    Xtr_t, Xte_t = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])
    X_disp = X.iloc[te][shap_feats].reset_index(drop=True)   # original units for colouring
    log(f"  SHAP model trained on fold-1 training set (n = {len(tr)}); "
        f"explained on fold-1 held-out test set (n = {len(te)})")

    if best_model_name == "SVM":
        background = shap.kmeans(Xtr_t, 30)
        explainer = shap.KernelExplainer(lambda d: clf.predict_proba(d)[:, 1], background)
        sv = np.asarray(explainer.shap_values(Xte_t, nsamples=300, silent=True))
        shap_scale = "probability of class 1 (KernelExplainer, 30 k-means background points)"
    else:
        explainer = shap.TreeExplainer(clf)
        sv = positive_class_shap(explainer.shap_values(Xte_t))
        shap_scale = ("probability of class 1 (TreeExplainer)" if best_model_name == "Random Forest"
                      else "log-odds of class 1 (TreeExplainer)")
    log(f"  SHAP output scale: {shap_scale}")

    mean_abs = np.abs(sv).mean(axis=0)
    rho = []
    for j in range(sv.shape[1]):
        xv = X_disp.iloc[:, j].to_numpy()
        if np.nanstd(xv) == 0 or np.std(sv[:, j]) == 0:
            rho.append(np.nan)
        else:
            rho.append(spearmanr(xv, sv[:, j], nan_policy="omit").statistic)
    rho = np.array(rho, dtype=float)

    def direction(r):
        if np.isnan(r):
            return "no variation / not determinable"
        if r >= 0.3:
            return "higher values push prediction towards DR (class 1)"
        if r <= -0.3:
            return "higher values push prediction towards no DR (class 0)"
        return "weak or non-monotonic relationship"

    shap_tbl = pd.DataFrame({
        "feature": shap_feats, "mean_abs_SHAP": mean_abs,
        "mean_SHAP": sv.mean(axis=0), "spearman_value_vs_SHAP": rho,
        "direction": [direction(r) for r in rho],
    }).sort_values("mean_abs_SHAP", ascending=False).reset_index(drop=True)
    shap_tbl.insert(0, "rank", range(1, len(shap_tbl) + 1))
    shap_tbl["description"] = shap_tbl.feature.map(desc)
    shap_tbl.round(6).to_csv(out_dir / "shap_feature_importance.csv", index=False, encoding="utf-8-sig")
    log("  saved: shap_feature_importance.csv")
    for _, r in shap_tbl.head(10).iterrows():
        log(f"   {r['rank']:>2}. {r.feature:<20} mean|SHAP| = {r.mean_abs_SHAP:.4f}  ({r.direction})")

    # Fig 7: SHAP summary (beeswarm) | Fig 8: SHAP feature importance (bar)
    shap.summary_plot(sv, X_disp, feature_names=shap_feats, show=False,
                      max_display=len(shap_feats), plot_size=(7.5, 0.32 * len(shap_feats) + 1.8))
    fig = plt.gcf()
    fig.axes[0].set_title(f"SHAP summary (beeswarm) – {best_model_name} ({best_fs})\n"
                          f"held-out test fold, n = {len(te)}", fontsize=10)
    fig.axes[0].set_xlabel(f"SHAP value (impact on {shap_scale.split(' (')[0]})")
    savefig(fig, fig_dir / "fig07_shap_summary_beeswarm.png")

    shap.summary_plot(sv, X_disp, feature_names=shap_feats, plot_type="bar", show=False,
                      max_display=len(shap_feats), color="#2a6f97",
                      plot_size=(7, 0.3 * len(shap_feats) + 1.6))
    fig = plt.gcf()
    fig.axes[0].set_title(f"SHAP feature importance – {best_model_name} ({best_fs})", fontsize=10)
    fig.axes[0].set_xlabel("mean(|SHAP value|)")
    savefig(fig, fig_dir / "fig08_shap_feature_importance.png")

    # ------------------------------------------------------------------ 7
    header("7. SUMMARY")
    fmt = lambda mt: f"{best[f'{mt}_mean']:.4f} ± {best[f'{mt}_std']:.4f}"  # noqa: E731
    top5 = shap_tbl.head(5).feature.tolist()

    def rfe_verdict(r) -> str:
        d, wins = r.d_ROC_AUC, r.wins_ROC_AUC
        if d > 0 and wins >= 4:
            return "consistent improvement"
        if d < 0 and wins <= 1:
            return "consistent decrease"
        return "no consistent change"

    rfe_effect["verdict_AUC"] = rfe_effect.apply(rfe_verdict, axis=1)
    n_improved = int((rfe_effect.d_ROC_AUC > 0).sum())

    summary += [
        "2. METHODS",
        "   Preprocessing    : exact duplicates removed; "
        + ("median imputation + " if impute else "")
        + "z-score standardisation (fitted on training folds only)",
        f"   Validation       : {N_SPLITS}-fold stratified CV (shuffle, random_state={RANDOM_STATE}); "
        "identical folds for all models",
        "   Classifiers      : Random Forest (500 trees), SVM (RBF, C=1), XGBoost (300 trees, depth 4, lr 0.05), "
        "LightGBM (300 trees, 15 leaves, lr 0.05); fixed hyper-parameters, no tuning",
        "   Class imbalance  : class_weight='balanced' (RF, SVM, LightGBM); scale_pos_weight = "
        "computed from each training fold (XGBoost; "
        f"{spw:.3f} on the complete data); stratified folds; selection not based on accuracy",
        f"   Feature selection: RFECV with L2 logistic regression, inner {RFE_INNER_SPLITS}-fold CV, ROC-AUC, "
        "performed inside every outer training fold (Pipeline) -> no leakage",
        "   Best-model rule  : lowest mean rank over ROC-AUC, F1, sensitivity and specificity",
        f"   Explainability   : SHAP; model trained on CV fold-1 training set (n={len(tr)}), "
        f"explained on fold-1 held-out test set (n={len(te)}); scale = {shap_scale}",
        "",
        "3. MODEL COMPARISON (5-fold CV, mean ± SD)",
        "   " + f"{'Model':<14}{'Features':<14}" + "".join(f"{METRIC_LABELS[m]:>18}" for m in METRICS)
        + f"{'MeanRank':>10}",
    ]
    for (mn, fs), r in comp.iterrows():
        summary.append("   " + f"{mn:<14}{fs:<14}"
                       + "".join(f"{r[f'{m}_mean']:>10.4f}±{r[f'{m}_std']:<7.4f}" for m in METRICS)
                       + f"{r['Mean_rank_AUC_F1_Sens_Spec']:>10.2f}")
    summary += [
        "",
        "4. BEST MODEL",
        f"   {best_model_name} ({best_fs})",
        f"   Accuracy    : {fmt('Accuracy')}",
        f"   Precision   : {fmt('Precision')}",
        f"   Sensitivity : {fmt('Recall_Sensitivity')}",
        f"   Specificity : {fmt('Specificity')}",
        f"   F1-score    : {fmt('F1')}",
        f"   ROC-AUC     : {fmt('ROC_AUC')}",
        f"   Pooled OOF confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
        "",
        "5. FEATURE SELECTION (RFE)",
        f"   Features selected per outer fold : {fold_counts}",
        f"   Final RFE on full data selected  : {len(selected)} of {len(features)} features",
        f"   Selected features                : {', '.join(selected)}",
        f"   Features selected in all {N_SPLITS} folds  : "
        f"{', '.join(fs_tbl[fs_tbl.times_selected_in_5_outer_folds == N_SPLITS].feature) or 'none'}",
        "   Effect of RFE (RFE minus all features, mean over folds; wins = folds where RFE was higher):",
    ]
    for _, r in rfe_effect.iterrows():
        summary.append(f"     {r.Model:<14} dAUC={r.d_ROC_AUC:+.4f} (wins {r.wins_ROC_AUC}/5)  "
                       f"dF1={r.d_F1:+.4f}  dSens={r.d_Recall_Sensitivity:+.4f}  "
                       f"dSpec={r.d_Specificity:+.4f}  dAcc={r.d_Accuracy:+.4f}  -> {r.verdict_AUC}")
    summary += ["", "6. SHAP FEATURE RANKING (best model, held-out test fold)"]
    for _, r in shap_tbl.iterrows():
        summary.append(f"   {r['rank']:>2}. {r.feature:<20} mean|SHAP|={r.mean_abs_SHAP:.4f}  "
                       f"rho={r.spearman_value_vs_SHAP:+.2f}  {r.direction}")
    summary += [
        "   Note: directions describe the model's learned associations in this dataset, "
        "not causal or clinical effects.",
        "",
        "7. ANSWERS TO THE RESEARCH QUESTIONS",
        f"   Best model                 : {best_model_name} ({best_fs})",
        f"   Accuracy / Sens / Spec / F1 / AUC : {best.Accuracy_mean:.4f} / {best.Recall_Sensitivity_mean:.4f} / "
        f"{best.Specificity_mean:.4f} / {best.F1_mean:.4f} / {best.ROC_AUC_mean:.4f}",
        f"   Features selected by RFE   : {len(selected)} (full data); per fold {fold_counts}",
        f"   Most important features    : {', '.join(top5)}",
        f"   Did RFE improve AUC?       : higher mean AUC for {n_improved} of {len(models)} models; "
        + "; ".join(f"{r.Model}: {r.verdict_AUC}" for _, r in rfe_effect.iterrows()),
        "",
    ]

    # English Results paragraph generated from the actual numbers
    all_rank = comp.reset_index()
    auc_sorted = all_rank.sort_values("ROC_AUC_mean", ascending=False)
    auc_lo, auc_hi = all_rank.ROC_AUC_mean.min(), all_rank.ROC_AUC_mean.max()
    top_auc = auc_sorted.iloc[0]
    top_tbl = shap_tbl.head(5)
    dir_pos = top_tbl[top_tbl.spearman_value_vs_SHAP >= 0.3].feature.tolist()
    dir_neg = top_tbl[top_tbl.spearman_value_vs_SHAP <= -0.3].feature.tolist()
    rfe_sentence = (
        f"Recursive feature elimination, nested within each training fold, retained between "
        f"{min(fold_counts)} and {max(fold_counts)} of the {len(features)} features across the outer folds "
        f"({len(selected)} when applied to the complete dataset: {', '.join(selected)}). "
        f"Compared with the corresponding all-feature models, RFE changed the mean ROC-AUC by "
        + ", ".join(f"{r.d_ROC_AUC:+.3f} ({r.Model})" for _, r in rfe_effect.iterrows())
        + f", i.e. a higher mean AUC for {n_improved} of {len(models)} classifiers"
        + (", although the differences were small relative to the between-fold variability."
           if rfe_effect.d_ROC_AUC.abs().max() < comp.ROC_AUC_std.mean() else ".")
    )
    results_en = (
        (f"After removal of {n_dup_full} exact duplicate record(s), " if n_dup_full
         else "No duplicate records were found; ")
        + f"{n_clean} observations "
        f"({n_pos} [{n_pos / n_clean:.1%}] with and {n_neg} [{n_neg / n_clean:.1%}] without signs of diabetic "
        f"retinopathy) described by {len(features)} image-derived features were analysed. "
        f"Across the eight model configurations evaluated with stratified {N_SPLITS}-fold cross-validation, "
        f"the mean ROC-AUC ranged from {auc_lo:.3f} to {auc_hi:.3f}; the highest AUC was obtained by "
        f"{top_auc.Model} ({'RFE-selected features' if top_auc.Feature_set == 'RFE' else 'all features'}; {top_auc.ROC_AUC_mean:.3f} ± {top_auc.ROC_AUC_std:.3f}). "
        f"Considering ROC-AUC, F1-score, sensitivity and specificity jointly, {best_model_name} "
        f"({'with RFE-selected features' if best_fs == 'RFE' else 'with all features'}) was identified as the "
        f"best-performing model, achieving an accuracy of {fmt('Accuracy')}, sensitivity of "
        f"{fmt('Recall_Sensitivity')}, specificity of {fmt('Specificity')}, F1-score of {fmt('F1')} and "
        f"ROC-AUC of {fmt('ROC_AUC')}. {rfe_sentence} SHAP analysis of the best model on a held-out test fold "
        f"(n = {len(te)}) identified {', '.join(top5[:-1])} and {top5[-1]} as the most influential features. "
        + (f"Higher values of {', '.join(dir_pos)} shifted predictions towards the DR class"
           if dir_pos else "")
        + ("; " if dir_pos and dir_neg else "")
        + (f"higher values of {', '.join(dir_neg)} shifted predictions towards the non-DR class"
           if dir_neg else "")
        + ("." if (dir_pos or dir_neg) else "")
    )
    summary += ["8. RESULTS PARAGRAPH (draft for the manuscript, generated from the actual results)",
                results_en, ""]

    title = ("Confidence-band representation of multi-threshold lesion counts and validation-induced "
             "optimism in diabetic retinopathy sign classification")
    text = "\n".join([title, "ANALYSIS SUMMARY", "=" * len(title), ""] + summary)
    (out_dir / "analysis_summary.txt").write_text(text, encoding="utf-8")
    log("  saved: analysis_summary.txt")
    log("\n" + results_en)
    log(f"\nAll outputs written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
