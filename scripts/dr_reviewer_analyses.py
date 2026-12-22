# -*- coding: utf-8 -*-
"""
Reviewer-oriented supplementary analyses for:
An Explainable Machine Learning Framework for Automated Diabetic Retinopathy
Detection Using Retinal Image Features

This script does NOT change the main analysis (dr_analysis.py). It re-uses the
same data, preprocessing, models and seed, and adds the analyses reviewers
typically request:

  A. Repeated stratified CV (10 x 5) for all 8 configurations, with balanced
     accuracy, MCC and Brier score added, and corrected resampled t-tests
     (Nadeau & Bengio) of the best configuration against every other one.
  B. Nested hyper-parameter tuning (sensitivity analysis): randomized search in
     an inner 3-fold CV inside the same 5 outer folds as the main analysis.
  C. Out-of-fold SHAP for the best configuration on ALL observations
     (5 folds), with fold-to-fold stability of the feature ranking.
  D. Correlation among microaneurysm / exudate features (supports SHAP reading).
  E. Stability of RFECV feature selection (Nogueira stability index).
  F. Calibration (Brier score, calibration curve), bootstrap 95% CIs and an
     operating-point (threshold) table for the best configuration.

Run  : python dr_reviewer_analyses.py
       (optional) --data <file.arff> --out <folder> --quick (fast test run)

REQUIRED PACKAGES: same as dr_analysis.py
    pip install numpy pandas scipy scikit-learn xgboost lightgbm shap matplotlib joblib

Expected run time on a normal PC: roughly 15-40 minutes (mostly part A and B).
"""

import argparse
import importlib.util
import re
import sys
import time
import warnings
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. CONFIGURATION
# ---------------------------------------------------------------------------
DATA_PATH = Path(r"C:\diabetic\messidor_features.arff")
OUT_DIR = Path(r"C:\diabetic\DR_Results_Claude\reviewer_analyses")

BEST_MODEL = "XGBoost"      # best configuration of the main analysis
BEST_FS = "RFE"

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10              # repeated CV: 10 x 5 = 50 train/test splits
RFE_INNER_SPLITS = 5
RFE_MIN_FEATURES = 3
TUNING_ITER = 20            # randomized-search candidates per outer fold
TUNING_INNER_SPLITS = 3
N_BOOT = 2000               # bootstrap resamples for 95% CIs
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
warnings.filterwarnings("ignore", message="All-NaN slice")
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


from scipy import stats  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss,  # noqa: E402
                             matthews_corrcoef)
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold  # noqa: E402

EXTRA_METRICS = ["Balanced_accuracy", "MCC", "Brier"]
ALL_METRICS = METRICS + EXTRA_METRICS


def full_metrics(y_true, y_pred, y_prob) -> dict:
    m = compute_metrics(y_true, y_pred, y_prob)
    m["Balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    m["MCC"] = matthews_corrcoef(y_true, y_pred)
    m["Brier"] = brier_score_loss(y_true, y_prob)
    return m


def corrected_ttest(d: np.ndarray, n_train: int, n_test: int):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated CV."""
    k = len(d)
    mean, s2 = float(np.mean(d)), float(np.var(d, ddof=1))
    var = (1.0 / k + n_test / n_train) * s2
    if var <= 0:
        return mean, np.nan, np.nan
    t = mean / np.sqrt(var)
    return mean, t, 2 * stats.t.sf(abs(t), k - 1)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def nogueira_stability(masks: np.ndarray) -> float:
    """Nogueira, Sechidis & Brown (2018) stability index; masks = (M runs x d features)."""
    masks = np.asarray(masks, dtype=float)
    M, d = masks.shape
    p = masks.mean(axis=0)
    s2 = M / (M - 1) * p * (1 - p)
    kbar = masks.sum(axis=1).mean()
    denom = (kbar / d) * (1 - kbar / d)
    return float(1 - s2.mean() / denom) if denom > 0 else np.nan


def tuning_space(name: str) -> dict:
    if name == "Random Forest":
        return {"clf__n_estimators": [200, 300, 500], "clf__max_depth": [None, 4, 6, 8, 12, 20],
                "clf__min_samples_leaf": randint(1, 21), "clf__max_features": ["sqrt", 0.3, 0.5, 0.8]}
    if name == "SVM":
        return {"clf__C": loguniform(1e-2, 1e2), "clf__gamma": loguniform(1e-3, 1e0)}
    if name == "XGBoost":
        return {"clf__n_estimators": randint(100, 701), "clf__max_depth": randint(2, 8),
                "clf__learning_rate": loguniform(1e-2, 3e-1), "clf__subsample": uniform(0.6, 0.4),
                "clf__colsample_bytree": uniform(0.6, 0.4), "clf__min_child_weight": randint(1, 11),
                "clf__reg_lambda": loguniform(1e-1, 1e1)}
    return {"clf__n_estimators": randint(100, 701), "clf__num_leaves": randint(7, 64),
            "clf__learning_rate": loguniform(1e-2, 3e-1), "clf__subsample": uniform(0.6, 0.4),
            "clf__colsample_bytree": uniform(0.6, 0.4), "clf__min_child_samples": randint(5, 51),
            "clf__reg_lambda": loguniform(1e-1, 1e1)}


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main() -> None:
    global N_REPEATS, TUNING_ITER, N_BOOT
    parser = argparse.ArgumentParser(description="Reviewer-oriented supplementary analyses")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--quick", action="store_true", help="fast test run (fewer repeats)")
    parser.add_argument("--feature-set", choices=["17", "19"], default="17",
                    help="17 = without AMFM_result and pre_screening (primary analysis); 19 = all features")
    args = parser.parse_args()
    if args.quick:
        N_REPEATS, TUNING_ITER, N_BOOT = 2, 3, 200

    out_dir: Path = args.out / f"features_{args.feature_set}"
    fig_dir = out_dir / "figures"
    try:
        fig_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        sys.exit(f"ERROR: cannot create output folder {out_dir}: {exc}")
    t0 = time.time()
    S: list[str] = []

    # ------------------------------------------------------------------ data
    header("0. DATA (same preprocessing as the main analysis)")
    df = load_data(args.data)
    target_col = next((c for c in df.columns if c.lower() == "class"), df.columns[-1])
    raw_feats = [c for c in df.columns if c != target_col]
    if len(raw_feats) != len(UCI_NAMES):
        sys.exit("ERROR: column count differs from the UCI description; this script expects 19 features.")
    rename = dict(zip(raw_feats, UCI_NAMES))
    df = df.rename(columns={**rename, target_col: "Class"}).dropna(subset=["Class"])
    classes = sorted(df["Class"].unique())
    if len(classes) != 2:
        sys.exit(f"ERROR: target must be binary, found {classes}")
    df["Class"] = (df["Class"] == classes[1]).astype(int)
    features = [f for f in UCI_NAMES if not (args.feature_set == "17" and f in SYSTEM_FEATURES)]
    impute = bool(df[features].isna().any().any())
    df = df.drop_duplicates().reset_index(drop=True)
    X = df[features].astype(float)
    y = df["Class"].to_numpy()
    n = len(y)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    spw = n_neg / n_pos
    models = base_models(spw)
    configs = [(m, fs) for fs in ("All features", "RFE") for m in models]
    log(f"  observations: {n} (class 1: {n_pos}, class 0: {n_neg}); best configuration: {BEST_MODEL} ({BEST_FS})")
    S += ["0. DATA", f"   Observations: {n} (class 1 = {n_pos}, class 0 = {n_neg}); "
          f"best configuration from the main analysis: {BEST_MODEL} ({BEST_FS})", ""]

    # ------------------------------------------------------------------ A
    header(f"A. REPEATED STRATIFIED CV ({N_REPEATS} x {N_SPLITS})")
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    rsplits = list(rskf.split(X, y))
    rows, rep_masks = [], []
    for mi, (mname, fs) in enumerate(configs, 1):
        for s, (tr, te) in enumerate(rsplits):
            pipe = build_pipeline(models[mname], fs == "RFE", impute).fit(X.iloc[tr], y[tr])
            prob = pipe.predict_proba(X.iloc[te])[:, 1]
            pred = pipe.predict(X.iloc[te]).astype(int)
            rows.append({"Model": mname, "Feature_set": fs, "Repeat": s // N_SPLITS + 1,
                         "Fold": s % N_SPLITS + 1, "Split": s, "n_train": len(tr), "n_test": len(te),
                         **full_metrics(y[te], pred, prob)})
            if fs == "RFE" and mname == configs[0][0]:
                rep_masks.append(pipe.named_steps["rfe"].support_)
        cur = pd.DataFrame([r for r in rows if r["Model"] == mname and r["Feature_set"] == fs])
        log(f"  [{mi}/8] {mname:<14} {fs:<12} AUC {cur.ROC_AUC.mean():.4f} ± {cur.ROC_AUC.std():.4f}"
            f"  ({time.time() - t0:.0f} s)")
    rep = pd.DataFrame(rows)
    rep.round(6).to_csv(out_dir / "A_repeated_cv_all_splits.csv", index=False, encoding="utf-8-sig")

    g = rep.groupby(["Model", "Feature_set"], sort=False)
    summ = g[ALL_METRICS].mean().add_suffix("_mean").join(g[ALL_METRICS].std(ddof=1).add_suffix("_sd"))
    for mt in ALL_METRICS:   # 95% interval of the mean using the corrected variance
        k = len(rsplits)
        n_tr, n_te = len(rsplits[0][0]), len(rsplits[0][1])
        se = np.sqrt((1 / k + n_te / n_tr) * g[mt].var(ddof=1))
        tq = stats.t.ppf(0.975, k - 1)
        summ[f"{mt}_CI95_low"] = summ[f"{mt}_mean"] - tq * se
        summ[f"{mt}_CI95_high"] = summ[f"{mt}_mean"] + tq * se
    ranks = pd.concat([summ[f"{mt}_mean"].rank(ascending=False) for mt in SELECTION_METRICS], axis=1)
    summ["Mean_rank_AUC_F1_Sens_Spec"] = ranks.mean(axis=1)
    summ = summ.sort_values("Mean_rank_AUC_F1_Sens_Spec")
    summ.reset_index().round(6).to_csv(out_dir / "A_repeated_cv_summary.csv", index=False, encoding="utf-8-sig")

    best_rows = rep[(rep.Model == BEST_MODEL) & (rep.Feature_set == BEST_FS)].sort_values("Split")
    n_tr, n_te = len(rsplits[0][0]), len(rsplits[0][1])
    tt = []
    for (mname, fs) in configs:
        if (mname, fs) == (BEST_MODEL, BEST_FS):
            continue
        other = rep[(rep.Model == mname) & (rep.Feature_set == fs)].sort_values("Split")
        r = {"Comparison": f"{BEST_MODEL} ({BEST_FS}) vs {mname} ({fs})"}
        for mt in ("ROC_AUC", "F1", "Balanced_accuracy"):
            d = best_rows[mt].to_numpy() - other[mt].to_numpy()
            r[f"{mt}_diff"], r[f"{mt}_t"], r[f"{mt}_p"] = corrected_ttest(d, n_tr, n_te)
        tt.append(r)
    tt = pd.DataFrame(tt)
    for mt in ("ROC_AUC", "F1", "Balanced_accuracy"):
        tt[f"{mt}_p_Holm"] = holm(tt[f"{mt}_p"].to_numpy())
    tt.round(6).to_csv(out_dir / "A_corrected_ttests_best_vs_others.csv", index=False, encoding="utf-8-sig")
    log("  saved: A_repeated_cv_all_splits.csv, A_repeated_cv_summary.csv, A_corrected_ttests_best_vs_others.csv")

    # Fig A: AUC distribution over the 50 splits
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    order = list(summ.index)
    data = [rep[(rep.Model == m) & (rep.Feature_set == f)].ROC_AUC.to_numpy() for m, f in order]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": "black"})
    for patch, (m, f) in zip(bp["boxes"], order):
        patch.set_facecolor(MODEL_COLORS[m])
        patch.set_alpha(0.85 if f == "RFE" else 0.45)
    ax.set_xticks(range(1, len(order) + 1), [f"{m}\n({'RFE' if f == 'RFE' else 'All'})" for m, f in order],
                  fontsize=8)
    ax.set_ylabel("ROC-AUC per test fold")
    ax.set_title(f"ROC-AUC across {len(rsplits)} test folds ({N_REPEATS} x {N_SPLITS} repeated stratified CV)")
    ax.grid(axis="y", alpha=0.3)
    savefig(fig, fig_dir / "figA_repeated_cv_auc_boxplot.png")

    S += [f"A. REPEATED STRATIFIED CV ({N_REPEATS} x {N_SPLITS} = {len(rsplits)} splits)",
          "   mean ± SD across splits; [95% CI of the mean, corrected for overlapping training sets]",
          "   " + f"{'Model':<14}{'Features':<14}{'ROC-AUC':>34}{'F1':>16}{'Sens':>16}{'Spec':>16}"
          f"{'BalAcc':>16}{'MCC':>16}{'Brier':>16}{'Rank':>7}"]
    for (m, f), r in summ.iterrows():
        S.append("   " + f"{m:<14}{f:<14}"
                 f"{r.ROC_AUC_mean:>8.4f} ± {r.ROC_AUC_sd:.4f} [{r.ROC_AUC_CI95_low:.3f}, {r.ROC_AUC_CI95_high:.3f}]"
                 + "".join(f"{r[f'{mt}_mean']:>8.4f} ± {r[f'{mt}_sd']:.3f}"
                           for mt in ("F1", "Recall_Sensitivity", "Specificity", "Balanced_accuracy", "MCC", "Brier"))
                 + f"{r.Mean_rank_AUC_F1_Sens_Spec:>7.2f}")
    S += ["", "   Corrected resampled t-tests (Nadeau & Bengio), best configuration minus comparator; "
          "p-values Holm-adjusted within each metric:"]
    for _, r in tt.iterrows():
        S.append(f"   {r.Comparison:<52} dAUC={r.ROC_AUC_diff:+.4f} (p_adj={r.ROC_AUC_p_Holm:.3f})  "
                 f"dF1={r.F1_diff:+.4f} (p_adj={r.F1_p_Holm:.3f})  "
                 f"dBalAcc={r.Balanced_accuracy_diff:+.4f} (p_adj={r.Balanced_accuracy_p_Holm:.3f})")
    S.append("")

    # ------------------------------------------------------------------ B
    header("B. NESTED HYPER-PARAMETER TUNING (sensitivity analysis, all features)")
    splits = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    trow, params = [], []
    for mname in models:
        for k, (tr, te) in enumerate(splits, 1):
            # untuned (identical to the main analysis)
            base = build_pipeline(models[mname], False, impute).fit(X.iloc[tr], y[tr])
            pb = base.predict_proba(X.iloc[te])[:, 1]
            mb = full_metrics(y[te], base.predict(X.iloc[te]).astype(int), pb)
            # tuned in an inner CV on the outer training fold only
            search = RandomizedSearchCV(
                build_pipeline(models[mname], False, impute), tuning_space(mname), n_iter=TUNING_ITER,
                scoring="roc_auc", cv=StratifiedKFold(TUNING_INNER_SPLITS, shuffle=True,
                                                      random_state=RANDOM_STATE),
                random_state=RANDOM_STATE, n_jobs=1, refit=True, error_score="raise")
            search.fit(X.iloc[tr], y[tr])
            pt = search.predict_proba(X.iloc[te])[:, 1]
            mt_ = full_metrics(y[te], search.predict(X.iloc[te]).astype(int), pt)
            trow.append({"Model": mname, "Fold": k, **{f"untuned_{a}": mb[a] for a in ALL_METRICS},
                         **{f"tuned_{a}": mt_[a] for a in ALL_METRICS}})
            params.append({"Model": mname, "Fold": k, "inner_CV_AUC": search.best_score_,
                           **{p.replace("clf__", ""): v for p, v in search.best_params_.items()}})
        cur = pd.DataFrame([r for r in trow if r["Model"] == mname])
        log(f"  {mname:<14} AUC untuned {cur.untuned_ROC_AUC.mean():.4f} | tuned {cur.tuned_ROC_AUC.mean():.4f}"
            f"  ({time.time() - t0:.0f} s)")
    tdf = pd.DataFrame(trow)
    tdf.round(6).to_csv(out_dir / "B_nested_tuning_per_fold.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(params).to_csv(out_dir / "B_selected_hyperparameters.csv", index=False, encoding="utf-8-sig")
    log("  saved: B_nested_tuning_per_fold.csv, B_selected_hyperparameters.csv")
    S += [f"B. NESTED HYPER-PARAMETER TUNING (outer = the 5 folds of the main analysis; inner = "
          f"{TUNING_INNER_SPLITS}-fold randomized search, {TUNING_ITER} candidates, ROC-AUC; all features)",
          "   " + f"{'Model':<14}" + "".join(f"{a + ' untuned':>22}{a + ' tuned':>22}"
                                          for a in ("ROC_AUC", "F1", "Bal_acc"))]
    for mname in models:
        c = tdf[tdf.Model == mname]
        S.append("   " + f"{mname:<14}" + "".join(
            f"{c[f'untuned_{a}'].mean():>13.4f} ± {c[f'untuned_{a}'].std():.3f}"
            f"{c[f'tuned_{a}'].mean():>13.4f} ± {c[f'tuned_{a}'].std():.3f}"
            for a in ("ROC_AUC", "F1", "Balanced_accuracy")))
    S += ["   (untuned columns reproduce the all-features results of the main analysis)", ""]

    # ------------------------------------------------------------------ C + F (same fitted models)
    header(f"C/F. OUT-OF-FOLD SHAP, CALIBRATION AND CIs FOR {BEST_MODEL} ({BEST_FS})")
    d = len(features)
    sv_all = np.zeros((n, d))
    disp_all = np.full((n, d), np.nan)
    fold_imp, fold_masks = [], []
    oof_prob, oof_pred = np.zeros(n), np.zeros(n, dtype=int)
    for k, (tr, te) in enumerate(splits, 1):
        pipe = build_pipeline(models[BEST_MODEL], BEST_FS == "RFE", impute).fit(X.iloc[tr], y[tr])
        oof_prob[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        oof_pred[te] = pipe.predict(X.iloc[te]).astype(int)
        mask = pipe.named_steps["rfe"].support_ if BEST_FS == "RFE" else np.ones(d, bool)
        fold_masks.append(mask)
        Xte_t = pipe[:-1].transform(X.iloc[te])
        clf = pipe.named_steps["clf"]
        if BEST_MODEL == "SVM":
            bg = shap.kmeans(pipe[:-1].transform(X.iloc[tr]), 30)
            sv = np.asarray(shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], bg)
                            .shap_values(Xte_t, nsamples=300, silent=True))
        else:
            sv = positive_class_shap(shap.TreeExplainer(clf).shap_values(Xte_t))
        full = np.zeros((len(te), d))
        full[:, mask] = sv
        sv_all[te] = full
        disp = X.iloc[te].to_numpy().copy()
        disp[:, ~mask] = np.nan
        disp_all[te] = disp
        fold_imp.append(np.abs(full).mean(axis=0))
        log(f"  fold {k}: {mask.sum()} features, SHAP computed for {len(te)} test records")
    fold_imp = np.array(fold_imp)
    mean_abs = np.abs(sv_all).mean(axis=0)
    rho_dir = []
    for j in range(d):
        sel = ~np.isnan(disp_all[:, j])
        xv, sj = disp_all[sel, j], sv_all[sel, j]
        rho_dir.append(np.nan if sel.sum() < 3 or np.std(xv) == 0 or np.std(sj) == 0
                       else spearmanr(xv, sj).statistic)
    fold_rank = pd.DataFrame(fold_imp, columns=features).rank(axis=1, ascending=False, method="min")
    shap_oof = pd.DataFrame({
        "feature": features, "mean_abs_SHAP_all_records": mean_abs,
        "share_of_total_pct": 100 * mean_abs / mean_abs.sum(),
        "folds_selected": np.array(fold_masks).sum(axis=0),
        "rank_min_over_folds": fold_rank.min().to_numpy(), "rank_max_over_folds": fold_rank.max().to_numpy(),
        "spearman_value_vs_SHAP": rho_dir,
    }).sort_values("mean_abs_SHAP_all_records", ascending=False).reset_index(drop=True)
    shap_oof.insert(0, "rank", range(1, d + 1))
    shap_oof.round(6).to_csv(out_dir / "C_shap_out_of_fold_importance.csv", index=False, encoding="utf-8-sig")

    pair_rho = [spearmanr(fold_imp[a], fold_imp[b]).statistic
                for a in range(len(splits)) for b in range(a + 1, len(splits))]
    top5 = [list(np.array(features)[np.argsort(-fi)[:5]]) for fi in fold_imp]
    groups = {"Microaneurysm (MA)": [f for f in features if f.startswith("MA_")],
              "Exudate (EX)": [f for f in features if f.startswith("EX_")]}
    groups["Other"] = [f for f in features if f not in groups["Microaneurysm (MA)"] + groups["Exudate (EX)"]]
    gshare = {gname: [100 * fi[[features.index(f) for f in gf]].sum() / fi.sum() for fi in fold_imp]
              for gname, gf in groups.items()}
    pd.DataFrame({"fold": range(1, len(splits) + 1), "n_features": [int(m.sum()) for m in fold_masks],
                  "top5_features": [", ".join(t) for t in top5],
                  **{f"share_{g}_pct": v for g, v in gshare.items()}}).round(3).to_csv(
        out_dir / "C_shap_fold_stability.csv", index=False, encoding="utf-8-sig")
    log("  saved: C_shap_out_of_fold_importance.csv, C_shap_fold_stability.csv")

    shap.summary_plot(sv_all, pd.DataFrame(disp_all, columns=features), feature_names=features, show=False,
                      max_display=d, plot_size=(7.5, 0.32 * d + 1.8))
    fig = plt.gcf()
    fig.axes[0].set_title(f"Out-of-fold SHAP summary – {BEST_MODEL} ({BEST_FS})\n"
                          f"all {n} records, each explained by the model that did not see it", fontsize=10)
    fig.axes[0].set_xlabel("SHAP value (log-odds of class 1); grey = not selected in that fold")
    savefig(fig, fig_dir / "figC_shap_out_of_fold_beeswarm.png")

    S += [f"C. OUT-OF-FOLD SHAP ({BEST_MODEL}, {BEST_FS}; all {n} records, 5 folds; "
          "features not selected in a fold contribute 0)"]
    for _, r in shap_oof.head(10).iterrows():
        S.append(f"   {r['rank']:>2}. {r.feature:<20} mean|SHAP|={r.mean_abs_SHAP_all_records:.4f} "
                 f"({r.share_of_total_pct:.1f}%)  rank range over folds {int(r.rank_min_over_folds)}-"
                 f"{int(r.rank_max_over_folds)}  rho={r.spearman_value_vs_SHAP:+.2f}")
    S += [f"   Fold-to-fold agreement of SHAP importance vectors (Spearman, 10 fold pairs): "
          f"mean {np.mean(pair_rho):.3f}, range {np.min(pair_rho):.3f}-{np.max(pair_rho):.3f}",
          "   Group shares of total mean|SHAP| per fold (mean ± SD): "
          + "; ".join(f"{g} {np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}%" for g, v in gshare.items()),
          f"   MA_a0.5 ranked first in {int((fold_rank['MA_a0.5'] == 1).sum())} of {len(splits)} folds", ""]

    # ------------------------------------------------------------------ D
    header("D. CORRELATION AMONG LESION FEATURES")
    corr = X.corr(method="spearman")
    corr.round(4).to_csv(out_dir / "D_spearman_feature_correlation.csv", encoding="utf-8-sig")

    def offdiag(a, b):
        sub = corr.loc[a, b].to_numpy()
        if a == b:
            sub = sub[~np.eye(len(a), dtype=bool)]
        return sub.min(), sub.mean(), sub.max()

    ma, ex = groups["Microaneurysm (MA)"], groups["Exudate (EX)"]
    S += ["D. SPEARMAN CORRELATION AMONG LESION FEATURES (complete dataset)"]
    for lab, a, b in (("within MA features", ma, ma), ("within EX features", ex, ex), ("MA vs EX", ma, ex)):
        lo, mu, hi = offdiag(a, b)
        S.append(f"   {lab:<20}: min {lo:.3f}, mean {mu:.3f}, max {hi:.3f}")
    adj = [corr.loc[ma[i], ma[i + 1]] for i in range(len(ma) - 1)]
    S += [f"   adjacent MA thresholds (0.5-0.6, ..., 0.9-1.0): {', '.join(f'{v:.3f}' for v in adj)}", ""]
    log("  saved: D_spearman_feature_correlation.csv")

    # ------------------------------------------------------------------ E
    header("E. STABILITY OF RFECV FEATURE SELECTION")
    stab5 = nogueira_stability(np.array(fold_masks))
    stab50 = nogueira_stability(np.array(rep_masks))
    freq50 = np.array(rep_masks).mean(axis=0)
    pd.DataFrame({"feature": features, "selection_frequency_repeated_cv": freq50,
                  "selected_in_main_5_folds": np.array(fold_masks).sum(axis=0)}).sort_values(
        "selection_frequency_repeated_cv", ascending=False).round(4).to_csv(
        out_dir / "E_feature_selection_stability.csv", index=False, encoding="utf-8-sig")
    sizes50 = np.array(rep_masks).sum(axis=1)
    S += ["E. STABILITY OF RFECV FEATURE SELECTION (Nogueira index; 1 = identical subsets, 0 = chance level)",
          f"   main 5 folds              : {stab5:.3f}",
          f"   repeated CV ({len(rep_masks)} splits)  : {stab50:.3f}; subset size median "
          f"{np.median(sizes50):.0f} (range {sizes50.min()}-{sizes50.max()})",
          "   features selected in >= 90% of repeated-CV splits: "
          + (", ".join(np.array(features)[freq50 >= 0.9]) or "none"),
          "   features selected in <= 20% of repeated-CV splits: "
          + (", ".join(np.array(features)[freq50 <= 0.2]) or "none"), ""]
    log("  saved: E_feature_selection_stability.csv")

    # ------------------------------------------------------------------ F
    header("F. CALIBRATION, BOOTSTRAP CIs AND OPERATING POINTS")
    rng = np.random.default_rng(RANDOM_STATE)
    boot = {k: [] for k in ("ROC_AUC", "Recall_Sensitivity", "Specificity", "Accuracy", "F1", "Brier")}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        m = full_metrics(y[idx], oof_pred[idx], oof_prob[idx])
        for k in boot:
            boot[k].append(m[k])
    point = full_metrics(y, oof_pred, oof_prob)
    ci = pd.DataFrame({"metric": list(boot), "pooled_OOF_estimate": [point[k] for k in boot],
                       "CI95_low": [np.percentile(boot[k], 2.5) for k in boot],
                       "CI95_high": [np.percentile(boot[k], 97.5) for k in boot]})
    ci.round(4).to_csv(out_dir / "F_bootstrap_CI_best_model.csv", index=False, encoding="utf-8-sig")

    thr = []
    for t in np.round(np.arange(0.20, 0.81, 0.05), 2):
        p_ = (oof_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, p_, labels=[0, 1]).ravel()
        thr.append({"threshold": t, "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
                    "PPV": tp / (tp + fp) if tp + fp else np.nan, "NPV": tn / (tn + fn) if tn + fn else np.nan,
                    "TP": tp, "FP": fp, "TN": tn, "FN": fn})
    thr = pd.DataFrame(thr)
    thr.round(4).to_csv(out_dir / "F_operating_points_best_model.csv", index=False, encoding="utf-8-sig")

    frac_pos, mean_pred = calibration_curve(y, oof_prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8, label="Perfect calibration")
    ax.plot(mean_pred, frac_pos, "-o", color=MODEL_COLORS.get(BEST_MODEL, "#2a6f97"), ms=4,
            label=f"{BEST_MODEL} ({BEST_FS})")
    ax.set_xlabel("Mean predicted probability (decile bins)")
    ax.set_ylabel("Observed proportion of DR")
    ax.set_title(f"Calibration, pooled out-of-fold predictions\nBrier score = {point['Brier']:.3f}", fontsize=10)
    ax.legend(frameon=False, loc="upper left")
    ax.set_aspect("equal")
    savefig(fig, fig_dir / "figF_calibration_best_model.png")
    log("  saved: F_bootstrap_CI_best_model.csv, F_operating_points_best_model.csv")

    S += [f"F. BEST CONFIGURATION, POOLED OUT-OF-FOLD PREDICTIONS (n = {n}); bootstrap 95% CI ({N_BOOT} resamples)"]
    for _, r in ci.iterrows():
        S.append(f"   {r.metric:<20} {r.pooled_OOF_estimate:.4f}  [{r.CI95_low:.4f}, {r.CI95_high:.4f}]")
    S += ["   Operating points (descriptive; thresholds not chosen on independent data):"]
    for _, r in thr.iterrows():
        S.append(f"   threshold {r.threshold:.2f}: sensitivity {r.sensitivity:.3f}, specificity {r.specificity:.3f},"
                 f" PPV {r.PPV:.3f}, NPV {r.NPV:.3f}")
    S.append("")

    title = "REVIEWER-ORIENTED SUPPLEMENTARY ANALYSES"
    text = "\n".join([title, "=" * len(title), f"Data: {args.data}",
                      f"Settings: repeated CV {N_REPEATS}x{N_SPLITS}; tuning {TUNING_ITER} candidates x "
                      f"{TUNING_INNER_SPLITS}-fold inner CV; bootstrap {N_BOOT}; seed {RANDOM_STATE}"
                      + ("  [QUICK TEST RUN - do not report]" if args.quick else ""), ""] + S)
    (out_dir / "reviewer_summary.txt").write_text(text, encoding="utf-8")
    log(f"\n  saved: reviewer_summary.txt\nTotal time: {(time.time() - t0) / 60:.1f} min\n"
        f"All outputs written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
