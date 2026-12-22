# -*- coding: utf-8 -*-
"""
Interpretable final model (logistic regression with microaneurysm confidence bands) for:
Confidence-band representation of multi-threshold lesion counts and validation-induced
optimism in diabetic retinopathy sign classification (Diabetic Retinopathy Debrecen)

Plain L2 logistic regression (LR) discriminated as well as LR with engineered
features and much better than the tree ensembles, but its coefficients are
unreadable because the six microaneurysm (MA) counts are almost collinear.
This script re-expresses the MA counts as counts per detection-confidence band
(an invertible linear re-parameterisation, so LR keeps the same information):

    MA_band_0.5-0.6 = MA_a0.5 - MA_a0.6     ...     MA_band_0.9-1.0 = MA_a0.9 - MA_a1.0
    MA_band_1.0     = MA_a1.0

and reports the resulting model ("LR-band") in full:

  A. 10 x 5 repeated CV: LR-band vs plain LR vs XGBoost + RFECV (reference);
     corrected resampled t-tests (Holm-adjusted).
  B. Primary 5 folds: per-fold metrics, pooled ROC, confusion matrix,
     calibration, bootstrap 95% CIs, operating points.
  C. Out-of-fold exact linear SHAP (all records), group shares, fold stability.
  D. Final model on all data: coefficients, odds ratios per SD and (for MA
     bands) per additional lesion, bootstrap 95% CIs, sign stability, VIF.
  E. Check that MA counts decrease monotonically with confidence (so that the
     band counts are non-negative lesion counts).

Run  : python dr_lr_band_model.py   [--data file.arff] [--out folder] [--quick]
Packages: same as dr_analysis.py.  Expected run time: about 10-20 minutes.
"""

import argparse
import importlib.util
import re
import sys
import time
import warnings
from pathlib import Path

DATA_PATH = Path(r"C:\diabetic\messidor_features.arff")
OUT_DIR = Path(r"C:\diabetic\DR_results\final_model_LR_band")

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10
RFE_INNER_SPLITS = 5
RFE_MIN_FEATURES = 3
TUNING_ITER = 15
TUNING_INNER_SPLITS = 3
N_BOOT_METRICS = 2000
N_BOOT_COEF = 1000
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


from scipy import stats  # noqa: E402
from scipy.stats import loguniform  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402
from sklearn.ensemble import VotingClassifier  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, matthews_corrcoef  # noqa: E402
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold  # noqa: E402
from sklearn.preprocessing import FunctionTransformer  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*lbfgs failed to converge.*")
ALL_METRICS = METRICS + ["Balanced_accuracy", "MCC", "Brier"]
MA_COLS = [f"MA_a{a}" for a in ("0.5", "0.6", "0.7", "0.8", "0.9", "1.0")]
EX_COLS = [f"EX_{i}" for i in range(1, 9)]
ENGINEERED = ["MA_log_mean", "MA_high_low_ratio", "MA_drop", "EX_sum", "EX_max"]


def add_engineered(X):
    """Append label-free, documentation-based features (stateless: no leakage)."""
    df = pd.DataFrame(X).copy()
    ma, ex = df[MA_COLS].to_numpy(float), df[EX_COLS].to_numpy(float)
    extra = np.column_stack([np.log1p(np.clip(ma, 0, None)).mean(axis=1),
                             (ma[:, -1] + 1) / (ma[:, 0] + 1),
                             ma[:, 0] - ma[:, -1],
                             ex.sum(axis=1), ex.max(axis=1)])
    return np.hstack([df.to_numpy(float), extra])


def fe_step():
    return ("engineer", FunctionTransformer(add_engineered, validate=False))


class TunedSVC(ClassifierMixin, BaseEstimator):
    """RBF-SVM whose C and gamma are tuned by an inner CV on the data passed to fit."""

    def __init__(self, n_iter=15, cv=3, random_state=42):
        self.n_iter, self.cv, self.random_state = n_iter, cv, random_state

    def fit(self, X, y):
        search = RandomizedSearchCV(
            Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf", class_weight="balanced"))]),
            {"svc__C": loguniform(1e-2, 1e2), "svc__gamma": loguniform(1e-3, 1e0)},
            n_iter=self.n_iter, scoring="roc_auc", refit=False, n_jobs=1, random_state=self.random_state,
            cv=StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state))
        search.fit(X, y)
        self.best_params_ = {k.replace("svc__", ""): v for k, v in search.best_params_.items()}
        self.model_ = Pipeline([("scaler", StandardScaler()),
                                ("svc", SVC(kernel="rbf", class_weight="balanced", probability=True,
                                            random_state=self.random_state, **self.best_params_))]).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


def tuned_lr(fe: bool):
    steps = ([fe_step()] if fe else []) + [
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE))]
    return RandomizedSearchCV(Pipeline(steps), {"clf__C": loguniform(1e-3, 1e2)}, n_iter=TUNING_ITER,
                              scoring="roc_auc", n_jobs=1, random_state=RANDOM_STATE,
                              cv=StratifiedKFold(TUNING_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE))


def svm_pipe(fe: bool):
    return Pipeline(([fe_step()] if fe else []) +
                    [("clf", TunedSVC(TUNING_ITER, TUNING_INNER_SPLITS, RANDOM_STATE))])


def tree_pipe(model, fe: bool):
    return Pipeline(([fe_step()] if fe else []) + [("scaler", StandardScaler()), ("clf", clone(model))])


def voting(models: dict, fe: bool):
    return VotingClassifier([("svm", svm_pipe(fe)), ("xgb", tree_pipe(models["XGBoost"], fe)),
                             ("lgbm", tree_pipe(models["LightGBM"], fe))], voting="soft")


def candidates(models: dict, impute: bool) -> dict:
    return {
        "XGBoost + RFECV (reference)": build_pipeline(models["XGBoost"], True, impute),
        "Logistic regression": tuned_lr(False),
        "Logistic regression + FE": tuned_lr(True),
        "SVM (tuned)": svm_pipe(False),
        "SVM (tuned) + FE": svm_pipe(True),
        "XGBoost + FE": tree_pipe(models["XGBoost"], True),
        "Ensemble (SVM + XGBoost + LightGBM)": voting(models, False),
        "Ensemble + FE": voting(models, True),
    }


def full_metrics(y_true, y_pred, y_prob) -> dict:
    m = compute_metrics(y_true, y_pred, y_prob)
    m["Balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    m["MCC"] = matthews_corrcoef(y_true, y_pred)
    m["Brier"] = brier_score_loss(y_true, y_prob)
    return m


def corrected_ttest(d, n_train, n_test):
    k = len(d)
    mean, s2 = float(np.mean(d)), float(np.var(d, ddof=1))
    var = (1.0 / k + n_test / n_train) * s2
    if var <= 0:
        return mean, np.nan, np.nan
    t = mean / np.sqrt(var)
    return mean, t, 2 * stats.t.sf(abs(t), k - 1)


def holm(p):
    p = np.asarray(p, float)
    order, adj, running, m = np.argsort(p), np.empty(len(p)), 0.0, len(p)
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def fit_eval(est, X, y, tr, te):
    est.fit(X.iloc[tr], y[tr])
    prob = est.predict_proba(X.iloc[te])[:, 1]
    return full_metrics(y[te], est.predict(X.iloc[te]).astype(int), prob)



from sklearn.calibration import calibration_curve  # noqa: E402

BANDS = ["MA_band_0.5-0.6", "MA_band_0.6-0.7", "MA_band_0.7-0.8", "MA_band_0.8-0.9", "MA_band_0.9-1.0",
         "MA_band_1.0"]
def band_features(feats):
    return [b for f in feats for b in (BANDS if f == "MA_a0.5" else [] if f in MA_COLS else [f])]


CUR_FEATS = list(UCI_NAMES)
FEATURES_FE = band_features(CUR_FEATS)
GROUP_OF = {**{f: "Microaneurysm" for f in BANDS}, **{f: "Exudate" for f in EX_COLS}}


def to_bands(X):
    """Re-express the six cumulative MA counts as counts per confidence band (invertible, label-free)."""
    df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=CUR_FEATS)
    ma = df[MA_COLS].to_numpy(float)
    bands = np.column_stack([ma[:, i] - ma[:, i + 1] for i in range(5)] + [ma[:, 5]])
    out = df.drop(columns=MA_COLS)
    for j, b in enumerate(BANDS):
        out[b] = bands[:, j]
    return out[band_features(list(df.columns))].to_numpy(float)


def band_step():
    return ("engineer", FunctionTransformer(to_bands, validate=False))


def tuned_lr_band():
    return RandomizedSearchCV(
        Pipeline([band_step(), ("scaler", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE))]),
        {"clf__C": loguniform(1e-3, 1e2)}, n_iter=TUNING_ITER, scoring="roc_auc", n_jobs=1,
        random_state=RANDOM_STATE, cv=StratifiedKFold(TUNING_INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE))


def group(f):
    return GROUP_OF.get(f, "Other")


def lr_final_pipe(C: float):
    return Pipeline([band_step(), ("scaler", StandardScaler()),
                     ("clf", LogisticRegression(C=C, max_iter=5000, class_weight="balanced",
                                                random_state=RANDOM_STATE))])


def main() -> None:
    global N_REPEATS, TUNING_ITER, N_BOOT_METRICS, N_BOOT_COEF
    ap = argparse.ArgumentParser(description="Interpretable final model (LR-band)")
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--feature-set", choices=["17", "19"], default="17",
                    help="17 = without AMFM_result and pre_screening (primary analysis); 19 = all features")
    args = ap.parse_args()
    if args.quick:
        N_REPEATS, TUNING_ITER, N_BOOT_METRICS, N_BOOT_COEF = 1, 3, 200, 100
    out_dir = args.out / f"features_{args.feature_set}"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    S = ["INTERPRETABLE FINAL MODEL: LOGISTIC REGRESSION WITH MA CONFIDENCE BANDS (LR-band)", "=" * 80, f"Data: {args.data}",
         f"Settings: repeated CV {N_REPEATS}x{N_SPLITS}; C tuned by {TUNING_ITER}-candidate randomized search in "
         f"{TUNING_INNER_SPLITS}-fold inner CV; bootstrap {N_BOOT_METRICS} (metrics) / {N_BOOT_COEF} (coefficients);"
         f" seed {RANDOM_STATE}" + ("  [QUICK TEST RUN - do not report]" if args.quick else ""),
         "MA representation: " + ", ".join(BANDS), ""]

    header("0. DATA")
    df = load_data(args.data)
    target_col = next((c for c in df.columns if c.lower() == "class"), df.columns[-1])
    raw = [c for c in df.columns if c != target_col]
    if len(raw) != len(UCI_NAMES):
        sys.exit("ERROR: this script expects the 19 documented UCI features.")
    df = df.rename(columns={**dict(zip(raw, UCI_NAMES)), target_col: "Class"}).dropna(subset=["Class"])
    cls = sorted(df["Class"].unique())
    df["Class"] = (df["Class"] == cls[1]).astype(int)
    if df[UCI_NAMES].isna().any().any():
        sys.exit("ERROR: missing values found; this script assumes complete data.")
    df = df.drop_duplicates().reset_index(drop=True)
    global CUR_FEATS, FEATURES_FE
    CUR_FEATS = [f for f in UCI_NAMES if not (args.feature_set == "17" and f in SYSTEM_FEATURES)]
    FEATURES_FE = band_features(CUR_FEATS)
    X, y = df[CUR_FEATS].astype(float), df["Class"].to_numpy()
    log(f"  feature set: {len(CUR_FEATS)} features")
    n = len(y)
    models = base_models(int((y == 0).sum()) / int(y.sum()))
    C_ = {"LR-band": lambda: tuned_lr_band(), "LR": lambda: tuned_lr(False),
          "XGBoost + RFECV (reference)": lambda: build_pipeline(models["XGBoost"], True, False)}
    log(f"  {n} observations")

    # ------------------------------------------------------------------ A
    header(f"A. REPEATED CV ({N_REPEATS} x {N_SPLITS})")
    rsplits = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                           random_state=RANDOM_STATE).split(X, y))
    rows = []
    for name, make in C_.items():
        for s, (tr, te) in enumerate(rsplits):
            rows.append({"Model": name, "Split": s, **fit_eval(make(), X, y, tr, te)})
        cur = pd.DataFrame([r for r in rows if r["Model"] == name])
        log(f"  {name:<30} AUC {cur.ROC_AUC.mean():.4f} ± {cur.ROC_AUC.std():.4f}  ({(time.time()-t0)/60:.1f} min)")
    rep = pd.DataFrame(rows)
    rep.round(6).to_csv(out_dir / "A_repeated_cv_all_splits.csv", index=False, encoding="utf-8-sig")
    n_tr, n_te = len(rsplits[0][0]), len(rsplits[0][1])
    S += [f"A. REPEATED CV ({N_REPEATS} x {N_SPLITS}), mean ± SD"]
    for name in C_:
        c = rep[rep.Model == name]
        S.append(f"   {name:<30}" + "  ".join(f"{METRIC_LABELS.get(m, m)} {c[m].mean():.4f} ± {c[m].std():.4f}"
                                             for m in ("ROC_AUC", "Balanced_accuracy", "Recall_Sensitivity",
                                                       "Specificity", "F1", "MCC", "Brier")))
    S.append("   Corrected resampled t-tests (first minus second; Holm-adjusted over the 3 comparisons):")
    pairs = [("LR-band", "LR"), ("LR-band", "XGBoost + RFECV (reference)"), ("LR", "XGBoost + RFECV (reference)")]
    res = []
    for a, b in pairs:
        da = rep[rep.Model == a].sort_values("Split")
        db = rep[rep.Model == b].sort_values("Split")
        res.append({mt: corrected_ttest(da[mt].to_numpy() - db[mt].to_numpy(), n_tr, n_te)
                    for mt in ("ROC_AUC", "Balanced_accuracy", "Brier")})
    for mt in ("ROC_AUC", "Balanced_accuracy", "Brier"):
        adj = holm([r[mt][2] for r in res])
        for r, p in zip(res, adj):
            r[mt] = (*r[mt], p)
    for (a, b), r in zip(pairs, res):
        S.append(f"   {a} vs {b:<28}" + "  ".join(f"d{m}={r[m][0]:+.4f} (p_adj={r[m][3]:.4f})"
                                                   for m in ("ROC_AUC", "Balanced_accuracy", "Brier")))
    S.append("")

    # ------------------------------------------------------------------ B + C
    header("B/C. PRIMARY 5 FOLDS: OOF PREDICTIONS, ROC, CALIBRATION, SHAP")
    splits = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    oof = {nm: (np.zeros(n), np.zeros(n, dtype=int)) for nm in C_}
    fold_rows, Cs, tprs = [], [], {nm: [] for nm in C_}
    mean_fpr = np.linspace(0, 1, 201)
    d = len(FEATURES_FE)
    sv_all, z_all, fold_imp = np.zeros((n, d)), np.zeros((n, d)), []
    for k, (tr, te) in enumerate(splits, 1):
        for nm, make in C_.items():
            est = make().fit(X.iloc[tr], y[tr])
            prob = est.predict_proba(X.iloc[te])[:, 1]
            pred = est.predict(X.iloc[te]).astype(int)
            oof[nm][0][te], oof[nm][1][te] = prob, pred
            fold_rows.append({"Model": nm, "Fold": k, **full_metrics(y[te], pred, prob)})
            fpr, tpr, _ = roc_curve(y[te], prob)
            t = np.interp(mean_fpr, fpr, tpr)
            t[0] = 0
            tprs[nm].append(t)
            if nm == "LR-band":
                pipe = est.best_estimator_
                Cs.append(est.best_params_["clf__C"])
                z = pipe[:-1].transform(X.iloc[te])          # standardized (train mean = 0)
                w = pipe.named_steps["clf"].coef_.ravel()
                sv = z * w                                    # exact interventional linear SHAP (log-odds)
                sv_all[te], z_all[te] = sv, pipe.named_steps["engineer"].transform(X.iloc[te])
                fold_imp.append(np.abs(sv).mean(axis=0))
        log(f"  fold {k} done  ({(time.time()-t0)/60:.1f} min)")
    fr = pd.DataFrame(fold_rows)
    fr.round(6).to_csv(out_dir / "B_primary_folds_metrics.csv", index=False, encoding="utf-8-sig")

    # bootstrap CIs and operating points for LR-band
    rng = np.random.default_rng(RANDOM_STATE)
    p_, l_ = oof["LR-band"]
    keys = ("ROC_AUC", "Recall_Sensitivity", "Specificity", "Accuracy", "F1", "Balanced_accuracy", "Brier")
    boot = {kk: [] for kk in keys}
    for _ in range(N_BOOT_METRICS):
        idx = rng.integers(0, n, n)
        m = full_metrics(y[idx], l_[idx], p_[idx])
        for kk in keys:
            boot[kk].append(m[kk])
    point = full_metrics(y, l_, p_)
    pd.DataFrame({"metric": keys, "pooled_OOF": [point[kk] for kk in keys],
                  "CI95_low": [np.percentile(boot[kk], 2.5) for kk in keys],
                  "CI95_high": [np.percentile(boot[kk], 97.5) for kk in keys]}).round(4).to_csv(
        out_dir / "B_bootstrap_CI_LR_band.csv", index=False, encoding="utf-8-sig")
    thr = []
    for t in np.round(np.arange(0.20, 0.81, 0.05), 2):
        pp = (p_ >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pp, labels=[0, 1]).ravel()
        thr.append({"threshold": t, "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
                    "PPV": tp / (tp + fp) if tp + fp else np.nan, "NPV": tn / (tn + fn) if tn + fn else np.nan})
    thr = pd.DataFrame(thr)
    thr.round(4).to_csv(out_dir / "B_operating_points_LR_band.csv", index=False, encoding="utf-8-sig")

    # Figures: ROC comparison, confusion matrix, calibration
    cols = {"LR-band": "#c0504d", "LR": "#e0a96d", "XGBoost + RFECV (reference)": "#2a6f97"}
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    for nm in C_:
        tm = np.mean(tprs[nm], axis=0)
        tm[-1] = 1
        a = fr[fr.Model == nm].ROC_AUC
        ax.plot(mean_fpr, tm, color=cols[nm], lw=2.2 if nm == "LR-band" else 1.4,
                label=f"{nm} (AUC = {a.mean():.3f} ± {a.std():.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("Mean ROC curves, primary 5-fold CV")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    ax.set_aspect("equal")
    savefig(fig, fig_dir / "fig_roc_LR_band_vs_reference.png")

    cm = confusion_matrix(y, l_, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["No DR (0)", "DR (1)"])
    ax.set_yticks([0, 1], ["No DR (0)", "DR (1)"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.spines[:].set_visible(False)
    ax.set_title("Confusion matrix – LR-band\nout-of-fold predictions, 5-fold CV", fontsize=9.5)
    savefig(fig, fig_dir / "fig_confusion_matrix_LR_band.png")

    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8, label="Perfect calibration")
    for nm in ("LR-band", "XGBoost + RFECV (reference)"):
        fp_, mp_ = calibration_curve(y, oof[nm][0], n_bins=10, strategy="quantile")
        ax.plot(mp_, fp_, "-o", ms=3.5, color=cols[nm],
                label=f"{nm} (Brier {brier_score_loss(y, oof[nm][0]):.3f})")
    ax.set_xlabel("Mean predicted probability (decile bins)")
    ax.set_ylabel("Observed proportion of DR")
    ax.set_title("Calibration, pooled out-of-fold predictions", fontsize=10)
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    ax.set_aspect("equal")
    savefig(fig, fig_dir / "fig_calibration_LR_band_vs_reference.png")

    S += ["B. PRIMARY 5 FOLDS (same folds as the main analysis), mean ± SD across folds"]
    for nm in C_:
        c = fr[fr.Model == nm]
        S.append(f"   {nm:<30}" + "  ".join(f"{METRIC_LABELS.get(m, m)} {c[m].mean():.4f} ± {c[m].std():.4f}"
                                           for m in METRICS + ["Balanced_accuracy", "MCC", "Brier"]))
    tn, fp, fn, tp = cm.ravel()
    S += [f"   LR-band selected C per fold: {', '.join(f'{c:.4g}' for c in Cs)}",
          f"   LR-band pooled OOF confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
          f"   LR-band pooled OOF with bootstrap 95% CI ({N_BOOT_METRICS} resamples):"]
    for kk in keys:
        S.append(f"      {kk:<20} {point[kk]:.4f} [{np.percentile(boot[kk], 2.5):.4f}, "
                 f"{np.percentile(boot[kk], 97.5):.4f}]")
    S.append("   Operating points (descriptive):")
    for _, r in thr.iterrows():
        S.append(f"      threshold {r.threshold:.2f}: sens {r.sensitivity:.3f}, spec {r.specificity:.3f}, "
                 f"PPV {r.PPV:.3f}, NPV {r.NPV:.3f}")
    S.append("")

    # SHAP (exact linear)
    fold_imp = np.array(fold_imp)
    mean_abs = np.abs(sv_all).mean(axis=0)
    rho = [spearmanr(z_all[:, j], sv_all[:, j]).statistic if np.std(z_all[:, j]) > 0 else np.nan
           for j in range(d)]
    rank_f = pd.DataFrame(fold_imp, columns=FEATURES_FE).rank(axis=1, ascending=False, method="min")
    sh = pd.DataFrame({"feature": FEATURES_FE, "group": [group(f) for f in FEATURES_FE],
                       "mean_abs_SHAP": mean_abs, "share_pct": 100 * mean_abs / mean_abs.sum(),
                       "rank_min": rank_f.min().to_numpy(), "rank_max": rank_f.max().to_numpy(),
                       "direction": ["+ towards DR" if r > 0 else "- towards no DR" if r < 0 else "none" for r in np.nan_to_num(rho)]}).sort_values("mean_abs_SHAP", ascending=False)
    sh.insert(0, "rank", range(1, d + 1))
    sh.round(6).to_csv(out_dir / "C_shap_LR_band_out_of_fold.csv", index=False, encoding="utf-8-sig")
    gsh = {gname: [100 * fi[[i for i, f in enumerate(FEATURES_FE) if group(f) == gname]].sum() / fi.sum()
                   for fi in fold_imp] for gname in ("Microaneurysm", "Exudate", "Other")}
    pair = [spearmanr(fold_imp[a], fold_imp[b]).statistic for a in range(5) for b in range(a + 1, 5)]
    shap.summary_plot(sv_all, pd.DataFrame(z_all, columns=FEATURES_FE), feature_names=FEATURES_FE, show=False,
                      max_display=15, plot_size=(7.5, 6.5))
    fig = plt.gcf()
    fig.axes[0].set_title(f"Out-of-fold SHAP summary – LR-band (all {n} records)", fontsize=10)
    fig.axes[0].set_xlabel("SHAP value (impact on log-odds of class 1)")
    savefig(fig, fig_dir / "fig_shap_LR_band_beeswarm.png")
    S += ["C. OUT-OF-FOLD SHAP, LR-band (exact linear SHAP on the log-odds scale, all records)"]
    for _, r in sh.head(12).iterrows():
        S.append(f"   {r['rank']:>2}. {r.feature:<20} [{r.group:<13}] mean|SHAP|={r.mean_abs_SHAP:.4f} "
                 f"({r.share_pct:.1f}%)  rank range {int(r.rank_min)}-{int(r.rank_max)}  {r.direction}")
    S += ["   Group shares per fold (mean ± SD): " + "; ".join(f"{g} {np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}%"
                                                         for g, v in gsh.items()),
          f"   Fold-to-fold Spearman agreement of importance vectors: mean {np.mean(pair):.3f} "
          f"(range {np.min(pair):.3f}-{np.max(pair):.3f})",
          "   Note: for a linear model, SHAP = coefficient x standardized value, so the direction of each feature",
          "   is the sign of its coefficient (rho is +1 or -1 by construction).", ""]

    # ------------------------------------------------------------------ D
    header("D. FINAL MODEL ON ALL DATA: COEFFICIENTS, ODDS RATIOS, VIF")
    final_search = tuned_lr_band().fit(X, y)
    C_final = final_search.best_params_["clf__C"]
    final = lr_final_pipe(C_final).fit(X, y)
    beta = final.named_steps["clf"].coef_.ravel()
    Bs = []
    for _ in range(N_BOOT_COEF):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        Bs.append(lr_final_pipe(C_final).fit(X.iloc[idx], y[idx]).named_steps["clf"].coef_.ravel())
    Bs = np.array(Bs)
    Z = final[:-1].transform(X)
    corr = np.corrcoef(Z, rowvar=False)
    try:
        vif = np.diag(np.linalg.inv(corr))
    except np.linalg.LinAlgError:
        vif = np.full(len(corr), np.nan)
    sd_raw = pd.DataFrame(to_bands(X), columns=FEATURES_FE).std(ddof=0).to_numpy()
    coef = pd.DataFrame({"feature": FEATURES_FE, "group": [group(f) for f in FEATURES_FE],
                         "coef_std": beta, "coef_CI95_low": np.percentile(Bs, 2.5, axis=0),
                         "coef_CI95_high": np.percentile(Bs, 97.5, axis=0),
                         "OR_per_SD": np.exp(beta), "OR_CI95_low": np.exp(np.percentile(Bs, 2.5, axis=0)),
                         "OR_CI95_high": np.exp(np.percentile(Bs, 97.5, axis=0)),
                         "sign_stability_pct": 100 * np.mean(np.sign(Bs) == np.sign(beta), axis=0),
                         "OR_per_unit": np.exp(beta / sd_raw),
                         "OR_per_unit_CI95_low": np.exp(np.percentile(Bs, 2.5, axis=0) / sd_raw),
                         "OR_per_unit_CI95_high": np.exp(np.percentile(Bs, 97.5, axis=0) / sd_raw),
                         "VIF": vif}).reindex(np.argsort(-np.abs(beta)))
    coef.round(5).to_csv(out_dir / "D_final_coefficients_odds_ratios.csv", index=False, encoding="utf-8-sig")
    joblib.dump({"pipeline": final, "C": C_final, "features_in": CUR_FEATS, "features_model": FEATURES_FE,
                 "note": "L2 logistic regression with MA confidence-band features, trained on all records; "
                         "input = DataFrame with the 19 UCI features (descriptive names)."},
                out_dir / "final_model_LR_band.pkl")

    fig, ax = plt.subplots(figsize=(6.4, 0.3 * d + 1.4))
    cs = coef.iloc[::-1]
    yy = np.arange(len(cs))
    ax.errorbar(cs.OR_per_SD, yy, xerr=[cs.OR_per_SD - cs.OR_CI95_low, cs.OR_CI95_high - cs.OR_per_SD],
                fmt="o", ms=4, color="#2a6f97", ecolor="#8aa9c1", capsize=2)
    ax.axvline(1, ls="--", color="grey", lw=0.8)
    ax.set_xscale("log")
    lo, hi = cs.OR_CI95_low.min(), cs.OR_CI95_high.max()
    cand = [0.1, 0.25, 0.5, 1, 2, 4, 10, 20, 50]
    ticks = [t for t in cand if lo / 1.3 <= t <= hi * 1.3] or [1]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(yy, cs.feature, fontsize=8)
    ax.set_xlabel("Odds ratio per 1 SD (log scale), bootstrap 95% CI")
    ax.set_title(f"Final LR-band model (C = {C_final:.3g}, all {n} records)", fontsize=10)
    savefig(fig, fig_dir / "fig_odds_ratios_LR_band.png")

    S += [f"D. FINAL MODEL ON ALL DATA (C = {C_final:.4g}); standardized coefficients, odds ratio per SD, "
          f"bootstrap 95% CI ({len(Bs)} resamples), sign stability, VIF"]
    for _, r in coef.iterrows():
        S.append(f"   {r.feature:<20} [{r.group:<13}] beta={r.coef_std:+.3f} [{r.coef_CI95_low:+.3f}, "
                 f"{r.coef_CI95_high:+.3f}]  OR={r.OR_per_SD:.3f} [{r.OR_CI95_low:.3f}, {r.OR_CI95_high:.3f}]  "
                 f"sign stable {r.sign_stability_pct:.0f}%  VIF={r.VIF:.1f}"
                 + (f"  OR per additional lesion={r.OR_per_unit:.3f} [{r.OR_per_unit_CI95_low:.3f}, "
                    f"{r.OR_per_unit_CI95_high:.3f}]" if r.feature in BANDS else ""))
    S.append("")

    # ------------------------------------------------------------------ E
    ma = X[MA_COLS].to_numpy()
    mono = np.all(np.diff(ma, axis=1) <= 0, axis=1)
    bands_all = pd.DataFrame(to_bands(X), columns=FEATURES_FE)[BANDS]
    S += ["E. MONOTONICITY OF MA COUNTS ACROSS CONFIDENCE LEVELS",
          f"   records with MA_a0.5 >= MA_a0.6 >= ... >= MA_a1.0: {mono.sum()} of {n} ({100 * mono.mean():.1f}%)",
          "   band counts (mean ± SD, % of records with a negative value): "
          + "; ".join(f"{b} {bands_all[b].mean():.2f} ± {bands_all[b].std():.2f} ({100 * (bands_all[b] < 0).mean():.1f}%)"
                      for b in BANDS),
          "   pairwise Pearson correlation among band features: "
          f"max |r| = {np.max(np.abs(np.corrcoef(bands_all.to_numpy(), rowvar=False) - np.eye(6))):.3f}", ""]
    (out_dir / "lr_band_summary.txt").write_text("\n".join(S), encoding="utf-8")
    log(f"\n  saved: lr_band_summary.txt\nTotal time: {(time.time()-t0)/60:.1f} min\nOutputs: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
