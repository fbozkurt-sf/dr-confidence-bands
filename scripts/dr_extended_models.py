# -*- coding: utf-8 -*-
"""
Extended model comparison for:
Confidence-band representation of multi-threshold lesion counts and validation-induced
optimism in diabetic retinopathy sign classification (Diabetic Retinopathy Debrecen)

Tests whether other, predefined methods discriminate better than the reference
model of the paper (XGBoost with RFECV), WITHOUT optimistic selection bias:

  Candidates (fixed in advance)
    1  XGBoost + RFECV (reference; identical to the main analysis)
    2  Logistic regression (L2, C tuned)
    3  Logistic regression + engineered features
    4  SVM-RBF (C, gamma tuned)
    5  SVM-RBF + engineered features
    6  XGBoost + engineered features
    7  Soft-voting ensemble: tuned SVM + XGBoost + LightGBM
    8  Soft-voting ensemble + engineered features

  Engineered features (defined from the documented feature meanings only, no
  use of the class label): mean log microaneurysm count, high/low-confidence
  microaneurysm ratio, microaneurysm count drop (alpha 0.5 -> 1.0), exudate sum,
  exudate maximum.

  Part 1  10 x 5 repeated stratified CV of every candidate; corrected
          resampled t-tests (Nadeau & Bengio) vs the reference, Holm-adjusted.
          All tuning runs in an inner CV inside each training fold.
  Part 2  Nested model selection: in each outer fold an inner CV chooses ONE
          candidate by ROC-AUC; the outer test fold scores that choice. This is
          the unbiased estimate of "pick the best of these methods".

Run  : python dr_extended_models.py   [--data file.arff] [--out folder] [--quick]
Packages: same as dr_analysis.py
Expected run time on a normal PC: roughly 30-60 minutes.
"""

import argparse
import importlib.util
import re
import sys
import time
import warnings
from pathlib import Path

DATA_PATH = Path(r"C:\diabetic\messidor_features.arff")
OUT_DIR = Path(r"C:\diabetic\DR_results\extended_models")

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10
RFE_INNER_SPLITS = 5
RFE_MIN_FEATURES = 3
TUNING_ITER = 15
TUNING_INNER_SPLITS = 3
SELECTION_INNER_SPLITS = 3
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


def main() -> None:
    global N_REPEATS, TUNING_ITER
    ap = argparse.ArgumentParser(description="Extended model comparison")
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--quick", action="store_true", help="fast test run")
    ap.add_argument("--feature-set", choices=["17", "19"], default="17",
                    help="17 = without AMFM_result and pre_screening (primary analysis); 19 = all features")
    args = ap.parse_args()
    if args.quick:
        N_REPEATS, TUNING_ITER = 1, 3
    out_dir = args.out / f"features_{args.feature_set}"
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    header("0. DATA (same preprocessing as the main analysis)")
    df = load_data(args.data)
    target_col = next((c for c in df.columns if c.lower() == "class"), df.columns[-1])
    raw = [c for c in df.columns if c != target_col]
    if len(raw) != len(UCI_NAMES):
        sys.exit("ERROR: this script expects the 19 documented UCI features.")
    df = df.rename(columns={**dict(zip(raw, UCI_NAMES)), target_col: "Class"}).dropna(subset=["Class"])
    cls = sorted(df["Class"].unique())
    df["Class"] = (df["Class"] == cls[1]).astype(int)
    impute = bool(df[UCI_NAMES].isna().any().any())
    if impute:
        sys.exit("ERROR: missing values found; this script assumes complete data (as in the main analysis).")
    df = df.drop_duplicates().reset_index(drop=True)
    feats = [f for f in UCI_NAMES if not (args.feature_set == "17" and f in SYSTEM_FEATURES)]
    X, y = df[feats].astype(float), df["Class"].to_numpy()
    log(f"  feature set: {len(feats)} features")
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    models = base_models(n_neg / n_pos)
    cands = candidates(models, impute)
    ref = "XGBoost + RFECV (reference)"
    log(f"  {len(y)} observations; {len(cands)} candidates")

    # ---------------------------------------------------------------- Part 1
    header(f"1. REPEATED STRATIFIED CV ({N_REPEATS} x {N_SPLITS}) OF ALL CANDIDATES")
    rsplits = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                           random_state=RANDOM_STATE).split(X, y))
    rows = []
    for ci, (name, est) in enumerate(cands.items(), 1):
        for s, (tr, te) in enumerate(rsplits):
            try:
                m = fit_eval(clone(est), X, y, tr, te)
            except Exception as exc:
                sys.exit(f"ERROR in {name}, split {s}: {exc}")
            rows.append({"Candidate": name, "Split": s, "Repeat": s // N_SPLITS + 1, **m})
        cur = pd.DataFrame([r for r in rows if r["Candidate"] == name])
        log(f"  [{ci}/{len(cands)}] {name:<38} AUC {cur.ROC_AUC.mean():.4f} ± {cur.ROC_AUC.std():.4f}"
            f" | BalAcc {cur.Balanced_accuracy.mean():.4f}  ({(time.time() - t0) / 60:.1f} min)")
    rep = pd.DataFrame(rows)
    rep.round(6).to_csv(out_dir / "ext_repeated_cv_all_splits.csv", index=False, encoding="utf-8-sig")
    g = rep.groupby("Candidate", sort=False)
    summ = g[ALL_METRICS].mean().add_suffix("_mean").join(g[ALL_METRICS].std(ddof=1).add_suffix("_sd"))
    k, n_tr, n_te = len(rsplits), len(rsplits[0][0]), len(rsplits[0][1])
    tq = stats.t.ppf(0.975, k - 1)
    se = np.sqrt((1 / k + n_te / n_tr) * g["ROC_AUC"].var(ddof=1))
    summ["ROC_AUC_CI95_low"], summ["ROC_AUC_CI95_high"] = summ.ROC_AUC_mean - tq * se, summ.ROC_AUC_mean + tq * se
    summ = summ.sort_values("ROC_AUC_mean", ascending=False)
    summ.reset_index().round(6).to_csv(out_dir / "ext_repeated_cv_summary.csv", index=False, encoding="utf-8-sig")

    base = rep[rep.Candidate == ref].sort_values("Split")
    tt = []
    for name in cands:
        if name == ref:
            continue
        o = rep[rep.Candidate == name].sort_values("Split")
        r = {"Candidate": name}
        for mt in ("ROC_AUC", "Balanced_accuracy", "F1", "Brier"):
            r[f"{mt}_diff_vs_ref"], r[f"{mt}_t"], r[f"{mt}_p"] = corrected_ttest(
                o[mt].to_numpy() - base[mt].to_numpy(), n_tr, n_te)
        tt.append(r)
    tt = pd.DataFrame(tt)
    for mt in ("ROC_AUC", "Balanced_accuracy", "F1", "Brier"):
        tt[f"{mt}_p_Holm"] = holm(tt[f"{mt}_p"].to_numpy())
    tt.round(6).to_csv(out_dir / "ext_ttests_vs_reference.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 4.4))
    order = list(summ.index)
    bp = ax.boxplot([rep[rep.Candidate == c].ROC_AUC for c in order], patch_artist=True, widths=0.55,
                    medianprops={"color": "black"})
    for patch, c in zip(bp["boxes"], order):
        patch.set_facecolor("#c0504d" if c == ref else "#8aa9c1")
    ax.set_xticks(range(1, len(order) + 1), [c.replace(" (", "\n(").replace(" + ", "\n+ ") for c in order],
                  fontsize=7)
    ax.set_ylabel("ROC-AUC per test fold")
    ax.set_title(f"Extended comparison: ROC-AUC across {k} test folds (red = reference model)")
    ax.grid(axis="y", alpha=0.3)
    savefig(fig, out_dir / "figures" / "figE_extended_models_auc.png")

    # ---------------------------------------------------------------- Part 2
    header("2. NESTED MODEL SELECTION (unbiased estimate of 'choose the best candidate')")
    splits = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    sel_rows = []
    for fo, (tr, te) in enumerate(splits, 1):
        Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
        inner = list(StratifiedKFold(SELECTION_INNER_SPLITS, shuffle=True,
                                     random_state=RANDOM_STATE).split(Xtr, ytr))
        scores = {name: np.mean([fit_eval(clone(est), Xtr, ytr, itr, ite)["ROC_AUC"] for itr, ite in inner])
                  for name, est in cands.items()}
        chosen = max(scores, key=scores.get)
        m = fit_eval(clone(cands[chosen]), X, y, tr, te)
        ref_m = fit_eval(clone(cands[ref]), X, y, tr, te)
        sel_rows.append({"Outer_fold": fo, "Chosen_candidate": chosen, "Inner_AUC_of_chosen": scores[chosen],
                         **{f"selected_{a}": m[a] for a in ALL_METRICS},
                         **{f"reference_{a}": ref_m[a] for a in ALL_METRICS},
                         **{f"inner_AUC::{nm}": v for nm, v in scores.items()}})
        log(f"  outer fold {fo}: chose '{chosen}' (inner AUC {scores[chosen]:.4f}) -> outer AUC {m['ROC_AUC']:.4f}"
            f" | reference {ref_m['ROC_AUC']:.4f}  ({(time.time() - t0) / 60:.1f} min)")
    sel = pd.DataFrame(sel_rows)
    sel.round(6).to_csv(out_dir / "ext_nested_model_selection.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- summary
    S = ["EXTENDED MODEL COMPARISON", "=========================", f"Data: {args.data}",
         f"Settings: repeated CV {N_REPEATS}x{N_SPLITS}; tuning {TUNING_ITER} candidates x {TUNING_INNER_SPLITS}-fold"
         f" inner CV; nested selection {N_SPLITS} outer x {SELECTION_INNER_SPLITS} inner folds; seed {RANDOM_STATE}"
         + ("  [QUICK TEST RUN - do not report]" if args.quick else ""),
         f"Engineered features: {', '.join(ENGINEERED)}", "",
         f"1. REPEATED CV ({N_REPEATS} x {N_SPLITS}); mean ± SD; ROC-AUC with corrected 95% CI of the mean; sorted by ROC-AUC",
         "   " + f"{'Candidate':<38}{'ROC-AUC [95% CI]':>34}{'BalAcc':>16}{'Sens':>16}{'Spec':>16}{'F1':>16}"
         f"{'MCC':>16}{'Brier':>16}"]
    for name, r in summ.iterrows():
        S.append("   " + f"{name:<38}{r.ROC_AUC_mean:>9.4f} ± {r.ROC_AUC_sd:.4f} [{r.ROC_AUC_CI95_low:.3f}, "
                 f"{r.ROC_AUC_CI95_high:.3f}]" + "".join(f"{r[f'{m}_mean']:>9.4f} ± {r[f'{m}_sd']:.3f}" for m in
                 ("Balanced_accuracy", "Recall_Sensitivity", "Specificity", "F1", "MCC", "Brier")))
    S += ["", "   Corrected resampled t-tests vs the reference (candidate minus reference; Holm-adjusted):"]
    for _, r in tt.iterrows():
        S.append(f"   {r.Candidate:<38} dAUC={r.ROC_AUC_diff_vs_ref:+.4f} (p_adj={r.ROC_AUC_p_Holm:.3f})  "
                 f"dBalAcc={r.Balanced_accuracy_diff_vs_ref:+.4f} (p_adj={r.Balanced_accuracy_p_Holm:.3f})  "
                 f"dF1={r.F1_diff_vs_ref:+.4f} (p_adj={r.F1_p_Holm:.3f})  "
                 f"dBrier={r.Brier_diff_vs_ref:+.4f} (p_adj={r.Brier_p_Holm:.3f})")
    S += ["", "2. NESTED MODEL SELECTION (outer = the 5 folds of the main analysis)"]
    for _, r in sel.iterrows():
        S.append(f"   fold {r.Outer_fold}: chosen {r.Chosen_candidate:<38} outer AUC {r.selected_ROC_AUC:.4f}"
                 f"  (reference {r.reference_ROC_AUC:.4f})")
    S += [f"   Selection procedure : AUC {sel.selected_ROC_AUC.mean():.4f} ± {sel.selected_ROC_AUC.std():.4f}, "
          f"BalAcc {sel.selected_Balanced_accuracy.mean():.4f}, Sens {sel.selected_Recall_Sensitivity.mean():.4f}, "
          f"Spec {sel.selected_Specificity.mean():.4f}, F1 {sel.selected_F1.mean():.4f}",
          f"   Reference (same folds): AUC {sel.reference_ROC_AUC.mean():.4f} ± {sel.reference_ROC_AUC.std():.4f}, "
          f"BalAcc {sel.reference_Balanced_accuracy.mean():.4f}, Sens {sel.reference_Recall_Sensitivity.mean():.4f}, "
          f"Spec {sel.reference_Specificity.mean():.4f}, F1 {sel.reference_F1.mean():.4f}",
          f"   Candidates chosen: {sel.Chosen_candidate.value_counts().to_dict()}", ""]
    (out_dir / "extended_summary.txt").write_text("\n".join(S), encoding="utf-8")
    log(f"\n  saved: extended_summary.txt\nTotal time: {(time.time() - t0) / 60:.1f} min\nOutputs: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
