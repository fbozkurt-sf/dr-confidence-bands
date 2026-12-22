# -*- coding: utf-8 -*-
"""
Revision analyses requested by the advisor (Diabetic Retinopathy Debrecen dataset)

Primary feature set: 17 features (AMFM_result and pre_screening excluded); --feature-set 19 repeats
everything with all 19 features as a sensitivity analysis.

  A. Mechanism test (advisor item 2): do tree ensembles improve when the cumulative microaneurysm
     (MA) counts are given as confidence-band counts?  XGBoost and LightGBM with raw MA counts vs
     with MA bands (and with MA + exudate bands).
  B. Non-linear but interpretable models (item 3): Explainable Boosting Machine (EBM) and
     spline logistic regression, compared with LR-band.
  C. Exudate representation (item 5): LR-band with log-transformed exudates and with exudate
     bands (EX_1 - EX_2, ..., EX_8).
  D. Monotone-constrained XGBoost (item 4): signs of the constraints are estimated inside each
     training set (Spearman correlation with the label), never from test data.
  E. All candidates: 10 x 5 repeated stratified CV, corrected resampled t-tests (Nadeau & Bengio)
     against LR-band (Holm within each metric), and nested model selection among all candidates
     on the 5 primary folds (inner 3-fold CV, ROC-AUC).
  F. Optional (--optuna N): nested Optuna tuning of XGBoost and LightGBM (raw and MA-band
     features), N trials per outer fold, inner 3-fold CV, on the 5 primary folds.

Every transformation is label-free and stateless, or fitted inside the training data only.
Run:  python dr_revision_models.py --data C:\\diabetic\\messidor_features.arff
      python dr_revision_models.py --data ... --optuna 100      (adds part F; slower)
      python dr_revision_models.py --data ... --feature-set 19   (sensitivity analysis)
Packages: numpy pandas scipy scikit-learn xgboost lightgbm matplotlib interpret optuna
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import loguniform, spearmanr
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, matthews_corrcoef, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_PATH = Path(r"C:\diabetic\messidor_features.arff")
OUT_DIR = Path(r"C:\diabetic\DR_Results_Claude\revision_models")
RS = 42
N_SPLITS, N_REPEATS = 5, 10
TUNING_ITER, TUNING_INNER, SEL_INNER = 15, 3, 3

UCI_NAMES = (["quality", "pre_screening"] + [f"MA_a{a}" for a in ("0.5", "0.6", "0.7", "0.8", "0.9", "1.0")]
             + [f"EX_{i}" for i in range(1, 9)] + ["macula_OD_distance", "OD_diameter", "AMFM_result"])
SYSTEM_FEATURES = ["AMFM_result", "pre_screening"]
MA_COLS = [f"MA_a{a}" for a in ("0.5", "0.6", "0.7", "0.8", "0.9", "1.0")]
EX_COLS = [f"EX_{i}" for i in range(1, 9)]
MA_BANDS = ["MA_band_0.5-0.6", "MA_band_0.6-0.7", "MA_band_0.7-0.8", "MA_band_0.8-0.9", "MA_band_0.9-1.0",
            "MA_band_1.0"]
EX_BANDS = [f"EX_band_{i}-{i + 1}" for i in range(1, 8)] + ["EX_band_8"]
BINARY = ["quality", "pre_screening", "AMFM_result"]
LINES = []


def log(s=""):
    print(s, flush=True)
    LINES.append(s)


# ----------------------------------------------------------------------------- data
def load(path, feature_set):
    from scipy.io import arff
    raw, _ = arff.loadarff(str(path))
    df = pd.DataFrame(raw)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.decode() if isinstance(v, bytes) else v)
        df[c] = pd.to_numeric(df[c])
    tgt = next((c for c in df.columns if str(c).lower() == "class"), df.columns[-1])
    feats = [c for c in df.columns if c != tgt]
    df = df.rename(columns={**dict(zip(feats, UCI_NAMES)), tgt: "Class"}).drop_duplicates().reset_index(drop=True)
    cols = [f for f in UCI_NAMES if not (feature_set == "17" and f in SYSTEM_FEATURES)]
    return df[cols].astype(float), df["Class"].astype(int).to_numpy()


# ----------------------------------------------------------------------------- representations
def represent(X, ma="raw", ex="raw"):
    """Label-free re-expression of the MA and EX features (stateless, so no leakage)."""
    df = pd.DataFrame(X).copy()
    if ma == "band":
        m = df[MA_COLS].to_numpy(float)
        for j, n in enumerate(MA_BANDS):
            df[n] = m[:, j] - m[:, j + 1] if j < 5 else m[:, 5]
        df = df.drop(columns=MA_COLS)
    if ex == "log":
        for c in EX_COLS:
            df[c] = np.log1p(np.clip(df[c].to_numpy(float), 0, None))
    elif ex == "band":
        e = df[EX_COLS].to_numpy(float)
        for j, n in enumerate(EX_BANDS):
            df[n] = e[:, j] - e[:, j + 1] if j < 7 else e[:, 7]
        df = df.drop(columns=EX_COLS)
    return df


def rep_step(ma, ex):
    return ("represent", FunctionTransformer(represent, kw_args={"ma": ma, "ex": ex}, validate=False))


class FoldWeightedXGB(XGBClassifier):
    """XGBoost with scale_pos_weight computed from the class counts of the data passed to fit."""

    def fit(self, X, y, **kw):
        y = np.asarray(y)
        self.set_params(scale_pos_weight=float((y == 0).sum()) / float((y == 1).sum()))
        return super().fit(X, y, **kw)


class MonotoneXGB(ClassifierMixin, BaseEstimator):
    """XGBoost with monotone constraints whose signs are estimated on the training data only
    (sign of the Spearman correlation with the label; 0 if |rho| < threshold or binary feature)."""

    def __init__(self, threshold=0.05, random_state=RS):
        self.threshold, self.random_state = threshold, random_state

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = np.asarray(y)
        signs = []
        for c in X.columns:
            v = X[c].to_numpy(float)
            if np.unique(v).size <= 2 or np.std(v) == 0:
                signs.append(0)
                continue
            r = spearmanr(v, y).statistic
            signs.append(0 if not np.isfinite(r) or abs(r) < self.threshold else int(np.sign(r)))
        self.constraints_ = dict(zip(X.columns, signs))
        self.model_ = FoldWeightedXGB(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                                      colsample_bytree=0.8, eval_metric="logloss", random_state=self.random_state,
                                      n_jobs=-1, verbosity=0,
                                      monotone_constraints="(" + ",".join(map(str, signs)) + ")")
        self.model_.fit(X.to_numpy(float), y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(pd.DataFrame(X).to_numpy(float))

    def predict(self, X):
        return self.model_.predict(pd.DataFrame(X).to_numpy(float))


def xgb():
    return FoldWeightedXGB(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                           eval_metric="logloss", random_state=RS, n_jobs=-1, verbosity=0)


def lgbm():
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, class_weight="balanced", random_state=RS, n_jobs=-1, verbose=-1)


def tuned_lr(ma="raw", ex="raw"):
    pipe = Pipeline([rep_step(ma, ex), ("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RS))])
    return RandomizedSearchCV(pipe, {"clf__C": loguniform(1e-3, 1e2)}, n_iter=TUNING_ITER, scoring="roc_auc",
                              n_jobs=1, random_state=RS,
                              cv=StratifiedKFold(TUNING_INNER, shuffle=True, random_state=RS))


def spline_cols(X):
    df = pd.DataFrame(X)
    return [c for c in df.columns if c not in BINARY and df[c].nunique() > 5]


class SplineLR(ClassifierMixin, BaseEstimator):
    """L2 logistic regression on cubic spline bases (4 knots at training quantiles) of the
    continuous features; C tuned by inner CV on the data passed to fit."""

    def __init__(self, ex="log", n_knots=4, random_state=RS):
        self.ex, self.n_knots, self.random_state = ex, n_knots, random_state

    def fit(self, X, y):
        X = represent(X, "band", self.ex)
        cont = spline_cols(X)
        other = [c for c in X.columns if c not in cont]
        pre = ColumnTransformer([("spl", SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                                            extrapolation="linear"), cont),
                                 ("pass", "passthrough", other)])
        pipe = Pipeline([("pre", pre), ("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=5000, class_weight="balanced",
                                                    random_state=self.random_state))])
        self.search_ = RandomizedSearchCV(pipe, {"clf__C": loguniform(1e-3, 1e2)}, n_iter=TUNING_ITER,
                                          scoring="roc_auc", n_jobs=1, random_state=self.random_state,
                                          cv=StratifiedKFold(TUNING_INNER, shuffle=True,
                                                             random_state=self.random_state)).fit(X, y)
        self.classes_ = self.search_.classes_
        return self

    def predict_proba(self, X):
        return self.search_.predict_proba(represent(X, "band", self.ex))

    def predict(self, X):
        return self.search_.predict(represent(X, "band", self.ex))


EBM_KW = {}


def ebm(ma, ex):
    from interpret.glassbox import ExplainableBoostingClassifier
    return Pipeline([rep_step(ma, ex), ("clf", ExplainableBoostingClassifier(random_state=RS, n_jobs=-1, **EBM_KW))])


def tree(model, ma, ex):
    return Pipeline([rep_step(ma, ex), ("clf", model)])


def candidates():
    return {
        "LR-band (MA bands)": lambda: tuned_lr("band", "raw"),
        "Logistic regression (raw)": lambda: tuned_lr("raw", "raw"),
        "LR-band + log exudates": lambda: tuned_lr("band", "log"),
        "LR-band + exudate bands": lambda: tuned_lr("band", "band"),
        "Spline LR (MA bands)": lambda: SplineLR(ex="raw"),
        "Spline LR (MA bands, log exudates)": lambda: SplineLR(ex="log"),
        "EBM (raw)": lambda: ebm("raw", "raw"),
        "EBM (MA bands, log exudates)": lambda: ebm("band", "log"),
        "XGBoost (raw)": lambda: tree(xgb(), "raw", "raw"),
        "XGBoost (MA bands)": lambda: tree(xgb(), "band", "raw"),
        "XGBoost (MA + exudate bands)": lambda: tree(xgb(), "band", "band"),
        "LightGBM (raw)": lambda: tree(lgbm(), "raw", "raw"),
        "LightGBM (MA bands)": lambda: tree(lgbm(), "band", "raw"),
        "Monotone XGBoost (MA bands)": lambda: tree(MonotoneXGB(), "band", "raw"),
    }


REF = "LR-band (MA bands)"
PAIRS = [("XGBoost (MA bands)", "XGBoost (raw)"), ("XGBoost (MA + exudate bands)", "XGBoost (raw)"),
         ("LightGBM (MA bands)", "LightGBM (raw)"), ("LR-band (MA bands)", "Logistic regression (raw)"),
         ("EBM (MA bands, log exudates)", "EBM (raw)"), ("LR-band + log exudates", "LR-band (MA bands)"),
         ("LR-band + exudate bands", "LR-band (MA bands)"),
         ("Spline LR (MA bands)", "LR-band (MA bands)"),
         ("Spline LR (MA bands, log exudates)", "LR-band + log exudates")]


# ----------------------------------------------------------------------------- metrics and tests
def metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"ROC_AUC": roc_auc_score(y, prob), "Balanced_accuracy": balanced_accuracy_score(y, pred),
            "Sensitivity": recall_score(y, pred), "Specificity": tn / (tn + fp), "F1": f1_score(y, pred),
            "Accuracy": accuracy_score(y, pred), "MCC": matthews_corrcoef(y, pred), "Brier": brier_score_loss(y, prob)}


def fit_eval(est, X, y, tr, te):
    est.fit(X.iloc[tr], y[tr])
    prob = est.predict_proba(X.iloc[te])[:, 1]
    return metrics(y[te], (prob >= 0.5).astype(int), prob)


def corrected_t(d, n_tr, n_te):
    k, m, s2 = len(d), float(np.mean(d)), float(np.var(d, ddof=1))
    if s2 == 0:
        return m, np.nan
    t = m / np.sqrt((1 / k + n_te / n_tr) * s2)
    return m, 2 * stats.t.sf(abs(t), k - 1)


def holm(p):
    p = np.asarray(p, float)
    order, adj, run, m = np.argsort(p), np.empty(len(p)), 0.0, len(p)
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


# ----------------------------------------------------------------------------- Optuna (part F)
def optuna_nested(X, y, splits, n_trials):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def space(trial, kind):
        if kind == "xgb":
            return FoldWeightedXGB(
                n_estimators=trial.suggest_int("n_estimators", 100, 800),
                max_depth=trial.suggest_int("max_depth", 2, 8),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                subsample=trial.suggest_float("subsample", 0.5, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                min_child_weight=trial.suggest_float("min_child_weight", 1, 20, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 30, log=True),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                gamma=trial.suggest_float("gamma", 1e-3, 5, log=True),
                eval_metric="logloss", random_state=RS, n_jobs=-1, verbosity=0)
        return LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800),
            num_leaves=trial.suggest_int("num_leaves", 4, 64),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 80),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            class_weight="balanced", random_state=RS, n_jobs=-1, verbose=-1)

    rows = []
    for kind in ("xgb", "lgbm"):
        for ma in ("raw", "band"):
            name = f"{'XGBoost' if kind == 'xgb' else 'LightGBM'} Optuna ({'MA bands' if ma == 'band' else 'raw'})"
            for k, (tr, te) in enumerate(splits, 1):
                Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
                inner = list(StratifiedKFold(TUNING_INNER, shuffle=True, random_state=RS).split(Xtr, ytr))

                def objective(trial):
                    model = space(trial, kind)
                    return np.mean([roc_auc_score(ytr[ite], tree(clone(model), ma, "raw").fit(
                        Xtr.iloc[itr], ytr[itr]).predict_proba(Xtr.iloc[ite])[:, 1]) for itr, ite in inner])

                study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RS))
                study.optimize(objective, n_trials=n_trials)
                best = space(optuna.trial.FixedTrial(study.best_params), kind)
                m = fit_eval(tree(best, ma, "raw"), X, y, tr, te)
                rows.append({"Model": name, "Fold": k, "inner_AUC": study.best_value, **m})
            cur = pd.DataFrame([r for r in rows if r["Model"] == name])
            log(f"   {name:<36} outer AUC {cur.ROC_AUC.mean():.4f} ± {cur.ROC_AUC.std():.4f} "
                f"(inner {cur.inner_AUC.mean():.4f})  ({(time.time() - T0) / 60:.1f} min)")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--feature-set", choices=["17", "19"], default="17")
    ap.add_argument("--optuna", type=int, default=0, help="Optuna trials per outer fold (0 = skip part F)")
    ap.add_argument("--quick", action="store_true", help="fast test run (2 x 5 CV, few tuning candidates)")
    a = ap.parse_args()
    if a.quick:
        N_REPEATS, TUNING_ITER = 1, 3
        EBM_KW.update(outer_bags=2, interactions=0, max_rounds=500)
    OUT = a.out / f"features_{a.feature_set}"
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    import sklearn, xgboost, lightgbm, interpret
    X, y = load(a.data, a.feature_set)
    log(f"REVISION ANALYSES - {len(X.columns)} features ({'AMFM_result and pre_screening excluded' if a.feature_set == '17' else 'all features'})"
        + ("  [QUICK TEST RUN - do not report]" if a.quick else ""))
    log(f"Data: {a.data}; n = {len(y)} (class 1: {int(y.sum())}); python {sys.version.split()[0]}, scikit-learn "
        f"{sklearn.__version__}, xgboost {xgboost.__version__}, lightgbm {lightgbm.__version__}, interpret {interpret.__version__}")
    e = X[EX_COLS].to_numpy()
    log(f"Exudate values non-increasing from EX_1 to EX_8 in {np.all(np.diff(e, axis=1) <= 1e-12, axis=1).mean() * 100:.1f}% "
        "of records (exudate bands are non-negative only where this holds)")

    cands = candidates()
    splits = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=RS).split(X, y))
    rsplits = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RS).split(X, y))
    n_tr, n_te = len(rsplits[0][0]), len(rsplits[0][1])

    # ---- repeated CV
    log(f"\nE1. REPEATED STRATIFIED CV ({N_REPEATS} x {N_SPLITS}); mean ± SD; corrected 95% CI for ROC-AUC")
    rows = []
    for name, make in cands.items():
        for s, (tr, te) in enumerate(rsplits):
            rows.append({"Model": name, "Split": s, **fit_eval(make(), X, y, tr, te)})
        c = pd.DataFrame([r for r in rows if r["Model"] == name])
        log(f"   {name:<36} AUC {c.ROC_AUC.mean():.4f} ± {c.ROC_AUC.std():.4f}  ({(time.time() - T0) / 60:.1f} min)")
    rep = pd.DataFrame(rows)
    rep.round(6).to_csv(OUT / "rev_repeated_cv_all_splits.csv", index=False, encoding="utf-8-sig")
    tq = stats.t.ppf(0.975, len(rsplits) - 1)
    summ = []
    for name in cands:
        c = rep[rep.Model == name]
        se = np.sqrt((1 / len(rsplits) + n_te / n_tr) * c.ROC_AUC.var(ddof=1))
        summ.append({"Model": name, **{f"{m}_mean": c[m].mean() for m in metrics(np.array([0, 1]), np.array([0, 1]), np.array([.2, .8]))},
                     **{f"{m}_sd": c[m].std() for m in ("ROC_AUC", "Balanced_accuracy", "Sensitivity", "Specificity", "F1", "Brier")},
                     "AUC_CI_low": c.ROC_AUC.mean() - tq * se, "AUC_CI_high": c.ROC_AUC.mean() + tq * se})
    summ = pd.DataFrame(summ).sort_values("ROC_AUC_mean", ascending=False)
    summ.round(6).to_csv(OUT / "rev_repeated_cv_summary.csv", index=False, encoding="utf-8-sig")
    log("   " + f"{'Model':<36}{'ROC-AUC [95% CI]':>32}{'BalAcc':>9}{'Sens':>8}{'Spec':>8}{'F1':>8}{'Brier':>8}")
    for _, r in summ.iterrows():
        log("   " + f"{r.Model:<36}{r.ROC_AUC_mean:>9.4f} ± {r.ROC_AUC_sd:.4f} [{r.AUC_CI_low:.3f}, {r.AUC_CI_high:.3f}]"
            f"{r.Balanced_accuracy_mean:>9.4f}{r.Sensitivity_mean:>8.4f}{r.Specificity_mean:>8.4f}{r.F1_mean:>8.4f}{r.Brier_mean:>8.4f}")

    # ---- tests vs LR-band (Holm over all other candidates, per metric)
    log(f"\nE2. CORRECTED RESAMPLED t-TESTS vs {REF} (candidate minus LR-band; Holm over {len(cands) - 1} comparisons per metric)")
    base = rep[rep.Model == REF].sort_values("Split")
    tt = []
    for name in cands:
        if name == REF:
            continue
        o = rep[rep.Model == name].sort_values("Split")
        r = {"Model": name}
        for m in ("ROC_AUC", "Balanced_accuracy", "Brier"):
            r[f"{m}_diff"], r[f"{m}_p"] = corrected_t(o[m].to_numpy() - base[m].to_numpy(), n_tr, n_te)
        tt.append(r)
    tt = pd.DataFrame(tt)
    for m in ("ROC_AUC", "Balanced_accuracy", "Brier"):
        tt[f"{m}_p_Holm"] = holm(tt[f"{m}_p"].to_numpy())
    tt.round(6).to_csv(OUT / "rev_ttests_vs_LR_band.csv", index=False, encoding="utf-8-sig")
    for _, r in tt.iterrows():
        log(f"   {r.Model:<36} dAUC {r.ROC_AUC_diff:+.4f} (p_adj {r.ROC_AUC_p_Holm:.3f})  dBalAcc "
            f"{r.Balanced_accuracy_diff:+.4f} (p_adj {r.Balanced_accuracy_p_Holm:.3f})  dBrier {r.Brier_diff:+.4f} "
            f"(p_adj {r.Brier_p_Holm:.3f})")

    # ---- specific paired questions (mechanism test etc.), Holm over these pairs
    log(f"\nE3. PREDEFINED PAIRED QUESTIONS (first minus second; Holm over {len(PAIRS)} pairs)")
    pr = []
    for a_, b_ in PAIRS:
        da = rep[rep.Model == a_].sort_values("Split")
        db = rep[rep.Model == b_].sort_values("Split")
        d, p = corrected_t(da.ROC_AUC.to_numpy() - db.ROC_AUC.to_numpy(), n_tr, n_te)
        pr.append({"First": a_, "Second": b_, "dAUC": d, "p": p})
    pr = pd.DataFrame(pr)
    pr["p_Holm"] = holm(pr.p.to_numpy())
    pr.round(6).to_csv(OUT / "rev_paired_questions.csv", index=False, encoding="utf-8-sig")
    for _, r in pr.iterrows():
        log(f"   {r.First:<34} vs {r.Second:<28} dAUC {r.dAUC:+.4f}  p {r.p:.3f}  p_Holm {r.p_Holm:.3f}")

    # ---- nested model selection among all candidates
    log(f"\nE4. NESTED MODEL SELECTION AMONG ALL {len(cands)} CANDIDATES (primary 5 folds; inner {SEL_INNER}-fold CV, ROC-AUC)")
    sel = []
    for k, (tr, te) in enumerate(splits, 1):
        Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
        inner = list(StratifiedKFold(SEL_INNER, shuffle=True, random_state=RS).split(Xtr, ytr))
        sc = {n: np.mean([fit_eval(mk(), Xtr, ytr, itr, ite)["ROC_AUC"] for itr, ite in inner]) for n, mk in cands.items()}
        ch = max(sc, key=sc.get)
        m = fit_eval(cands[ch](), X, y, tr, te)
        sel.append({"Fold": k, "Chosen": ch, "Inner_AUC": sc[ch], **m})
        log(f"   fold {k}: chose {ch:<36} inner AUC {sc[ch]:.4f}  outer AUC {m['ROC_AUC']:.4f}  ({(time.time() - T0) / 60:.1f} min)")
    sel = pd.DataFrame(sel)
    sel.round(6).to_csv(OUT / "rev_nested_selection.csv", index=False, encoding="utf-8-sig")
    log(f"   Selection procedure: AUC {sel.ROC_AUC.mean():.4f} ± {sel.ROC_AUC.std():.4f}, BalAcc {sel.Balanced_accuracy.mean():.4f}, "
        f"Sens {sel.Sensitivity.mean():.4f}, Spec {sel.Specificity.mean():.4f}; chosen: {sel.Chosen.value_counts().to_dict()}")

    # ---- figure
    order = list(summ.Model)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    bp = ax.boxplot([rep[rep.Model == m].ROC_AUC for m in order], vert=False, patch_artist=True, widths=0.6,
                    medianprops={"color": "black"})
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor("#c0504d" if m == REF else "#2a6f97" if ("XGBoost" in m or "LightGBM" in m) else "#8aa9c1")
    ax.set_yticks(range(1, len(order) + 1), order, fontsize=8.5)
    ax.set_xlabel("ROC-AUC per test fold")
    ax.set_title(f"ROC-AUC across {len(rsplits)} test folds ({len(X.columns)} features)\n"
                 "red = LR-band (reference); dark blue = tree ensembles; light blue = other models", fontsize=9.5)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "figures" / "fig_revision_models_auc.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- optional Optuna
    if a.optuna > 0:
        log(f"\nF. NESTED OPTUNA TUNING ({a.optuna} trials per outer fold, inner {TUNING_INNER}-fold CV), primary 5 folds")
        opt = optuna_nested(X, y, splits, a.optuna)
        opt.round(6).to_csv(OUT / "rev_optuna_nested.csv", index=False, encoding="utf-8-sig")
        lr_primary = np.mean([fit_eval(cands[REF](), X, y, tr, te)["ROC_AUC"] for tr, te in splits])
        log(f"   LR-band on the same 5 folds: AUC {lr_primary:.4f}")

    log(f"\nTotal time {(time.time() - T0) / 60:.1f} min")
    (OUT / "revision_summary.txt").write_text("\n".join(LINES), encoding="utf-8")
