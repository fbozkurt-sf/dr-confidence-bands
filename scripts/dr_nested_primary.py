# -*- coding: utf-8 -*-
"""
Diabetic retinopathy (UCI Debrecen) - two additional analyses requested in review

A. Nested model selection over the EIGHT PRESPECIFIED configurations of the primary
   comparison (RF, SVM, XGBoost, LightGBM x {all features, RFECV}).
   In each outer training fold of the primary 5-fold CV, the eight configurations are
   compared by an inner stratified 5-fold CV using the SAME rule as the primary analysis
   (lowest mean rank over ROC-AUC, F1, sensitivity, specificity; ties -> ROC-AUC, F1).
   The winner is refitted on the outer training fold and evaluated once on the outer test
   fold. The outer test folds are never used for the choice.
   An ROC-AUC-only selection rule is reported as a secondary variant from the same inner CV.

B. Feature-provenance sensitivity analysis: every primary configuration, plain logistic
   regression and LR-band evaluated on the primary folds (and LR-band / LR / reference also
   in 10 x 5 repeated CV) with all 19 features and without AMFM_result and pre_screening.

No values are hard-coded: everything printed comes from the data.
Run:  python dr_nested_primary.py --data C:\\diabetic\\messidor_features.arff
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from scipy import stats
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_PATH = Path(r"C:\diabetic\messidor_features.arff")
OUT_DIR = Path(r"C:\diabetic\DR_Results_Claude\nested_primary_and_provenance")
RS = 42
N_SPLITS, INNER_SPLITS, N_REPEATS = 5, 5, 10
RFE_INNER, RFE_MIN = 5, 3
TUNING_ITER, TUNING_INNER = 15, 3
DROP = ["AMFM_result", "pre_screening"]

UCI_NAMES = (["quality", "pre_screening"] + [f"MA_a{a}" for a in ("0.5", "0.6", "0.7", "0.8", "0.9", "1.0")]
             + [f"EX_{i}" for i in range(1, 9)] + ["macula_OD_distance", "OD_diameter", "AMFM_result"])
MA_COLS = [f"MA_a{a}" for a in ("0.5", "0.6", "0.7", "0.8", "0.9", "1.0")]
BANDS = ["MA_band_0.5-0.6", "MA_band_0.6-0.7", "MA_band_0.7-0.8", "MA_band_0.8-0.9", "MA_band_0.9-1.0",
         "MA_band_1.0"]
SEL = ["ROC_AUC", "F1", "Sensitivity", "Specificity"]
LINES = []


def log(s=""):
    print(s, flush=True)
    LINES.append(s)


# ----------------------------------------------------------------------------- data
def load(path):
    from scipy.io import arff
    raw, _ = arff.loadarff(str(path))
    df = pd.DataFrame(raw)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.decode() if isinstance(v, bytes) else v)
        df[c] = pd.to_numeric(df[c])
    tgt = next((c for c in df.columns if str(c).lower() == "class"), df.columns[-1])
    feats = [c for c in df.columns if c != tgt]
    df = df.rename(columns={**dict(zip(feats, UCI_NAMES)), tgt: "Class"})
    df = df.drop_duplicates().reset_index(drop=True)
    return df[UCI_NAMES].astype(float), df["Class"].astype(int).to_numpy()


# ----------------------------------------------------------------------------- models
def tree_models(spw):
    return {
        "Random Forest": RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=RS, n_jobs=-1),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=RS),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="logloss", scale_pos_weight=spw,
                                 random_state=RS, n_jobs=-1, verbosity=0),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                                   random_state=RS, n_jobs=-1, verbose=-1),
    }


def primary_pipe(name, rfe, spw):
    steps = [("scaler", StandardScaler())]
    if rfe:
        steps.append(("rfe", RFECV(LogisticRegression(max_iter=5000, random_state=RS), step=1,
                                   min_features_to_select=RFE_MIN, scoring="roc_auc", n_jobs=1,
                                   cv=StratifiedKFold(RFE_INNER, shuffle=True, random_state=RS))))
    steps.append(("clf", clone(tree_models(spw)[name])))
    return Pipeline(steps)


CONFIGS = [(m, rfe) for rfe in (False, True) for m in ("Random Forest", "SVM", "XGBoost", "LightGBM")]


def cname(c):
    return f"{c[0]}, {'RFECV' if c[1] else 'all features'}"


def make_bands(cols):
    def f(X):
        df = pd.DataFrame(X, columns=cols)
        ma = df[MA_COLS].to_numpy(float)
        b = np.column_stack([ma[:, i] - ma[:, i + 1] for i in range(5)] + [ma[:, 5]])
        out = df.drop(columns=MA_COLS)
        for j, n in enumerate(BANDS):
            out[n] = b[:, j]
        return out.to_numpy(float)
    return f


def tuned_lr(cols=None):
    steps = ([("bands", FunctionTransformer(make_bands(cols), validate=False))] if cols else []) + [
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RS))]
    return RandomizedSearchCV(Pipeline(steps), {"clf__C": loguniform(1e-3, 1e2)}, n_iter=TUNING_ITER,
                              scoring="roc_auc", n_jobs=1, random_state=RS,
                              cv=StratifiedKFold(TUNING_INNER, shuffle=True, random_state=RS))


# ----------------------------------------------------------------------------- metrics
def metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Sensitivity": recall_score(y, pred), "Specificity": tn / (tn + fp), "F1": f1_score(y, pred),
            "ROC_AUC": roc_auc_score(y, prob), "Balanced_accuracy": balanced_accuracy_score(y, pred),
            "MCC": matthews_corrcoef(y, pred), "Brier": brier_score_loss(y, prob)}


def fit_eval(est, X, y, tr, te):
    est.fit(X.iloc[tr], y[tr])
    return metrics(y[te], est.predict(X.iloc[te]).astype(int), est.predict_proba(X.iloc[te])[:, 1])


def spw_of(y):
    return float((y == 0).sum()) / float((y == 1).sum())


def composite_choice(inner):
    """inner: DataFrame indexed by config name with mean inner-CV metrics -> chosen name (primary rule)."""
    r = pd.concat([inner[m].rank(ascending=False, method="average") for m in SEL], axis=1).mean(axis=1)
    t = inner.assign(rank=r).sort_values(["rank", "ROC_AUC", "F1"], ascending=[True, False, False])
    return t.index[0], t


def corrected_t(d, n_tr, n_te):
    k, m, s2 = len(d), float(np.mean(d)), float(np.var(d, ddof=1))
    t = m / np.sqrt((1 / k + n_te / n_tr) * s2)
    return m, 2 * stats.t.sf(abs(t), k - 1)


# ----------------------------------------------------------------------------- A
def nested_selection(X, y, splits, label):
    log(f"\nA. NESTED MODEL SELECTION OVER THE 8 PRESPECIFIED CONFIGURATIONS  [{label}]")
    log(f"   inner stratified {INNER_SPLITS}-fold CV on each outer training fold; primary selection rule")
    rows, all_outer = [], []
    for k, (tr, te) in enumerate(splits, 1):
        Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
        inner_splits = list(StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=RS).split(Xtr, ytr))
        inner = {}
        for c in CONFIGS:
            res = [fit_eval(primary_pipe(c[0], c[1], spw_of(ytr[itr])), Xtr, ytr, itr, ite)
                   for itr, ite in inner_splits]
            inner[cname(c)] = pd.DataFrame(res).mean()
        inner = pd.DataFrame(inner).T
        chosen, ranked = composite_choice(inner)
        chosen_auc = inner["ROC_AUC"].idxmax()
        # evaluate every configuration on the outer test fold (descriptive; not used for choice)
        outer = {}
        for c in CONFIGS:
            outer[cname(c)] = fit_eval(primary_pipe(c[0], c[1], spw_of(ytr)), X, y, tr, te)
            all_outer.append({"Fold": k, "Configuration": cname(c), **outer[cname(c)]})
        rows.append({"Fold": k, "Chosen_primary_rule": chosen, "Chosen_AUC_rule": chosen_auc,
                     **{f"outer_{m}": v for m, v in outer[chosen].items()},
                     **{f"outerAUCrule_{m}": v for m, v in outer[chosen_auc].items()}})
        log(f"   fold {k}: chosen = {chosen:<28} inner mean rank {ranked.loc[chosen, 'rank']:.2f}; "
            f"outer AUC {outer[chosen]['ROC_AUC']:.4f} | AUC-rule choice = {chosen_auc} "
            f"(outer AUC {outer[chosen_auc]['ROC_AUC']:.4f})")
        ranked.round(4).to_csv(OUT / f"A_inner_cv_fold{k}_{label}.csv", encoding="utf-8-sig")
    res = pd.DataFrame(rows)
    outer_all = pd.DataFrame(all_outer)
    res.round(6).to_csv(OUT / f"A_nested_selection_{label}.csv", index=False, encoding="utf-8-sig")
    outer_all.round(6).to_csv(OUT / f"A_outer_all_configs_{label}.csv", index=False, encoding="utf-8-sig")
    log("   Choice frequency (primary rule): " + ", ".join(f"{k} {v}/5" for k, v in
                                                          res.Chosen_primary_rule.value_counts().items()))
    log("   Choice frequency (AUC rule)    : " + ", ".join(f"{k} {v}/5" for k, v in
                                                          res.Chosen_AUC_rule.value_counts().items()))
    for m in ["ROC_AUC", "F1", "Sensitivity", "Specificity", "Accuracy", "Balanced_accuracy", "Brier"]:
        log(f"   Nested selection (primary rule) {m:<18} {res['outer_' + m].mean():.4f} ± "
            f"{res['outer_' + m].std(ddof=1):.4f}   per fold: "
            + ", ".join(f"{v:.3f}" for v in res['outer_' + m]))
    log(f"   Nested selection (AUC rule)     ROC_AUC            {res['outerAUCrule_ROC_AUC'].mean():.4f} ± "
        f"{res['outerAUCrule_ROC_AUC'].std(ddof=1):.4f}")
    agg = outer_all.groupby("Configuration")[["ROC_AUC", "F1", "Sensitivity", "Specificity"]].mean()
    r = pd.concat([agg[m].rank(ascending=False) for m in SEL], axis=1).mean(axis=1)
    agg = agg.assign(mean_rank=r).sort_values("mean_rank")
    log("   Same outer folds, every configuration (descriptive; this is how the reference was chosen):")
    for n_, row in agg.iterrows():
        log(f"     {n_:<28} AUC {row.ROC_AUC:.4f}  F1 {row.F1:.4f}  Sens {row.Sensitivity:.4f}  "
            f"Spec {row.Specificity:.4f}  mean rank {row.mean_rank:.2f}")
    best_post = agg.index[0]
    log(f"   Configuration ranked first on the outer folds: {best_post} "
        f"(AUC {agg.loc[best_post, 'ROC_AUC']:.4f}); optimism of choosing it on the test folds vs nested: "
        f"{agg.loc[best_post, 'ROC_AUC'] - res['outer_ROC_AUC'].mean():+.4f} ROC-AUC")
    return res


# ----------------------------------------------------------------------------- B
def provenance(X, y, splits, rsplits):
    log("\nB. SENSITIVITY ANALYSIS WITHOUT AMFM_result AND pre_screening")
    sets = {"all 19 features": list(X.columns), "without AMFM_result and pre_screening":
            [c for c in X.columns if c not in DROP]}
    rows = []
    for sname, cols in sets.items():
        Xs = X[cols]
        cands = {cname(c): (lambda c=c: lambda ytr: primary_pipe(c[0], c[1], spw_of(ytr)))() for c in CONFIGS}
        cands["Logistic regression"] = lambda ytr: tuned_lr()
        cands["LR-band"] = lambda ytr, cols=cols: tuned_lr(cols)
        for name, make in cands.items():
            for k, (tr, te) in enumerate(splits, 1):
                rows.append({"Feature_set": sname, "Model": name, "Design": "primary 5-fold", "Split": k,
                             **fit_eval(make(y[tr]), Xs, y, tr, te)})
        for name in ["LR-band", "Logistic regression", "XGBoost, RFECV"]:
            for s, (tr, te) in enumerate(rsplits):
                rows.append({"Feature_set": sname, "Model": name, "Design": "10x5 repeated", "Split": s,
                             **fit_eval(cands[name](y[tr]), Xs, y, tr, te)})
        log(f"   finished: {sname}  ({(time.time() - T0) / 60:.1f} min)")
    df = pd.DataFrame(rows)
    df.round(6).to_csv(OUT / "B_provenance_sensitivity_all_splits.csv", index=False, encoding="utf-8-sig")
    n_tr, n_te = len(rsplits[0][0]), len(rsplits[0][1])
    for design in ["primary 5-fold", "10x5 repeated"]:
        log(f"   {design}: mean ROC-AUC (SD); Δ = without − with, paired over identical splits"
            + ("; corrected resampled t-test" if design != "primary 5-fold" else ""))
        d = df[df.Design == design]
        for name in d.Model.unique():
            a = d[(d.Model == name) & (d.Feature_set == "all 19 features")].sort_values("Split")
            b = d[(d.Model == name) & (d.Feature_set != "all 19 features")].sort_values("Split")
            diff = b.ROC_AUC.to_numpy() - a.ROC_AUC.to_numpy()
            extra = ""
            if design != "primary 5-fold":
                m, p = corrected_t(diff, n_tr, n_te)
                extra = f"  p = {p:.3f}"
            log(f"     {name:<28} with {a.ROC_AUC.mean():.4f} ({a.ROC_AUC.std():.4f})  without "
                f"{b.ROC_AUC.mean():.4f} ({b.ROC_AUC.std():.4f})  Δ {diff.mean():+.4f}{extra}  | "
                f"Sens {a.Sensitivity.mean():.3f}->{b.Sensitivity.mean():.3f}  "
                f"Spec {a.Specificity.mean():.3f}->{b.Specificity.mean():.3f}  "
                f"Brier {a.Brier.mean():.4f}->{b.Brier.mean():.4f}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--skip-b", action="store_true")
    a = ap.parse_args()
    OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    import sklearn, xgboost, lightgbm
    X, y = load(a.data)
    log(f"Data: {a.data}  n = {len(y)} (class 1: {int(y.sum())}); python {sys.version.split()[0]}, "
        f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}, lightgbm {lightgbm.__version__}")
    splits = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=RS).split(X, y))
    rsplits = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RS).split(X, y))
    nested_selection(X, y, splits, "all19")
    log(f"   ({(time.time() - T0) / 60:.1f} min)")
    if not a.skip_b:
        provenance(X, y, splits, rsplits)
        nested_selection(X[[c for c in X.columns if c not in DROP]], y, splits, "without_AMFM_prescreen")
    log(f"\nTotal time {(time.time() - T0) / 60:.1f} min")
    (OUT / "nested_primary_and_provenance_summary.txt").write_text("\n".join(LINES), encoding="utf-8")
