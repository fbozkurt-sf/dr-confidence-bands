# -*- coding: utf-8 -*-
"""
Second-round revision analyses (Diabetic Retinopathy Debrecen dataset, 17 features by default)

  P. Placebo transformations of the six cumulative MA counts, given to tree ensembles:
       P1  random invertible linear maps (Gaussian 6 x 6 matrices, condition number < 50)
       P2  "shuffled bands": differences between consecutive thresholds taken in a random
           (non-original) order of the six thresholds - same sparsity as the bands, wrong ordering
     If the gain of XGBoost/LightGBM with MA bands is specific to the band transformation,
     these equally invertible, label-free maps should not reproduce it.
     LR is run on a few P1 draws as a sanity check (an invertible linear map cannot change it
     apart from regularisation).
  S. Where does the spline gain come from?  Spline logistic regression with spline bases on
       (a) MA bands only (exudates and distances linear), (b) exudates only (MA bands linear),
       (c) MA bands + exudates, (d) all continuous features (= model of the first revision).
  F. Shape-function figure: partial log-odds effects of the MA bands and the main exudate
     features in the final spline LR, EBM and LR-band models fitted to all records.

Same 10 x 5 repeated stratified CV splits (random_state 42) as dr_revision_models.py, so the
results are paired with it.  Needs dr_revision_models.py in the same folder.
Run:   python dr_placebo_shapes.py --data C:\\diabetic\\messidor_features.arff --out C:\\diabetic\\DR_v2\\revision2
Quick: add --quick (do not report)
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
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler
from sklearn.base import BaseEstimator, ClassifierMixin
from scipy.stats import loguniform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dr_revision_models as rm

warnings.filterwarnings("ignore")
LINES = []


def log(s=""):
    print(s, flush=True)
    LINES.append(s)


# ----------------------------------------------------------------------------- placebo maps
def gauss_matrix(seed):
    rng = np.random.default_rng(seed)
    while True:
        A = rng.normal(size=(6, 6))
        if np.linalg.cond(A) < 50:
            return A


def shuffled_order(seed):
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(6)
        if not (np.all(p == np.arange(6)) or np.all(p == np.arange(6)[::-1])):
            return p


def ma_map(X, kind="raw", param=None):
    """Stateless, label-free re-expression of the six MA columns."""
    df = pd.DataFrame(X).copy()
    if kind == "raw":
        return df
    if kind == "band":
        return rm.represent(df, "band", "raw")
    m = df[rm.MA_COLS].to_numpy(float)
    if kind == "gauss":
        z = m @ np.asarray(param).T
    elif kind == "shuffled":
        mp = m[:, np.asarray(param)]
        z = np.column_stack([mp[:, j] - mp[:, j + 1] for j in range(5)] + [mp[:, 5]])
    else:
        raise ValueError(kind)
    df = df.drop(columns=rm.MA_COLS)
    for j in range(6):
        df[f"MA_t{j + 1}"] = z[:, j]
    return df


def tree_pipe(model, kind, param=None):
    return Pipeline([("map", FunctionTransformer(ma_map, kw_args={"kind": kind, "param": param}, validate=False)),
                     ("clf", model)])


def lr_pipe(kind, param=None):
    pipe = Pipeline([("map", FunctionTransformer(ma_map, kw_args={"kind": kind, "param": param}, validate=False)),
                     ("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=rm.RS))])
    return RandomizedSearchCV(pipe, {"clf__C": loguniform(1e-3, 1e2)}, n_iter=rm.TUNING_ITER, scoring="roc_auc",
                              n_jobs=1, random_state=rm.RS,
                              cv=StratifiedKFold(rm.TUNING_INNER, shuffle=True, random_state=rm.RS))


# ----------------------------------------------------------------------------- spline variants
class SplineLRGroups(ClassifierMixin, BaseEstimator):
    """L2 logistic regression on MA bands (+ raw exudates); cubic spline bases (4 knots at training
    quantiles) only for the feature groups listed in `groups`; all other features enter linearly."""

    def __init__(self, groups=("MA", "EX", "OTHER"), n_knots=4, random_state=rm.RS):
        self.groups, self.n_knots, self.random_state = groups, n_knots, random_state

    def _cols(self, X):
        cont = rm.spline_cols(X)
        grp = {"MA": [c for c in cont if c.startswith("MA_")], "EX": [c for c in cont if c.startswith("EX_")]}
        grp["OTHER"] = [c for c in cont if c not in grp["MA"] + grp["EX"]]
        spl = [c for g in self.groups for c in grp[g]]
        return spl, [c for c in X.columns if c not in spl]

    def fit(self, X, y):
        X = rm.represent(X, "band", "raw")
        spl, lin = self._cols(X)
        pre = ColumnTransformer([("spl", SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                                            extrapolation="linear"), spl),
                                 ("lin", "passthrough", lin)])
        pipe = Pipeline([("pre", pre), ("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=5000, class_weight="balanced",
                                                    random_state=self.random_state))])
        self.search_ = RandomizedSearchCV(pipe, {"clf__C": loguniform(1e-3, 1e2)}, n_iter=rm.TUNING_ITER,
                                          scoring="roc_auc", n_jobs=1, random_state=self.random_state,
                                          cv=StratifiedKFold(rm.TUNING_INNER, shuffle=True,
                                                             random_state=self.random_state)).fit(X, y)
        self.classes_ = self.search_.classes_
        return self

    def predict_proba(self, X):
        return self.search_.predict_proba(rm.represent(X, "band", "raw"))


# ----------------------------------------------------------------------------- helpers
def cv_auc(make, X, y, splits):
    return np.array([rm.fit_eval(make(), X, y, tr, te)["ROC_AUC"] for tr, te in splits])


def test(a, b, n_tr, n_te):
    return rm.corrected_t(a - b, n_tr, n_te)


def partial_effect(predict_logit, Xrep, feat, grid):
    """Log-odds as `feat` moves over `grid` with all other features at their medians, centred at the
    feature's median."""
    base = Xrep.median().to_frame().T
    G = pd.concat([base] * len(grid), ignore_index=True)
    G[feat] = grid
    eff = predict_logit(G)
    B = base.copy()
    B[feat] = Xrep[feat].median()
    return eff - predict_logit(B)[0]


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=rm.DATA_PATH)
    ap.add_argument("--out", type=Path, default=Path(r"C:\diabetic\DR_v2\revision2"))
    ap.add_argument("--feature-set", choices=["17", "19"], default="17")
    ap.add_argument("--draws", type=int, default=20, help="placebo draws per family")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n_lr_draws = 5
    if a.quick:
        rm.N_REPEATS, rm.TUNING_ITER = 1, 3
        a.draws, n_lr_draws = 3, 1
        rm.EBM_KW.update(outer_bags=2, interactions=0, max_rounds=500)
    OUT = a.out / f"features_{a.feature_set}"
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    import sklearn, xgboost, lightgbm, interpret
    X, y = rm.load(a.data, a.feature_set)
    rs = list(RepeatedStratifiedKFold(n_splits=rm.N_SPLITS, n_repeats=rm.N_REPEATS, random_state=rm.RS).split(X, y))
    n_te = len(y) / rm.N_SPLITS
    n_tr = len(y) - n_te
    log(f"SECOND-ROUND REVISION ANALYSES - {len(X.columns)} features" + ("  [QUICK TEST RUN - do not report]" if a.quick else ""))
    log(f"Data: {a.data}; n = {len(y)}; {rm.N_REPEATS} x {rm.N_SPLITS} CV ({len(rs)} splits, same as dr_revision_models.py); "
        f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}, "
        f"lightgbm {lightgbm.__version__}, interpret {interpret.__version__}")

    # ---------------- P. placebo
    log(f"\nP. PLACEBO TRANSFORMATIONS OF THE MA COUNTS ({a.draws} draws per family; ROC-AUC, mean over {len(rs)} test folds)")
    rows, perdraw = [], []
    for name, mk in [("XGBoost", rm.xgb), ("LightGBM", rm.lgbm)]:
        raw = cv_auc(lambda: tree_pipe(mk(), "raw"), X, y, rs)
        band = cv_auc(lambda: tree_pipe(mk(), "band"), X, y, rs)
        fam = {}
        for kind, gen in [("gauss", gauss_matrix), ("shuffled", shuffled_order)]:
            mats = []
            for d in range(a.draws):
                p = gen(1000 + d)
                v = cv_auc(lambda: tree_pipe(mk(), kind, p), X, y, rs)
                mats.append(v)
                perdraw.append({"Model": name, "Family": kind, "Draw": d, "Param": np.array2string(np.asarray(p), precision=3,
                                separator=",").replace("\n", ""), "ROC_AUC": v.mean()})
            fam[kind] = np.vstack(mats)
            log(f"   {name:8s} {kind:9s} draws: mean {fam[kind].mean(1).mean():.4f}, range {fam[kind].mean(1).min():.4f}-"
                f"{fam[kind].mean(1).max():.4f}; draws reaching the band AUC: {(fam[kind].mean(1) >= band.mean()).sum()}/{a.draws}")
        log(f"   {name:8s} raw {raw.mean():.4f}   MA bands {band.mean():.4f}")
        for kind in fam:
            pl = fam[kind].mean(0)
            m1, p1 = test(pl, raw, n_tr, n_te)
            m2, p2 = test(band, pl, n_tr, n_te)
            rows.append({"Model": name, "Family": kind, "Raw": raw.mean(), "Placebo_mean": pl.mean(),
                         "Placebo_min": fam[kind].mean(1).min(), "Placebo_max": fam[kind].mean(1).max(),
                         "Bands": band.mean(), "d_placebo_vs_raw": m1, "p_placebo_vs_raw": p1,
                         "d_bands_vs_placebo": m2, "p_bands_vs_placebo": p2})
    # LR sanity check
    lr_raw = cv_auc(lambda: lr_pipe("raw"), X, y, rs)
    lr_band = cv_auc(lambda: lr_pipe("band"), X, y, rs)
    lr_g = np.vstack([cv_auc(lambda: lr_pipe("gauss", gauss_matrix(1000 + d)), X, y, rs) for d in range(n_lr_draws)])
    log(f"   LR (sanity) raw {lr_raw.mean():.4f}, MA bands {lr_band.mean():.4f}, Gaussian placebo ({n_lr_draws} draws) "
        f"{lr_g.mean(1).mean():.4f} (range {lr_g.mean(1).min():.4f}-{lr_g.mean(1).max():.4f})")
    P = pd.DataFrame(rows)
    pa = rm.holm(list(P.p_placebo_vs_raw) + list(P.p_bands_vs_placebo))
    P["p_holm_placebo_vs_raw"], P["p_holm_bands_vs_placebo"] = pa[:len(P)], pa[len(P):]
    log("   Paired tests (placebo = per-fold mean over draws; corrected resampled t-test; Holm over the 8 tests):")
    for _, r in P.iterrows():
        log(f"   {r.Model:8s} {r.Family:9s} placebo - raw {r.d_placebo_vs_raw:+.4f} (p_Holm {r.p_holm_placebo_vs_raw:.3f});  "
            f"bands - placebo {r.d_bands_vs_placebo:+.4f} (p_Holm {r.p_holm_bands_vs_placebo:.3f})")
    P.round(6).to_csv(OUT / "placebo_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(perdraw).round(6).to_csv(OUT / "placebo_per_draw.csv", index=False, encoding="utf-8-sig")
    log(f"   ({(time.time() - T0) / 60:.1f} min)")

    # ---------------- S. spline ablation
    log("\nS. SOURCE OF THE SPLINE GAIN (spline bases only for the listed groups; MA as bands; same splits)")
    variants = {"LR-band (no splines)": None, "Splines: MA bands only": ("MA",), "Splines: exudates only": ("EX",),
                "Splines: MA bands + exudates": ("MA", "EX"), "Splines: all continuous": ("MA", "EX", "OTHER")}
    res = {}
    for nme, g in variants.items():
        res[nme] = cv_auc((lambda: rm.tuned_lr("band", "raw")) if g is None else (lambda g=g: SplineLRGroups(groups=g)), X, y, rs)
        log(f"   {nme:30s} AUC {res[nme].mean():.4f} ± {res[nme].std(ddof=1):.4f}  ({(time.time() - T0) / 60:.1f} min)")
    comps = [("Splines: MA bands only", "LR-band (no splines)"), ("Splines: exudates only", "LR-band (no splines)"),
             ("Splines: MA bands + exudates", "LR-band (no splines)"), ("Splines: all continuous", "LR-band (no splines)"),
             ("Splines: all continuous", "Splines: MA bands only"), ("Splines: all continuous", "Splines: exudates only")]
    tst = [test(res[a1], res[b1], n_tr, n_te) for a1, b1 in comps]
    ph = rm.holm([t[1] for t in tst])
    log("   Corrected resampled t-tests (first minus second; Holm over 6):")
    for (a1, b1), (m, p), q in zip(comps, tst, ph):
        log(f"   {a1:30s} vs {b1:30s} dAUC {m:+.4f}  p {p:.3f}  p_Holm {q:.3f}")
    pd.DataFrame({k: v for k, v in res.items()}).round(6).to_csv(OUT / "spline_ablation_splits.csv", index=False)

    # ---------------- F. shape functions (all records)
    log("\nF. SHAPE FUNCTIONS (models fitted to all records; partial log-odds, other features at their medians)")
    Xb = rm.represent(X, "band", "raw")
    spl = SplineLRGroups(groups=("MA", "EX", "OTHER")).fit(X, y)
    spl_est = spl.search_.best_estimator_
    lrb = rm.tuned_lr("band", "raw").fit(X, y).best_estimator_
    ebm_pipe = rm.ebm("band", "log").fit(X, y)
    ebm_clf = ebm_pipe.named_steps["clf"]
    log(f"   spline LR C = {spl.search_.best_params_['clf__C']:.4g}; LR-band C = {lrb.named_steps['clf'].C:.4g}")

    def logit_spline(G): return spl_est.decision_function(G[Xb.columns])
    def logit_lrb(G): return lrb[1:].decision_function(G[Xb.columns])
    def logit_ebm(G):
        H = G[Xb.columns].copy()
        for c in rm.EX_COLS:
            H[c] = np.log1p(np.clip(H[c].to_numpy(float), 0, None))
        return ebm_clf.decision_function(H)

    feats = rm.MA_BANDS + ["EX_1", "EX_2", "EX_4", "EX_7", "EX_6", "OD_diameter"]
    feats = [f for f in feats if f in Xb.columns]
    nc = 4
    nr = int(np.ceil(len(feats) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.7 * nr), squeeze=False)
    shape_rows = []
    for ax, f in zip(axes.ravel(), feats):
        lo, hi = np.percentile(Xb[f], [1, 99])
        grid = np.linspace(lo, hi, 60)
        for lab, fn, col, ls in [("Spline LR", logit_spline, "#2a6f97", "-"), ("EBM", logit_ebm, "#e09f3e", "-"),
                                 ("LR-band", logit_lrb, "#c0504d", "--")]:
            eff = partial_effect(fn, Xb, f, grid)
            ax.plot(grid, eff, color=col, ls=ls, lw=1.8, label=lab)
            shape_rows.append(pd.DataFrame({"Feature": f, "Model": lab, "x": grid, "partial_logodds": eff}))
        ax.plot(Xb[f].clip(lo, hi), np.full(len(Xb), ax.get_ylim()[0]), "|", color="grey", alpha=0.25, ms=6)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(f, fontsize=9)
        ax.tick_params(labelsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[len(feats):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("Partial log-odds", fontsize=8.5)
    axes[0, 0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("Shape functions fitted to all records (other features at their medians; 1st-99th percentile; "
                 "ticks = observed values)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_shape_functions.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    S = pd.concat(shape_rows)
    S.round(5).to_csv(OUT / "shape_functions.csv", index=False)
    # departure from linearity: range of (spline effect - best linear fit) over the grid
    log("   Departure of the spline shape from a straight line (max |residual| of a linear fit, log-odds):")
    for f in feats:
        s = S[(S.Feature == f) & (S.Model == "Spline LR")]
        res_lin = s.partial_logodds - np.polyval(np.polyfit(s.x, s.partial_logodds, 1), s.x)
        rng_eff = s.partial_logodds.max() - s.partial_logodds.min()
        log(f"   {f:18s} effect range {rng_eff:6.2f}; non-linear part {np.abs(res_lin).max():5.2f}")

    log(f"\nTotal time {(time.time() - T0) / 60:.1f} min")
    (OUT / "revision2_summary.txt").write_text("\n".join(LINES), encoding="utf-8")
