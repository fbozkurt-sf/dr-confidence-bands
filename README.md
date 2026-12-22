# Confidence-band representation of multi-threshold lesion counts and validation-induced optimism (Diabetic Retinopathy Debrecen)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25516315.svg)](https://doi.org/10.5281/zenodo.25516315)

Code accompanying the manuscript *Confidence-Band Representation of Multi-Threshold Lesion Counts and Validation-Induced Optimism in Diabetic Retinopathy Sign Classification* (Bozkurt F., in preparation).

All results in the manuscript are produced by the scripts in `scripts/`. Every data-dependent step (standardisation, representation, feature selection, hyper-parameter tuning, model selection) is fitted inside training folds only.

## Data
Download `messidor_features.arff` from the UCI Machine Learning Repository: *Diabetic Retinopathy Debrecen* (https://archive.ics.uci.edu/dataset/329). The data are not redistributed here.

## Environment
Results in the manuscript were obtained with Python 3.13.11, scikit-learn 1.8.0, xgboost 3.2.0, lightgbm 4.7.0, interpret 0.7.8, optuna 5.1.0 and shap 0.54.1 on Windows. Tree-ensemble results can differ slightly across platforms even with identical package versions.

```
pip install -r requirements.txt
```

## Run order
Primary analysis uses 17 features (`AMFM_result` and `pre_screening` excluded); add `--feature-set 19` to any of the first four scripts for the sensitivity analysis. `--quick` gives a fast smoke test (not for reporting).

```
python scripts/dr_analysis.py           --data messidor_features.arff --out out/main         # primary comparison (8 configurations, 5-fold CV)
python scripts/dr_reviewer_analyses.py  --data messidor_features.arff --out out/reviewer     # 10x5 repeated CV, nested tuning, OOF SHAP, RFECV stability
python scripts/dr_extended_models.py    --data messidor_features.arff --out out/extended     # extended candidates, nested selection
python scripts/dr_lr_band_model.py      --data messidor_features.arff --out out/lr_band      # LR-band model, odds ratios, calibration
python scripts/dr_nested_primary.py     --data messidor_features.arff --out out/nested       # nested selection over the 8 primary configurations (17 vs 19 features)
python scripts/dr_revision_models.py    --data messidor_features.arff --out out/revision --optuna 100   # representation experiment, EBM, spline LR, Optuna
python scripts/dr_placebo_shapes.py     --data messidor_features.arff --out out/revision2    # placebo transformations, spline ablation, shape functions
```
`dr_placebo_shapes.py` imports `dr_revision_models.py` (keep both in the same folder). `plot_revision_figure.py` redraws Figure 2 from the saved per-split results.

Each script writes a plain-text summary (`*_summary.txt`), CSV files with per-fold results and figures (`figures/`) to `<out>/features_17` (or `features_19`).

## Licence
MIT (see `LICENSE`).
