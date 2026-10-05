# Corrected QSPR validation

This repository contains the revised ANN and SVR validation analyses for the supplied 100-record dataset. Results generated from the current workbooks are **provisional**, not ready for scientific resubmission: the PETN-labelled row has an incompatible structure, Allisartan and Losartan share one identity, chemical forms are mixed, and the provenance of some response columns is not supplied.

## Run

Use Python 3.12; the recorded analysis used Python 3.12.14. Install the pinned dependencies and run the checks from the repository's main directory:

```bash
python -m pip install -r requirements-validation.txt
python test_validation.py
```

The test script checks identity-group isolation, preprocessing and model-selection leakage, and the saved results in `validation_results/`.

To reproduce the complete analyses in a separate output folder:

```bash
python validate_qspr.py --data-dir . --out validation_results_reproduced --jobs 1 --permutations 50 --bootstrap 2000 --allow-provisional
```

The explicit provisional flag is required. Run time can be substantial because tuning is repeated in each outer training set and for every permutation. The command uses one worker; increase `--jobs` only if your computer has sufficient resources. The script does not download or modify molecular data. Keep `100_Drugs_13_Indices.xlsx` and `Drug_Properties_filled (1).xlsx` in the main directory with those exact filenames.

Published results and the recorded run information are in `validation_results/`, including `run_manifest.json`. The reproduction command writes to `validation_results_reproduced/`, preserving the published files. The test script reads `validation_results/`; it does not automatically switch to the reproduction folder.

## Prespecified protocol

1. Merge the two source workbooks one-to-one on Drug and reject unmatched, missing or nonfinite values. The outer merge orders rows by Drug; `split_assignments.csv` records the exact order and split. There are 100 rows and 99 identity groups in this snapshot. Group together rows sharing an identical CID or exact SMILES. Grouping is a safeguard, not a chemical identity audit or a scaffold split.
2. Fix all hyperparameter grids, seeds and validation choices before viewing results. Preserve the original ANN search `(4,)`, `(8,)`, `(8,4)` with 13 inputs and one output. Use ReLU, L-BFGS, alpha=0.0001, max_iter=2000, max_fun=15000, tol=0.0001 and random_state=42. Use RBF SVR with C in {1,10}, epsilon in {0.01,0.1}, gamma in {scale,auto}. All 13 predictors are retained. No target scaling, feature selection or feature-importance-driven selection is performed.
3. Retrospective internal hold-out: use GroupShuffleSplit(test_size=0.20, random_state=42). Twenty identity groups contain 21 rows, leaving 79 training rows. Only these training rows enter five-fold tuning and scaler fitting for the hold-out model. Store the test predictions once. This is a new internal split of data previously used in the study, not an external dataset or historically untouched validation set.
4. In a separate, prespecified branch, evaluate all rows by nested leave-one-identity-out CV. There are 99 outer folds: 98 single-row test folds and one two-row test fold. Every outer training set undergoes a new grouped five-fold hyperparameter search. StandardScaler is fitted inside each inner training fold and refitted on the outer training set for prediction. No outer test responses enter selection. This reduces to nested LOOCV if all identities are unique. The full-data CV branch must not be used to change the separately fixed hold-out protocol after seeing its outcome.
5. Within each inner search, select the candidate with the highest pooled out-of-fold R2 over the five inner folds (not the mean of five R2 values). Ties select the first listed candidate. Selection uses only outer-training data. Row-weighted metrics are used throughout; repeated aliases remain in their group, rather than being silently removed.
6. Fit a final descriptive model on all rows, with five-fold tuning, to report R2_fit and a final architecture/hyperparameter set. This fit is not an independent performance estimate. Nested folds have their own selected configurations, exported individually. Do not claim one final architecture was used in every fold.
7. Bootstrap 2,000 samples of identity groups with replacement, retaining paired observed and predicted values. Compute 2.5th/97.5th percentiles for R2/Q2, RMSE and MAE separately for nested predictions and hold-out predictions. Use seeds 142 and 242 respectively. These are approximate conditional intervals based on fixed predictions. They do not refit models or capture all training/model-selection variability; nested-fold predictions also share training data. No CI for apparent full-data R2_fit is supplied. Report fitting R2 descriptively and delete unsupported fitting-CI columns.
8. Y-randomization: 50 permutations of responses across identity groups, with repeated aliases assigned the same permuted value (requires consistent responses within each identity). Seed each run with 1042+run, run=1,...,50. For each permutation, repeat an entire nested five-fold evaluation with five-fold inner tuning and training-only preprocessing. Evaluate the unpermuted response with exactly the same folds, search and metrics. This compares matched nested-five-fold scores, not a permuted-five-fold score against original LOOCV. Permutation p=(1+count(null Q2 >= observed Q2))/51, one-sided and unadjusted for multiple endpoints. Minimum p=1/51. Fifty runs provide coarse evidence, not high-precision significance estimates; a low p does not establish useful predictive accuracy.
9. Define Q2=1-SSE/SST from pooled outer predictions, with SST computed around the mean of the evaluated responses. Use the same R2 formula for hold-out predictions. A negative score is worse than the constant mean of those evaluated responses; this is not automatically a comparison with a separately trained mean-predictor model.
10. Capture and count ANN convergence warnings rather than globally suppressing them. Warnings mean some optimizer fits did not converge at the fixed limits. They require disclosure and a prespecified sensitivity check after data curation, not an assumption of stable convergence.

## Output files

- `run_manifest.json`: versions, hashes, grids, seeds and sample sizes.
- `data_audit.json`: chemical identity and endpoint concerns detected in the supplied data.
- `split_assignments.csv`: every drug, CID, SMILES, group and training/test allocation.
- `nested_summary.csv`, `holdout_summary.csv`: both models and all nine response columns, with approximate bootstrap intervals.
- `final_summary.csv`: full-data fitting R2 and selected settings.
- `*_predictions.csv`: observed, nested, hold-out and apparent-fit predictions for each response and model.
- `*_folds.json`: outer split row indices and independently selected parameters.
- `permutation_runs.csv`: all original and randomized nested-five-fold scores.
- `permutation_summary.csv`: null mean/SD/range and permutation p-values for both models.
- `*_metrics.json`: saved per-model metric checkpoints.

Individual `*_perm_*.json` checkpoint files are generated during reruns and are omitted from the published file selection. The combined `permutation_runs.csv` retains all 918 original and randomized evaluations: one original evaluation and 50 randomized evaluations for each of the 18 model/property combinations. The output filenames above are within `validation_results/` for the published results and `validation_results_reproduced/` for the reproduction command.

## What this change does not establish

It fixes tuning/preprocessing leakage in these validation branches and protects against the detected repeated identity crossing folds. It does not verify compound identities, reconcile salt/neutral-parent forms, authenticate target values, establish an applicability domain, provide a chemically independent external test, enlarge the dataset, or add conventional-descriptor baselines. All values must be recomputed after correcting the source data. Do not use provisional figures as final replacements in the manuscript.

Method references: scikit-learn documentation on [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) and [permutation testing](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html). The script implements grouped pooled-score evaluation explicitly rather than calling permutation_test_score.
