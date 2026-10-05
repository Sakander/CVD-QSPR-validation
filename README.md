# CVD-QSPR-validation

Structure-property analysis of CAD-related and cardiovascular therapy drugs.

## Corrected validation

See [VALIDATION_README.md](VALIDATION_README.md) for the protocol implemented in `validate_qspr.py`: nested identity-grouped validation, a retrospective internal hold-out, matched Y-randomization, and approximate bootstrap confidence intervals. Existing source data have unresolved identity/provenance problems. Outputs are provisional until those problems are corrected.

## Installation and execution

Use Python 3.12; the recorded analysis used Python 3.12.14. Dependency versions are pinned in `requirements-validation.txt`, and the recorded run information is in `validation_results/run_manifest.json`.

Run these commands from the repository's main directory to install the dependencies and check split isolation and the published results:

```bash
python -m pip install -r requirements-validation.txt
python test_validation.py
```

To reproduce the complete analyses:

```bash
python validate_qspr.py --data-dir . --out validation_results_reproduced --jobs 1 --permutations 50 --bootstrap 2000 --allow-provisional
```

The `--allow-provisional` flag is required by the supplied script. The full run can take substantial time because model selection is repeated within the validation folds and for each permutation. Increase `--jobs` only if your computer has sufficient resources.

Published results are in `validation_results/`. The reproduction command writes to `validation_results_reproduced/`, preserving the published files. `test_validation.py` checks the saved results in `validation_results/`.

The two input workbooks must remain in the main directory with their original filenames:

- `100_Drugs_13_Indices.xlsx`
- `Drug_Properties_filled (1).xlsx`

Individual `*_perm_*.json` checkpoint files are generated during reruns and are omitted from the published file selection. All 918 original and randomized evaluations are retained in `validation_results/permutation_runs.csv`.
