# CVD-QSPR-validation

Structure-property analysis of CAD-related and cardiovascular therapy drugs.

The runnable protocol is in [VALIDATION_README.md](VALIDATION_README.md). It includes nested identity-grouped ANN/SVR validation, an internal hold-out, Y-randomization, paired identity-group bootstrap intervals, repeated grouped hold-outs, training-only descriptor applicability domains, regenerated single-descriptor linear regressions with residual diagnostics, and a conventional structural descriptor benchmark on identical validation splits.

**Results status:** `validation_results/` contains historical outputs from the earlier 100-record analysis. They do not describe the current corrected modelling dataset. The corrected-data consolidated run completed on 2 December 2026 and passed saved-result verification. Current numerical results, predictions, LaTeX tables and the manuscript-change guide are in [results/20261202](results/20261202/README.md). Manuscript integration and justified responses remain pending. Do not mix these outputs with the historical results.

## Install and check

Use Python 3.12 and the pinned dependency versions:

```bash
python -m pip install -r requirements-validation.txt
python test_validation.py
python test_reviewer2_additions.py
python test_reviewer5_benchmark.py
python test_consolidated.py
```

Checks use the current inputs, small isolation/integration fits and temporary verification outputs. They do not launch the complete ANN/SVR or permutation analyses.

## Consolidated run — when ready

```bash
python validate_qspr.py --data-dir . --out validation_results_curated --jobs 1 --permutations 50 --bootstrap 2000 --repeats 20
python test_validation.py --results-dir validation_results_curated
```

Use an empty output directory. The full run is computationally expensive; increase `--jobs` only if resources permit. The historical `--allow-provisional` option is accepted for compatibility but is no longer required. No run downloads or changes the input workbooks.

Keep both input workbooks in the repository root with their exact filenames:

- `100_Drugs_13_Indices.xlsx`
- `Drug_Properties_filled (1).xlsx`

The workbooks retain 100 raw records. The loader excludes Co-trimoxazole (CID 358641), then groups identical CIDs or exact SMILES, yielding **99 modelling records and 98 identity groups**. Allisartan/Losartan are retained together in every split and resample. CMR is modelled once; its duplicate `Molar_Ref` column is not a separate target.

The conventional benchmark is included automatically in the consolidated command above. It calculates a predefined 13-descriptor structural panel from SMILES using pinned RDKit 2026.03.6, excluding endpoint-equivalent descriptors and components of the derived-target formulae. Both descriptor sets use the same ANN/SVR grids, nested outer folds, original hold-out and 20 repeated splits. Prediction comparisons include paired identity-group bootstrap intervals. New outputs are in `validation_results_curated/conventional_descriptor_benchmark/`; `paired_comparison.csv` is the main comparison table. No manual Excel changes or second run command are needed.

The repeated analysis uses random identity-group splits, not chemical/scaffold clustering. The benchmark covers a specified conventional 2D structural panel; it does not add external data, 3D representations or a larger dataset. Numerical conclusions and manuscript revisions remain pending the full run.

## Consolidated review coverage and numerical exports

[REVIEWER_COVERAGE.md](REVIEWER_COVERAGE.md) maps all five reports to the frozen analyses or the agreed editorial/limitation responses. The run also verifies all 13 indices from explicit molecular graphs, checks calculated/derived targets and retrieved endpoints against archived official-source evidence, regenerates descriptor correlations/VIFs and performs five-fold scaffold-separated internal evaluation for both representations. This is not a genuinely independent external dataset.

Numerical LaTeX/CSV tables, fitted equations and 300-dpi PNG/vector PDF figures are written to `validation_results_curated/manuscript_artifacts/`. Reformat these saved results without model fitting:

```bash
python regenerate_artifacts.py --data-dir . --results-dir validation_results_curated
```

An interrupted run can resume completed checkpoints with the same analysis/data/runtime signature:

```bash
python validate_qspr.py --data-dir . --out validation_results_curated --jobs 1 --permutations 50 --bootstrap 2000 --repeats 20 --resume
```

Do not change model settings or inputs mid-run. The provenance archive holds retrospective verification records, not unavailable original historical downloads. Nonconverged ANN fits remain counted/disclosed under the fixed stopping policy; the code does not claim to prove absence of overfitting. No later editorial reformatting requires refitting the saved models.
