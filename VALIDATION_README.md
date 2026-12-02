# QSPR validation protocol

## Current inputs and results status

The two root workbooks preserve 100 raw records. The loader excludes Co-trimoxazole (CID 358641) from single-molecule modelling, then merges identical CID or exact SMILES identities: **99 modelling records, 98 identity groups**. Allisartan/Losartan remain as two row-weighted records in one group, with identical descriptors and responses required. Grouping is a validation safeguard, not chemical standardization or a scaffold split. CMR is used once; `Molar_Ref` is not counted as an additional target. Some targets are method-specific or derived, so they must not all be described as experimental measurements.

`validation_results/` contains historical 100-record outputs, not corrected-dataset results. Do not use them as replacements in the revised manuscript. The script writes new outputs to a separate empty directory. Source hashes, exact split assignments, seeds and actual runtime versions accompany every new run. The workbooks are never modified. A structural/numeric audit does not independently authenticate every source value.

## Execution

Use Python 3.12 and install `requirements-validation.txt` from the root:

```bash
python -m pip install -r requirements-validation.txt
python test_validation.py
python test_reviewer2_additions.py
python test_reviewer5_benchmark.py
```

These are verification checks, not the full scientific run. To perform the consolidated analysis when all planned code changes are ready:

```bash
python validate_qspr.py --data-dir . --out validation_results_curated --jobs 1 --permutations 50 --bootstrap 2000 --repeats 20
python test_validation.py --results-dir validation_results_curated
```

The output directory must be empty; use another name for another run. The optional `--allow-provisional` flag is deprecated and has no effect. The full nested ANN/SVR and permutation run can take substantial time. A run is complete only when `completion.json` exists. Tests with `--results-dir` reject outputs with different input hashes or the earlier modelling counts.

## ANN/SVR protocol

1. Merge one-to-one on Drug, reject unmatched/missing/nonfinite data, apply the exclusion before any splits, construct identity groups, and reject conflicting descriptor/target values within identities. All downstream analyses use this same modelling table and group vector.
2. Fix ANN widths `(4,)`, `(8,)`, `(8,4)` with 13 inputs and one output. Use ReLU, L-BFGS, alpha=0.0001, max_iter=2000, max_fun=15000, tol=0.0001, random_state=42. RBF SVR searches C={1,10}, epsilon={0.01,0.1}, gamma={scale,auto}. No target scaling or descriptor selection occurs in ANN/SVR.
3. Internal hold-out: `GroupShuffleSplit(test_size=0.20, random_state=42)` selects 20 of 98 identity groups for testing. For the current workbooks this gives **78 training records and 21 test records**, in 78 and 20 groups respectively. This retrospective internal split is not external or historically untouched validation.
4. Separately perform nested leave-one-identity-out validation: **98 outer folds**, 97 single-record test folds and one two-record fold. Each outer training set repeats grouped five-fold tuning. Shuffled unique identity groups use seed 42. StandardScaler is fitted inside inner training folds and refitted only on the outer training set. Neither test descriptors nor responses influence tuning or scaling.
5. Select the candidate with the highest pooled inner out-of-fold R2, with first-candidate tie breaking. Report row-weighted pooled outer metrics. Fit a final full-data model only for descriptive R2_fit/settings; do not claim that this configuration was used in every outer fold.
6. Bootstrap 2,000 paired identity-group samples of fixed observations/predictions, retaining both aliases together. Use percentile 2.5/97.5 limits for R2/Q2, RMSE and MAE. Seeds are 142 (nested) and 242 (hold-out). These approximate conditional intervals do not refit models or capture all training/selection uncertainty; overlapping CV training sets remain a limitation. No fitting R2 confidence intervals are supplied.
7. Y-randomization exchanges one response per identity, keeping aliases consistent. Runs 1–50 use seeds `1042 + run`. Each shuffled response and the original response use matched nested five-fold evaluation with inner grouped five-fold tuning and training-only scaling. Compare these matched scores, not randomized five-fold scores with original LOOCV. The one-sided unadjusted p-value is `(1 + count(null >= original))/(permutations + 1)`; 50 permutations give coarse evidence with minimum 1/51.
8. Q2 and test R2 are `1-SSE/SST`, with SST around the mean of the evaluated responses. Negative values are worse than that evaluated-set mean. This is not automatically a comparison with a separately trained mean predictor.
9. Capture ANN convergence warnings during selection and fitting. Review and disclose counts; fixed stopping limits do not guarantee convergence. Any sensitivity analysis should be specified before interpreting results.

## Reviewer 2: repeated validation

`repeated_holdout_validation` performs 20 group-separated 80/20 splits with seeds **42–61**. ANN and SVR use exactly the same test records for every property in each repeat. Every fit repeats training-only grouped five-fold selection and scaling. Save per-repeat metrics, settings, warnings, predictions and complete assignments.

The first repeat is the original seed-42 hold-out; it is not an additional independent experiment. Mean and sample SD across overlapping repeated splits describe split sensitivity, **not confidence intervals or independent replicates**. This implements repeated validation, not chemical clustering or external validation. Changing `--repeats` is recorded in the run manifest.

## Reviewer 2: applicability domain

`reviewer2_additions.py` defines a descriptor-space domain for each original hold-out, nested outer fold and repeated split:

- Fit StandardScaler to one representative per **training identity** only.
- For each unique training identity calculate its mean distance to its five nearest other training identities in standardized 13-descriptor Euclidean space. Remove its own zero-distance neighbour; other identities with equal descriptors remain.
- Set the cutoff to the 95th percentile of these training distances. Test compounds are inside if their mean distance to five training neighbours does not exceed the cutoff. Neither test responses nor test descriptors set the cutoff.
- Annotate predictions and report coverage, counts and inside/outside R2, RMSE and MAE. Empty or constant-response subsets have undefined R2 with an explicit note. Repeated-split summaries include counts of defined scores; small outside subsets require caution.

Domain flags do not remove rows. Allisartan/Losartan count once in domain calibration. Thirteen correlated descriptors can weight redundant directions; this is an explicit descriptor-coverage rule, not a molecular similarity/3D domain or a guarantee of prediction accuracy. Saved predictions must match the current compounds, responses and complete outer-fold records; stale outputs are rejected.

## Reviewer 2: linear regressions and diagnostics

Regenerate **117 separate univariate OLS fits** (13 descriptors x 9 properties), each `Y = intercept + slope * descriptor`. This does not implement multiple linear regression. Export coefficients, signed Pearson r, R2_fit, conventional residual scale SEE, RMSE_fit, MAE_fit, and approximate identity-cluster-robust coefficient SEs, confidence intervals and slope tests. The finite-sample sandwich correction uses identity groups with G-1 reference degrees of freedom; the one-slope Wald F is squared cluster t. These are exploratory, unadjusted comparisons, not multiplicity-controlled evidence.

Keep row-weighted fits with both retained aliases. Export observed/fitted values, residuals (observed minus fitted), leverage, internally studentized residuals, ordinary Cook's distance and exact leave-one-identity-out deletion Cook's distance. Flags use leverage >4/n, absolute studentized residual >3, Cook's D >4/n and identity deletion Cook's D >4/G as review heuristics; never delete observations automatically.

For descriptive manuscript equations select the highest full-data fitting R2 per property and export four-panel 300-dpi diagnostic plots: observed/fitted, residual/fitted, normal Q-Q, and leverage/studentized residuals. These fitted equations and plots are descriptive, not independent validation.

For predictive evaluation separately select one descriptor within each outer training set by grouped five-fold pooled squared error, with seed 42 and first-candidate ties. Generate 98 outer-fold predictions and an original hold-out prediction set with training-only descriptor choice. Export selected descriptors, metrics and paired identity-group bootstrap intervals. Thus full-data descriptor selection never feeds the reported predictive scores. Normal Q-Q plots and influence diagnostics require scientific interpretation; the code does not certify OLS assumptions from a single pass/fail test.

## Reviewer 5: conventional structural descriptor comparison

`reviewer5_benchmark.py` is called automatically by the consolidated command. Before model fitting it calculates a fixed **13-descriptor** panel from the same 99 modelling SMILES, using **RDKit 2026.03.6** (`rdkit==2026.3.6`). It never reads endpoint columns to construct predictors, downloads structures, changes the supplied chemical forms, or changes either workbook. SMILES parsing/sanitization and removal of explicit hydrogen atoms are the only additional structure operations. Failure to parse a molecule stops the run before expensive fitting; records are not silently dropped.

| Descriptor | Definition |
| --- | --- |
| HeavyAtomCount | Non-hydrogen atom count |
| NumHDonors | Lipinski hydrogen-bond donor count |
| NumHAcceptors | Lipinski hydrogen-bond acceptor count |
| NumHeteroatoms | Lipinski heteroatom count |
| RingCount | RDKit ring count |
| NumAromaticRings | Aromatic ring count |
| FractionCSP3 | Fraction of carbon atoms with sp3 hybridization |
| NumAmideBonds | Amide bond count |
| NumSpiroAtoms | Spiro atom count |
| NumN, NumO, NumS | Separate counts for nitrogen, oxygen and sulfur atoms |
| NumHalogens | Total F, Cl, Br and I atom count |

All feature names have the prefix `Conv_`. They are predefined counts/fractions, not a subset selected using the observed targets. Preserve the fixed panel across targets and folds; a feature that is constant within a training fold is handled by StandardScaler. The 13 inputs match the number of topological inputs, so the candidate ANN architectures have the same parameter counts. The panel can contain correlated structural counts; no independence claim is made.

**Conservative exclusion policy:** omit all endpoint-equivalent predictors and contributions to their calculation for every target, rather than changing the feature set from one endpoint to another. This excludes molecular weight/exact mass, LogP estimates and contributions, TPSA/PSA estimates and contributions, rotatable-bond count, molar refractivity/polarizability and contributions, calculated solubility, and all supplied property columns. In particular, CMR must not be used to predict its rescaling Polar, and CLogP/MW/Rot_Bonds must not be inputs to predict their formula-derived LogS. Use this whitelist rather than calculating every available RDKit descriptor, which would include endpoint equivalents and related fragment-property descriptors.

Reuse the existing ANN/SVR evaluation functions, changing only the descriptor columns. Repeat training-only scaling and selection using the **same grids and seed** for each descriptor set; do not transfer selected hyperparameters between them. Both sets use identical nested identity-group outer folds, the identical original hold-out and identical 20 repeated hold-outs. Outer fold indices and repeated assignments are checked for equality before producing comparisons. The first repeated split remains the original seed-42 hold-out. Both Allisartan/Losartan aliases remain grouped throughout.

Export separate conventional nested/hold-out/final summaries, outer-fold settings, predictions, repeated metrics and convergence-warning counts. `all_descriptor_set_metrics.csv` combines the existing per-set conditional metric intervals and descriptive full-data fitting results. `paired_comparison.csv` has nested and hold-out R2/Q2, RMSE and MAE for each set, with **2,000 paired identity-group bootstrap intervals for their differences**. Both predictions receive the exact same resampled identities; use seeds 142 (nested) and 242 (hold-out). Delta means **topological minus conventional**: positive Delta_R2 favours topological indices, while negative Delta_RMSE/MAE favours topological indices. These approximate percentile intervals hold predictions fixed, do not refit/select models, and do not capture all training uncertainty. Endpoint/model comparisons are exploratory and not multiplicity-adjusted. Overlapping repeated-split paired differences are summarized by mean and sample SD, not independent-replicate confidence intervals.

This is a comparison with a specific conventional **2D structural panel**, not an exhaustive comparison with every conventional descriptor, fingerprints, 3D models or an external validation dataset. LogS and Polar remain derived computational targets; good benchmark performance does not establish experimental predictive validity. The existing topological Y-randomization, applicability-domain and single-descriptor regression reports are not automatically duplicated for the conventional panel. Report this scope accurately in the manuscript and reviewer response. The larger-dataset/3D reviewer requests still require the separately planned analyses or justified responses.

## Output map (inside the new output directory)

| Path | Contents |
| --- | --- |
| `run_manifest.json`, `data_audit.json` | Runtime versions, input/code hashes, seeds, settings and modelling policy |
| `split_assignments.csv` | Original hold-out assignments with names, CIDs, SMILES and groups |
| `nested_summary.csv`, `holdout_summary.csv`, `final_summary.csv` | ANN/SVR scores, conditional intervals, final fitting settings |
| `*_predictions.csv`, `*_folds.json`, `*_metrics.json` | Predictions and nested-selection audit records |
| `permutation_runs.csv`, `permutation_summary.csv` | Matched original/null scores, null summaries and p-values |
| `repeated_holdout/` | Per-repeat metrics, mean/SD summary, predictions and full split assignments |
| `applicability_domain/` | Protocol, per-fold coverage flags, inside/outside performance and repeated summaries |
| `linear_regressions/` | 117 fits, residuals, descriptive equations, separately validated predictions/metrics and diagnostic PNGs |
| `conventional_descriptor_inputs.csv`, `conventional_descriptor_protocol.json` | Generated structural predictors, definitions, RDKit version, input hash and exclusion policy |
| `conventional_descriptor_benchmark/` | Conventional ANN/SVR predictions/settings/metrics and repeated split assignments; paired comparisons with topological models |
| `completion.json` | Written only after all analyses finish |

Individual `*_perm_*.json` checkpoints are also written. With 50 permutations there are 918 original/randomized topological ANN/SVR evaluations, plus the separate nested/hold-out/repeated fits for both descriptor sets. These analyses do not enlarge the dataset or establish chemical/external independence. Numerical results, convergence warnings, limitations, manuscript tables and figures must be reviewed after the final rerun.

## Final audit additions before the corrected-data run

See `REVIEWER_COVERAGE.md` for every supplied comment. `consolidated_checks.py` independently computes all thirteen indices from hydrogen-excluded SMILES bond connectivity and rejects discrepancies beyond four-decimal rounding (absolute tolerance 0.000051). The general exponents are fixed at -0.319 and -0.553. It checks calculated/derived target columns against their algorithms/formulae and PSA/CLogP against retained per-CID official-response evidence. It exports raw-100 and modelling-99 descriptive summaries, row-weighted and unique-identity Pearson/VIF matrices, and explicit scaffold assignments. These descriptive analyses never select predictors. Source workbooks remain unchanged.

The added scaffold sensitivity analysis uses five-fold GroupKFold over nonchiral Bemis-Murcko scaffolds: 76 scaffold groups in the current modelling table, including one shared acyclic group. Test scaffolds and identities never enter that fold's training set. Inner model selection remains grouped five-fold CV of training identities; both representations use the same outer scaffold folds. Outputs include fold-level settings/predictions, training-only descriptor-domain flags, pooled metrics and approximate fixed-prediction intervals from 2,000 scaffold-group bootstrap resamples (seed 342), plus paired representation differences. This is internal chemical separation, not independent external validation. Outside-domain predictions are flagged as extrapolations, reported separately, and must not be described as validated reliable estimates. No observations are discarded on domain/influence grounds.

`regenerate_artifacts.py` creates numerical manuscript Tables 2-27, equations, regression panels, absolute Pearson rankings, the correlation heatmap, pipeline diagram and performance plots/heatmaps directly from saved outputs, alongside new supplementary analysis tables. The 117 OLS tables use identity-cluster robust exploratory slope tests, so their F/t/p columns must be relabelled accordingly. Reference/fitted Tables 14-17 describe the selected univariate OLS fits, not ANN/SVR or independent predictions. Exact CSV values accompany rounded LaTeX; independent metric and equation/prediction checks must pass. Table 1 definitions and the aspirin molecular illustration are retained theoretical/illustrative material, not modelling results. Authors must verify final numbering, titles and prose. Layout/caption changes can be regenerated without any ANN/SVR refitting.

`--resume` rejects changed inputs, analysis scripts, provenance archive, runtime package versions or resampling settings. Complete per-model/permutation/scaffold checkpoints are reused, while incomplete stages are repeated. The output format module can regenerate presentation files independently of fitting. Repeated split outputs are reused only when complete for the frozen protocol. Test fixtures in `test_consolidated.py` use DummyRegressor to exercise the complete workflow; they are not manuscript results.
