# Frozen consolidated analysis and reviewer coverage

This plan was checked against all five supplied reports before the corrected-data rerun. It freezes the modelling population and methods; it does not guarantee that reviewers will request no further work in a later round. No new numerical data correction was found in the descriptor preflight.

## Dataset and decisions

- Preserve both raw workbooks (100 records); exclude Co-trimoxazole CID 358641 from all single-molecule modelling.
- Model 99 records / 98 identity groups. Retain Allisartan/Losartan as two records of one identity, grouped in every split and bootstrap. This remains an accepted limitation.
- Keep nine response columns, count CMR/Molar_Ref once, distinguish method-specific LogP/CLogP and PSA/tPSA, and identify Polar/LogS as derived computational endpoints. They are not nine independent experimental measurements.
- The authors will give justified responses for Reviewer 5's larger-dataset and 3D requests. No new compounds, changed response definitions, reduced-descriptor search or 3D models are introduced in this run.

## Numerical analysis coverage

| Reviewer / comments | Frozen analysis or response |
| --- | --- |
| R1.1, R1.3, R1.5-R1.7 | Nested identity-group evaluation; separate 78/21 internal hold-out; 20 repeated grouped splits; matched 50-run nested Y-randomization; 2,000 paired group bootstrap draws; saved settings, folds, predictions and warnings |
| R1.4 | Regenerate Pearson correlation matrix and auxiliary-regression VIFs from the modelling subset; also report unique-identity sensitivity; retain fixed 13 inputs with a stated justification rather than claiming independent contributions or optimality |
| R1.2, R1.8-R1.9 | Interpret each endpoint from the new out-of-fold/hold-out scores and uncertainty; no universal reliability, external applicability or experimental-solubility claims |
| R1.10 | Regenerate numerical tables, equation predictions, units, captions and 300-dpi/vector figures from one output directory |
| R2.1-R2.3 | Curated identity/form and endpoint dictionaries in the workbooks; preserve retrospective verification evidence; independently verify supplied descriptor values from explicit SMILES before fitting; no free-text structure lookup during the run |
| R2.4 | Editorial response: describe the population as a literature-derived heterogeneous drug list, explain exceptions, and change CAD/clinical-approval wording if unsupported. No new model is needed for this wording |
| R2.5 | In addition to random repeated internal splits, add five-fold nonchiral Bemis-Murcko scaffold-separated INTERNAL validation on identical outer folds for both representations; no scaffold crosses folds; all acyclic compounds share one scaffold group. Inner tuning remains training-only grouped by identity. Report domain flags and paired scaffold-bootstrap intervals |
| R2.5 external component | The existing data do not provide a genuinely independent external dataset. Scaffold-separated internal validation is not external validation. Explicitly acknowledge this limitation and justify the restricted exploratory scope in the response; do not claim this request has been fulfilled literally |
| R2.6 | Regenerate all 117 one-descriptor OLS regressions, exact coefficients, reference/fitted tables, separately nested descriptor-selection predictions, residual and influence diagnostics; cluster-robust exploratory slope inference; independent saved-metric/equation checks |
| R2.7 | Use reference computational values, remove undefined Good/Acceptable/Poor labels, compare properties separately with intervals and limitations |
| R2.8 | One command for model fitting and all numerical exports; raw/curated workbooks, exact versions/seeds, reproducible descriptor calculation, run signatures and resumable checkpoints. Retrospective raw PubChem responses must be identified as verification evidence; unavailable original historical downloads cannot be reconstructed or claimed |
| R3.1-R3.2, R3.5 | Editorial: contribution/organization subsection, assess relevance of suggested citations, grammar/results checks. R3.3-R3.4 are positive observations, not extra numerical requests |
| R4.1-R4.6 | Editorial: concise abstract/conclusion, relevant introduction, readable Figures 2-3, move detailed tables/code to supplementary material, language corrections. Figure/table regeneration requires no extra fitting |
| R5.1-R5.2 | Author-approved justified responses for 3D and sample-size requests; limitations retained |
| R5.3 | Move code and detailed data to repository/SI; no new fitting |
| R5.4 | Fixed 13-descriptor conventional structural panel; exclude endpoint-equivalent/formula-derived predictors; use identical ANN/SVR grids and validation splits; paired performance differences with conditional bootstrap intervals |

## Interpretation and convergence

Primary ANN stopping settings remain max_iter=2000, max_fun=15000 and tol=0.0001, with warning counts retained. Do not call every fit converged or tune settings after inspecting test performance. Report nonconvergence as a limitation. The multiple validation branches provide prespecified robustness evidence; they cannot prove the absence of overfitting.

All fixed-prediction bootstrap intervals are approximate and conditional, not full refitting uncertainty. The scaffold branch resamples scaffold groups; other main branches resample identity groups. Repeated overlapping split means/SD are not independent-replicate confidence intervals. Statistical tests are exploratory and unadjusted for multiple comparisons.

## Reformatting versus refitting

A frozen analysis signature records input hashes, modelling scripts, runtime versions, permutations, bootstrap draws and repeats. `--resume` reuses complete checkpoints only when that signature matches. New datasets, target definitions or model protocols require a separately identified run.

Numerical tables, equations, figures and captions are generated in `manuscript_artifacts/`. Subsequent layout/caption changes can be made by rerunning `regenerate_artifacts.py` on saved outputs; that does not refit any model. Authors must still integrate replacements, verify final manuscript numbering and update interpretations after the results exist. Theoretical tables and the aspirin illustration are not empirical modelling outputs.
