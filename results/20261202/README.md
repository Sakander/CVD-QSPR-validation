# Consolidated QSPR run: 2 December 2026

The agreed corrected-data analysis is COMPLETE. All saved-result verification checks passed. Analysis code was frozen at GitHub commit 788b 462fac 29034e 3f 5a 33e 27bd 4b 6e 5a 6da 7e 68 before the scientific fits. Presentation exports were then regenerated from saved predictions to improve figure readability, without refitting any model.

## Scope and population

The raw workbooks retain 100 records. Co-trimoxazole (CID 358641) is excluded from all single-molecule modelling, yielding 99 modelling records / 98 identity groups. Allisartan/Losartan remain grouped as an explicitly retained limitation. All 99 modelling structures have zero net formal charge and one connected component. The original hold-out contains 78 training and 21 test records (78 and 20 identity groups). Nested leave-one-identity-out uses 98 outer folds; training sizes 97 or 98. There are 76 nonchiral Murcko scaffold groups for the five-fold scaffold-separated INTERNAL evaluation.

The data were not changed for this run. Before fitting, all 1287 topological values reproduced their supplied molecular graphs within four-decimal rounding; all calculated/derived responses and retrieved PSA/CLogP fields matched their algorithms/archived official source evidence.

## Included numerical work

- Nested grouped ANN/SVR tuning and scaling; original internal hold-out.
- Matched 50-permutation nested-five-fold Y-randomization, plus its unpermuted baseline:918 evaluations.
- Approximate conditional 95% percentile intervals from 2000 paired identity-group bootstrap draws; no refitting in these intervals.
- Twenty repeated grouped hold-outs, seeds 42-61, for both representations.
- Fixed 13-descriptor conventional structural benchmark excluding endpoint equivalents and derived-target formula components, with paired performance differences.
- Five-fold scaffold-separated internal validation for both representations, with 2000 scaffold-group bootstrap intervals and paired comparisons.
- Training-only applicability-domain flags and inside/outside performance; flags are not guarantees of accuracy.
- Regenerated descriptor summaries/Pearson/VIF analyses; no feature selection from full-data correlations.
-117 separate one-descriptor OLS fits, exact equations, reference/fitted tables, residual/influence diagnostics and separately nested descriptor-selection validation.
- Numerical CSV/LaTeX tables, equations and 300-dpi PNG/vector PDF figures.

## What the results mean

Do not retain the old numerical conclusions. Results depend on endpoint, model, representation and validation design.

In particular, topological ANN MW has nested Q²=0.9388 but scaffold Q²=-1.2353, and Rot-Bonds has nested Q²=0.8140 but scaffold Q²=-0.0469. These models cannot be described as consistently reliable on novel scaffolds. This is an observed model limitation, not a reason to delete test records, clip predictions or retune against the held-out outcomes.

Examples of instability are Eplerenone MW 414.498 predicted as 2007.9342 and Acetazolamide Rot-Bonds 2 predicted as-29.4317 in scaffold validation. Both satisfy the descriptor-distance domain rule; being inside this domain therefore does not establish prediction accuracy. Retain/discuss these cases.

CMR and Polar show stronger internal results, but Polar is a direct rescaling of CMR and is not independent confirmation. LogS is a modified-ESOL computational estimate, not measured aqueous solubility. LogP/CLogP and PSA/tPSA are method-specific estimates of the same quantities. The nine response columns are not nine independent experimental endpoints.

Y-randomization gives unadjusted p<=0.05 for all 9 SVR models and 8/9 ANN models; ANN PSA has p=0.3529. A small permutation p-value does not establish useful prediction: for example, ANN CLogP retains negative nested Q². Fifty permutations give coarse evidence; tests are exploratory and unadjusted for multiplicity.

ANN convergence warnings remain recorded under the fixed stopping limits. Do not claim that every fit converged or that validation proves absence of overfitting. Conditional bootstrap intervals do not capture all training/selection uncertainty. Repeated-split mean/SD is not a confidence interval from independent experiments.

## Key results

| Property | Model | Topological nested Q² | Conventional nested Q² | Topological scaffold Q² | Conventional scaffold Q² |
|---|---|---:|---:|---:|---:|
| LogP | ANN | 0.0909 | 0.5328 | 0.1408 | 0.3609 |
| LogP | SVR | 0.3551 | 0.7864 | 0.3957 | 0.5860 |
| PSA | ANN | 0.0428 | 0.6161 | 0.0126 | 0.6174 |
| PSA | SVR | 0.0284 | 0.5402 | 0.0134 | 0.4074 |
| MW | ANN | 0.9388 | 0.7427 | -1.2353 | 0.8793 |
| MW | SVR | 0.6126 | 0.4274 | 0.5737 | 0.3403 |
| Rot_Bonds | ANN | 0.8140 | 0.7964 | -0.0469 | 0.4588 |
| Rot_Bonds | SVR | 0.7384 | 0.6636 | 0.7389 | 0.5775 |
| Polar | ANN | 0.9471 | 0.9499 | 0.9184 | 0.9607 |
| Polar | SVR | 0.8445 | 0.7540 | 0.8040 | 0.6223 |
| tPSA | ANN | 0.1792 | 0.8020 | 0.0436 | 0.5524 |
| tPSA | SVR | 0.0476 | 0.5455 | 0.0467 | 0.4189 |
| CLogP | ANN | -0.1182 | -2.9190 | -0.1315 | -0.5709 |
| CLogP | SVR | 0.2247 | 0.5117 | 0.2795 | 0.4115 |
| CMR | ANN | 0.9466 | 0.8253 | 0.9253 | 0.9366 |
| CMR | SVR | 0.7754 | 0.6266 | 0.7421 | 0.5150 |
| LogS | ANN | 0.4276 | 0.6209 | 0.4457 | -0.0308 |
| LogS | SVR | 0.4998 | 0.6259 | 0.5170 | 0.5239 |

## Manuscript replacement guide for SR_R1(4).pdf

- Abstract, pages 1-2: replace numerical claims and property rankings; describe computational response variables and split-dependent results. Remove the statement that ANN Rot-Bonds has negative nested Q²; it is the scaffold result that is negative now. ANN LogP nested Q² is positive but weak/uncertain; CLogP is negative. PSA and tPSA require cautious discussion.
- Sections 3-4, pages 11-16: use regenerated descriptor statistics, one-descriptor coefficients, correlations/rankings and reference/fitted tables. These tables describe OLS, not ANN/SVR predictions. Table 1 definitions and the aspirin illustration are theoretical/illustrative and should be retained/checked separately.
- Section 4.2, pages 16/20: actual runtime Python 3.12.16; use run_manifest for package versions. Revised graph verification uses RDKit bond connectivity directly. Do not claim that NetworkX/PubChemPy were used by this revised script merely because historical work used them. Distinguish retained retrospective official responses from unverified original historical retrieval dates. Preserve endpoint/form/source distinctions.
- The current compound dictionary has complete identity/source/rationale fields but no therapeutic-classification columns. Remove the unsupported statement that classifications are provided, or add properly sourced classifications. This is documentation and does not require model refitting.
- Section 5, pages 21-23:99 model records,98 identity groups,98 outer folds,78/21 original split. Add 20 repeated splits and the scaffold/conventional comparison methods. Keep inner scaling/tuning inside each outer training set; Y-randomization compares matched nested-five-fold scores, not LOOCV with randomized five-fold scores.
- Sections 5.1-5.4 and Tables 6-13, pages 23-33: replace ALL previous metrics/settings/intervals with the new outputs. Final full-data architectures/parameters can differ from outer-fold configurations. Training-fold sample sizes are 97/98. Use the new repeated, domain, scaffold and conventional-comparison summaries; discuss adverse scaffold results explicitly.
- Figures 2-9: replacement files and captions are supplied. Figure 2 includes readable four-panel parts in addition to overviews. Figure 3 is absolute Pearson correlation ranking, not model-based feature importance. Figure 9 error magnitudes retain different property-specific units and should not be compared across endpoints.
- Limitations/conclusion, pages 34-35: restricted internal computational prediction; no universal ANN superiority, no experimental-solubility validation, no demonstrated drug-design/virtual-screening applicability. Include scaffold instability, retained duplicate, derived endpoints, convergence warnings and conditional uncertainty.
- Supplementary Tables 14-17: replace with reference computational values and full-data univariate OLS FITTED values. The fitted equation/target labels now match. They contain 99 model rows, not the excluded combination. Separate nested prediction files supply out-of-sample results.
- Supplementary Tables 18-26: regenerate all 117 fits. The new F/t/p columns use approximate identity-cluster robust inference and must be labelled accordingly, rather than retaining classical-test labels or undefined significance/quality indicators.
- Table 27: retain method-specific/derived endpoint definitions, actual version/source evidence and chemical-form references. Do not substitute retrospective verification timestamps for undocumented original retrieval dates.
- Availability, page 35: refer to this dated corrected-data run rather than historical validation_results. Preserve exact input files, code, source archive, split assignments, predictions, versions and results.

LaTeX exports are numerical drafts: integrate with the manuscript's booktabs/graphicx/tr commands, choose page breaks/fonts and verify numbering/units in the final compilation. Large detailed analysis tables can remain machine-readable SI rather than single oversized floats. The environment lacked the LaTeX compiler resource bundle, so a successful full-manuscript compilation is not claimed. PNG/PDF figures were generated and inspected separately.

## Reviewer work remaining without more model fitting

REVIEWER_COVERAGE.md maps all five reports. Reviewers 3/4 require editorial/structure/citation/relevance/readability/table-placement work, not new model fits. Reviewer 5 larger-dataset and 3D requests will receive the author-approved justified responses. Reviewer 2's literal request for independent external validation is NOT supplied by internal scaffold separation: acknowledge the limitation and justify exploratory scope rather than calling these tests external.

No further fitting is currently planned for the agreed numerical work. Captions, table formatting, prose and reviewer responses can be updated using these saved results. No audit can guarantee that reviewers will not insist on new data, different models or further experiments in a later round.

## Files and reproduction

The numerical archive has results/ (all non-image outputs and verification logs) and source/ (frozen scripts, exact raw workbooks, dependency pins and retrospective source archive). To reproduce from scratch, run from source/:

    python -m pip install -r requirements-validation.txt
    python validate_qspr.py --data-dir . --out ../reproduced_results --jobs 1 --permutations 50 --bootstrap 2000 --repeats 20

To reformat/replot saved results only, without model fitting:

    python regenerate_artifacts.py --data-dir . --results-dir ../results

Primary model checkpoints remain unchanged by presentation exports. Raw historical source downloads that were not supplied cannot be reconstructed or claimed.
