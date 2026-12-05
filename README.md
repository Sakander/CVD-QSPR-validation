# CVD-QSPR-validation

Reproducibility materials for *Structure-property analysis of cardiovascular therapy drugs using ensemble of graph theory and machine learning models*.

The corrected-data consolidated run completed on **2 December 2026**. Current
results are in [results/20261202](results/20261202/README.md). The final manuscript
source and supplied figures are in [manuscript](manuscript/). The resubmission
snapshot is pinned by release/tag **`v1.0-resubmission`**; its release notes identify
the exact commit. Editorial review of the manuscript and point-by-point responses
remains the authors' responsibility.

**Historical results:** `validation_results/` contains the earlier 100-record
analysis. Do not use or mix it with the corrected consolidated outputs.

## Reproduce the final manuscript figures and check numbers

Download the `v1.0-resubmission` source bundle or check out that tag, use Python 3.12,
and install the pinned dependencies:

```bash
python -m pip install -r requirements-validation.txt
python presentation/reproduce.py --output-dir ../CVD-QSPR-reproduced
```

This reads saved results, verifies frozen inputs, checks 30 numerical tables and nine
equations, regenerates 24 PNG/PDF plot pairs, and checks PNG pixels against the supplied
final figures. It **does not rerun models**. Instructions and boundaries are in
[presentation/README.md](presentation/README.md). Results of the release checks are
in [presentation/verification.json](presentation/verification.json). Compile
`manuscript/main.tex` from its directory with a TeX installation providing
`elsarticle` and all preamble packages; full-document compilation is not included
in the recorded checks.

## Dataset and endpoints

Keep both exact input filenames in the repository root:

- `100_Drugs_13_Indices.xlsx`
- `Drug_Properties_filled (1).xlsx`

The workbooks retain 100 raw records. The loader excludes Co-trimoxazole (CID358641)
and groups identical CIDs or exact SMILES: **99 modelling records, 98 identity groups**.
The retained Allisartan/Losartan duplication stays together in every split/resample;
both records retain row weights. The seed-42 hold-out has 78 training and 21 test
records (78 and 20 groups). CMR is counted once; `Molar_Ref` is an alias. Targets
are computational, method-specific or derived as documented in the manuscript.

## Scientific protocol and optional full rerun

The executable scientific protocol is [VALIDATION_README.md](VALIDATION_README.md).
It includes nested identity-grouped ANN/SVR evaluation, hold-out evaluation,
Y-randomization, paired group bootstrap intervals, 20 repeated hold-outs, five-fold
scaffold-separated evaluation, training-only applicability domains, single-descriptor
regression diagnostics, and a matched conventional 2D structural descriptor benchmark.
[REVIEWER_COVERAGE.md](REVIEWER_COVERAGE.md) maps reviewer requests to analyses and
limitations. These are internal validations; no external dataset or 3D comparison
is claimed.

For code isolation/integration checks:

```bash
python test_validation.py
python test_reviewer2_additions.py
python test_reviewer5_benchmark.py
python test_consolidated.py
```

Only if deliberately repeating the expensive scientific run, use an empty output:

```bash
python validate_qspr.py --data-dir . --out validation_results_curated --jobs 1 --permutations 50 --bootstrap 2000 --repeats 20
python test_validation.py --results-dir validation_results_curated
```

The conventional benchmark and scaffold branch are included in that command.
No run downloads or modifies the input workbooks. `--resume` can reuse compatible
checkpoints; do not change settings/inputs mid-run. Nonconverged ANN fits remain
included under the fixed stopping policy and are disclosed in the manuscript.
`regenerate_artifacts.py` formats the original numerical exports; the `presentation/`
scripts reproduce the **final manuscript layout** using those saved outputs.

## Provenance and version pinning

[provenance](provenance/README.md) contains archived **retrospective verification**
evidence. Original historical retrieval dates/downloads cannot be inferred from
these later records. The original descriptor-calculation script is not included;
`consolidated_checks.py` supplies the later graph/endpoint verification.
The frozen scientific code revision was
`788b462fac29034e3f5a33e27bd4b6e5a6da7e68`; completed numerical outputs were published
at `39365b4692c97a4e4dab466a2ba731ad65320712`. The resubmission release pins the final
presentation, input hashes, saved outputs and these scripts together.
