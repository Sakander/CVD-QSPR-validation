"""Conventional structural descriptor benchmark with paired validation comparisons.

Inputs come only from the supplied SMILES, never endpoint columns. The fixed
whitelist omits endpoint equivalents and inputs to derived-target formulae.
No Excel file is changed. See VALIDATION_README.md for the scope and limitations.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


DESCRIPTORS = {
    'Conv_HeavyAtomCount': 'Number of non-hydrogen atoms',
    'Conv_NumHDonors': 'RDKit Lipinski hydrogen-bond donor count',
    'Conv_NumHAcceptors': 'RDKit Lipinski hydrogen-bond acceptor count',
    'Conv_NumHeteroatoms': 'RDKit Lipinski heteroatom count',
    'Conv_RingCount': 'RDKit ring count',
    'Conv_NumAromaticRings': 'RDKit aromatic ring count',
    'Conv_FractionCSP3': 'Fraction of carbon atoms with sp3 hybridization',
    'Conv_NumAmideBonds': 'RDKit amide bond count',
    'Conv_NumSpiroAtoms': 'RDKit spiro atom count',
    'Conv_NumN': 'Count of atoms with atomic number 7',
    'Conv_NumO': 'Count of atoms with atomic number 8',
    'Conv_NumS': 'Count of atoms with atomic number 16',
    'Conv_NumHalogens': 'Count of F, Cl, Br and I atoms (atomic numbers 9,17,35,53)',
}
CONVENTIONAL_FEATURES = list(DESCRIPTORS)


def build_conventional_descriptors(d, groups):
    """Calculate a fixed 13-descriptor panel without access to response values."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import Lipinski
    rows = []
    for row in d[['Drug', 'CID', 'SMILES']].itertuples(index=False):
        mol = Chem.MolFromSmiles(str(row.SMILES))
        if mol is None:
            raise ValueError(f'Cannot parse supplied SMILES: {row.Drug}')
        mol = Chem.RemoveHs(mol)
        numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        values = [Lipinski.HeavyAtomCount(mol), Lipinski.NumHDonors(mol),
                  Lipinski.NumHAcceptors(mol), Lipinski.NumHeteroatoms(mol),
                  Lipinski.RingCount(mol), Lipinski.NumAromaticRings(mol),
                  Lipinski.FractionCSP3(mol), Lipinski.NumAmideBonds(mol),
                  Lipinski.NumSpiroAtoms(mol), numbers.count(7), numbers.count(8),
                  numbers.count(16), sum(n in (9, 17, 35, 53) for n in numbers)]
        rows.append(values)
    result = d[['Drug', 'CID', 'SMILES']].copy()
    result['identity_group'] = np.asarray(groups)
    result[CONVENTIONAL_FEATURES] = np.asarray(rows, float)
    if not np.isfinite(result[CONVENTIONAL_FEATURES].to_numpy()).all():
        raise ValueError('Nonfinite conventional descriptors')
    for group in np.unique(groups):
        x = result.loc[np.asarray(groups) == group, CONVENTIONAL_FEATURES].to_numpy()
        if not np.array_equal(x, np.broadcast_to(x[0], x.shape)):
            raise ValueError('Repeated identities have conflicting conventional descriptors')
    protocol = {
        'RDKit': rdBase.rdkitVersion,
        'features': DESCRIPTORS,
        'n_features': len(CONVENTIONAL_FEATURES),
        'source': 'Supplied modelling SMILES only; no endpoint columns read',
        'structure_handling': 'RDKit SMILES parsing/sanitization and RemoveHs only; no new neutralization, fragment selection or salt removal',
        'excluded_families': ['Molecular weight/exact mass', 'LogP estimates and fragment contributions',
                              'TPSA/PSA estimates and contributions', 'Rotatable-bond count',
                              'Molar refractivity/polarizability and contributions',
                              'Solubility estimates', 'All supplied endpoint columns'],
        'exclusion_policy': 'Conservative fixed structural whitelist for every target; do not calculate all descriptors and select by observed performance',
        'all_constant_features': [c for c in CONVENTIONAL_FEATURES if result[c].nunique() <= 1],
        'constant_feature_policy': 'Retain the fixed panel; StandardScaler handles zero-variance features within training folds',
        'units': 'All descriptors are counts or dimensionless fractions',
        'scope': 'A predefined conventional 2D structural panel, not every conventional descriptor or a 3D/fingerprint comparison',
        'input_sha256': hashlib.sha256(pd.util.hash_pandas_object(
            d[['Drug', 'CID', 'SMILES']], index=False).values.tobytes()).hexdigest(),
    }
    return result, protocol


def _metrics(y, p):
    return np.array([r2_score(y, p), np.sqrt(mean_squared_error(y, p)),
                     mean_absolute_error(y, p)], float)


def paired_metric_difference(y, topological, conventional, groups, draws=2000, seed=142):
    """Same identity resample for both sets: fixed predictions, no model refitting."""
    y, topological, conventional = map(lambda a: np.asarray(a, float),
                                      (y, topological, conventional))
    groups = np.asarray(groups)
    if not (len(y) == len(topological) == len(conventional) == len(groups)):
        raise ValueError('Paired comparison lengths differ')
    if not np.isfinite(np.column_stack([y, topological, conventional])).all():
        raise ValueError('Nonfinite paired comparison input')
    if len(y) < 2 or np.var(y) == 0:
        raise ValueError('Paired comparison needs a nonconstant response')
    if draws < 1:
        raise ValueError('Bootstrap draws must be positive')
    members = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        ii = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        if np.var(y[ii]) == 0:
            continue
        values.append(_metrics(y[ii], topological[ii]) - _metrics(y[ii], conventional[ii]))
    if not values:
        raise ValueError('No valid paired bootstrap resamples')
    difference = _metrics(y, topological) - _metrics(y, conventional)
    limits = np.quantile(values, [.025, .975], axis=0)
    result = {'valid_paired_bootstrap_draws': len(values), 'bootstrap_seed': seed}
    for j, name in enumerate(['R2', 'RMSE', 'MAE']):
        result[f'Delta_{name}'] = difference[j]
        result[f'Delta_{name}_CI_low'] = limits[0, j]
        result[f'Delta_{name}_CI_high'] = limits[1, j]
    return result


def _validate_predictions(p, d, g, prop):
    if len(p) != len(d) or not np.array_equal(p.Drug.astype(str), d.Drug.astype(str)):
        raise ValueError('Benchmark prediction rows/order do not match current data')
    np.testing.assert_array_equal(pd.to_numeric(p.CID), pd.to_numeric(d.CID))
    np.testing.assert_array_equal(p.identity_group, g)
    np.testing.assert_allclose(p.observed, d[prop], rtol=1e-10, atol=1e-10)
    if not np.isfinite(p.nested_prediction).all():
        raise ValueError('Missing/nonfinite nested benchmark predictions')


def compare_descriptor_outputs(d, g, train, test, out, properties, draws=2000, repeats=20):
    """Reject mismatched splits before pairing topological/conventional predictions."""
    out = Path(out)
    dest = out / 'conventional_descriptor_benchmark'
    comparisons = []
    scores = []
    for prop in properties:
        for family in ['ANN', 'SVR']:
            prefix = f'{family}_{prop}'
            top = pd.read_csv(out / f'{prefix}_predictions.csv')
            conventional = pd.read_csv(dest / f'{prefix}_predictions.csv')
            for p in [top, conventional]:
                _validate_predictions(p, d, g, prop)
                np.testing.assert_array_equal(np.flatnonzero(p.holdout_prediction.notna()), test)
            top_folds = json.loads((out / f'{prefix}_folds.json').read_text())
            conventional_folds = json.loads((dest / f'{prefix}_folds.json').read_text())
            for folds in [top_folds, conventional_folds]:
                if len(folds) != len(np.unique(g)):
                    raise ValueError('Incorrect number of nested benchmark folds')
                seen = []
                for fold, group in zip(folds, np.unique(g)):
                    a, b = np.asarray(fold['train_rows']), np.asarray(fold['test_rows'])
                    np.testing.assert_array_equal(a, np.flatnonzero(g != group))
                    np.testing.assert_array_equal(b, np.flatnonzero(g == group))
                    seen.extend(b.tolist())
                if sorted(seen) != list(range(len(d))):
                    raise ValueError('Incomplete nested benchmark folds')
            for evaluation, indices, column, seed in [
                    ('nested_identity_LOOCV', np.arange(len(d)), 'nested_prediction', 142),
                    ('holdout', np.asarray(test), 'holdout_prediction', 242)]:
                y = d[prop].to_numpy(float)[indices]
                p = top[column].to_numpy(float)[indices]
                q = conventional[column].to_numpy(float)[indices]
                comparisons.append({'Property': prop, 'Model': family, 'Evaluation': evaluation,
                                    'n_test': len(indices), 'n_identity_groups': len(np.unique(g[indices])),
                                    **{f'Topological_{k}': v for k, v in zip(['R2', 'RMSE', 'MAE'], _metrics(y, p))},
                                    **{f'Conventional_{k}': v for k, v in zip(['R2', 'RMSE', 'MAE'], _metrics(y, q))},
                                    **paired_metric_difference(y, p, q, g[indices], draws, seed)})
            for label in ['nested', 'holdout', 'final']:
                for descriptor_set, directory in [('topological', out), ('conventional', dest)]:
                    record = json.loads((directory / f'{prefix}_metrics.json').read_text())[label]
                    scores.append({'Descriptor_set': descriptor_set, 'Score_type': label, **record})

    a = pd.read_csv(out / 'repeated_holdout/split_assignments.csv')
    b = pd.read_csv(dest / 'repeated_holdout/split_assignments.csv')
    pd.testing.assert_frame_equal(a, b)
    if set(a.Repeat) != set(range(1, repeats + 1)):
        raise ValueError('Incomplete repeated benchmark assignments')
    for _, block in a.groupby('Repeat'):
        np.testing.assert_array_equal(block.Drug.astype(str), d.Drug.astype(str))
        np.testing.assert_array_equal(block.identity_group, g)
        training = block.loc[block.split == 'train', 'identity_group']
        testing = block.loc[block.split == 'test', 'identity_group']
        if set(training) & set(testing):
            raise ValueError('An identity crosses a repeated benchmark split')
    keys = ['Repeat', 'Seed', 'Property', 'Model', 'Drug', 'CID', 'identity_group']
    a = pd.read_csv(out / 'repeated_holdout/test_predictions.csv')
    b = pd.read_csv(dest / 'repeated_holdout/test_predictions.csv')
    paired = a.merge(b, on=keys, how='outer', validate='one_to_one', indicator=True,
                     suffixes=('_topological', '_conventional'))
    if not (paired['_merge'] == 'both').all():
        raise ValueError('Repeated benchmark predictions use different records/splits')
    np.testing.assert_allclose(paired.observed_topological, paired.observed_conventional)
    repeated = []
    for key, block in paired.groupby(['Repeat', 'Seed', 'Property', 'Model'], sort=False):
        y = block.observed_topological.to_numpy(float)
        p, q = block.prediction_topological.to_numpy(float), block.prediction_conventional.to_numpy(float)
        if not np.isfinite(np.column_stack([y, p, q])).all():
            raise ValueError('Nonfinite repeated benchmark predictions')
        repeated.append({**dict(zip(['Repeat', 'Seed', 'Property', 'Model'], key)),
                         **{f'Delta_{k}': v for k, v in zip(['R2', 'RMSE', 'MAE'], _metrics(y, p) - _metrics(y, q))}})
    repeated = pd.DataFrame(repeated)
    if len(repeated) != repeats * len(properties) * 2:
        raise ValueError('Incomplete model/property/repeat benchmark comparisons')
    pd.DataFrame(comparisons).to_csv(dest / 'paired_comparison.csv', index=False)
    pd.DataFrame(scores).to_csv(dest / 'all_descriptor_set_metrics.csv', index=False)
    repeated.to_csv(dest / 'repeated_paired_differences.csv', index=False)
    summary = repeated.groupby(['Property', 'Model'])[['Delta_R2', 'Delta_RMSE', 'Delta_MAE']].agg(['mean', 'std'])
    summary.columns = [f'{metric}_{stat}' for metric, stat in summary.columns]
    summary.reset_index().to_csv(dest / 'repeated_paired_summary.csv', index=False)
    (dest / 'interpretation.txt').write_text(
        'Delta = topological minus conventional. Positive Delta_R2 favours topological indices; '
        'negative Delta_RMSE/MAE favours topological indices. Intervals are approximate conditional '
        'percentile intervals from paired identity-group resampling of fixed predictions, without '
        'refitting. They do not capture all selection/training variability and are not multiplicity '
        'adjusted. Repeated-split differences are summarized by mean and sample SD, not a confidence '
        'interval. The first repeated split is the original hold-out, not another independent test. '
        'The prespecified structural panel excludes endpoint equivalents and formula components for '
        'every target. A benchmark outcome does not establish superiority over all conventional '
        'descriptors or performance on experimental endpoints. Existing Y-randomization, applicability '
        'domain and linear-regression reports in the parent directory refer to the topological models.\n')
    return pd.DataFrame(comparisons)


def run_conventional_benchmark(d, g, train, test, out, descriptors, properties,
                               bootstrap_draws, repeats, jobs, evaluate_fn, repeat_fn):
    """Reuse the same evaluation functions/grids with only the input columns changed."""
    dest = Path(out) / 'conventional_descriptor_benchmark'
    dest.mkdir(parents=True, exist_ok=True)
    pd.testing.assert_frame_equal(descriptors[['Drug', 'CID', 'SMILES']].reset_index(drop=True),
                                  d[['Drug', 'CID', 'SMILES']].reset_index(drop=True))
    np.testing.assert_array_equal(descriptors.identity_group, g)
    data = d.copy()
    for name in CONVENTIONAL_FEATURES:
        data[name] = descriptors[name].to_numpy(float)
    print('Starting conventional structural descriptor ANN/SVR benchmark', flush=True)
    result = Parallel(n_jobs=jobs)(
        delayed(evaluate_fn)(data, g, prop, family, train, test, dest, bootstrap_draws,
                             features=CONVENTIONAL_FEATURES)
        for prop in properties for family in ['ANN', 'SVR'])
    for label in ['holdout', 'nested', 'final']:
        pd.DataFrame([r[label] for r in result]).to_csv(dest / f'{label}_summary.csv', index=False)
    repeat_fn(data, g, dest, repeats=repeats, features=CONVENTIONAL_FEATURES)
    return compare_descriptor_outputs(d, g, train, test, out, properties, bootstrap_draws, repeats)
