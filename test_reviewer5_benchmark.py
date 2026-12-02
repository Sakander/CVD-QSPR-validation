"""Target independence, split parity and paired comparison checks; not a full rerun."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
import validate_qspr as v
import reviewer5_benchmark as b

base = Path(__file__).parent
d, g, _ = v.load_data(base)
original = d.copy(deep=True)
descriptors, protocol = b.build_conventional_descriptors(d, g)
assert len(descriptors) == 99 and protocol['n_features'] == 13
assert protocol['RDKit'] == '2026.03.6', 'Install the pinned RDKit dependency'
# Even an input with no endpoint columns must produce exactly the same features.
identity_only, _ = b.build_conventional_descriptors(d[['Drug', 'CID', 'SMILES']], g)
pd.testing.assert_frame_equal(descriptors, identity_only)
changed = d.copy()
changed[v.PROPERTIES] = changed[v.PROPERTIES] + 1e6
changed_descriptors, _ = b.build_conventional_descriptors(changed, g)
pd.testing.assert_frame_equal(descriptors, changed_descriptors)
pd.testing.assert_frame_equal(d, original)

# Independent chemical examples check atom counts, aromaticity and donors/acceptors.
examples = pd.DataFrame({'Drug': ['ethanol', 'benzene', 'chloromethane'],
                         'CID': [702, 241, 6327], 'SMILES': ['CCO', 'c1ccccc1', 'CCl']})
examples, _ = b.build_conventional_descriptors(examples, np.arange(3))
np.testing.assert_allclose(examples.Conv_HeavyAtomCount, [3, 6, 2])
np.testing.assert_allclose(examples.Conv_NumHDonors, [1, 0, 0])
np.testing.assert_allclose(examples.Conv_NumHAcceptors, [1, 0, 0])
np.testing.assert_allclose(examples.Conv_RingCount, [0, 1, 0])
np.testing.assert_allclose(examples.Conv_FractionCSP3, [1, 0, 1])
np.testing.assert_allclose(examples.Conv_NumHalogens, [0, 0, 1])

# Identical predictions must have exactly zero paired differences and CI bounds.
y = np.array([1., 2., 2., 4., 5.]); groups = np.array([0, 1, 1, 2, 3])
p = y + np.array([.1, -.2, -.2, .4, .1])
zero = b.paired_metric_difference(y, p, p, groups, draws=30)
assert all(value == 0 for name, value in zero.items() if name.startswith('Delta_'))
comparison = b.paired_metric_difference(y, p, y + 1., groups, draws=30)
assert comparison['Delta_R2'] > 0 and comparison['Delta_RMSE'] < 0
# Independently reproduce the group-resampled differences and percentile bounds.
rng = np.random.default_rng(142)
members = [np.flatnonzero(groups == k) for k in np.unique(groups)]
differences = []
for _ in range(30):
    ii = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
    if np.var(y[ii]) == 0:
        continue
    def independent_metrics(target, prediction):
        residual = target - prediction
        return np.array([1 - np.sum(residual**2) / np.sum((target-target.mean())**2),
                         np.sqrt(np.mean(residual**2)), np.mean(np.abs(residual))])
    differences.append(independent_metrics(y[ii], p[ii])-independent_metrics(y[ii], y[ii]+1.))
limits = np.quantile(differences, [.025, .975], axis=0)
for j, name in enumerate(['R2', 'RMSE', 'MAE']):
    np.testing.assert_allclose([comparison[f'Delta_{name}_CI_low'], comparison[f'Delta_{name}_CI_high']], limits[:, j])

# Small real-data integration run retains both aliases but reduces the fit count.
indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 54]
small = d.iloc[indices].reset_index(drop=True)
sg = v.identity_groups(small)
conventional, _ = b.build_conventional_descriptors(small, sg)
train, test = next(v.GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(small, groups=sg))
extended = small.copy()
extended[b.CONVENTIONAL_FEATURES] = conventional[b.CONVENTIONAL_FEATURES]
X = extended[b.CONVENTIONAL_FEATURES].to_numpy(float)
target = small.LogP.to_numpy(float)
small_grids = {'ANN': [{'hidden_layer_sizes': (4,)}],
               'SVR': [{'C': 1, 'epsilon': .1, 'gamma': 'scale'}]}
with patch.dict(v.GRIDS, small_grids), patch.object(v, 'PROPERTIES', ['LogP']):
    for family in ['ANN', 'SVR']:
        first = v.evaluate_fold(X, target, sg, train, test, family)
        perturbed = target.copy(); perturbed[test] += 1e6
        second = v.evaluate_fold(X, perturbed, sg, train, test, family)
        np.testing.assert_array_equal(first[0], second[0])
        assert first[1] == second[1], 'Test targets affected conventional model selection'
        fitted = v.make_model(family, first[1]); v.fit(fitted, X[train], target[train])
        np.testing.assert_allclose(fitted.named_steps['scaler'].mean_, X[train].mean(axis=0))
    with TemporaryDirectory(prefix='qspr_benchmark_verification_') as tmp:
        out = Path(tmp)
        for family in ['ANN', 'SVR']:
            v.main_evaluation(small, sg, 'LogP', family, train, test, out, 20)
        v.repeated_holdout_validation(small, sg, out, repeats=2)
        result = b.run_conventional_benchmark(small, sg, train, test, out,
            conventional, ['LogP'], 20, 2, 1, v.main_evaluation, v.repeated_holdout_validation)
        assert len(result) == 4
        dest = out/'conventional_descriptor_benchmark'
        repeated = pd.read_csv(dest/'repeated_paired_differences.csv')
        assert len(repeated) == 4
        top_assignments = pd.read_csv(out/'repeated_holdout/split_assignments.csv')
        conventional_assignments = pd.read_csv(dest/'repeated_holdout/split_assignments.csv')
        pd.testing.assert_frame_equal(top_assignments, conventional_assignments)
        # Fold mismatch must be rejected even if prediction rows happen to match.
        path = dest/'ANN_LogP_folds.json'
        folds = json.loads(path.read_text())
        folds[0]['test_rows'] = [1]
        path.write_text(json.dumps(folds))
        try:
            b.compare_descriptor_outputs(small, sg, train, test, out, ['LogP'], 20, 2)
            raise RuntimeError('Accepted mismatched outer folds')
        except AssertionError:
            pass
print('PASS: endpoint-independent descriptors, chemical examples, paired bootstrap, training-only ANN/SVR selection and scaling, identical outer/repeated splits and mismatch rejection')
print('Verification used a small subset, reduced grids and 20 bootstrap draws; these are not manuscript results.')
