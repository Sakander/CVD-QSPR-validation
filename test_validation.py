"""Meaningful checks of split isolation and numerical output integrity."""
from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
import validate_qspr as v

ap=argparse.ArgumentParser()
ap.add_argument('--results-dir',type=Path,help='Optional completed corrected-dataset output directory')
args=ap.parse_args()
base=Path(__file__).parent
d,g,_=v.load_data(base);X=d[v.FEATURES].to_numpy(float);y=d.LogP.to_numpy(float)
a,b=next(v.GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d,groups=g))
assert set(g[a]).isdisjoint(g[b])
for inner_a,inner_b in v.splits(g[a]):
    assert set(g[a][inner_a]).isdisjoint(g[a][inner_b])
for model in ['ANN','SVR']:
    p,pr,_,_=v.evaluate_fold(X,y,g,a,b,model)
    changed=y.copy();changed[b]+=10000
    q,qr,_,_=v.evaluate_fold(X,changed,g,a,b,model)
    assert np.array_equal(p,q) and pr==qr, 'Outer test responses affect predictions'
    fitted=v.make_model(model,pr);v.fit(fitted,X[a],y[a])
    np.testing.assert_allclose(fitted.named_steps['scaler'].mean_,X[a].mean(axis=0))
print('PASS: identity isolation, outer-target noninterference, training-only scaler')

out=args.results_dir
if out is not None:
    manifest=json.loads((out/'run_manifest.json').read_text())
    _,_,audit=v.load_data(base)
    assert manifest['input_sha256']==audit['input_sha256'], 'Saved results use different inputs'
    assert manifest['rows']==len(d) and manifest['identity_groups']==len(np.unique(g)), 'Saved results use old modelling policy'
    assert (out/'completion.json').exists(), 'Full run is not complete'
if out is not None:
    assert (out/'nested_summary.csv').exists()
    nested=pd.read_csv(out/'nested_summary.csv');hold=pd.read_csv(out/'holdout_summary.csv')
    for _,r in nested.iterrows():
        pred=pd.read_csv(out/f'{r.Model}_{r.Property}_predictions.csv')
        np.testing.assert_allclose(list(v.metrics(pred.observed,pred.nested_prediction).values()),r[['R2','RMSE','MAE']].to_numpy(float))
        h=hold[(hold.Model==r.Model)&(hold.Property==r.Property)].iloc[0]
        test=pred.dropna(subset=['holdout_prediction'])
        np.testing.assert_allclose(list(v.metrics(test.observed,test.holdout_prediction).values()),h[['R2','RMSE','MAE']].to_numpy(float))
        folds=json.loads((out/f'{r.Model}_{r.Property}_folds.json').read_text());seen=[]
        for fold in folds:
            aa=np.array(fold['train_rows']);bb=np.array(fold['test_rows'])
            assert set(g[aa]).isdisjoint(g[bb]);seen.extend(bb)
        assert sorted(seen)==list(range(len(d)))
        for k in ['R2','RMSE','MAE']:
            assert r[k+'_CI_low']<=r[k+'_CI_high']
    print('PASS: all saved outer folds isolated and complete; all metrics independently recomputed')
if out is not None:
    assert (out/'permutation_runs.csv').exists()
    runs=pd.read_csv(out/'permutation_runs.csv');summ=pd.read_csv(out/'permutation_summary.csv')
    for _,r in summ.iterrows():
        rr=runs[(runs.Model==r.Model)&(runs.Property==r.Property)]
        count=manifest['permutations']+1
        assert len(rr)==count and set(rr.run)==set(range(count))
        real=rr.loc[rr.run==0,'R2'].iloc[0];null=rr.loc[rr.run>0,'R2']
        assert np.isclose(r.p_value,(1+(null>=real).sum())/count)
    print('PASS: permutation/baseline evaluations present; all p-values recomputed')

if out is not None:
    repeats=pd.read_csv(out/'repeated_holdout/repeat_metrics.csv')
    assert len(repeats)==manifest['repeated_holdout']['repeats']*len(v.PROPERTIES)*2
    assignment=pd.read_csv(out/'repeated_holdout/split_assignments.csv')
    predictions=pd.read_csv(out/'repeated_holdout/test_predictions.csv')
    for repeat, part in assignment.groupby('Repeat'):
        assert len(part)==len(d) and part.Drug.is_unique
        np.testing.assert_array_equal(part.Drug,d.Drug)
        np.testing.assert_array_equal(part.identity_group,g)
        a=np.flatnonzero(part.split.to_numpy()=='train')
        b=np.flatnonzero(part.split.to_numpy()=='test')
        assert set(g[a]).isdisjoint(g[b])
        expected_a,expected_b=next(v.GroupShuffleSplit(n_splits=1,test_size=.2,
             random_state=int(part.Seed.iloc[0])).split(d,groups=g))
        np.testing.assert_array_equal(a,expected_a);np.testing.assert_array_equal(b,expected_b)
        for prop in v.PROPERTIES:
            for model in ['ANN','SVR']:
                p=predictions[(predictions.Repeat==repeat)&(predictions.Property==prop)&(predictions.Model==model)]
                np.testing.assert_array_equal(p.Drug,d.iloc[b].Drug)
                np.testing.assert_allclose(p.observed,d.iloc[b][prop])
                r=repeats[(repeats.Repeat==repeat)&(repeats.Property==prop)&(repeats.Model==model)].iloc[0]
                np.testing.assert_allclose(list(v.metrics(p.observed,p.prediction).values()),r[['R2','RMSE','MAE']].to_numpy(float))
    for name in ['applicability_domain/domain_performance.csv',
                 'linear_regressions/all_117_regression_statistics.csv',
                 'linear_regressions/selected_SLR_validation.csv']:
        assert (out/name).exists(), 'Missing Reviewer 2 output: '+name
    print('PASS: repeated splits isolated and reproducible; repeated metrics independently recomputed; Reviewer 2 reports present')
    from reviewer5_benchmark import build_conventional_descriptors
    conventional, protocol=build_conventional_descriptors(d,g)
    assert manifest['conventional_benchmark']['input_sha256']==protocol['input_sha256']
    assert manifest['conventional_benchmark']['RDKit']==protocol['RDKit']
    pd.testing.assert_frame_equal(pd.read_csv(out/'conventional_descriptor_inputs.csv'),conventional)
    dest=out/'conventional_descriptor_benchmark'
    summary=pd.read_csv(dest/'nested_summary.csv')
    hold=pd.read_csv(dest/'holdout_summary.csv')
    assert len(summary)==len(v.PROPERTIES)*2
    for _,r in summary.iterrows():
        pred=pd.read_csv(dest/f'{r.Model}_{r.Property}_predictions.csv')
        np.testing.assert_array_equal(pred.Drug,d.Drug)
        np.testing.assert_array_equal(pred.identity_group,g)
        np.testing.assert_allclose(pred.observed,d[r.Property])
        np.testing.assert_allclose(list(v.metrics(pred.observed,pred.nested_prediction).values()),r[['R2','RMSE','MAE']].to_numpy(float))
        h=hold[(hold.Model==r.Model)&(hold.Property==r.Property)].iloc[0]
        top=pd.read_csv(out/f'{r.Model}_{r.Property}_predictions.csv')
        np.testing.assert_array_equal(pred.holdout_prediction.notna(),top.holdout_prediction.notna())
        test=pred.dropna(subset=['holdout_prediction'])
        np.testing.assert_allclose(list(v.metrics(test.observed,test.holdout_prediction).values()),h[['R2','RMSE','MAE']].to_numpy(float))
        for directory in [out,dest]:
            folds=json.loads((directory/f'{r.Model}_{r.Property}_folds.json').read_text())
            assert len(folds)==len(np.unique(g))
            for fold,group in zip(folds,np.unique(g)):
                np.testing.assert_array_equal(fold['train_rows'],np.flatnonzero(g!=group))
                np.testing.assert_array_equal(fold['test_rows'],np.flatnonzero(g==group))
    pd.testing.assert_frame_equal(assignment,pd.read_csv(dest/'repeated_holdout/split_assignments.csv'))
    paired=pd.read_csv(dest/'paired_comparison.csv')
    assert len(paired)==len(v.PROPERTIES)*2*2
    for metric in ['R2','RMSE','MAE']:
        np.testing.assert_allclose(paired['Delta_'+metric],paired['Topological_'+metric]-paired['Conventional_'+metric])
        assert (paired['Delta_'+metric+'_CI_low']<=paired['Delta_'+metric+'_CI_high']).all()
    assert len(pd.read_csv(dest/'repeated_paired_differences.csv'))==manifest['repeated_holdout']['repeats']*len(v.PROPERTIES)*2
    print('PASS: conventional inputs, prediction metrics, identical outer/repeated splits and paired comparison differences')
    descriptor_checks=pd.read_csv(out/'descriptor_audit/descriptor_recalculation_checks.csv')
    assert len(descriptor_checks)==len(d)*len(v.FEATURES) and descriptor_checks.pass_4decimal_rounding.all()
    assert len(pd.read_csv(out/'descriptor_audit/endpoint_recalculation_checks.csv'))==7*len(d)
    assert len(pd.read_csv(out/'descriptor_audit/retrieved_endpoint_source_checks.csv'))==2*len(d)
    scaffolds=pd.read_csv(out/'descriptor_audit/scaffold_assignments.csv')
    assert len(pd.read_csv(out/'scaffold_validation/summary.csv'))==2*2*len(v.PROPERTIES)
    for path in (out/'scaffold_validation').glob('*.json'):
        for fold in json.loads(path.read_text())['folds']:
            aa,bb=fold['train_rows'],fold['test_rows']
            assert set(g[aa]).isdisjoint(g[bb])
            assert set(scaffolds.scaffold_group.iloc[aa]).isdisjoint(scaffolds.scaffold_group.iloc[bb])
    assert json.loads((out/'manuscript_artifacts/numeric_checks.json').read_text())['status']=='PASS'
    print('PASS: descriptor/source checks, scaffold disjointness and numerical manuscript exports')

else:
    print('Saved-result checks skipped: pass --results-dir after the consolidated rerun.')
