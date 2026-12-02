"""Targeted verification; this does not run the ANN/SVR validation analyses."""
from pathlib import Path
import importlib.util
import tempfile
import json
import numpy as np
import pandas as pd
from scipy import stats
import reviewer2_additions as add

HERE=Path(__file__).parent
import validate_qspr as v
d,g,audit=v.load_data(HERE)
X=d[v.FEATURES].to_numpy(float)
a,b=next(v.GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d,groups=g))
assert len(d)==99 and len(np.unique(g))==98
domain=add.descriptor_domain(X,g,a,b)
changed=X.copy();changed[b]+=1e6
changed_domain=add.descriptor_domain(changed,g,a,b)
np.testing.assert_array_equal(domain.domain_cutoff,changed_domain.domain_cutoff)
assert not changed_domain.in_domain.any()
try:
    add.descriptor_domain(X,g,a,np.array([a[0]]))
    raise AssertionError('Domain accepted an overlapping identity')
except ValueError:pass
duplicate=np.flatnonzero(d.CID.to_numpy()==3961)
full=np.array([i for i in range(len(d)) if i!=b[0] and g[i]!=g[b[0]]])
one=np.array([b[0]])
base=add.descriptor_domain(X,g,full,one)
rep=np.concatenate([full,full[:5]])
np.testing.assert_allclose(base.domain_cutoff,
                           add.descriptor_domain(X,g,rep,one).domain_cutoff)

# Independent scipy fit and an analytic single-row deletion check of Cook's D.
rng=np.random.default_rng(101)
x=np.linspace(-3,4,35);y=1.7-2.3*x+rng.normal(0,.5,len(x));unique=np.arange(len(x))
fit,diag=add._ols_details(x,y,unique)
reference=stats.linregress(x,y)
np.testing.assert_allclose([fit['intercept'],fit['slope'],fit['r'],fit['R2_fit']],
                           [reference.intercept,reference.slope,reference.rvalue,reference.rvalue**2])
np.testing.assert_allclose(diag.Cooks_distance,diag.identity_deletion_Cooks_distance,rtol=1e-9,atol=1e-12)
np.testing.assert_allclose(diag.leverage.sum(),2)
assert abs(diag.residual.sum())<1e-10

# A hold-out response perturbation must not affect descriptor selection/prediction.
y=d.LogP.to_numpy(float)
j=add._select_linear(X,y,g,a)
prediction=add._linear_predictions(X,y,a,b)[:,j]
perturbed=y.copy();perturbed[b]+=1e8
assert j==add._select_linear(X,perturbed,g,a)
np.testing.assert_allclose(prediction,add._linear_predictions(X,perturbed,a,b)[:,j])

with tempfile.TemporaryDirectory(prefix='qspr_helper_test_') as tmp:
    out=Path(tmp)
    # Labelled verification fixtures, not fitted ANN/SVR results.
    props=v.PROPERTIES[:2]
    for prop in props:
        for family in ['ANN','SVR']:
            pred=d[['Drug','CID']].copy();pred['identity_group']=g
            pred['observed']=d[prop].to_numpy();pred['nested_prediction']=pred.observed+.1
            pred['holdout_prediction']=np.nan
            pred.loc[b,'holdout_prediction']=pred.loc[b,'observed']+.2
            pred.to_csv(out/f'{family}_{prop}_predictions.csv',index=False)
            folds=[{'train_rows':np.flatnonzero(g!=group).tolist(),'test_rows':np.flatnonzero(g==group).tolist()} for group in np.unique(g)]
            (out/f'{family}_{prop}_folds.json').write_text(json.dumps(folds))
    repeated=[]
    for prop in props:
        for family in ['ANN','SVR']:
            p=d.iloc[b][['Drug','CID']].copy();p['identity_group']=g[b]
            p['Repeat']=1;p['Seed']=42;p['Property']=prop;p['Model']=family
            p['observed']=d[prop].to_numpy()[b];p['prediction']=p.observed+.3
            repeated.append(p)
    (out/'repeated_holdout').mkdir()
    pd.concat(repeated).to_csv(out/'repeated_holdout/test_predictions.csv',index=False)
    summary=add.applicability_domain_reports(d,g,a,b,out,v.FEATURES,props)
    assert len(summary)==24
    p=pd.read_csv(out/'applicability_domain/prediction_domain_flags.csv')
    for _,part in p.groupby(['Evaluation','Property','Model']):
        assert part.domain_cutoff.notna().all()
    # Ensure stale 100-row predictions cannot silently be annotated as current.
    source=out/f'ANN_{props[0]}_predictions.csv'
    bad=pd.read_csv(source);pd.concat([bad,bad.iloc[:1]]).to_csv(source,index=False)
    try:
        add.applicability_domain_reports(d,g,a,b,out,v.FEATURES,props)
        raise AssertionError('Accepted a stale/mismatched prediction file')
    except ValueError:pass

temporary=tempfile.TemporaryDirectory(prefix='qspr_linear_verification_')
light=Path(temporary.name)
validation=add.linear_regression_reports(d,g,a,b,light,v.FEATURES,v.PROPERTIES,
                                        bootstrap_fn=v.bootstrap,bootstrap_draws=20)
fits=pd.read_csv(light/'linear_regressions/all_117_regression_statistics.csv')
assert len(fits)==117 and len(validation)==18
assert len(pd.read_csv(light/'linear_regressions/all_regression_residuals.csv'))==117*99
assert len(list((light/'linear_regressions/diagnostic_plots').glob('*.png')))==9
assert len(pd.read_csv(light/'linear_regressions/selected_SLR_outer_folds.csv'))==9*98
for prop in v.PROPERTIES:
    pp=pd.read_csv(light/f'linear_regressions/SLR_{prop}_predictions.csv')
    for evaluation,column in [('nested_identity_LOOCV','nested_prediction'),('holdout','holdout_prediction')]:
        selected=pp.dropna(subset=[column]);metrics=add._metrics(selected.observed,selected[column])
        row=validation[(validation.Property==prop)&(validation.Evaluation==evaluation)].iloc[0]
        np.testing.assert_allclose([row.R2,row.RMSE,row.MAE],
                                   [metrics['R2'],metrics['RMSE'],metrics['MAE']])
report={'status':'PASS','records':99,'identity_groups':98,'train_records':len(a),'test_records':len(b),
        'checks':['Training-only domain cutoff','Duplicate-neutral domain calibration','Identity separation',
                  'Independent scipy OLS coefficients','Cook deletion identity','Nested selection target isolation',
                  'Domain annotation of saved predictions','Rejection of stale predictions',
                  '117 regression fits and 11583 residual records','882 outer linear-selection folds',
                  'Nine diagnostic figures','Independent predictive metric recomputation'],
        'ANN_SVR_models_rerun':False,'verification_bootstrap_draws':20,
        'note':'Small-bootstrap verification outputs are not manuscript results.'}
temporary.cleanup()
print(json.dumps(report,indent=2))

# Exercise the real repeated-split writer with small real SVR fits. Patching only
# family/grid configuration keeps this a fast integration check, not a full run.
from unittest.mock import patch
with tempfile.TemporaryDirectory(prefix='qspr_repeats_test_') as tmp:
    original_evaluate=v.evaluate_fold
    calls=[]
    def checked_fold(X,y,groups,train,test,family):
        calls.append((train.copy(),test.copy(),family))
        assert set(groups[train]).isdisjoint(groups[test])
        return original_evaluate(X,y,groups,train,test,'SVR')
    with patch.object(v,'PROPERTIES',['LogP']), patch.object(v,'evaluate_fold',checked_fold), patch.dict(v.GRIDS,{'SVR':[v.GRIDS['SVR'][0]]}):
        scores=v.repeated_holdout_validation(d,g,Path(tmp),repeats=2)
    assert len(scores)==4 and len(calls)==4
    for offset in [0,2]:
        np.testing.assert_array_equal(calls[offset][1],calls[offset+1][1])
    assignments=pd.read_csv(Path(tmp)/'repeated_holdout/split_assignments.csv')
    assert len(assignments)==2*len(d)
    assert set(assignments.Seed)=={42,43}
    predictions=pd.read_csv(Path(tmp)/'repeated_holdout/test_predictions.csv')
    for (repeat,model),p in predictions.groupby(['Repeat','Model']):
        row=scores[(scores.Repeat==repeat)&(scores.Model==model)].iloc[0]
        np.testing.assert_allclose(list(v.metrics(p.observed,p.prediction).values()),row[['R2','RMSE','MAE']].to_numpy(float))
print('PASS: repeated-split integration, identical model splits, recorded seeds and recomputed metrics')
