"""Numerical cells for the approved final manuscript, read exclusively from saved CSVs.

Table definitions/drug-list/endpoint provenance (1, 2, 27) and narrative are editorial
inputs. This module regenerates data cells in Tables 3--26 and 28--33 plus fitted
coefficients. It imports no modelling code and cannot refit models.
"""
from pathlib import Path
import ast
import numpy as np
import pandas as pd

PROPS=['LogP','PSA','MW','Rot_Bonds','Polar','tPSA','CLogP','CMR','LogS']

def interval(r,k):
    return f'${r[k]:.4f}\\;[{r[k+"_CI_low"]:.4f}, {r[k+"_CI_high"]:.4f}]$'

def expected_tables(run):
    run=Path(run); out={}
    def read(p,index=None):return pd.read_csv(run/p).set_index(index) if index else pd.read_csv(run/p)
    fit=read('final_summary.csv',['Property','Model'])
    nested=read('nested_summary.csv',['Property','Model'])
    hold=read('holdout_summary.csv',['Property','Model'])
    perm=read('permutation_summary.csv',['Property','Model'])
    stats=read('linear_regressions/all_117_regression_statistics.csv')
    best=read('linear_regressions/descriptive_fitting_equations.csv','Property')
    summary=read('manuscript_artifacts/tables/Table03_descriptor_summary.csv')
    features=summary.Descriptor.tolist()
    def arch(p):
        v=ast.literal_eval(fit.loc[(p,'ANN'),'params'])['hidden_layer_sizes']
        return '('+', '.join(str(x) for x in v)+')'
    # Each row maps column index -> expected LaTeX cell. Omitted columns are
    # editorial row labels/units retained from the approved manuscript template.
    out['tab:statistics']=[dict(enumerate([f'{r[k]:.4f}' for k in ['max','min','mean','std']],1)) for _,r in summary.iterrows()]
    corr=read('descriptor_audit/row_weighted99_correlation.csv').iloc[:,1:]
    out['tab:S1-correlation']=[{j+1:f'{v:.3f}' for j,v in enumerate(row)} for row in corr.to_numpy()]
    vif=read('descriptor_audit/row_weighted99_VIF.csv')
    assert np.isinf(vif.VIF).all() and (vif.Tolerance<=1e-12).all()
    out['tab:S2-vif']=[{1:'1.000000',2:r'$\infty$',3:'Numerically singular'} for _ in features]
    out['tab:y randomization']=[]
    for p in PROPS:
        for m in ['ANN','SVR']:
            r=perm.loc[(p,m)]
            vals=[f'${r.original_nested_5fold_Q2:.4f}$',f'${r.randomized_Q2_mean:.4f} \\pm {r.randomized_Q2_sd:.4f}$',f'${r.original_nested_5fold_Q2-r.randomized_Q2_mean:.4f}$',f'${r.p_value:.4f}$']
            out['tab:y randomization'].append(dict(enumerate(vals,2)))
    for m,label,err in [('ANN','tab:ANN results','tab:ANN-RMSE'),('SVR','tab:svr results','tab:svr_rmse_mae')]:
        out[label]=[];out[err]=[]
        for p in PROPS:
            r=nested.loc[(p,m)]
            out[label].append({1:f'{fit.loc[(p,m),"R2_fit"]:.4f}',2:f'${r.R2:.4f}$',3:f'$[{r.R2_CI_low:.4f}, {r.R2_CI_high:.4f}]$'})
            vals=([arch(p)] if m=='ANN' else [])+[f'{r.RMSE:.4f}',f'{r.MAE:.4f}']
            out[err].append(dict(enumerate(vals,1)))
    out['tab:model_complexity']=[]
    for p in ['LogP','CLogP','tPSA','MW','CMR','PSA','Rot_Bonds','Polar','LogS']:
        n=int(fit.loc[(p,'ANN'),'trainable_parameters'])
        vals=[arch(p),str(n),'97--98',f'{n/98:.2f}--{n/97:.2f}',f'${nested.loc[(p,"ANN"),"R2"]:.4f}$']
        out['tab:model_complexity'].append(dict(enumerate(vals,1)))
    out['tab:svr_params']=[]
    for p in PROPS:
        d=ast.literal_eval(fit.loc[(p,'SVR'),'params'])
        out['tab:svr_params'].append({1:str(d['C']),2:str(d['epsilon']),3:d['gamma']})
    out['tab:holdout_results']=[dict(enumerate([interval(hold.loc[(p,m)],k) for k in ['R2','RMSE','MAE']],2)) for p in PROPS for m in ['ANN','SVR']]
    ref=read('manuscript_artifacts/tables/all_reference_fitted_values.csv')
    ref['Drug']=ref.Drug.str.strip().replace({'Nebivolol hydrochloride':'Dexnebivolol'})
    ref=ref.set_index('Drug')
    # Drug names key the row values, avoiding dependence on workbook row order.
    for label,ps in [('tab:pred1',['LogP','PSA','MW','CMR']),('tab:pred2',['Rot_Bonds','Polar','tPSA','CLogP','LogS']),('tab:pred3',['LogP','PSA','MW','CMR']),('tab:pred4',['Rot_Bonds','Polar','tPSA','CLogP','LogS'])]:
        out[label]={name:dict(enumerate([f'{r[p+suffix]:.3f}' for p in ps for suffix in ['_reference','_fitted']],1)) for name,r in ref.iterrows()}
    for p,label in zip(PROPS,['tab:LogP','tab:PSA','tab:MW','tab:Rot-Bond','tab:Polar','tab:tPSA','tab:CLogP','tab:CMR','tab:LogS']):
        sub=stats[stats.Property.eq(p)].set_index('Descriptor').loc[features]
        rows=[]
        for _,r in sub.iterrows():
            pv=float(r.p_slope_cluster)
            vals=[f'{r.r:.4f}',f'{r.R2_fit:.4f}',f'{r.SEE:.4f}',f'{r.F_Wald_cluster:.4f}',f'{pv:.4e}' if pv<.0001 else f'{pv:.4f}',f'{r.t_slope_cluster:.4f}','S' if pv<.05 else 'N-S']
            rows.append(dict(enumerate(vals,1)))
        out[label]=rows
    slr=read('linear_regressions/selected_SLR_validation.csv',['Property','Evaluation'])
    out['tab:slr_validation']=[dict(enumerate([interval(slr.loc[(p,ev)],k) for k in ['R2','RMSE','MAE']],2)) for p in PROPS for ev in ['nested_identity_LOOCV','holdout']]
    residuals=read('linear_regressions/all_regression_residuals.csv')
    out['tab:slr_diagnostics']=[]
    for p in PROPS:
        sub=residuals[(residuals.Property==p)&(residuals.Descriptor==best.loc[p,'Descriptor'])]
        out['tab:slr_diagnostics'].append(dict(enumerate([str(int(sub[k].sum())) for k in ['high_leverage_flag','large_residual_flag','influence_flag','identity_influence_flag']],2)))
    repeated=read('repeated_holdout/summary.csv',['Property','Model'])
    out['tab:repeated_validation']=[dict(enumerate([f'${repeated.loc[(p,m),k+"_mean"]:.4f} \\pm {repeated.loc[(p,m),k+"_std"]:.4f}$' for k in ['R2','RMSE','MAE']],2)) for p in PROPS for m in ['ANN','SVR']]
    scaffold=read('scaffold_validation/summary.csv',['Descriptor_set','Property','Model'])
    out['tab:scaffold_validation']=[dict(enumerate([interval(scaffold.loc[('topological',p,m)],k) for k in ['R2','RMSE','MAE']],2)) for p in PROPS for m in ['ANN','SVR']]
    domain=read('applicability_domain/domain_performance.csv')
    domain=domain[domain.Evaluation.eq('nested_identity_LOOCV')].set_index(['Evaluation','Property','Model','Domain']).sort_index()
    out['tab:domain_validation']=[dict(enumerate([f'{domain.loc[("nested_identity_LOOCV",p,m,d),k]:.4f}' for d in ['inside','outside'] for k in ['R2','RMSE','MAE']],2)) for p in PROPS for m in ['ANN','SVR']]
    paired=read('conventional_descriptor_benchmark/paired_comparison.csv',['Evaluation','Property','Model'])
    out['tab:conventional_validation']=[]
    for p in PROPS:
        for m in ['ANN','SVR']:
            r=paired.loc[('nested_identity_LOOCV',p,m)]
            vals=[f'{r.Topological_R2:.4f}',f'{r.Conventional_R2:.4f}',interval(r,'Delta_R2')]+[f'{scaffold.loc[(d,p,m),"R2"]:.4f}' for d in ['topological','conventional']]
            out['tab:conventional_validation'].append(dict(enumerate(vals,2)))
    return out,best
