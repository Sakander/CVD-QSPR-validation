"""Regenerate numerical manuscript tables/figures from a completed frozen analysis.

This module reads saved results. Reformatting/replotting never refits ANN/SVR.
"""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def escaped(x):
    replacements={'\\':r'\textbackslash{}','_':r'\_','%':r'\%','&':r'\&','#':r'\#',
                  '$':r'\$','{':r'\{','}':r'\}','^':r'\textasciicircum{}','~':r'\textasciitilde{}'}
    return ''.join(replacements.get(c,c) for c in str(x))


def number(x):
    if isinstance(x,(float,np.floating)):
        if np.isnan(x): return 'NA'
        if np.isinf(x): return r'$\infty$'
        if x!=0 and abs(x)<.00005: return f'{x:.4e}'
        return f'{x:.4f}'
    return escaped(x)


def save_table(dest,name,frame,caption):
    frame.to_csv(dest/(name+'.csv'),index=False)
    rows=['\\begin{table}[htbp!]','\\centering',r'\caption{\tr{'+escaped(caption)+'}}',
          r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{'+'l'*len(frame.columns)+'}',r'\toprule',
          ' & '.join(r'\tr{'+escaped(c)+'}' for c in frame.columns)+r' \\',r'\midrule']
    for row in frame.itertuples(index=False,name=None):
        rows.append(' & '.join(r'\tr{'+number(x)+'}' for x in row)+r' \\')
    rows.extend([r'\bottomrule',r'\end{tabular}%',r'}',r'\end{table}'])
    (dest/(name+'.tex')).write_text('\n'.join(rows)+'\n')


def save_figure(fig,dest,name):
    fig.tight_layout();fig.savefig(dest/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight');plt.close(fig)


def generate_artifacts(d,g,out,features,properties,base):
    out=Path(out);dest=out/'manuscript_artifacts';tables=dest/'tables';figures=dest/'figures'
    tables.mkdir(parents=True,exist_ok=True);figures.mkdir(exist_ok=True)
    units={'LogP':'dimensionless','CLogP':'dimensionless','PSA':'angstrom^2','tPSA':'angstrom^2',
           'MW':'g mol^-1','Rot_Bonds':'bond count','Polar':'angstrom^3','CMR':'cm^3 mol^-1','LogS':'log10 estimated molar-solubility units'}
    dictionary={'LogP':'RDKit Wildman-Crippen LogP','CLogP':'PubChem XLogP (XLogP3/XLogP3-AA)',
        'PSA':'PubChem/Cactvs TPSA','tPSA':'RDKit TPSA, default settings',
        'MW':'Calculated molecular weight','Rot_Bonds':'RDKit default rotatable-bond count',
        'Polar':'Derived from CMR / 2.523','CMR':'RDKit Wildman-Crippen molar refractivity; Molar_Ref alias',
        'LogS':'Modified ESOL: 0.16 - 0.63*CLogP - 0.0062*MW + 0.066*Rot_Bonds'}
    nested=pd.read_csv(out/'nested_summary.csv');final=pd.read_csv(out/'final_summary.csv');hold=pd.read_csv(out/'holdout_summary.csv')
    save_table(tables,'Table02_modelling_records',d[['Drug','CID']],f'Modelling records: {len(d)} rows, {len(np.unique(g))} identity groups; raw dataset retains 100 rows.')
    summary=pd.read_csv(out/'descriptor_audit/modelling99_summary.csv').rename(columns={'Unnamed: 0':'Descriptor'})
    save_table(tables,'Table03_descriptor_summary',summary,'Statistical summary for the modelling subset; sample SD uses ddof=1.')
    correlation=pd.read_csv(out/'descriptor_audit/row_weighted99_correlation.csv',index_col=0)
    save_table(tables,'Table04_correlations',correlation.reset_index().rename(columns={'index':'Descriptor'}),'Descriptive Pearson correlations among the fixed topological inputs.')
    save_table(tables,'Table05_VIF',pd.read_csv(out/'descriptor_audit/row_weighted99_VIF.csv'),'Descriptor variance inflation factors; numerical singularities are shown explicitly.')
    save_table(tables,'Table06_permutations',pd.read_csv(out/'permutation_summary.csv'),'Matched nested-five-fold Y-randomization; exploratory unadjusted permutation p-values.')
    for family,score_id,error_id in [('ANN','07','08'),('SVR','11','12')]:
        sub=nested[nested.Model==family].copy();fit=final[final.Model==family][['Property','R2_fit']]
        scores=fit.merge(sub[['Property','R2','R2_CI_low','R2_CI_high']],on='Property').rename(columns={'R2':'Q2_nested'})
        save_table(tables,f'Table{score_id}_{family}_performance',scores,f'{family} full-data fitting R2 and nested identity-grouped Q2 with approximate conditional 95% percentile intervals.')
        errors=sub[['Property','RMSE','MAE']].copy();errors['Units']=errors.Property.map(units)
        save_table(tables,f'Table{error_id}_{family}_errors',errors,f'{family} errors from pooled nested outer predictions; units apply to RMSE and MAE.')
    ann=final[final.Model=='ANN'].copy();ann['architecture']=ann.params.map(lambda p: str(__import__('ast').literal_eval(p)['hidden_layer_sizes']))
    ann['training_rows_min']=len(d)-pd.Series(g).value_counts().max();ann['training_rows_max']=len(d)-pd.Series(g).value_counts().min()
    ann['parameter_sample_ratio_min']=ann.trainable_parameters/ann.training_rows_max
    ann['parameter_sample_ratio_max']=ann.trainable_parameters/ann.training_rows_min
    save_table(tables,'Table09_ANN_complexity',ann[['Property','architecture','trainable_parameters','training_rows_min','training_rows_max','parameter_sample_ratio_min','parameter_sample_ratio_max']],
        'Final full-data ANN architectures; per-fold selected architectures vary. Ratios describe each final architecture against outer training sizes.')
    svr=final[final.Model=='SVR'].copy();parameters=pd.DataFrame([__import__('ast').literal_eval(p) for p in svr.params]);parameters.insert(0,'Property',svr.Property.to_numpy())
    save_table(tables,'Table10_SVR_parameters',parameters,'SVR parameters selected for final full-data fitting; nested folds repeat selection independently.')
    hold['Units']=hold.Property.map(units)
    columns=['Property','Model','R2','R2_CI_low','R2_CI_high','RMSE','RMSE_CI_low','RMSE_CI_high','MAE','MAE_CI_low','MAE_CI_high','Units']
    save_table(tables,'Table13_holdout',hold[columns],'Retrospective internal hold-out: 78 training records and 21 test records; fixed-prediction identity-bootstrap 95% intervals.')
    linear=out/'linear_regressions';equations=pd.read_csv(linear/'descriptive_fitting_equations.csv')
    fits=pd.read_csv(linear/'all_117_regression_statistics.csv');all_predictions=d[['Drug','CID']].copy()
    for prop in properties:
        row=equations[equations.Property==prop].iloc[0]
        expected=row.intercept+row.slope*d[row.Descriptor].to_numpy(float)
        saved=pd.read_csv(linear/f'SLR_{prop}_predictions.csv')
        np.testing.assert_allclose(expected,saved.descriptive_full_fit_prediction,rtol=1e-10,atol=1e-9)
        all_predictions[prop+'_reference']=d[prop].to_numpy(float);all_predictions[prop+'_fitted']=expected
    equation_lines=[]
    for row in equations.itertuples(index=False):
        label=escaped(row.Property);descriptor=escaped(row.Descriptor)
        equation_lines.append(r'\text{'+label+r'} &= \tr{'+f'{row.intercept:.6f} {row.slope:+.6f}'+r'\,\text{'+descriptor+r'}} \\')
    (tables/'Equations_4_1_to_4_9.tex').write_text('\\begin{align}\n'+'\n'.join(equation_lines)+'\n\\end{align}\n')
    equations.to_csv(tables/'Equations_full_precision.csv',index=False)
    for number_id,props,part in [(14,['LogP','PSA','MW','tPSA'],slice(0,50)),(15,['Rot_Bonds','Polar','CMR','CLogP','LogS'],slice(0,50)),
                              (16,['LogP','PSA','MW','tPSA'],slice(50,None)),(17,['Rot_Bonds','Polar','CMR','CLogP','LogS'],slice(50,None))]:
        columns=['Drug']+[p+s for p in props for s in ['_reference','_fitted']]
        save_table(tables,f'Table{number_id}_reference_fitted',all_predictions.loc[:,columns].iloc[part],
            'Reference computational values and descriptive single-descriptor OLS fitted values, not ANN/SVR or out-of-sample predictions. Units are defined in Table 27.')
    all_predictions.to_csv(tables/'all_reference_fitted_values.csv',index=False)
    for i,prop in enumerate(properties,18):
        frame=fits[fits.Property==prop].copy()
        save_table(tables,f'Table{i}_{prop}_regressions',frame[['Descriptor','r','R2_fit','SEE','F_Wald_cluster','p_slope_cluster','t_slope_cluster','slope','intercept']],
            f'{dictionary[prop]}: separate single-descriptor OLS fits. Approximate identity-cluster-robust slope tests; unadjusted exploratory p-values. SEE units: {units[prop]}.')
    exact={'LogP':'RDKit Crippen.MolLogP(mol)','CLogP':'PubChem Compound.xlogp / PUG REST XLogP',
        'PSA':'PubChem Compound.tpsa / PUG REST TPSA','tPSA':'RDKit CalcTPSA(mol), includeSandP=False',
        'MW':'RDKit Descriptors.MolWt(mol)','Rot_Bonds':'RDKit CalcNumRotatableBonds(mol), default definition',
        'CMR':'RDKit Crippen.MolMR(mol)','Polar':'CMR / 2.523','LogS':'Modified ESOL without aromatic-proportion term'}
    versions={p:'RDKit 2026.03.6 verified recalculation; original historical version not independently established' for p in properties}
    versions['CLogP']='XLogP3 or XLogP3-AA version 3.0; retrospective verification timestamp/query archived per CID'
    versions['PSA']='Cactvs 3.4.6.11 / 3.4.8.18 / 3.4.8.24 as archived per CID; retrospective verification timestamps supplied'
    versions['Polar']=versions['LogS']='Custom formula recorded in the analysis code; not experimentally measured'
    endpoint=pd.DataFrame([{'Property':p,'Definition_and_method':dictionary[p],'Exact_field_function':exact[p],
        'Status':'Structure-calculated count' if p=='Rot_Bonds' else 'Derived estimate' if p in ['Polar','LogS'] else 'Computational estimate',
        'Units':units[p],'Version_source':versions[p],
        'Chemical_form':'Represented supplied entity; exact CID/SMILES/form in input compound dictionary; Co-trimoxazole excluded'} for p in properties])
    save_table(tables,'Table27_endpoints',endpoint,'Computational response definitions; not nine independent experimental endpoints. Exact identity/form metadata accompany the input workbook.')
    for name,path in [('TableS_repeated_topological',out/'repeated_holdout/summary.csv'),('TableS_applicability_domain',out/'applicability_domain/domain_performance.csv'),
        ('TableS_conventional_comparison',out/'conventional_descriptor_benchmark/paired_comparison.csv'),('TableS_scaffold_validation',out/'scaffold_validation/summary.csv')]:
        save_table(tables,name,pd.read_csv(path),name.replace('_',' '))
    captions={}
    for family,n in [('ANN',6),('SVR',7)]:
        frame=final[final.Model==family][['Property','R2_fit']].merge(nested[nested.Model==family][['Property','R2']],on='Property')
        fig,ax=plt.subplots(figsize=(7,6));ax.scatter(frame.R2_fit,frame.R2)
        for r in frame.itertuples():ax.annotate(r.Property.replace('_','-'),(r.R2_fit,r.R2),xytext={'Polar':(-8,15),'CMR':(-35,-18),'MW':(8,-18)}.get(r.Property,(4,4)),textcoords='offset points',fontsize=9)
        ax.axhline(0,color='grey',ls='--');ax.set(xlabel='Full-data fitting R2',ylabel='Nested identity-grouped Q2',title=f'{family}: fitting and nested validation')
        save_figure(fig,figures,f'Figure{n}_{family}_performance')
        captions[str(n)]=f'{family} descriptive full-data fitting R2 versus Q2 from pooled predictions across {len(np.unique(g))} nested identity-group outer folds; training-only tuning/scaling.'
    pivot=nested.pivot(index='Property',columns='Model',values='R2').reindex(properties)
    fig,ax=plt.subplots(figsize=(10,5));pivot.plot.bar(ax=ax);ax.axhline(0,color='grey');ax.set(ylabel='Nested identity-grouped Q2',xlabel='Computational response variable');save_figure(fig,figures,'Figure8_ANN_vs_SVR')
    captions['8']=f'ANN/SVR pooled nested Q2 across {len(np.unique(g))} identity-group folds; negative values indicate greater squared error than the evaluated-set mean.'
    fig,axes=plt.subplots(2,2,figsize=(13,7))
    for ax,metric,label in zip(axes.ravel(),['R2_fit','R2','RMSE','MAE'],['Full-data fitting R2','Nested Q2','Nested RMSE','Nested MAE']):
        source=final if metric=='R2_fit' else nested
        matrix=source.pivot(index='Model',columns='Property',values=metric).reindex(index=['ANN','SVR'],columns=properties)
        image=ax.imshow(matrix.to_numpy(),aspect='auto',cmap='coolwarm');fig.colorbar(image,ax=ax,fraction=.04)
        ax.set_xticks(range(len(properties)),properties,rotation=45,ha='right');ax.set_yticks([0,1],['ANN','SVR']);ax.set_title(label)
        for i in range(2):
            for j in range(len(properties)):ax.text(j,i,f'{matrix.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8)
    save_figure(fig,figures,'Figure9_performance_heatmaps')
    captions['9']='Full-data fitting R2 and nested Q2/RMSE/MAE. Error metrics retain property-specific units (Table 27); error magnitudes must not be compared across different endpoints.'
    fig,ax=plt.subplots(figsize=(11,10));image=ax.imshow(correlation,vmin=-1,vmax=1,cmap='coolwarm');fig.colorbar(image,ax=ax)
    ax.set_xticks(range(len(features)),features,rotation=70,ha='right');ax.set_yticks(range(len(features)),features)
    for i in range(len(features)):
        for j in range(len(features)):ax.text(j,i,f'{correlation.iloc[i,j]:.2f}',ha='center',va='center',fontsize=6)
    save_figure(fig,figures,'Figure4_descriptor_correlations');captions['4']='Descriptive Pearson correlations among the fixed 13 topological descriptors; no full-data screening or selection is used.'
    for prop in properties:
        data=fits[fits.Property==prop].set_index('Descriptor').reindex(features)
        order=np.argsort(np.abs(data.r.to_numpy()));fig,ax=plt.subplots(figsize=(7,5))
        ax.barh(np.array(features)[order],np.abs(data.r.to_numpy())[order]);ax.set(xlim=(0,1),xlabel='Absolute Pearson correlation |r|',title=dictionary[prop])
        save_figure(fig,figures,f'Figure3_{prop}_absolute_correlations')
        fig,axes=plt.subplots(4,4,figsize=(15,13))
        for ax,feature in zip(axes.ravel(),features):
            x=d[feature].to_numpy(float);y=d[prop].to_numpy(float);row=data.loc[feature];order=np.argsort(x)
            ax.scatter(x,y,s=10);ax.plot(x[order],row.intercept+row.slope*x[order],color='red',lw=1)
            ax.set(xlabel=feature,ylabel=f'{prop} ({units[prop]})');ax.tick_params(labelsize=7)
        for ax in axes.ravel()[len(features):]:ax.set_visible(False)
        fig.suptitle(f'{dictionary[prop]}: descriptive single-descriptor regressions')
        save_figure(fig,figures,f'Figure2_{prop}_regressions')
        # Readable four-panel parts are provided in addition to the overview.
        for part,start in enumerate(range(0,len(features),4),1):
            fig,axes=plt.subplots(2,2,figsize=(8,7))
            short_units={'PSA':'angstrom^2','tPSA':'angstrom^2','MW':'g/mol','Polar':'angstrom^3','CMR':'cm^3/mol','Rot_Bonds':'count','LogS':'dimensionless'}.get(prop,'dimensionless')
            block=features[start:start+4]
            for ax,feature in zip(axes.ravel(),block):
                x=d[feature].to_numpy(float);y=d[prop].to_numpy(float);row=data.loc[feature];order=np.argsort(x)
                ax.scatter(x,y,s=13);ax.plot(x[order],row.intercept+row.slope*x[order],color='red',lw=1)
                ax.set(xlabel=feature,ylabel=f'{prop.replace("_","-")} ({short_units})')
                ax.tick_params(labelsize=9)
            for ax in axes.ravel()[len(block):]:ax.set_visible(False)
            fig.suptitle(f'{dictionary[prop]}: part {part}',fontsize=12)
            save_figure(fig,figures,f'Figure2_{prop}_part{part}')

    captions['2']='Separate single-descriptor OLS fitted lines for the modelling subset, using reference computational responses; panels are descriptive, not predictive validation. Units appear on response axes.'
    captions['3']='Absolute Pearson correlation rankings calculated descriptively on the modelling subset, one descriptor-response pair at a time; not model-based feature importance or a selection criterion.'
    fig,ax=plt.subplots(figsize=(10,10));ax.set_axis_off()
    blocks=[('Frozen input table',f'{len(d)} records / {len(np.unique(g))} identity groups; exclude Co-trimoxazole'),
        ('Paired representations','13 topological indices and 13 conventional structural descriptors'),
        ('Define outer training/test splits',f'{len(np.unique(g))} identity-group folds; internal hold-out; 20 repeats; 5 scaffold folds'),
        ('Within each outer training set','Inner grouped 5-fold tuning with training-only scaling; refit on outer training data'),
        ('Predict held-out records','Outer test records never enter preprocessing or model selection; pool outer predictions'),
        ('Robustness and reporting','Matched Y-randomization; paired bootstrap intervals; applicability-domain flags')]
    for i,(title,text) in enumerate(blocks):
        y=.97-i*.16;ax.add_patch(FancyBboxPatch((.03,y-.115),.94,.115,boxstyle='round,pad=.012',facecolor='#EAF2F8',edgecolor='#245A81'))
        ax.text(.5,y-.028,title,ha='center',weight='bold',fontsize=11);ax.text(.5,y-.076,text,ha='center',fontsize=8.5,wrap=True)
        if i<len(blocks)-1:ax.annotate('',xy=(.5,y-.147),xytext=(.5,y-.129),arrowprops={'arrowstyle':'->'})
    save_figure(fig,figures,'Figure5_pipeline');captions['5']='Prespecified workflow. Inner selection is repeated within every outer training set. Y-randomization and descriptor-domain reports refer to topological models; paired benchmark and scaffold evaluation include both representations.'
    (dest/'figure_captions.json').write_text(json.dumps(captions,indent=2))
    # Export workbook metadata without changing or simplifying the curated workbooks.
    metadata=dest/'input_worksheets';metadata.mkdir(exist_ok=True)
    for name in ['100_Drugs_13_Indices.xlsx','Drug_Properties_filled (1).xlsx']:
        for sheet,frame in pd.read_excel(Path(base)/name,sheet_name=None).items():
            frame.to_csv(metadata/(Path(name).stem.replace(' ','_')+'_'+re.sub(r'[^A-Za-z0-9_-]','_',sheet)+'.csv'),index=False)
    (dest/'README.md').write_text('Generated numerical manuscript replacements. LaTeX requires booktabs, graphicx and the manuscript tr command. Tables 14-17 are descriptive one-descriptor OLS fitted values, NOT ANN/SVR predictions. Full precision is retained in CSV; printed decimals are rounded. Tables/figures retain existing numbering; authors must integrate new supplementary analyses and endpoint notes. Re-run this exporter to change layout without refitting models. Figure 1 and theoretical definitions are not numerical modelling outputs and are retained from the manuscript. Endpoint sources are computational; raw reference records are retrospective verification evidence, not original historical downloads.\n')
    # Independent table-level numeric checks: saved fits/predictions must yield their metrics.
    checks=[]
    for family in ['ANN','SVR']:
        for prop in properties:
            p=pd.read_csv(out/f'{family}_{prop}_predictions.csv');r=nested[(nested.Model==family)&(nested.Property==prop)].iloc[0]
            residual=p.observed.to_numpy()-p.nested_prediction.to_numpy();sst=np.sum((p.observed-p.observed.mean())**2)
            actual=[1-np.sum(residual**2)/sst,np.sqrt(np.mean(residual**2)),np.mean(np.abs(residual))]
            np.testing.assert_allclose(actual,r[['R2','RMSE','MAE']].to_numpy(float),rtol=1e-9,atol=1e-9)
            checks.append({'Model':family,'Property':prop,'metrics_independently_verified':True})
    (dest/'numeric_checks.json').write_text(json.dumps({'status':'PASS','prediction_checks':checks,'equations_and_fitted_tables_verified':True,'n_linear_fits':len(fits)},indent=2))
    return dest


if __name__=='__main__':
    import argparse
    import validate_qspr as v
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,default=Path(__file__).parent)
    ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args()
    d,g,audit=v.load_data(args.data_dir)
    manifest=json.loads((args.results_dir/'run_manifest.json').read_text())
    if manifest['input_sha256']!=audit['input_sha256']:raise ValueError('Saved results use different source data')
    generate_artifacts(d,g,args.results_dir,v.FEATURES,v.PROPERTIES,args.data_dir)
    print('Regenerated manuscript artifacts from saved predictions; no model refitting.')
