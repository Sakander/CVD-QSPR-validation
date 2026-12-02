"""Frozen preflight, descriptor audit and scaffold-separated internal validation."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupKFold
from joblib import Parallel, delayed


def calculate_indices(smiles):
    mol=Chem.MolFromSmiles(str(smiles))
    if mol is None: raise ValueError('Invalid supplied SMILES')
    mol=Chem.RemoveHs(mol)
    pairs=np.array([(b.GetBeginAtom().GetDegree(),b.GetEndAtom().GetDegree()) for b in mol.GetBonds()],float)
    if not len(pairs): raise ValueError('No heavy-atom edges')
    a,b=pairs.T;s=a+b;p=a*b;h=np.hypot(a,b)
    if (s<=2).any(): raise ValueError('Undefined AZ denominator for an isolated single edge')
    return np.array([sum(p**-.5),sum(p**-.319),sum(s),sum(p),sum(2*np.sqrt(p)/s),
        sum(s/(2*np.sqrt(p))),sum((p/(s-2))**3),sum(2/s),sum(h),sum(a*a+b*b),
        sum(s*h),sum(s**-.5),sum(s**-.553)])


def descriptor_preflight(d,g,out,features,base):
    dest=Path(out)/'descriptor_audit';dest.mkdir(parents=True,exist_ok=True)
    raw=pd.read_excel(Path(base)/'100_Drugs_13_Indices.xlsx')
    records=[]
    for _,row in d.iterrows():
        calculated=calculate_indices(row.SMILES)
        for name,expected,actual in zip(features,calculated,row[features].to_numpy(float)):
            records.append({'Drug':row.Drug,'CID':row.CID,'Descriptor':name,
                'supplied':actual,'recalculated':expected,'absolute_error':abs(actual-expected),
                'pass_4decimal_rounding':abs(actual-expected)<=5.1e-5})
    checks=pd.DataFrame(records);checks.to_csv(dest/'descriptor_recalculation_checks.csv',index=False)
    if not checks.pass_4decimal_rounding.all(): raise ValueError('Descriptor values disagree with the supplied molecular graphs')
    from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
    endpoint_checks=[]
    for _,row in d.iterrows():
        mol=Chem.MolFromSmiles(row.SMILES)
        calculated={'MW':Descriptors.MolWt(mol),'LogP':Crippen.MolLogP(mol),'tPSA':rdMolDescriptors.CalcTPSA(mol),
            'Rot_Bonds':rdMolDescriptors.CalcNumRotatableBonds(mol),'CMR':Crippen.MolMR(mol),
            'Polar':row.CMR/2.523,'LogS':.16-.63*row.CLogP-.0062*row.MW+.066*row.Rot_Bonds}
        for prop,expected in calculated.items():
            tolerance=.00051 if prop=='LogS' else .000051
            endpoint_checks.append({'Drug':row.Drug,'Property':prop,'supplied':row[prop],'recalculated':expected,
                'rounding_tolerance':tolerance,'pass':abs(row[prop]-expected)<=tolerance})
    endpoint_checks=pd.DataFrame(endpoint_checks);endpoint_checks.to_csv(dest/'endpoint_recalculation_checks.csv',index=False)
    if not endpoint_checks['pass'].all():raise ValueError('Calculated/derived endpoint fails rounding check')
    if not np.array_equal(d.Molar_Ref,d.CMR):raise ValueError('Molar_Ref/CMR alias changed')
    with zipfile.ZipFile(Path(base)/'provenance/retrospective_verification_sources.zip') as archive:
        evidence=pd.read_csv(archive.open('audit/PubChem_row_checks.csv'))
    retrieved=[]
    for _,row in d.iterrows():
        for prop in ['PSA','CLogP']:
            source=evidence[(evidence.CID==row.CID)&(evidence.Endpoint==prop)&evidence.Use_for_modelling]
            if source.empty or not np.isclose(row[prop],source.Source_value.iloc[0],rtol=0,atol=5.1e-5):
                raise ValueError('Retrieved endpoint differs from archived source evidence: '+row.Drug+' '+prop)
            r=source.iloc[0]
            retrieved.append({'Drug':row.Drug,'CID':row.CID,'Property':prop,'supplied':row[prop],
                'source_value':r.Source_value,'Algorithm':r.Algorithm,'Software':r.Software,'Version':r.Version,
                'verification_timestamp':r.Access_timestamp,'source_query':r.Source_query,'evidence_sha256':r.Evidence_sha256})
    pd.DataFrame(retrieved).to_csv(dest/'retrieved_endpoint_source_checks.csv',index=False)

    raw[features].agg(['max','min','mean','std']).T.to_csv(dest/'raw100_summary.csv')
    d[features].agg(['max','min','mean','std']).T.to_csv(dest/'modelling99_summary.csv')
    for label,frame in [('row_weighted99',d),('unique_identity98',d.iloc[[np.flatnonzero(g==v)[0] for v in np.unique(g)]])]:
        X=frame[features].to_numpy(float);X=(X-X.mean(0))/X.std(0,ddof=0)
        corr=pd.DataFrame(X,columns=features).corr();corr.to_csv(dest/f'{label}_correlation.csv')
        rows=[]
        for j,name in enumerate(features):
            other=np.column_stack([np.ones(len(X)),np.delete(X,j,axis=1)])
            residual=X[:,j]-other@np.linalg.lstsq(other,X[:,j],rcond=None)[0]
            tolerance=float(residual@residual/(X[:,j]@X[:,j]))
            rows.append({'Descriptor':name,'Tolerance':tolerance,'VIF':np.inf if tolerance<=1e-12 else 1/tolerance,
                         'status':'Numerically singular' if tolerance<=1e-12 else 'Finite'})
        pd.DataFrame(rows).to_csv(dest/f'{label}_VIF.csv',index=False)
    scaffold=[]
    for s in d.SMILES:
        scaffold.append(MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s),includeChirality=False) or 'ACYCLIC')
    sg=pd.factorize(np.array(scaffold))[0]
    for identity in np.unique(g):
        if len(np.unique(sg[g==identity]))!=1: raise ValueError('One identity has different scaffold assignments')
    assignment=d[['Drug','CID','SMILES']].copy();assignment['identity_group']=g
    assignment['scaffold']=scaffold;assignment['scaffold_group']=sg
    assignment.to_csv(dest/'scaffold_assignments.csv',index=False)
    protocol={'model_records':len(d),'identity_groups':len(np.unique(g)),'scaffold_groups':len(np.unique(sg)),
        'descriptor_checks_passed':int(checks.pass_4decimal_rounding.sum()),'descriptor_rounding_tolerance':5.1e-5,
        'graph_policy':'Heavy-atom simple bond connectivity; bond orders do not change graph degrees',
        'exponents':{'General Randic':-.319,'General SCI':-.553},
        'std_definition':'Sample SD, ddof=1',
        'VIF_method':'Least-squares auxiliary regressions on standardized columns including an intercept; tolerance<=1e-12 reported as infinite VIF',
        'scaffold_policy':'Exact nonchiral Bemis-Murcko scaffold; all acyclic structures grouped together',
        'scaffold_scope':'Five-fold scaffold-separated INTERNAL validation, not independent external validation',
        'feature_selection':'None; correlation/VIF/rankings are descriptive and do not change either fixed descriptor panel'}
    (dest/'protocol.json').write_text(json.dumps(protocol,indent=2))
    return sg


def scaffold_evaluation(d,g,sg,features,prop,family,label,out,B,evaluate_fn,metrics_fn,bootstrap_fn):
    dest=Path(out)/'scaffold_validation';dest.mkdir(exist_ok=True)
    path=dest/f'{label}_{family}_{prop}.json'
    if path.exists():
        return json.loads(path.read_text())['summary']
    from reviewer2_additions import descriptor_domain
    X=d[features].to_numpy(float);y=d[prop].to_numpy(float);prediction=np.full(len(d),np.nan);folds=[];warnings=0;domain=[]
    for k,(a,b) in enumerate(GroupKFold(n_splits=5).split(d,groups=sg)):
        if set(sg[a])&set(sg[b]) or set(g[a])&set(g[b]): raise ValueError('Scaffold/identity crosses outer split')
        p,params,inner,wc=evaluate_fn(X,y,g,a,b,family)
        prediction[b]=p;warnings+=wc
        domain.append(descriptor_domain(X,g,a,b))
        folds.append({'fold':k,'train_rows':a.tolist(),'test_rows':b.tolist(),'params':params,'inner_selection_R2':inner,'warnings':wc})
    summary={'Descriptor_set':label,'Property':prop,'Model':family,'Evaluation':'scaffold_grouped_5fold',
        **metrics_fn(y,prediction),**bootstrap_fn(y,prediction,sg,B,342),'convergence_warnings':warnings}
    result=d[['Drug','CID']].copy();result['identity_group']=g;result['scaffold_group']=sg
    result['observed']=y;result['prediction']=prediction
    flags=pd.concat(domain).set_index('row_index').sort_index()
    for column in ['domain_distance','domain_cutoff','in_domain']: result[column]=flags[column].to_numpy()
    result.to_csv(dest/f'{label}_{family}_{prop}_predictions.csv',index=False)
    path.write_text(json.dumps({'summary':summary,'folds':folds},indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x))
    return summary


def run_scaffold_validation(d,g,sg,conventional,features,properties,out,B,jobs,evaluate_fn,metrics_fn,bootstrap_fn):
    from reviewer5_benchmark import CONVENTIONAL_FEATURES
    extended=d.copy();extended[CONVENTIONAL_FEATURES]=conventional[CONVENTIONAL_FEATURES]
    result=Parallel(n_jobs=jobs)(delayed(scaffold_evaluation)(frame,g,sg,columns,prop,family,label,out,B,evaluate_fn,metrics_fn,bootstrap_fn)
        for label,frame,columns in [('topological',d,features),('conventional',extended,CONVENTIONAL_FEATURES)]
        for prop in properties for family in ['ANN','SVR'])
    pd.DataFrame(result).to_csv(Path(out)/'scaffold_validation/summary.csv',index=False)

    from reviewer5_benchmark import paired_metric_difference
    paired=[]
    for prop in properties:
        for family in ['ANN','SVR']:
            a=pd.read_csv(Path(out)/f'scaffold_validation/topological_{family}_{prop}_predictions.csv')
            b=pd.read_csv(Path(out)/f'scaffold_validation/conventional_{family}_{prop}_predictions.csv')
            np.testing.assert_array_equal(a.Drug,b.Drug)
            paired.append({'Property':prop,'Model':family,**paired_metric_difference(a.observed,a.prediction,b.prediction,sg,B,342)})
    pd.DataFrame(paired).to_csv(Path(out)/'scaffold_validation/paired_comparison.csv',index=False)
