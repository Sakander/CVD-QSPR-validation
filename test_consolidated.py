"""End-to-end orchestration smoke check, not scientific ANN/SVR results.

Real curated inputs, RDKit, OLS, bootstrap, domains, scaffolds and exports are used.
ANN/SVR estimators are replaced by a fast training-mean fixture only in this test.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,json
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import validate_qspr as v
from consolidated_checks import descriptor_preflight

base=Path(__file__).parent
compile_latex='--compile-latex' in sys.argv
with TemporaryDirectory(prefix='qspr_consolidated_smoke_') as tmp:
    out=Path(tmp)/'results';calls=[]
    def fixture_model(family,params):
        calls.append(family)
        return Pipeline([('scaler',StandardScaler()),('model',DummyRegressor(strategy='mean'))])
    args=['validate_qspr.py','--data-dir',str(base),'--out',str(out),'--jobs','1','--bootstrap','20','--permutations','2','--repeats','2']
    grids={'ANN':[{'hidden_layer_sizes':(4,)}], 'SVR':[{'C':1,'epsilon':.1,'gamma':'scale'}]}
    with patch.dict(v.GRIDS,grids),patch.object(v,'make_model',fixture_model),patch.object(sys,'argv',args):v.main()
    assert (out/'completion.json').exists()
    assert len(pd.read_csv(out/'scaffold_validation/summary.csv'))==36
    assert len(pd.read_csv(out/'scaffold_validation/paired_comparison.csv'))==18
    check=json.loads((out/'manuscript_artifacts/numeric_checks.json').read_text())
    assert check['status']=='PASS' and check['n_linear_fits']==117
    tables=out/'manuscript_artifacts/tables'
    assert len(list(tables.glob('Table[0-9]*.tex')))==26
    for p in (out/'scaffold_validation').glob('*_predictions.csv'):
        frame=pd.read_csv(p);assert len(frame)==99 and frame.in_domain.notna().all()
    # Independently check every scaffold fold, on both descriptor sets.
    d,g,_=v.load_data(base)
    assignment=pd.read_csv(out/'descriptor_audit/scaffold_assignments.csv')
    for p in (out/'scaffold_validation').glob('*.json'):
        result=json.loads(p.read_text())
        for fold in result['folds']:
            a,b=fold['train_rows'],fold['test_rows']
            assert set(assignment.scaffold_group.iloc[a]).isdisjoint(assignment.scaffold_group.iloc[b])
            assert set(g[a]).isdisjoint(g[b])
    before=len(calls)
    with patch.dict(v.GRIDS,grids),patch.object(v,'make_model',fixture_model),patch.object(v,'generate_artifacts',lambda *a,**k:None),patch.object(sys,'argv',args+['--resume']):v.main()
    assert len(calls)==before,'Resume refitted already complete models'
    bad=args.copy();bad[bad.index('--bootstrap')+1]='21'
    with patch.dict(v.GRIDS,grids),patch.object(sys,'argv',bad+['--resume']):
        try:v.main();raise RuntimeError('Accepted changed protocol during resume')
        except SystemExit as exc:assert exc.code==2
    corrupt=d.copy();corrupt.loc[0,'GA']+=.01
    try:
        descriptor_preflight(corrupt,g,Path(tmp)/'bad',v.FEATURES,base)
        raise RuntimeError('Accepted corrupt descriptor')
    except ValueError:pass
    # Compile the generated numerical tables and equations, independent of the manuscript.
    import subprocess,shutil
    import re
    for path in tables.glob('*.tex'):
        text=path.read_text();balance=0
        for brace in re.findall(r'(?<!\\)[{}]',text):
            balance+=1 if brace=='{' else -1
            assert balance>=0, 'Unbalanced LaTeX braces: '+path.name
        assert balance==0, 'Unbalanced LaTeX braces: '+path.name
    latex_status='SKIPPED: optional --compile-latex not requested'
    if compile_latex and (shutil.which('tectonic') or shutil.which('pdflatex')):
        sample=Path(tmp)/'sample.tex'
        sample.write_text('\\documentclass{article}\n\\usepackage{booktabs,graphicx,xcolor,amsmath}\n\\newcommand{\\tr}[1]{\\textcolor{red}{#1}}\n\\begin{document}\n'+
            '\n'.join('\\input{'+str(p)+'}' for p in sorted(tables.glob('Table[0-9]*.tex')))+
            '\n\\input{'+str(tables/'Equations_4_1_to_4_9.tex')+'}\n\\end{document}\n')
        command=['tectonic','--only-cached','--outdir',tmp,str(sample)] if shutil.which('tectonic') else ['pdflatex','-interaction=nonstopmode','-halt-on-error','-output-directory',tmp,str(sample)]
        result=subprocess.run(command,capture_output=True,text=True,timeout=60)
        if result.returncode:
            log=result.stdout+result.stderr
            if any(s in log for s in ["bundle isn't cached","pdflatex.fmt",'403 Forbidden',"couldn't get it from the internet"]):
                latex_status='SKIPPED: compiler resource bundle unavailable in this environment'
            else:
                print(log[-5000:]);raise RuntimeError('Generated LaTeX tables failed to compile')
        else:latex_status='PASS'
    print(json.dumps({'status':'PASS','real_inputs':99,'identity_groups':98,'scaffold_groups':76,
        'checks':['Descriptor/endpoint provenance checks','All numerical artifact generation','117 OLS fits',
                  'Scaffold disjointness','Cached resume without refitting','Changed-protocol rejection',
                  'Corrupt-descriptor rejection','Generated LaTeX syntax/escaping'],
        'latex_compilation':latex_status,'scientific_ANN_SVR_run':False,'model_fixture':'DummyRegressor, not manuscript results'},indent=2))
