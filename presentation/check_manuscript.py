"""Check or regenerate final numerical manuscript cells from frozen saved results.

No ANN, SVR, regression fitting, hyperparameter selection, or downloading is done.
The final approved prose/layout is a template; static editorial Tables 1, 2 and 27
are preserved, not inferred from numerical results. Use --write for a new .tex.
"""
from pathlib import Path
import argparse, hashlib, json, re
import numpy as np
from manuscript_values import expected_tables, PROPS

TABLE=re.compile(r'^[ \t]*\\begin\{(table\*?)\}.*?^[ \t]*\\end\{\1\}',re.S|re.M)
NUMBER=re.compile(r'(?<![A-Za-z])[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?')

def plain(t):
    old=None
    while t!=old:
        old=t;t=re.sub(r'\\t[rb]\{([^{}]*)\}',r'\1',t)
    return t.strip()

def equivalent(a,b):
    a=plain(a);b=plain(b)
    if re.sub(r'[\s$]','',a)==re.sub(r'[\s$]','',b):return True
    na=NUMBER.findall(a);nb=NUMBER.findall(b)
    # Permit 1 versus 1.000, dollar delimiters, and unchanged colour commands.
    skeleton=lambda s:re.sub(r'[\s$]','',NUMBER.sub('#',s))
    return bool(na) and len(na)==len(nb) and skeleton(a)==skeleton(b) and np.allclose(list(map(float,na)),list(map(float,nb)),rtol=1e-11,atol=1e-12)

def check(tex,run):
    expected,best=expected_tables(run)
    report={'tables':[],'changes':[],'equations':0,'no_model_refitting':True}
    seen=set();names={}
    def process(match):
        text=match.group();labels=re.findall(r'\\label\{([^}]+)\}',text)
        label=next((x for x in labels if x in expected),None)
        if not label:return text
        assert label not in seen,label
        seen.add(label);spec=expected[label]
        if r'\midrule' in text:
            start=text.index(r'\midrule')+len(r'\midrule');end=text.index(r'\bottomrule',start)
        else:
            rules=list(re.finditer(r'\\hline',text));assert len(rules)>=3,label
            start=rules[1].end();end=rules[-1].start()
        i=0;cells_checked=0;numeric_checked=0;row_names=[]
        def row(m):
            nonlocal i,cells_checked,numeric_checked
            raw=m.group()
            if raw.lstrip().startswith('%'):return raw
            s=raw[:-2];cells=s.split('&')
            if len(cells)<2:return raw
            name=plain(cells[0].replace(r'\addlinespace','')).strip()
            vals=spec[name] if isinstance(spec,dict) else spec[i]
            row_names.append(name)
            for col,value in vals.items():
                assert col<len(cells),(label,i,col)
                cells_checked+=1;numeric_checked+=len(NUMBER.findall(value))
                if not equivalent(cells[col],value):
                    report['changes'].append({'table':label,'row':i,'column':col,'old':cells[col].strip(),'expected':value})
                    cells[col]=' '+r'\tb{'+value+'} '
            i+=1
            return '&'.join(cells)+r'\\'
        body=re.sub(r'[^\n]*&[^\n]*?\\\\',row,text[start:end])
        if not isinstance(spec,dict):assert i==len(spec),(label,i,len(spec))
        else:names[label]=row_names
        report['tables'].append({'label':label,'rows':i,'checked_cells':cells_checked,'numeric_values':numeric_checked})
        return text[:start]+body+text[end:]
    updated=TABLE.sub(process,tex)
    assert seen==set(expected),(set(expected)-seen)
    assert names['tab:pred1']==names['tab:pred2']
    assert names['tab:pred3']==names['tab:pred4']
    assert len(names['tab:pred1']+names['tab:pred3'])==99
    assert set(names['tab:pred1']+names['tab:pred3'])==set(expected['tab:pred1'])
    # Check coefficients of the single descriptive align block at eight decimals.
    align=re.search(r'\\begin\{align\}(.*?)\\end\{align\}',updated,re.S)
    assert align,'Fitted equation block missing'
    lines=align.group(1).strip().split(r'\\');assert len(lines)==9
    new=[]
    descriptors={'Randic':r"\text{Randi\'{c}}",'Harmonic':'H','Forgotten':'F'}
    for p,line in zip(PROPS,lines):
        row=best.loc[p];rhs=line.split('&=')[1]
        nums=NUMBER.findall(plain(rhs))[:2]
        expectednums=[f'{row.intercept:.8f}',f'{abs(row.slope):.8f}']
        # Minus before a colour command may be separated from its number.
        good=len(nums)==2 and np.allclose(list(map(float,nums)),list(map(float,expectednums)),rtol=0,atol=1e-9)
        sign='+' if row.slope>=0 else '-'
        if not good or descriptors[row.Descriptor] not in rhs or (' '+sign+' ') not in rhs:
            report['changes'].append({'equation':p,'old':line.strip(),'expected_coefficients':expectednums})
            line=line.split('&=')[0]+'&= '+r'\tb{'+expectednums[0]+'} '+sign+' '+r'\tb{'+expectednums[1]+'}('+descriptors[row.Descriptor]+')'
        new.append(line.strip());report['equations']+=1
    updated=updated[:align.start(1)]+'\n'+(' \\\\\n'.join(new))+'\n'+updated[align.end(1):]
    report['total_numeric_values']=sum(t['numeric_values'] for t in report['tables'])+18
    return updated,report

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-dir',type=Path,required=True)
    ap.add_argument('--manuscript',type=Path,required=True)
    ap.add_argument('--data-dir',type=Path)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--write',type=Path,help='Write a corrected copy; without this, mismatches fail.')
    args=ap.parse_args();tex=args.manuscript.read_text()
    manifest=json.loads((args.results_dir/'run_manifest.json').read_text())
    assert [manifest[k] for k in ['rows','identity_groups','train_rows','test_rows']]==[99,98,78,21]
    fixed,report=check(tex,args.results_dir)
    report['input_sha256']={}
    if args.data_dir:
        for name,digest in manifest['input_sha256'].items():
            got=hashlib.sha256((args.data_dir/name).read_bytes()).hexdigest()
            assert got==digest,f'Input hash differs: {name}'
            report['input_sha256'][name]=got
    uncommented='\n'.join(line.split('%')[0] for line in tex.splitlines() if not line.lstrip().startswith('%'))
    paths=re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',uncommented)
    missing=[s for s in paths if not (args.manuscript.parent/s).is_file()]
    assert not missing,f'Missing figures: {missing}'
    report['included_graphics']=len(paths)
    report['historical_date_claim_removed']='accessed 15 November 2026' not in tex
    report['retrospective_notice']='retrospective verification' in tex
    assert report['historical_date_claim_removed'] and report['retrospective_notice']
    report['limitations']='Checks cover numerical table cells, coefficient values, input hashes and figure paths. They do not prove editorial completeness or compile LaTeX; static Tables 1, 2 and 27 and narrative require human review.'
    if args.write:
        args.write.parent.mkdir(parents=True,exist_ok=True);args.write.write_text(fixed)
    report['passed']=not report['changes']
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':report['passed'],'numeric_values':report['total_numeric_values'],'tables':len(report['tables']),'equations':report['equations'],'changes':len(report['changes'])}))
    if report['changes'] and not args.write:raise SystemExit(1)

if __name__=='__main__':main()
