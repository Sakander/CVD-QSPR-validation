"""Extract saved results, regenerate final plots/cells, and check a fresh copy. No model fitting."""
from pathlib import Path
import argparse, hashlib, json, shutil, subprocess, sys, zipfile
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(*args):subprocess.run([sys.executable,*map(str,args)],check=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,required=True,help='New/empty directory outside the repository.')
    a=ap.parse_args();out=a.output_dir.resolve()
    if out.exists() and any(out.iterdir()):raise SystemExit('Output directory must be empty.')
    if out==ROOT or ROOT.is_relative_to(out):raise SystemExit('Output cannot contain the source repository.')
    out.mkdir(parents=True,exist_ok=True)
    hashes=json.loads((ROOT/'presentation/frozen_inputs.json').read_text())
    for name,digest in hashes.items():
        if sha(ROOT/name)!=digest:raise SystemExit(f'Frozen input changed: {name}')
    archive=ROOT/'results/20261202/Consolidated_QSPR_Numerical_Results.zip'
    saved=out/'saved'
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            if not (saved/m.filename).resolve().is_relative_to(saved.resolve()):raise ValueError('Unsafe ZIP member')
        z.extractall(saved)
    manuscript=out/'manuscript';shutil.copytree(ROOT/'manuscript',manuscript)
    run(ROOT/'presentation/check_manuscript.py','--results-dir',saved/'results','--manuscript',manuscript/'main.tex','--data-dir',ROOT,'--report',out/'numerical_check.json')
    run(ROOT/'presentation/regenerate_figures.py','--results-dir',saved/'results','--output-dir',manuscript/'Figs')
    comparisons=[]
    names=['LogP','PSA','MW','Rot-Bond','Polar','tPSA','CLogP','CMR','LogS']
    names += ['FeatureImportance-'+p for p in ['LogP','PSA','MW','Rot-Bonds','Polar','tPSA','CLogP','CMR','LogS']]
    names += ['Correlation','Pipeline','ANN-scatter','SVR-scatter','ANN-vs-SVR','Heatmap']
    for n in names:
        source=ROOT/'manuscript/Figs'/(n+'.png');new=manuscript/'Figs'/(n+'.png')
        with Image.open(source) as a,Image.open(new) as b:
            equal=a.size==b.size and np.array_equal(np.asarray(a),np.asarray(b))
        comparisons.append({'file':n+'.png','pixels_match':bool(equal)})
        if not equal:raise SystemExit(f'Figure pixels differ: {n}; check the pinned plotting/font environment.')
    # Exercise the table-cell generation path on the checked final template.
    run(ROOT/'presentation/check_manuscript.py','--results-dir',saved/'results','--manuscript',manuscript/'main.tex','--data-dir',ROOT,'--report',out/'regeneration_check.json','--write',manuscript/'regenerated_main.tex')
    run(ROOT/'presentation/check_manuscript.py','--results-dir',saved/'results','--manuscript',manuscript/'regenerated_main.tex','--data-dir',ROOT,'--report',out/'final_check.json')
    report={'passed':True,'model_refitting':False,'frozen_inputs_verified':len(hashes),'regenerated_figures':comparisons,'numerical_check':json.loads((out/'final_check.json').read_text()),'latex_compilation':'Not performed. Compile manuscript/main.tex with an installed TeX distribution providing elsarticle and the packages in its preamble.','static_assets':'Supplied illustrative diagrams and SLR diagnostic PNGs are retained. Tables 1, 2 and 27 and narrative remain approved editorial inputs.'}
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: 30 numerical tables, 9 equations, 24 pixel-identical figures; no model fitting.')

if __name__=='__main__':main()
