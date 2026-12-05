"""Package tracked resubmission files and record the exact Git revision. No model fitting."""
from pathlib import Path
import argparse, hashlib, subprocess, zipfile
ROOT=Path(__file__).resolve().parents[1]
a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output-dir',type=Path,required=True);args=a.parse_args()
args.output_dir.mkdir(parents=True,exist_ok=True)
revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
files=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
files=[f for f in files if f and not f.startswith('validation_results/')]
name='CVD-QSPR-v1.0-resubmission';archive=args.output_dir/(name+'.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(ROOT/f,name+'/'+f)
    z.writestr(name+'/REVISION.txt','Resubmission source revision: '+revision+'\nRelease/tag: v1.0-resubmission\nFrozen analysis code: 788b462fac29034e3f5a33e27bd4b6e5a6da7e68\nCompleted numerical outputs: 39365b4692c97a4e4dab466a2ba731ad65320712\n')
(args.output_dir/'SHA256SUMS.txt').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name+'\n')
print(archive)
