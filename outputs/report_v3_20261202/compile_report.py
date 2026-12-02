from pathlib import Path
import os,subprocess,time,json,tempfile
ROOT=Path(__file__).resolve().parents[2];src=ROOT/'reports/52300102_52300107_DACNTT_V3_20261202';build=Path(tempfile.mkdtemp(prefix='vlm-new-report-build-')).resolve();env=dict(os.environ,TEXINPUTS='/private/tmp/tacare-report-texmf/tex/latex//:');passes=[]
for i in range(3):
 start=time.monotonic();r=subprocess.run(['/Library/TeX/texbin/xelatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode','-output-directory='+str(build),'main.tex'],cwd=src,env=env,capture_output=True,text=True);passes.append({'pass':i+1,'exit':r.returncode,'seconds':round(time.monotonic()-start,2)});print(passes[-1],flush=True)
 if r.returncode:print(r.stdout[-3500:]);break
log=(build/'main.log').read_text(errors='replace');warnings=[x for x in log.splitlines() if any(k in x for k in ['Overfull','Underfull','too large','undefined','Output written'])];print('\n'.join(warnings),flush=True)
(Path(__file__).parent/'build.json').write_text(json.dumps({'passes':passes,'warnings':warnings,'build_directory':str(build)},ensure_ascii=False,indent=2))
raise SystemExit(1 if passes[-1]['exit'] else 0)
