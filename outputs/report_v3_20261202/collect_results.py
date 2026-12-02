from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent
sources={};records=[]
def read(rel):
 p=ROOT/rel;sources[rel]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
def check(m):
 c=np.asarray(m['confusion'],float);n=c.sum();r=c.sum(1);pred=c.sum(0);rec=np.divide(np.diag(c),r,out=np.zeros_like(r),where=r>0);f=np.divide(2*np.diag(c),r+pred,out=np.zeros_like(r),where=r+pred>0)
 for key,value in [('accuracy',np.trace(c)/n),('balanced_accuracy',rec.mean()),('macro_f1',f.mean())]:assert abs(m[key]-value)<1e-9,(key,m[key],value)
 assert np.allclose(m['recall'],rec);return int(n)
def aggregate(name,task,ms,source,variation=None):
 ns=[check(m) for m in ms];assert len(set(ns))==1
 d={'name':name,'task':task,'n':ns[0],'runs':len(ms),'variation':variation,'source':source}
 for k in ['accuracy','macro_f1','balanced_accuracy']:
  a=np.array([m[k] for m in ms]);d[k]=float(a.mean());d[k+'_std']=float(a.std(ddof=1)) if len(a)>1 else None
 for k in ['recall','confusion']:d[k]=np.mean([m[k] for m in ms],axis=0).tolist()
 records.append(d);return d
legacy='results/method_comparison/legacy_augmented/dev_n1497/legacy_augmented_v1/runs.json';runs=read(legacy)
for family in ['native','dclip','waffle','waffle_semantic']:
 for method in ['replacement_vt_control','augmented_vt','augmented_graph']:
  for task in ['2way','6way']:
   sel=[r for r in runs if r['task']==task and r['phase']=='zero' and r['method']==method and r['family']==family]
   aggregate(method+'_'+family,task,[r['metrics'] for r in sel],legacy,'prompt' if len(sel)>1 else None)
sel=[r for r in runs if r['task']=='6way' and r['phase']=='zero' and r['method']=='legacy_unit_image_reference' and r['family']=='native']
aggregate('legacy_unit_image_reference_native','6way',[r['metrics'] for r in sel],legacy)
# Genuine class-name CLIP control and author-inspired description controls, same cohort.
rel='results/zero_shot/class_name/dev_n1497/20261130_full_comparison_v3/summary.json';j=read(rel);aggregate('class_name_clip','6way',[r['metrics'] for r in j['results']['runs']],rel)
for f in ['dclip','waffle']:
 rel=f'results/zero_shot/legacy_ref_6way_{f}_unit_mean_image_only/dev_n1497/20261130_legacy_prompts/summary.json';j=read(rel);aggregate(f+'_unit_image','6way',[r['metrics'] for r in j['comparison']['runs']],rel,'prompt' if f=='waffle' else None)
# Full-cohort baselines; configs contain reported metrics, not model weights.
cfg=read('configs/fakeddit_v3/zero_candidate_v2.json')
for task in ['2way','6way']:
 m=next(r['metrics'] for r in cfg['results'] if r['name']==task+'_main_baseline');aggregate('fixed_prompt',task,[m],'configs/fakeddit_v3/zero_candidate_v2.json')
rel='results/zero_shot/pipeline_search/dev_n2997/context_geometry_v1/runs.json';j=read(rel);sel=[r for r in j if r['task']=='2way' and r['geometry']=='paired' and r['batch_size']==150 and r['neighbors']==3 and r['method']=='posterior'];assert len(sel)==5;aggregate('style_stata','2way',[r['metrics'] for r in sel],rel,'grouping')
rel='results/zero_shot/pipeline_search/dev_n2997/context_reference_confirmation_v1/runs.json';j=read(rel)
for w,name in [(0,'reference_prior'),(.1,'context_fusion'),(1,'context_raw')]:
 sel=[r for r in j if r['reference_seed'] is None and r['weight']==w];assert len(sel)==5
 aggregate(name,'6way',[r['metrics'] for r in sel],rel,'grouping' if w else None)
sensitivity=read('results/zero_shot/pipeline_search/dev_n2997/context_reference_confirmation_v1/summary.json')
rel='results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1/runs.json';j=read(rel)
for task in ['2way','6way']:
 sel=[r for r in j if r['task']==task and r['selected']];assert len(sel)==5;aggregate('fewshot_semantic_covariance',task,[r['metrics'] for r in sel],rel,'support')
 for c,balance,name in ([(1,False,'fewshot_unbalanced')] if task=='2way' else [(100,False,'fewshot_C100')]):
  sel=[r for r in j if r['task']==task and r['C']==c and r['balance']==balance];assert len(sel)==5;aggregate(name,task,[r['metrics'] for r in sel],rel,'support')
plan=read('results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1/plan.json');print('budget',plan['budget']);print('roles', {k:len(v) if isinstance(v,list) else type(v).__name__ for k,v in plan['roles'].items()})
(OUT/'metrics.json').write_text(json.dumps({'records':records,'reference_sensitivity':sensitivity,'source_sha256':sources},ensure_ascii=False,indent=2))
print('Verified',sum(r['runs'] for r in records),'confusion matrices;',len(records),'aggregated records')
for r in records:
 if r['n']==2997:print(r['task'],r['name'],*[round(100*r[k],3) for k in ['accuracy','macro_f1','balanced_accuracy']], 'std F1',r['macro_f1_std'])
