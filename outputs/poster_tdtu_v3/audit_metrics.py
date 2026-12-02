from pathlib import Path
import json,statistics,hashlib
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
paths=[]
def read(p):
 q=ROOT/p;paths.append({'path':p,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()});return json.loads(q.read_text())
def calc(cm):
 n=len(cm);support=[sum(row) for row in cm];pred=[sum(row[j] for row in cm) for j in range(n)];tp=[cm[i][i] for i in range(n)]
 rec=[tp[i]/support[i] if support[i] else 0 for i in range(n)]
 pre=[tp[i]/pred[i] if pred[i] else 0 for i in range(n)]
 f1=[2*tp[i]/(support[i]+pred[i]) if support[i]+pred[i] else 0 for i in range(n)]
 return dict(accuracy=sum(tp)/sum(support),macro_precision=statistics.mean(pre),macro_recall=statistics.mean(rec),macro_f1=statistics.mean(f1),recall=rec,confusion=cm,support=support)
def check(row):
 m=row['metrics'];c=calc(m['confusion']);assert sum(c['support'])==2997
 for key in ['accuracy','macro_f1']:
  assert abs(c[key]-m[key])<1e-10,(row.get('key'),key)
 return c
def aggregate(rows):
 vals=[check(r) for r in rows];assert len(rows) in (1,5)
 result={k:statistics.mean(v[k] for v in vals) for k in ['accuracy','macro_precision','macro_recall','macro_f1']}
 result['macro_f1_std']=statistics.stdev(v['macro_f1'] for v in vals) if len(vals)>1 else None
 result['mean_recall']=[statistics.mean(v['recall'][j] for v in vals) for j in range(len(vals[0]['recall']))]
 result['mean_row_normalized_confusion']=[[statistics.mean(v['confusion'][i][j]/v['support'][i] for v in vals) for j in range(len(vals[0]['support']))] for i in range(len(vals[0]['support']))]
 result['records']=[r.get('key',r.get('name')) for r in rows];result['n_runs']=len(rows);result['n_dev']=2997
 return result
p='results/zero_shot/pipeline_search/dev_n2997/'
base=read(p+'zero_pipeline_search_v1/runs.json')
ref=read(p+'zero_memory_confirmation_v1/runs.json')
v2=read(p+'refined_mix_confirmation_v1/runs.json')
context=read(p+'context_reference_confirmation_v1/runs.json')
binary=read(p+'context_geometry_v1/runs.json')
few=read('results/method_comparison/two_tasks/metaclip2_worldwide/dev_n2997/train_selected_v1/runs.json')
metrics={}
for task in ['2way','6way']:
 metrics['baseline_'+task]=aggregate([r for r in base if r['key']==task+'_main_baseline'])
 metrics['few_'+task]=aggregate([r for r in few if r['task']==task and r['selected']])
metrics['zs6_v1']=aggregate([r for r in ref if r['key']=='full_memory0.25'])
metrics['zs6_v2']=aggregate([r for r in v2 if r['key']=='full'])
metrics['context_6way']=aggregate([r for r in context if r['reference_seed'] is None and r['weight']==0.1])
metrics['context_2way']=aggregate([r for r in binary if r['task']=='2way' and r['geometry']=='paired' and r['batch_size']==150 and r['neighbors']==3 and r['method']=='posterior'])
cfg=read('configs/fakeddit_v3/zero_context_candidate_v2.json')
assert abs(metrics['context_6way']['macro_f1']-cfg['selected_research_metrics']['six_way_macro_f1_mean'])<1e-10
assert abs(metrics['context_2way']['macro_f1']-cfg['selected_research_metrics']['two_way_macro_f1_mean'])<1e-10
(OUT/'metrics_verified.json').write_text(json.dumps({'metrics':metrics,'sources':paths,'note':'Recomputed from stored confusion matrices; no inference, no test or dataset access. Std is across runs; not a confidence interval.'},ensure_ascii=False,indent=2))
for k,v in metrics.items():print(k,round(v['macro_f1']*100,3),'std',v['macro_f1_std'])
print('Verified',sum(x['n_runs'] for x in metrics.values()),'confusion matrices')
