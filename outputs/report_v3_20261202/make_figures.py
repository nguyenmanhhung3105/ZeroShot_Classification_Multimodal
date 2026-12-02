from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/52300102_52300107_DACNTT_V3_20261202/images';data=json.loads((Path(__file__).parent/'metrics.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':190})
def record(name,task):return next(r for r in data['records'] if r['name']==name and r['task']==task)
def save(fig,name):fig.savefig(OUT/name,bbox_inches='tight',facecolor='white');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,task,names,labels in [(axes[0],'2way',['fixed_prompt','style_stata'],['Prompt cố định','Style–StatA']), (axes[1],'6way',['fixed_prompt','reference_prior','context_fusion','context_raw'],['Prompt','Reference prior','Context 10%','Context đầy đủ'])]:
 rs=[record(n,task) for n in names];v=[100*r['macro_f1'] for r in rs];e=[100*(r['macro_f1_std'] or 0) for r in rs];bars=ax.bar(range(len(rs)),v,color=['#6c8195','#2d719c','#4c916c','#bc8451'][:len(rs)],yerr=e,capsize=4)
 ax.bar_label(bars,fmt='%.2f',padding=6);ax.set_xticks(range(len(rs)),labels,rotation=18,ha='right');ax.set_ylim(0,78);ax.set_title('Hai lớp độc lập' if task=='2way' else 'Sáu lớp');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axes[0].set_ylabel('Macro-F1 (%)');fig.tight_layout();save(fig,'zero_shot_comparison.png')
fig,grid=plt.subplots(2,2,figsize=(7.4,6.8));axes=grid.ravel();axes[3].axis('off')
labels=['Real','Satire','False conn.','Imposter','Manipulated','Misleading']
for ax,name,title in zip(axes,['fixed_prompt','context_fusion','context_raw'],['Prompt cố định','Context 10%','Context đầy đủ']):
 c=np.array(record(name,'6way')['confusion']);c=100*c/c.sum(1,keepdims=True);im=ax.imshow(c,vmin=0,vmax=100,cmap='Blues')
 for i in range(6):
  for j in range(6):ax.text(j,i,f'{c[i,j]:.0f}',ha='center',va='center',fontsize=10,color='white' if c[i,j]>55 else '#142d43')
 ax.set_xticks(range(6),labels,rotation=45,ha='right');ax.set_yticks(range(6),labels);ax.set_title(title);ax.set_xlabel('Nhãn dự đoán')
axes[0].set_ylabel('Nhãn dữ liệu');axes[2].set_ylabel('Nhãn dữ liệu');fig.subplots_adjust(left=.15,right=.97,bottom=.13,top=.95,wspace=.6,hspace=.85);cax=fig.add_axes([.72,.18,.025,.22]);fig.colorbar(im,cax=cax,label='Tỷ lệ theo hàng (%)');save(fig,'sixway_confusion.png')
fig,ax=plt.subplots(figsize=(8,4.2));labels2=['Real','Satire','False Connection','Imposter','Manipulated','Misleading'];x=np.arange(6)
for off,name,label,color in [(-.25,'reference_prior','Reference prior','#6c8195'),(0,'context_fusion','Context 10%','#4c916c'),(.25,'context_raw','Context đầy đủ','#bc8451')]:ax.bar(x+off,100*np.array(record(name,'6way')['recall']),.24,label=label,color=color)
ax.set_xticks(x,labels2,rotation=20,ha='right');ax.set_ylabel('Recall (%)');ax.set_ylim(0,100);ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.17));ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);fig.tight_layout();save(fig,'recall_tradeoff.png')
# Raw recorded counts only; no input images or feature caches read.
fig,axes=plt.subplots(1,2,figsize=(10,4.2))
for ax,metric,title in zip(axes,['accuracy','macro_f1'],['Accuracy','Macro-F1']):
 a=record('fewshot_unbalanced','2way');b=record('fewshot_semantic_covariance','2way');v=[100*r[metric] for r in [a,b]];e=[100*r[metric+'_std'] for r in [a,b]];bars=ax.bar([0,1],v,yerr=e,capsize=4,color=['#6c8195','#4c916c']);ax.bar_label(bars,fmt='%.2f',padding=5);ax.set_xticks([0,1],['Loss không cân bằng','Loss cân bằng']);ax.set_ylim(0,100);ax.set_title(title);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axes[0].set_ylabel('Giá trị (%)');fig.tight_layout();save(fig,'fewshot_balance.png')
print('Rendered four figures from checked metric artifacts')
