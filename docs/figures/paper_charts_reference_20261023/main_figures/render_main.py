"""Three main-paper figures organized around memory, retention, and systems cost."""
from pathlib import Path
import csv,json,os
OUT=Path(__file__).resolve().parent
SUPP=OUT.parent
os.environ['MPLCONFIGDIR']=str(OUT/'.cache/matplotlib')
os.environ['XDG_CACHE_HOME']=str(OUT/'.cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

C={'FP16':'#E68AC3','INT4':'#91A5CC','INT2+OSCAR':'#66C2A5'}
M={'FP16':'o','INT4':'D','INT2+OSCAR':'s'}
METHODS=list(C)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.labelsize':10.5,
 'xtick.labelsize':9,'ytick.labelsize':9,'axes.linewidth':.85,'pdf.fonttype':42,
 'ps.fonttype':42,'svg.fonttype':'none','legend.fontsize':9,'legend.edgecolor':'#D0D0D0',
 'legend.framealpha':.94,'legend.handletextpad':.4,'legend.borderpad':.35,'legend.labelspacing':.3})
BASE='https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.'
T=json.loads((SUPP/'data/source_tables.json').read_text())['tables']
def read(path):
 with path.open() as f:return list(csv.DictReader(f))
def source(s):return T[str(s)]['url'] if str(s) in T else BASE+'SLIDES_API402478769_0'
def n(v):return float(v.replace(' MB','').replace(',',''))
def color(m,b):
 c=np.array(matplotlib.colors.to_rgb(C[m]));return .42+.58*c if b=='3K' else .48*c
def dot(ax,x,y,m,b=None,filled=True,ms=115):
 return ax.scatter(x,y,marker=M[m],s=ms,facecolor=(color(m,b) if b else C[m]) if filled else 'white',edgecolor='#111111',lw=1.05,zorder=4)
def legend(ax,methods=METHODS,loc='best',**kw):
 h=[Line2D([],[],ls='',marker=M[m],mfc=C[m],mec='black',ms=9,label=m) for m in methods]
 leg=ax.legend(handles=h,loc=loc,**kw)
 for t in leg.get_texts():
  if t.get_text()=='INT4':t.set_weight('bold')
 return leg
def style(ax):
 ax.grid(False);ax.tick_params(direction='out',length=3,width=.85)
 for s in ax.spines.values():s.set_linewidth(.85)
def foot(fig,ax,text,y=.035):
 p=ax.get_position();fig.text((p.x0+p.x1)/2,y,text,ha='center',va='bottom',weight='bold',fontsize=12)
def datafile(name,rows):
 with (OUT/'data'/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
PDF=PdfPages(OUT/'main_figures.pdf');CAP=[]
def save(fig,name,title,caption,slides,notes):
 for ext in ['pdf','svg','png']:fig.savefig(OUT/(name+'.'+ext),dpi=600,bbox_inches='tight',pad_inches=.055)
 PDF.savefig(fig,bbox_inches='tight',pad_inches=.055);plt.close(fig)
 CAP.append({'id':name,'title':title,'caption':caption,'sources':[{'slide':s,'url':source(s)} for s in slides],'notes':notes})

# MAIN 1: two coherent cohorts. Never connect the 6K historical runs to these.
q2=[]
for row in T['11']['rows'][3:]:
 q2.append({'dataset':'Video-MME dev','budget':row[0],'method':row[1], 'kv_MB':n(row[2]),'accuracy_pct':n(row[-1]),'n':540})
mlvu=[{'dataset':'MLVU','budget':r['budget'],'method':r['method'],'kv_MB':float(r['kv_MB']), 'accuracy_pct':float(r['task_mean_pct']),'n':2174} for r in read(SUPP/'data/07_mlvu_tradeoff.csv')]
datafile('M1_memory_accuracy.csv',q2+mlvu)
fig,axes=plt.subplots(1,2,figsize=(8.1,4.45))
fig.subplots_adjust(left=.085,right=.985,bottom=.24,top=.95,wspace=.32)
for ax,rows in zip(axes,[q2,mlvu]):
 style(ax)
 for m in METHODS:
  rr=sorted([r for r in rows if r['method']==m],key=lambda r:r['kv_MB'])
  ax.plot([r['kv_MB'] for r in rr],[r['accuracy_pct'] for r in rr],c=C[m],lw=1.1,zorder=2)
  for r in rr:dot(ax,r['kv_MB'],r['accuracy_pct'],m,r['budget'])
 ax.set(xlabel='Mean KV Memory (MB)',ylabel='Accuracy (%)')
 legend(ax,loc='upper left',fontsize=8.6)
axes[0].set(xlim=(150,890),ylim=(58.85,61.05),xticks=[200,400,600,800])
axes[1].set(xlim=(100,780),ylim=(62.7,67),xticks=[200,400,600])
# Compare only within the same table: equal displayed score, not statistical equivalence.
saving=100*(1-233.1/801.9)
axes[0].annotate('',xy=(233.1,59.72),xytext=(801.9,59.72),arrowprops={'arrowstyle':'<->','lw':.85,'color':'#333333'})
axes[0].text(517.5,59.82,f'{saving:.0f}% less KV',ha='center',fontsize=9,weight='bold',bbox={'facecolor':'white','edgecolor':'none','pad':1})
axes[0].text(238,59.02,'3K',fontsize=8,ha='left');axes[0].text(805,59.02,'12K',fontsize=8,ha='center')
axes[1].annotate('',xy=(721,66.2),xytext=(721,64.1),arrowprops={'arrowstyle':'<->','lw':.85})
axes[1].text(712,65.15,'+2.1 pp',ha='right',va='center',fontsize=9,weight='bold',bbox={'facecolor':'white','edgecolor':'none','pad':1})
axes[1].text(170,62.85,'3K',fontsize=8,ha='center');axes[1].text(655,62.85,'12K',fontsize=8,ha='center')
foot(fig,axes[0],'(a) Video-MME · n=540');foot(fig,axes[1],'(b) MLVU · n=2,174')
save(fig,'M1_memory_accuracy','Memory–accuracy trade-off',
 'Memory–accuracy trade-offs of FP16, INT4 (KIVI), and INT2+OSCAR for Qwen2-VL-7B without pooling. Light/dark markers denote 3K/12K budgets. Each panel uses a separate evaluation cohort.',[11,16,17],
 'The 71% callout compares INT4 3K (233.1 MB, 59.6%) with FP16 12K (801.9 MB, 59.6%) in slide 11; equal rounded scores do not establish statistical equivalence. MLVU +2.1 pp compares INT2+OSCAR 12K (66.2%) with FP16 12K (64.1%). MLVU scores are task means including calibration-video questions. Missing Full KV memory is not fabricated. Lines only connect the two reported budgets, not an interpolated measurement sweep.')

# MAIN 2: same-token and same-byte controls, split by model and budget.
same=read(OUT/'data/same_tokens.csv')
eq={('Qwen2-VL-7B',r['budget'],r['method']):r['accuracy_pct'] for r in q2}
for row in T['12']['rows'][2:]:
 for m,v in zip(METHODS,row[1:]):eq[('Qwen2.5-VL-7B',row[0],m)]=float(v)
rows=[]
fig,axes=plt.subplots(2,2,figsize=(7.9,7.7),sharey=True)
fig.subplots_adjust(left=.10,right=.975,bottom=.11,top=.95,wspace=.24,hspace=.62)
for ri,model in enumerate(['Qwen2-VL-7B','Qwen2.5-VL-7B']):
 for ci,budget in enumerate(['3K','12K']):
  ax=axes[ri,ci];style(ax)
  fp=next(r for r in same if r['model']==model and r['budget']==budget and r['method']=='FP16')
  assert float(fp['accuracy_pct'])==eq[(model,budget,'FP16')]
  base=float(fp['accuracy_pct']);ax.axhline(0,color='#999999',lw=.9,ls='--')
  for m in METHODS[1:]:
   st=next(r for r in same if r['model']==model and r['budget']==budget and r['method']==m)
   a=float(st['accuracy_pct']);b=eq[(model,budget,m)]
   y=[a-base,b-base]
   ax.plot([0,1],y,c=C[m],lw=1.25)
   dot(ax,0,y[0],m,filled=False,ms=120);dot(ax,1,y[1],m,ms=120)
   rows.append({'model':model,'budget':budget,'method':m,'fp16_accuracy_pct':base,'same_tokens_pct':a,'same_bytes_pct':b,'same_tokens_delta_pp':round(y[0],2),'same_bytes_delta_pp':round(y[1],2),'same_tokens_KV_ratio':float(st['kv_MB'])/float(fp['kv_MB'])})
  ax.set(xticks=[0,1],xticklabels=['Same tokens','Same bytes'],xlim=(-.22,1.22),ylim=(-4.6,3.8),ylabel='Δ Accuracy vs. FP16 (pp)')
  if ri==0 and ci==0:legend(ax,METHODS[1:],loc='lower left',fontsize=8.5)
  if ri==1 and ci==1:ax.text(.05,.92,'More tokens,\nlower accuracy',transform=ax.transAxes,fontsize=9,va='top')
  p=ax.get_position();fig.text((p.x0+p.x1)/2,p.y0-.105,f'({chr(97+ri*2+ci)}) {model.replace("-7B","")} · {budget}',ha='center',weight='bold',fontsize=11.5)
datafile('M2_retention_precision.csv',rows)
save(fig,'M2_retention_precision','Retention–precision trade-off',
 'Accuracy changes relative to FP16 when quantizing a fixed retained-token count (open markers) or using the same nominal KV-byte budget to retain more tokens (filled markers). Qwen2-VL-7B and Qwen2.5-VL-7B, Video-MME dev, n=540. INT4=KIVI; INT2=OSCAR.',[11,12,31],
 'Slide 31 text columns were reconstructed by line index, including overlaid bold values. FP16 displayed baselines match slides 11/12 in all four cells. Same-token INT4 storage is 0.38–0.39× FP16; INT2 is 0.23–0.27×. Comparisons are descriptive across reported runs, without raw paired outputs or a verified common commit. They do not identify a pure causal effect of token count. Deltas use the displayed rounded scores, so Qwen2.5 12K INT4 is −1.6 pp, not the stale −1.7 prose value.')

# MAIN 3: capacity does not translate directly to GPU-memory savings or lower latency.
eff=read(SUPP/'data/08_efficiency.csv');fused=read(SUPP/'data/09_fused_kernel.csv')
fig,axes=plt.subplots(1,3,figsize=(10.9,4.35))
fig.subplots_adjust(left=.065,right=.985,bottom=.25,top=.95,wspace=.39)
derived=[]
for ax in axes:style(ax)
for b in ['3K','12K']:
 rr=[r for r in eff if r['budget']==b];base=next(r for r in rr if r['method']=='FP16')
 for r in rr:
  m=r['method'];x=float(r['token_ratio']);peak=float(r['peak_alloc_GiB'])/float(base['peak_alloc_GiB']);lat=float(r['latency_ratio'])
  dot(axes[0],x,peak,m,b);dot(axes[1],x,lat,m,b)
  derived.append({'budget':b,'method':m,'token_ratio':x,'peak_GPU_ratio':peak,'latency_ratio':lat})
for ax in axes[:2]:
 ax.set(xlabel='Tokens / FP16',xlim=(.5,5),xticks=[1,2,3,4,5]);ax.axhline(1,color='#AAAAAA',ls='--',lw=.75)
axes[0].set(ylabel='Peak GPU / FP16',ylim=(.94,1.025),yticks=[.95,.975,1])
axes[1].set(ylabel='Time / FP16',ylim=(.9,1.65))
legend(axes[0],loc='lower left',fontsize=8)
axes[0].text(.97,.94,'<3% lower',transform=axes[0].transAxes,ha='right',va='top',fontsize=9)
axes[1].text(.05,.94,'42–43% slower',transform=axes[1].transAxes,va='top',fontsize=9)
for row in fused:
 m=row['method'];speed=float(row['pytorch_s'])/float(row['fused_s']);delta=float(row['fused_pct'])-float(row['pytorch_pct'])
 dot(axes[2],speed,delta,m,ms=100)
 offsets={('INT4','3K'):(7,4),('INT4','6K'):(-7,5),('INT4','12K'):(5,-13),('INT2+OSCAR','3K'):(7,3),('INT2+OSCAR','12K'):(7,2)}
 off=offsets[(m,row['budget'])]
 axes[2].annotate(row['budget'],(speed,delta),xytext=off,textcoords='offset points',fontsize=8,ha='right' if off[0]<0 else 'left')
axes[2].axhline(0,color='#AAAAAA',ls='--',lw=.75);axes[2].axvline(1,color='#AAAAAA',ls='--',lw=.75)
axes[2].set(xlabel='Decode Speedup',ylabel='Δ Accuracy (pp)',xlim=(.99,1.36),ylim=(-.95,.95),xticks=[1,1.1,1.2,1.3])
legend(axes[2],METHODS[1:],loc='upper right',fontsize=8)
for ax,text in zip(axes,['(a) GPU Memory','(b) Runtime Cost','(c) Fused Kernel']):foot(fig,ax,text)
datafile('M3_systems_cost.csv',derived)
save(fig,'M3_systems_cost','From capacity to system efficiency',
 'Capacity, peak allocated GPU memory and runtime on MLVU (a–b; n=2,174), and decode speedup versus accuracy change for fused kernels on Video-MME dev (c; n=540). All models are Qwen2-VL-7B. Ratios in (a–b) use FP16 at the same budget; light/dark markers denote 3K/12K.',[17,24,25],
 'Different cohorts are shown in separate panels, never pooled. Maximum token ratio is 4.52×; maximum observed peak-allocation reduction is 2.84%. Per-sample runtime increases by 42–43%. Kernel speedups are 1.05–1.27× per question, not the 14–40× layer microbenchmark. Panel c changes range −0.7 to +0.6 pp, with no claim of statistical equivalence. Timing variances are unavailable.')

PDF.close()
(OUT/'captions.json').write_text(json.dumps(CAP,indent=2,ensure_ascii=False))
# A compact preview with three full-width figures, preserving aspect ratios.
ims=[Image.open(OUT/(c['id']+'.png')).convert('RGB') for c in CAP]
for im in ims:im.thumbnail((1700,1150),Image.Resampling.LANCZOS)
canvas=Image.new('RGB',(1760,sum(im.height+40 for im in ims)),'white');y=20
for im in ims:canvas.paste(im,((1760-im.width)//2,y));y+=im.height+40
canvas.save(OUT/'overview_main.png')
print(json.dumps({'main_figures':len(CAP),'output':str(OUT)},indent=2))
