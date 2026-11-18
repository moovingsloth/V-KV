"""Reference-image styling; all measured values come from the bundled source CSVs."""
import csv
import json
import os
from pathlib import Path

OUT = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(OUT / '.cache' / 'matplotlib')
os.environ['XDG_CACHE_HOME'] = str(OUT / '.cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

COL = {'FP16':'#E68AC3', 'INT4':'#91A5CC', 'INT2':'#FF8B62', 'INT2+OSCAR':'#66C2A5'}
MAR = {'FP16':'o','INT4':'D','INT2':'^','INT2+OSCAR':'s'}
METHODS = ['FP16','INT4','INT2+OSCAR']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
    'axes.labelsize':11,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
    'axes.linewidth':.85,'lines.linewidth':1.15,'lines.markersize':10,
    'lines.markeredgewidth':1.1,'lines.markeredgecolor':'#111111',
    'legend.fontsize':9,'legend.framealpha':.94,'legend.edgecolor':'#D5D5D5',
    'legend.fancybox':True,'legend.handlelength':1.25,'legend.handletextpad':.45,
    'legend.borderpad':.35,'legend.labelspacing':.3,'pdf.fonttype':42,
    'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white',
    'axes.spines.top':True,'axes.spines.right':True})
CAP=json.loads((OUT/'captions.json').read_text())
PDF=PdfPages(OUT/'all_charts.pdf')

def read(i):
    with next((OUT/'data').glob(f'{i:02d}_*.csv')).open() as f:
        return list(csv.DictReader(f))

def val(rows, method, budget, field):
    return float(next(r for r in rows if r['method']==method and r['budget']==budget)[field])

def series(ax,x,y,method,label=None,markersize=10,linestyle='-'):
    return ax.plot(x,y,color=COL[method],marker=MAR[method],ms=markersize,
                   mec='#111111',mew=1.1,lw=1.15,linestyle=linestyle,
                   label=label or method,zorder=3)

def style(ax):
    ax.grid(False)
    ax.tick_params(direction='out',length=3.5,width=.85,pad=3)
    for s in ax.spines.values():s.set_visible(True);s.set_linewidth(.85)

def legend(ax,methods=METHODS,loc='best',**kw):
    handles=[Line2D([],[],marker=MAR[m],ls='',mec='#111111',mew=1.1,
                    mfc=COL[m],ms=9.5,label=m) for m in methods]
    leg=ax.legend(handles=handles,loc=loc,**kw)
    for t in leg.get_texts():
        if t.get_text()=='INT4':t.set_weight('bold')
    return leg

def single():
    fig,ax=plt.subplots(figsize=(4.25,4.05))
    fig.subplots_adjust(left=.18,right=.96,bottom=.27,top=.96)
    style(ax)
    return fig,ax

def pair(width=7.5,height=4.15,wspace=.34):
    fig,axes=plt.subplots(1,2,figsize=(width,height))
    fig.subplots_adjust(left=.09,right=.98,bottom=.27,top=.94,wspace=wspace)
    for ax in axes:style(ax)
    return fig,axes

def foot(fig,ax,text,y=.045):
    pos=ax.get_position()
    fig.text((pos.x0+pos.x1)/2,y,text,ha='center',va='bottom',fontsize=12.5,weight='bold',linespacing=1.15)

def save(fig,i,title=None):
    name=CAP[i-1]['id']
    fig.canvas.draw()
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/(name+'.'+ext),dpi=600,bbox_inches='tight',pad_inches=.055)
    PDF.savefig(fig,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
    if title:CAP[i-1]['title']=title

# 01 — pastel fills, large outlined markers, compact boxed legend.
r=read(1);fig,ax=single()
for m in ['FP16','INT4','INT2','INT2+OSCAR']:
    series(ax,[3,6],[val(r,m,b,'accuracy_pct') for b in ['3K','6K']],m)
ax.set(xlabel='KV Budget',ylabel='Video-MME Accuracy (%)',xlim=(2.55,6.45),ylim=(52.4,64.3),xticks=[3,6],xticklabels=['3K','6K'])
legend(ax,['FP16','INT4','INT2','INT2+OSCAR'],loc='lower right',fontsize=8.5)
foot(fig,ax,'(a) Accuracy / KV Budget')
save(fig,1)

# 02 — retain the paired differences and the same row order.
r=read(2);fig,ax=plt.subplots(figsize=(5.55,4.1))
fig.subplots_adjust(left=.39,right=.97,bottom=.27,top=.96);style(ax)
ys=np.arange(len(r))[::-1]
for y,row in zip(ys,r):
    d=float(row['delta_pp']);c=COL['INT4'] if d>=0 else COL['INT2']
    ax.plot([0,d],[y,y],color=c,lw=1.1)
    ax.scatter(d,y,s=100,marker='D',facecolor=c,edgecolor='black',linewidth=1,zorder=3)
    ax.annotate(f'{d:+.2f}',(d,y),xytext=(10 if d>=0 else -10,0),textcoords='offset points',
                va='center',ha='left' if d>=0 else 'right',fontsize=9)
labels=[row['model'].replace('-VL-7B','')+' · '+row['benchmark'].replace('Video-MME','VMME')+' · '+row['budget'] for row in r]
ax.set(yticks=ys,yticklabels=labels,xlim=(-.65,3.0),ylim=(-.55,5.55),xlabel='INT4 − FP16 (pp)')
ax.axvline(0,color='#AAAAAA',lw=.75);ax.tick_params(axis='y',length=0)
foot(fig,ax,'(b) Cross-Benchmark Gains')
save(fig,2)

# 03 — reserve empty upper regions for the method legend.
r=read(3);fig,axes=pair()
for ax,model in zip(axes,['Qwen2-VL-7B','Qwen2.5-VL-7B']):
    rr=[row for row in r if row['model']==model]
    for m in METHODS:series(ax,[3,12],[val(rr,m,b,'accuracy_pct') for b in ['3K','12K']],m)
    ax.set(xlabel='KV Budget',ylabel='Accuracy (%)',xticks=[3,12],xticklabels=['3K','12K'],xlim=(1.8,13.2),ylim=(58,67.2))
    legend(ax,loc='upper left',fontsize=8.5)
    foot(fig,ax,'('+('a' if model.startswith('Qwen2-') else 'b')+') '+model.replace('-7B',''))
save(fig,3)

# 04 — capacity is now shown with the same marker-and-line language.
r=read(4);fig,axes=pair()
for m in METHODS:
    series(axes[0],[3,12],[val(r,m,b,'tokens_ratio') for b in ['3K','12K']],m)
for m in METHODS[1:]:
    series(axes[1],[3,12],[val(r,m,b,'fp16_set_recall_pct') for b in ['3K','12K']],m)
for ax in axes:ax.set(xlabel='KV Budget',xticks=[3,12],xticklabels=['3K','12K'],xlim=(1.8,13.2))
axes[0].set(ylabel='Tokens / FP16',ylim=(.6,5.2));legend(axes[0],loc='upper right',fontsize=8.5)
axes[1].set(ylabel='FP16-Set Recall (%)',ylim=(82,103));legend(axes[1],METHODS[1:],loc='lower right',fontsize=8.5)
foot(fig,axes[0],'(a) Retained Tokens');foot(fig,axes[1],'(b) Token Recall')
save(fig,4)

# 05 — distinct panels retain the original full/dev separation.
r=read(5);fig,axes=pair()
for j,row in enumerate(r):
    ax=axes[0] if j<2 else axes[1]
    m='INT4' if j!=1 else 'INT2+OSCAR'
    series(ax,[0,1],[float(row['pool_off_pct']),float(row['pool_on_pct'])],m,label=row['budget'])
for ax in axes:
    ax.set(xlabel='Pooling',ylabel='Accuracy (%)',xticks=[0,1],xticklabels=['Off','On'],xlim=(-.18,1.18),ylim=(59.6,64))
    ax.legend(loc='upper left')
foot(fig,axes[0],'(a) Full Set');foot(fig,axes[1],'(b) Dev Set')
save(fig,5)

# 06 — categorical ablation curves; all 32 original values are retained.
r=read(6);fig,axes=pair(width=8.15,height=4.5,wspace=.28)
selections=['Uniform Select','VaN','TaR','TaR+VaN']
specs=list(zip(selections,['FP16','INT2+OSCAR','INT2','INT4']))
for ax,budget in zip(axes,['3K','12K']):
    for selection,m in specs:
        y=[float(next(row for row in r if row['budget']==budget and row['selection']==selection and row['subset']==g)['delta_pp']) for g in ['Short','Medium','Long','Avg']]
        series(ax,range(4),y,m,label=selection.replace(' Select',''),markersize=8.5)
    ax.axhline(0,color='#B0B0B0',lw=.7,ls='--')
    ax.set(xticks=range(4),xticklabels=['Short','Med.','Long','Avg.'],xlim=(-.25,3.25),ylim=(-4.8,3.8),ylabel='Δ Accuracy (pp)')
    ax.legend(loc='lower left',ncol=2,fontsize=8,columnspacing=.8)
    foot(fig,ax,'('+('a' if budget=='3K' else 'b')+') Selection at '+budget)
save(fig,6)

# 07 — closest analogue to the supplied two-panel accuracy/memory example.
r=read(7);e=read(8)
fig=plt.figure(figsize=(4.65,8.7))
axes=[fig.add_axes([.17,.61,.71,.34]),fig.add_axes([.17,.13,.71,.34])]
for ax in axes:style(ax)
for m in METHODS:
    xx=[val(r,m,b,'kv_MB') for b in ['3K','12K']]
    yy=[val(r,m,b,'task_mean_pct') for b in ['3K','12K']]
    axes[0].plot(xx,yy,color=COL[m],lw=1.15,zorder=1)
    base=np.array(matplotlib.colors.to_rgb(COL[m]))
    for j,(x,y) in enumerate(zip(xx,yy)):
        fill=.45+base*.55 if j==0 else base*.45
        axes[0].scatter(x,y,s=160,marker=MAR[m],facecolor=fill,edgecolor='black',linewidth=1.15,zorder=3)
    series(axes[1],[val(e,m,b,'tokens_per_head')/1000 for b in ['3K','12K']],xx,m,markersize=11)
axes[0].set(xlabel='KV Memory (MB)',ylabel='MLVU Accuracy (%)',xlim=(100,740),ylim=(62.7,66.9),xticks=[200,400,600])
legend(axes[0],loc='upper left',fontsize=10)
cax=fig.add_axes([.90,.61,.025,.34]);cb=fig.colorbar(ScalarMappable(norm=Normalize(3,12),cmap='Greys'),cax=cax)
cb.set_ticks([3,12]);cb.set_ticklabels(['3K','12K']);cb.ax.tick_params(labelsize=9);cb.ax.set_title('Budget',fontsize=8,pad=5)
cb.solids.set_rasterized(False)
axes[1].set(xlabel='Retained Tokens / Head (K)',ylabel='KV Memory (MB)',xlim=(0,51),ylim=(100,740),xticks=[0,10,20,30,40,50])
legend(axes[1],loc='lower right',fontsize=10)
foot(fig,axes[0],'(a) MLVU Accuracy / Memory',y=.525)
foot(fig,axes[1],'(b) Memory / Retained Tokens',y=.035)
CAP[6]['caption']='MLVU accuracy versus KV memory (top) and KV memory versus retained tokens (bottom), Qwen2-VL-7B, n=2,174; no pooling. Light/dark markers denote 3K/12K budgets.'
CAP[6]['notes']+=' The second panel uses exactly the matching token counts from slide 17 (Figure 8 data). The original task-group scores remain in the CSV. No Full KV memory measurement is provided, so no Full KV star is plotted.'
save(fig,7,'MLVU accuracy and memory')

# 08 — three compact efficiency curves instead of dense grouped bars.
r=read(8);fig,axes=plt.subplots(1,3,figsize=(10.4,4.1))
fig.subplots_adjust(left=.075,right=.985,bottom=.28,top=.95,wspace=.37)
for ax,(field,ylabel,limits,title) in zip(axes,[
    ('token_ratio','Tokens / FP16',(.6,5.2),'(a) Token Capacity'),
    ('latency_ratio','Time / FP16',(.85,1.8),'(b) Latency'),
    ('peak_alloc_GiB','Peak GPU Memory (GiB)',(15.4,20),'(c) Peak Memory')]):
    style(ax)
    for m in METHODS:series(ax,[3,12],[val(r,m,b,field) for b in ['3K','12K']],m,markersize=9)
    ax.set(xlabel='KV Budget',ylabel=ylabel,xticks=[3,12],xticklabels=['3K','12K'],xlim=(1.8,13.2),ylim=limits)
    if field!='peak_alloc_GiB':ax.axhline(1,color='#B0B0B0',lw=.7,ls='--')
    legend(ax,loc='upper left',fontsize=8)
    foot(fig,ax,title)
save(fig,8)

# 09 — paired path curves with open/filled markers, using question-level units.
r=read(9);fig,axes=pair(width=7.8,height=4.25)
for ax,m in zip(axes,['INT4','INT2+OSCAR']):
    rr=[row for row in r if row['method']==m]
    x=[int(row['budget'].replace('K','')) for row in rr]
    for path,fill,ls in [('pytorch_s','white','--'),('fused_s',COL[m],'-')]:
        ax.plot(x,[float(row[path])*1000 for row in rr],marker=MAR[m],ms=10,mec='black',mew=1.1,
                mfc=fill,color=COL[m],lw=1.15,ls=ls,label='PyTorch' if path=='pytorch_s' else 'Fused')
    ax.set(xlabel='KV Budget',ylabel='Decode Latency (ms/Q)',xticks=x,xticklabels=[row['budget'] for row in rr],xlim=(1.8,13.2),ylim=(100,395))
    ax.legend(loc='upper left')
    foot(fig,ax,'('+('a' if m=='INT4' else 'b')+') '+m)
CAP[8]['notes']+=' The revised chart shows the original per-question latency values directly. Accuracy, answer agreement and speedup remain in the source CSV and caption notes.'
save(fig,9)

# 10 — retain exact KL values and directional flip counts.
r=read(10);fig,axes=pair(width=7.8,height=4.15,wspace=.5)
labels=['INT4','INT2+O'];cols=[COL['INT4'],COL['INT2+OSCAR']]
for j,row in enumerate(r):
    m='INT4' if j==0 else 'INT2+OSCAR'
    y=float(row['attention_KL'])
    axes[0].plot([j,j],[0,y],color=COL[m],lw=1.2)
    axes[0].scatter(j,y,s=150,marker=MAR[m],facecolor=COL[m],edgecolor='black',linewidth=1.1,zorder=3)
    axes[0].annotate(f'{y:.5f}',(j,y),xytext=(0,11),textcoords='offset points',ha='center',fontsize=9)
    yy=1-j;wrong=int(row['correct_to_wrong']);right=int(row['wrong_to_correct'])
    axes[1].barh(yy,-wrong,color=COL[m],alpha=.4,height=.38,edgecolor='black',lw=.85,hatch='//')
    axes[1].barh(yy,right,color=COL[m],height=.38,edgecolor='black',lw=.85)
    for x,ha,n in [(-wrong-4,'right',wrong),(right+4,'left',right)]:axes[1].text(x,yy,str(n),ha=ha,va='center',fontsize=9)
axes[0].set(xticks=[0,1],xticklabels=labels,xlim=(-.5,1.5),ylim=(-.001,.031),ylabel='Attention KL')
axes[1].set(yticks=[1,0],yticklabels=labels,xlim=(-115,120),ylim=(-.5,1.6),xlabel='Answer Flips',xticks=[-100,-50,0,50,100],xticklabels=['100','50','0','50','100'])
axes[1].axvline(0,color='#AAAAAA',lw=.75)
axes[1].text(-60,1.4,'→ wrong',ha='center',fontsize=9);axes[1].text(60,1.4,'→ right',ha='center',fontsize=9)
foot(fig,axes[0],'(a) Attention Divergence');foot(fig,axes[1],'(b) Answer Changes')
save(fig,10)

PDF.close()
(OUT/'captions.json').write_text(json.dumps(CAP,indent=2,ensure_ascii=False))

# Gallery: references to individual 600 dpi files remain available for actual submission.
from PIL import ImageDraw,ImageFont
cellw,cellh=1100,610
canvas=Image.new('RGB',(cellw*2,cellh*5),'white')
for i,c in enumerate(CAP):
    im=Image.open(OUT/(c['id']+'.png')).convert('RGB')
    im.thumbnail((cellw-40,cellh-35),Image.Resampling.LANCZOS)
    x=(i%2)*cellw+(cellw-im.width)//2;y=(i//2)*cellh+(cellh-im.height)//2
    canvas.paste(im,(x,y))
canvas.save(OUT/'overview.png')
print(json.dumps({'figures':10,'output':str(OUT)},indent=2))
