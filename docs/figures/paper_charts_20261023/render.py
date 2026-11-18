"""Redraw ten scientific figures from the supplied Slides snapshot only."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

ROOT = Path('/data/dlehddnjs245/projects/InfiniPot-V')
BUNDLE = Path(__file__).resolve().parent
PORTABLE = (BUNDLE / 'data/source_tables.json').exists()
WORK = BUNDLE / '.cache' if PORTABLE else ROOT / '.tmp/paper_charts_20261023'
OUT = BUNDLE if PORTABLE else ROOT / 'docs/figures/paper_charts_20261023'
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'data').mkdir(exist_ok=True)
(WORK / 'mplconfig').mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(WORK / 'mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if PORTABLE:
    SOURCE = json.loads((OUT / 'data/source_tables.json').read_text())
    P = {'presentationId': SOURCE['presentation_url'].split('/d/')[1].split('/')[0],
         'title': SOURCE['presentation_title'], 'slides': [{} for _ in range(37)]}
    for s,v in SOURCE['tables'].items():
        P['slides'][int(s)-1] = {'objectId': v['url'].split('#slide=id.')[1]}
else:
    P = json.loads((WORK / 'raw-template.json').read_text())['structuredContent']
BASE = 'https://docs.google.com/presentation/d/' + P['presentationId'] + '/edit'

def text_of(cell):
    return ''.join(t.get('textRun', {}).get('content', '')
                   for t in cell.get('text', {}).get('textElements', [])).strip()

def table(slide):
    if PORTABLE:
        return SOURCE['tables'][str(slide)]['rows']
    tables = [e['table'] for e in P['slides'][slide-1]['pageElements'] if 'table' in e]
    assert len(tables) == 1, (slide, len(tables))
    return [[text_of(c) for c in r['tableCells']] for r in tables[0]['tableRows']]

def number(v):
    return float(v.replace(',', '').replace('%', '').replace(' MB', '').replace('−', '-'))

def link(slide):
    return BASE + '#slide=id.' + P['slides'][slide-1]['objectId']

used_slides = [9, 10, 11, 12, 14, 16, 17, 20, 24, 25, 30, 33]
tables = {s: table(s) for s in used_slides}
snapshot = {'presentation_title': P['title'], 'presentation_url': BASE,
            'retrieved_date': '2026-10-23', 'tables': {
                str(s): {'url': link(s), 'rows': tables[s]} for s in used_slides}}
(OUT / 'data/source_tables.json').write_text(json.dumps(snapshot, indent=2, ensure_ascii=False))

COLORS = {'FP16': '#4B5563', 'INT4': '#0072B2', 'INT2': '#D55E00', 'INT2+OSCAR': '#009E73'}
MARKERS = {'FP16': 'o', 'INT4': 's', 'INT2': 'X', 'INT2+OSCAR': '^'}
plt.rcParams.update({
    'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.labelsize': 9,
    'axes.titlesize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'axes.linewidth': .65, 'lines.linewidth': 1.5,
    'lines.markersize': 5.5, 'grid.linewidth': .45, 'grid.color': '#DCE0E4',
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.facecolor': 'white',
    'axes.unicode_minus': True, 'mathtext.fontset': 'stix',
})
CAPTIONS = []
AUDIT = []
PDF = PdfPages(OUT / 'all_charts.pdf')

def clean(ax, axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis)
    ax.tick_params(length=3, width=.65)

def heatmap(ax, values, norm):
    """Draw discrete cells as vector patches, keeping PDF/SVG fully scalable."""
    cmap = plt.get_cmap('RdBu')
    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            ax.add_patch(Rectangle((x-.5, y-.5), 1, 1,
                                  facecolor=cmap(norm(values[y,x])), edgecolor='none'))
    ax.set_xlim(-.5, values.shape[1]-.5)
    ax.set_ylim(values.shape[0]-.5, -.5)
    return ScalarMappable(norm=norm, cmap=cmap)

def legend(fig, methods, y=1.02, ncol=None):
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=m) for m in methods]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, y),
               ncol=ncol or len(methods), frameon=False, handlelength=1.5,
               columnspacing=1.2, handletextpad=.4)

def save(fig, name, title, caption, sources, rows, notes=''):
    fig.canvas.draw()
    # Verify all text fits within the saved tight bounding box; inspect raster output separately.
    assert all(np.isfinite(ax.get_xlim()).all() and np.isfinite(ax.get_ylim()).all() for ax in fig.axes)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(OUT / (name + '.' + ext), dpi=600, bbox_inches='tight', pad_inches=.055)
    PDF.savefig(fig, bbox_inches='tight', pad_inches=.055)
    plt.close(fig)
    with (OUT / 'data' / (name + '.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    CAPTIONS.append({'id': name, 'title': title, 'caption': caption,
                     'sources': [{'slide': s, 'url': link(s)} for s in sources], 'notes': notes})
    AUDIT.append({'figure': name, 'data_rows': len(rows), 'source_slides': sources})

# 01: full evaluation, equal nominal byte budgets. Keep historical quantizers explicit in the caption.
t = tables[10]
methods = ['FP16', 'INT4', 'INT2', 'INT2+OSCAR']
vals = np.array([[number(v) for v in t[1][-4:]], [number(v) for v in t[2][-4:]]])
fig, ax = plt.subplots(figsize=(3.45, 2.45))
for i, m in enumerate(methods):
    ax.plot([0, 1], vals[:, i], marker=MARKERS[m], color=COLORS[m])
ax.set(xticks=[0, 1], xticklabels=['3K', '6K'], xlim=(-.22, 1.22), ylim=(52, 65),
       xlabel='KV budget', ylabel='Accuracy (%)')
clean(ax)
legend(fig, methods, y=1.13, ncol=2)
save(fig, '01_precision_budget', 'Precision vs. budget',
     'Video-MME accuracy at equal nominal KV-byte budgets (Qwen2-VL-7B, n=2,700; no pooling).', [10],
     [{'budget': ['3K','6K'][j], 'method': m, 'accuracy_pct': vals[j,i]} for j in range(2) for i,m in enumerate(methods)],
     'Historical INT4/INT2 rows use the default min-max quantizer; INT2+OSCAR is a separate method. '
     'Use slide 10 rather than slide 8, whose FP16 3K average conflicts with its duration rows. '
     'The 6K INT4–FP16 difference is not significant in the supplied appendix (Holm p=.366); 3K Holm p=.007.')

# 02: differences recomputed from the displayed measurements, not rounded narrative deltas.
rows = []
for r in tables[9][1:]:
    model, bench = r[0].split(' · ')
    rows.append({'model': model, 'benchmark': bench, 'budget': r[1], 'fp16_pct': number(r[2]),
                 'int4_pct': number(r[3]), 'delta_pp': round(number(r[3])-number(r[2]), 2)})
fig, ax = plt.subplots(figsize=(4.6, 2.6))
yy = np.arange(len(rows))[::-1]
delta = np.array([r['delta_pp'] for r in rows])
cc = [COLORS['INT4'] if d >= 0 else COLORS['INT2'] for d in delta]
ax.hlines(yy, 0, delta, colors=cc, lw=2)
ax.scatter(delta, yy, c=cc, s=30, zorder=3)
for y, d in zip(yy, delta):
    ax.annotate(f'{d:+.2f}', (d,y), xytext=(6 if d>=0 else -6,0), textcoords='offset points',
                ha='left' if d>=0 else 'right', va='center', fontsize=8)
labels = [(r['model'].replace('-VL-7B','') + ' · ' + r['benchmark'].replace('Video-MME','VMME') + ' · ' + r['budget']) for r in rows]
ax.set(yticks=yy, yticklabels=labels, xlim=(-.55, 2.9), ylim=(-.5,5.5), xlabel='INT4 − FP16 (pp)')
ax.axvline(0, color='#777777', lw=.8)
clean(ax, 'x')
ax.tick_params(axis='y', length=0)
save(fig, '02_cross_benchmark', 'Cross-benchmark gains',
     'INT4 accuracy change relative to FP16 within each reported model, benchmark and budget; differences are computed from the displayed table values.',
     [9], rows, 'Qwen2/Qwen2.5 denote the 7B VL models. VMME denotes Video-MME. '
     'Rows represent distinct runs and are not pooled. Exact run/sample identifiers for every MLVU row are not unambiguously linked in the deck; this chart is descriptive. No invented error bars.')

# 03: separate model panels, same dev sample count; no full-cache baseline from a different commit.
methods = ['FP16','INT4','INT2+OSCAR']
q2 = np.array([[number(r[-1]) for r in tables[11][6:9]], [number(r[-1]) for r in tables[11][3:6]]])
q25 = np.array([[number(v) for v in tables[12][2][1:]], [number(v) for v in tables[12][3][1:]]])
fig, axes = plt.subplots(1,2,figsize=(6.8,2.55),sharey=True)
rows = []
for a, model, vv in zip(axes, ['Qwen2-VL', 'Qwen2.5-VL'], [q2,q25]):
    for i,m in enumerate(methods):
        a.plot([0,1], vv[:,i], color=COLORS[m], marker=MARKERS[m])
        rows.extend({'model':model+'-7B','budget':b,'method':m,'accuracy_pct':vv[j,i]} for j,b in enumerate(['3K','12K']))
    a.set(xticks=[0,1],xticklabels=['3K','12K'],xlim=(-.15,1.15),ylim=(58,66),xlabel='KV budget')
    a.set_title(model, pad=6)
    clean(a)
axes[0].set_ylabel('Accuracy (%)')
legend(fig,methods,y=1.15)
fig.subplots_adjust(wspace=.15)
save(fig,'03_model_budget','Model-dependent budget effects',
     'Equal-budget accuracy for two 7B models on the Video-MME development subset (n=540; no pooling). Each panel is a separate experiment.',
     [11,12],rows,'Slide 11 table is authoritative for the left panel. Its narrative contains stale memory/accuracy claims. '
     'Slide 20/23 report a different INT4 12K run (60.37); it is not substituted for slide 11 (60.2). INT4=KIVI; INT2=OSCAR.')

# 04: ratios of reported means and preservation of the FP16-selected set; denominators kept separate.
t=tables[30]
tokens=np.array([number(v) for v in t[6][1:]]).reshape(2,3)
overlap=np.array([[number(v) for v in t[4][2:4]], [number(v) for v in t[4][5:7]]])
fig, axes=plt.subplots(1,2,figsize=(6.8,2.5))
xx=np.arange(2); width=.26
for i,m in enumerate(methods):
    vv=tokens[:,i]/tokens[:,0]
    axes[0].bar(xx+(i-1)*width,vv,width,color=COLORS[m],edgecolor='white',lw=.6)
    for x,y in zip(xx+(i-1)*width,vv): axes[0].text(x,y+.06,f'{y:.2f}',ha='center',fontsize=7.5)
axes[0].set(xticks=xx,xticklabels=['3K','12K'],ylim=(0,4.45),ylabel='Tokens / FP16',xlabel='KV budget')
for i,m in enumerate(methods[1:]):
    axes[1].plot(xx,overlap[:,i],color=COLORS[m],marker=MARKERS[m])
    for x,y in zip(xx,overlap[:,i]): axes[1].annotate(f'{y:g}',(x,y),xytext=(0,7 if i else -13),textcoords='offset points',ha='center',fontsize=7.5)
axes[1].set(xticks=xx,xticklabels=['3K','12K'],xlim=(-.2,1.2),ylim=(80,104),ylabel='FP16-set recall (%)',xlabel='KV budget')
for a in axes: clean(a)
legend(fig,methods,y=1.1)
fig.subplots_adjust(wspace=.4)
rows=[{'budget':b,'method':m,'tokens_per_head':tokens[j,i], 'tokens_ratio':tokens[j,i]/tokens[j,0],
       'fp16_set_recall_pct':100 if i==0 else overlap[j,i-1]} for j,b in enumerate(['3K','12K']) for i,m in enumerate(methods)]
save(fig,'04_token_retention','Token retention',
     'Retained-token capacity and recall of FP16-selected tokens at equal KV-byte budgets (Qwen2-VL-7B, Video-MME subset).',
     [30],rows,'Token/overlap statistics cover compressed questions only: 120/120 at 3K, 92/120 at 12K. '
     'Overlap averages layers 0/14/27 and four KV heads. Capacity is the ratio of reported mean token counts. '
     'Recall denominator is the FP16-kept set. INT4=KIVI g64, INT2=OSCAR; larger capacity is not itself evidence of greater accuracy.')

# 05: pooling, with a visual separator for the different evaluation set.
pool=np.array([[number(v) for v in r[-2:]] for r in tables[14][1:]])
fig,axes=plt.subplots(1,2,figsize=(5.5,2.3),gridspec_kw={'width_ratios':[2,1]},sharey=True)
for a,inds in zip(axes,[[0,1],[2]]):
    for k,j in enumerate(inds):
        a.plot([0,1],pool[j],marker='o' if j==0 else 's',color=['#0072B2','#009E73','#0072B2'][j],label=['3K','6K','12K'][j])
        a.annotate(f'+{pool[j,1]-pool[j,0]:.1f}',(1,pool[j,1]),xytext=(5,0),textcoords='offset points',va='center',fontsize=8)
    a.set(xticks=[0,1],xticklabels=['Off','On'],xlim=(-.15,1.45),ylim=(59.8,63.6),xlabel='Pooling')
    a.legend(frameon=False,loc='upper left',handlelength=1.3)
    clean(a)
axes[0].set_title('Full · n=2,700');axes[1].set_title('Dev · n=540')
axes[0].set_ylabel('Accuracy (%)')
fig.subplots_adjust(wspace=.15)
save(fig,'05_pooling','Pooling ablation',
     'Pooling ablation with INT4 KV storage on Qwen2-VL-7B. Full Video-MME (3K/6K) and the development subset (12K) are shown separately.',
     [14],[{'budget':b,'n':2700 if i<2 else 540,'pool_off_pct':pool[i,0],'pool_on_pct':pool[i,1]} for i,b in enumerate(['3K','6K','12K'])],
     'The 3K/6K results use the kept-token INT4 path; the 12K result uses the equal-memory development setting. No cross-panel budget trend is implied.')

# 06: one coherent equal-byte ablation cohort, including negative results.
t=tables[20]
base=np.array([number(v) for v in t[2][1:]]).reshape(2,4)
matrix=np.array([[number(v) for v in r[1:]] for r in t[3:7]]).reshape(4,2,4)
fig,axes=plt.subplots(1,2,figsize=(6.8,2.55),sharey=True)
norm=TwoSlopeNorm(vmin=-3.3,vcenter=0,vmax=3.3)
for j,a in enumerate(axes):
    delta=matrix[:,j,:]-base[j]
    im=heatmap(a,delta,norm)
    for y in range(4):
        for x in range(4): a.text(x,y,f'{delta[y,x]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(delta[y,x])>2.2 else '#222222')
    a.set(xticks=range(4),xticklabels=['Short','Med.','Long','Avg.'],yticks=range(4),yticklabels=['Uniform','VaN','TaR','TaR+VaN'])
    a.set_title(['3K','12K'][j]);a.tick_params(length=0)
    for sp in a.spines.values():sp.set_visible(False)
fig.subplots_adjust(left=.14,right=.88,wspace=.12)
cax=fig.add_axes([.91,.15,.018,.7]);cb=fig.colorbar(im,cax=cax);cb.set_label('Δ accuracy (pp)');cb.set_ticks([-3,0,3]);cb.solids.set_rasterized(False)
save(fig,'06_selection_ablation','Selection ablation',
     'INT4 selection ablation relative to FP16 TaR+VaN at the same KV-byte budget (Qwen2-VL-7B, Video-MME dev, n=540; pooling off).',
     [20],[{'budget':b,'selection':t[k+3][0],'subset':s,'accuracy_pct':matrix[k,j,c], 'fp16_pct':base[j,c], 'delta_pp':round(matrix[k,j,c]-base[j,c],2)} for j,b in enumerate(['3K','12K']) for k in range(4) for c,s in enumerate(['Short','Medium','Long','Avg'])],
     'INT4=KIVI g64. Budget targets: 3K=159 MB, 12K=634 MB. TaR alone is the highest-average INT4 selection in this cohort; the contrary generalization on earlier slides is not imported.')

# 07: MLVU memory-quality curve, paired only with the matching 3K/12K efficiency table.
mt=np.array([[number(v) for v in r[-4:]] for r in tables[16][7:13]]).reshape(2,3,4)
mem=np.array([number(r[1]) for r in tables[17][1:]]).reshape(2,3)
fig,axes=plt.subplots(1,2,figsize=(6.8,2.65),gridspec_kw={'width_ratios':[1,1.15]})
for i,m in enumerate(methods):
    axes[0].plot(mem[:,i],mt[:,i,3],color=COLORS[m],marker=MARKERS[m])
axes[0].set(xlabel='Mean KV (MB)',ylabel='MLVU score (%)',xlim=(100,730),ylim=(62.7,66.8),xticks=[170,400,670])
axes[0].text(170,62.8,'3K',ha='center',fontsize=8);axes[0].text(660,62.8,'12K',ha='center',fontsize=8)
clean(axes[0])
delta=np.vstack([mt[j,i,:3]-mt[j,0,:3] for j in range(2) for i in [1,2]])
im=heatmap(axes[1],delta,TwoSlopeNorm(vmin=-4.5,vcenter=0,vmax=4.5))
for y in range(4):
    for x in range(3):axes[1].text(x,y,f'{delta[y,x]:+.1f}',ha='center',va='center',fontsize=8,color='white' if abs(delta[y,x])>3 else '#222222')
axes[1].set(xticks=range(3),xticklabels=['Holistic','Single','Multi'],yticks=range(4),yticklabels=['4b · 3K','2b+O · 3K','4b · 12K','2b+O · 12K'])
axes[1].set_title('Δ vs. FP16 (pp)');axes[1].tick_params(length=0)
for sp in axes[1].spines.values():sp.set_visible(False)
legend(fig,methods,y=1.15)
fig.subplots_adjust(wspace=.57)
save(fig,'07_mlvu_tradeoff','MLVU memory–accuracy trade-off',
     'MLVU task-mean accuracy versus KV storage, with changes by task group relative to FP16 (Qwen2-VL-7B, n=2,174; no pooling).',
     [16,17],[{'budget':b,'method':m,'kv_MB':mem[j,i],'holistic_pct':mt[j,i,0],'single_pct':mt[j,i,1],'multi_pct':mt[j,i,2],'task_mean_pct':mt[j,i,3]} for j,b in enumerate(['3K','12K']) for i,m in enumerate(methods)],
     '2b+O denotes INT2+OSCAR; 4b denotes INT4. Avg is the mean of seven task accuracies, not the unweighted mean of the three groups. '
     'Includes calibration-video questions; slide 17 separately reports calibration-excluded results. Memory units are decimal MB, not MiB. Figures use reported rounded scores.')

# 08: preserve physical units; compare capacity and latency against the within-budget FP16 baseline.
eff=np.array([[number(r[1]),number(r[3]),number(r[4]),number(r[5])] for r in tables[17][1:]]).reshape(2,3,4)
fig,axes=plt.subplots(1,3,figsize=(7.05,2.4))
fields=[(1,'Tokens / FP16',5.2),(3,'Time / FP16',1.75),(2,'Peak GPU (GiB)',21)]
for a,(field,label,lim) in zip(axes,fields):
    for i,m in enumerate(methods):
        vv=eff[:,i,field] if field==2 else eff[:,i,field]/eff[:,0,field]
        a.bar(xx+(i-1)*width,vv,width,color=COLORS[m],edgecolor='white',lw=.6)
        if field == 1 and i > 0:
            for x,y in zip(xx+(i-1)*width,vv):a.text(x,y+.07,f'{y:.2f}',ha='center',fontsize=7.5)
    if field!=2:a.axhline(1,color='#555555',lw=.7,ls='--')
    a.set(xticks=xx,xticklabels=['3K','12K'],ylabel=label,ylim=(0,lim),xlabel='KV budget')
    clean(a)
legend(fig,methods,y=1.1)
fig.subplots_adjust(wspace=.48)
save(fig,'08_efficiency','Capacity and execution cost',
     'Retained-token capacity, per-sample latency and peak allocated GPU memory on MLVU (Qwen2-VL-7B, n=2,174). Ratios use FP16 at the same budget.',
     [17],[{'budget':b,'method':m,'kv_MB':eff[j,i,0],'tokens_per_head':eff[j,i,1],'peak_alloc_GiB':eff[j,i,2],'seconds_per_sample':eff[j,i,3], 'token_ratio':eff[j,i,1]/eff[j,0,1], 'latency_ratio':eff[j,i,3]/eff[j,0,3]} for j,b in enumerate(['3K','12K']) for i,m in enumerate(methods)],
     'Latency is per sample, not per generated token. KV storage and total peak GPU allocation are different quantities. '
     'INT4/INT2+OSCAR have larger token capacity but higher latency in these reported runs. Values are means, with no supplied timing variance.')

# 09: fused kernel results; actual question-level latency, no substitution of microbenchmark speedup.
fr=[]
for s in [24,25]:
    t=tables[s]
    for k in range(1,len(t),2):
        a,b=t[k:k+2]
        fr.append({'method':'INT4' if s==24 else 'INT2+OSCAR','budget':a[0].split()[-1],
                   'pytorch_s':number(a[4]),'fused_s':number(b[4]),'pytorch_pct':number(a[3]),
                   'fused_pct':number(b[3]),'same_answers':int(b[2].split('/')[0]),'n':540})
fig,axes=plt.subplots(1,3,figsize=(7.05,2.75),gridspec_kw={'width_ratios':[1.3,1,1]})
yy=np.arange(5)[::-1]
labels=[('4b' if r['method']=='INT4' else '2b+O')+' · '+r['budget'] for r in fr]
for y,r in zip(yy,fr):
    col=COLORS[r['method']]
    axes[0].plot([r['fused_s']*1000,r['pytorch_s']*1000],[y,y],color=col,lw=1.2)
    axes[0].scatter(r['pytorch_s']*1000,y,marker='o',facecolor='white',edgecolor=col,zorder=3)
    axes[0].scatter(r['fused_s']*1000,y,marker='o',color=col,zorder=3)
    speed=r['pytorch_s']/r['fused_s']
    axes[1].scatter(speed,y,color=col,marker=MARKERS[r['method']],zorder=3)
    axes[1].annotate(f'{speed:.2f}×',(speed,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=7)
    d=round(r['fused_pct']-r['pytorch_pct'],2)
    axes[2].scatter(d,y,color=col,marker=MARKERS[r['method']],zorder=3)
    axes[2].annotate(f'{d:+.1f}',(d,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=7)
axes[0].set(yticks=yy,yticklabels=labels,xlabel='Decode (ms/Q)',xlim=(100,395))
axes[1].set(xlabel='Speedup',xlim=(1,1.39),xticks=[1,1.15,1.3])
axes[2].set(xlabel='Δ accuracy (pp)',xlim=(-.9,1),xticks=[-.5,0,.5])
axes[1].axvline(1,color='#777777',ls='--',lw=.7);axes[2].axvline(0,color='#777777',ls='--',lw=.7)
for i,a in enumerate(axes):
    a.set_ylim(-.5,4.5)
    if i:a.set(yticks=yy,yticklabels=[])
    a.tick_params(axis='y',length=0);clean(a,'x')
fig.legend(handles=[Line2D([],[],marker='o',color='#555555',mfc='white',linestyle='',label='PyTorch'),Line2D([],[],marker='o',color='#555555',linestyle='',label='Fused')],loc='upper center',bbox_to_anchor=(.5,1.04),ncol=2,frameon=False)
fig.subplots_adjust(wspace=.25)
save(fig,'09_fused_kernel','Fused-kernel trade-off',
     'Fused versus PyTorch dequantization/attention paths on Video-MME dev (Qwen2-VL-7B, n=540). Speedup uses mean decode latency per question.',
     [24,25],fr,'INT4=KIVI; INT2=OSCAR. 2b+O denotes INT2+OSCAR. Answer agreement ranges from 529/540 to 536/540; '
     'accuracy agreement does not mean identical answers. These 1.05–1.27× question-level speedups are distinct from the 14–40× layer microbenchmark on slide 35. No statistical equivalence is claimed.')

# 10: avoid an unsupported correlation fit through two aggregate observations.
t=tables[33]
kl=[number(t[k][1]) for k in [2,3]]
acc=[number(t[k][2]) for k in [2,3]]
flips=[list(map(int,t[k][3].split('/'))) for k in [2,3]]
fig,axes=plt.subplots(1,2,figsize=(6.1,2.3),gridspec_kw={'width_ratios':[1,1.25]})
cols=[COLORS['INT4'],COLORS['INT2+OSCAR']]
axes[0].bar([0,1],kl,color=cols,width=.55)
for x,y in enumerate(kl):axes[0].text(x,y+.0007,f'{y:.5f}',ha='center',fontsize=8)
axes[0].set(xticks=[0,1],xticklabels=['INT4','INT2+O'],ylabel='Attention KL',ylim=(0,.03))
ys=[1,0]
for y,(wrong,right),col in zip(ys,flips,cols):
    axes[1].barh(y,-wrong,color=col,alpha=.35,height=.46,edgecolor=col,hatch='//')
    axes[1].barh(y,right,color=col,height=.46)
    axes[1].text(-wrong-3,y,str(wrong),ha='right',va='center',fontsize=8)
    axes[1].text(right+3,y,str(right),ha='left',va='center',fontsize=8)
axes[1].set(yticks=ys,yticklabels=['INT4','INT2+O'],xlim=(-110,115),ylim=(-.55,1.55),xlabel='Answer flips',xticks=[-100,-50,0,50,100],xticklabels=['100','50','0','50','100'])
axes[1].axvline(0,color='#777777',lw=.7)
axes[1].text(-55,1.45,'→ wrong',ha='center',fontsize=8);axes[1].text(55,1.45,'→ right',ha='center',fontsize=8)
clean(axes[0]);clean(axes[1],'x')
fig.subplots_adjust(wspace=.55)
save(fig,'10_kl_answer_flips','Attention divergence and answer flips',
     'Last-prompt-token attention KL and paired answer flips under fixed token selection (Qwen2-VL-7B, Video-MME, n=2,700; 6K tokens).',
     [33],[{'method':m,'attention_KL':kl[i],'accuracy_pct':acc[i],'fp16_accuracy_pct':number(t[1][2]),'correct_to_wrong':flips[i][0],'wrong_to_correct':flips[i][1],'n':2700} for i,m in enumerate(['INT4 minmax (interim)','INT2 OSCAR'])],
     'KL is KL(FP16 || quantized), averaged over layers and query heads at the last prompt token. INT4 is explicitly interim min-max. '
     'These are aggregate values; the chart does not estimate a correlation or claim that KL predicts individual answer flips. '
     'FP16/INT4/INT2 accuracies are 62.19/62.15/62.52%.')

PDF.close()
(OUT/'captions.json').write_text(json.dumps(CAPTIONS,ensure_ascii=False,indent=2))
(OUT/'data/validation.json').write_text(json.dumps({'figure_count':len(AUDIT),'source':BASE,'checks':AUDIT},indent=2))

# One small, browsable overview. Individual PNGs retain 600 dpi.
thumb_w,thumb_h=1040,430
sheet=Image.new('RGB',(thumb_w*2,thumb_h*5+70),'white')
draw=ImageDraw.Draw(sheet)
font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font=ImageFont.truetype(font_path,22)
draw.text((25,20),'InfiniPot-V · Paper figures',font=ImageFont.truetype(font_path,30),fill='#222222')
for i,c in enumerate(CAPTIONS):
    im=Image.open(OUT/(c['id']+'.png')).convert('RGB')
    im.thumbnail((thumb_w-55,thumb_h-58),Image.Resampling.LANCZOS)
    x=(i%2)*thumb_w; y=(i//2)*thumb_h+70
    draw.text((x+24,y+9),f'{i+1:02d}  {c["title"]}',font=font,fill='#333333')
    sheet.paste(im,(x+(thumb_w-im.width)//2,y+48+(thumb_h-58-im.height)//2))
sheet.save(OUT/'overview.png')
print(json.dumps({'output':str(OUT),'figures':len(CAPTIONS)},indent=2))
