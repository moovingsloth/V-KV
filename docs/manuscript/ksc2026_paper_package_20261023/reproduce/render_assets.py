from pathlib import Path
import json, os, csv
OUT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(OUT / '.cache' / 'matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from PIL import Image

D=json.loads((OUT/'data/summary.json').read_text())
R={r['run']:r for r in D['videomme']}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
 'axes.linewidth':.8,'lines.linewidth':1.1,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'legend.fontsize':8,'legend.frameon':True,'legend.edgecolor':'#c9c9c9','legend.framealpha':.95})
C={'FP16':'#de88b9','INT4':'#7894c2','INT2':'#f09568','INT2+O':'#5ebba7'}
M={'FP16':'o','INT4':'D','INT2':'^','INT2+O':'s'}
figures=[]
def save(fig,name):
    for e in ['pdf','svg','png']:fig.savefig(OUT/'figures'/f'{name}.{e}',dpi=600,bbox_inches='tight',pad_inches=.035,facecolor='white')
    figures.append(fig)

# Preserve the uploaded overview exactly; its PDF is an image container, not a vector redraw.
im=Image.open(OUT/'figures/F1_overview.png')
fig=plt.figure(figsize=(7.1,7.1*im.height/im.width));ax=fig.add_axes([0,0,1,1]);ax.imshow(im);ax.axis('off')
fig.savefig(OUT/'figures/F1_overview.pdf',dpi=600,pad_inches=0)
plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(6.8,2.45),sharey=True)
for ax,b in zip(axs,['3K','6K']):
    vals=[R[f'{b}_{m}']['accuracy'] for m in ['FP16','INT4-kept','INT4']]
    ax.plot([0,1,2],vals,c=C['INT4'],lw=1.1,zorder=1)
    for i,v in enumerate(vals):
        ax.plot(i,v,marker='o' if i==0 else 'D',markersize=8,markeredgecolor='black',markeredgewidth=.85,
                markerfacecolor=C['FP16'] if i==0 else ('white' if i==1 else C['INT4']),linestyle='none',zorder=3)
        ax.text(i,v+.16,f'{v:.2f}',ha='center',fontsize=8)
    ax.set_xlim(-.3,2.3);ax.set_ylim(60,63.8);ax.set_yticks([60,61,62,63])
    ax.set_xticks([0,1,2],['FP16','INT4\nbase count','INT4\nexpanded'])
    ax.text(.5,-.34,f'({"a" if b=="3K" else "b"}) {b}',transform=ax.transAxes,ha='center',fontweight='bold',fontsize=10)
    ax.tick_params(direction='out',length=3)
axs[0].set_ylabel('Accuracy (%)')
fig.subplots_adjust(left=.09,right=.99,top=.93,bottom=.28,wspace=.19)
save(fig,'F2_precision_retention')

fig,axs=plt.subplots(1,2,figsize=(6.8,2.55),sharey=True)
for ax,b in zip(axs,['3K','6K']):
    for m in ['FP16','INT4','INT2','INT2+O']:
        r=R[f'{b}_{m}'];ax.plot(r['tokens_per_head']/1000,r['accuracy'],marker=M[m],ms=8.5,
                markerfacecolor=C[m],markeredgecolor='black',markeredgewidth=.9,ls='none',label='INT2+OSCAR' if m=='INT2+O' else m)
    ax.set_ylim(52.8,65.8);ax.set_yticks([54,57,60,63]);ax.set_xlabel('Retained tokens / head (K)')
    ax.set_xlim((2,18) if b=='3K' else (6,26));ax.set_xticks([5,10,15] if b=='3K' else [10,15,20,25])
    ax.text(.5,-.31,f'({"a" if b=="3K" else "b"}) {b}',transform=ax.transAxes,ha='center',fontweight='bold',fontsize=10)
axs[0].set_ylabel('Accuracy (%)');axs[0].legend(loc='lower left',ncol=1,handletextpad=.35,borderpad=.35)
fig.subplots_adjust(left=.09,right=.99,top=.95,bottom=.27,wspace=.19)
save(fig,'F3_capacity_accuracy')

fig,ax=plt.subplots(figsize=(6.8,2.8))
names=['Spatial Perception','Spatial Reasoning','Temporal Perception','Temporal Reasoning']
for j,b in enumerate(['3K','6K']):
    rs=[next(r for r in D['tasks'] if r['budget']==b and r['task']==t) for t in names]
    ys=[i+(-.12 if j==0 else .12) for i in range(4)]
    xs=[r['delta_pp'] for r in rs]
    lo=[r['delta_pp']-r['ci95_low'] for r in rs];hi=[r['ci95_high']-r['delta_pp'] for r in rs]
    ax.errorbar(xs,ys,xerr=[lo,hi],fmt='D' if j==0 else 's',color=C['INT4'] if j==0 else C['INT2+O'],mec='black',mew=.7,ms=6,
                capsize=2,lw=1,label=b)
ax.axvline(0,c='#888',lw=.8,ls='--');ax.set_yticks(range(4),[f'{n} (n={next(r["n"] for r in D["tasks"] if r["task"]==n)})' for n in names])
ax.invert_yaxis();ax.set_xlabel('Δ Accuracy vs. FP16 (pp)');ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
fig.subplots_adjust(left=.31,right=.98,bottom=.19,top=.84)
save(fig,'S1_spatial_temporal_tasks')

tables={}
def table(name,caption,columns,rows,width=6.5):
    tables[name]={'caption':caption,'columns':columns,'rows':rows}
    with (OUT/'tables'/f'{name}.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(columns);w.writerows(rows)
    md='**'+caption+'**\n\n|'+'|'.join(columns)+'|\n|'+'|'.join(['---']*len(columns))+'|\n'
    md+=''.join('|'+'|'.join(map(str,r))+'|\n' for r in rows)
    (OUT/'tables'/f'{name}.md').write_text(md)
    esc=lambda s:str(s).replace('&','\\&').replace('%','\\%').replace('_','\\_').replace('Δ',r'$\Delta$')
    tex='\\begin{table}[t]\n\\centering\n\\caption{'+esc(caption)+'}\n\\begin{tabular}{l'+'r'*(len(columns)-1)+'}\n\\toprule\n'
    tex+=' & '.join(map(esc,columns))+r' \\'+'\n\\midrule\n'
    tex+=''.join(' & '.join(map(esc,r))+r' \\'+'\n' for r in rows)+'\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    (OUT/'tables'/f'{name}.tex').write_text(tex)
    h=.30*(len(rows)+1)+.1
    fig,ax=plt.subplots(figsize=(width,h));ax.axis('off')
    t=ax.table(cellText=rows,colLabels=columns,loc='center',cellLoc='center',edges='open')
    t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.5)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor('#333');cell.set_linewidth(.6)
        if r==0:cell.visible_edges='TB';cell.set_text_props(weight='bold')
        if r==len(rows):cell.visible_edges='B'
    fig.tight_layout(pad=.1)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/'tables'/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)

methods=['FP16','INT4','INT2','INT2+O']
table('T1_videomme','Video-MME accuracy (%).',['Method','3K','6K'],
      [['INT2+OSCAR' if m=='INT2+O' else m]+[f'{R[f"{b}_{m}"]["accuracy"]:.2f}' for b in ['3K','6K']] for m in methods],4.1)
table('T2_mlvu','MLVU task-mean accuracy (%), matched questions.',['Budget','n','FP16','INT4','Δ (pp)'],
      [[r['budget'],str(r['n_matched']),f'{r["fp16_task_mean"]:.2f}',f'{r["int4_task_mean"]:.2f}',f'+{r["delta_pp"]:.2f}'] for r in D['mlvu']],5.2)
table('S1_controls','Precision and retention controls.',['Budget','Storage','Tokens/head (K)','Acc. (%)'],
      [[b,{'FP16':'FP16','INT4-kept':'INT4 base count','INT4':'INT4 expanded'}[m],f'{R[f"{b}_{m}"]["tokens_per_head"]/1000:.2f}',f'{R[f"{b}_{m}"]["accuracy"]:.2f}'] for b in ['3K','6K'] for m in ['FP16','INT4-kept','INT4']],6.0)
table('S2_system_cost','Video-MME cache storage and execution cost.',['Budget','Method','KV (MiB)','GPU (GiB)','Prefill (s)','Decode (s)'],
      [[b,'INT2+O' if m=='INT2+O' else m,f'{R[f"{b}_{m}"]["kv_MiB"]:.1f}',f'{R[f"{b}_{m}"]["gpu_peak_GiB"]:.2f}',f'{R[f"{b}_{m}"]["prefill_s"]:.2f}',f'{R[f"{b}_{m}"]["decode_s"]:.3f}'] for b in ['3K','6K'] for m in ['FP16','INT4','INT2+O']],7.0)
table('S3_selection_controls','Additional 6K controls.',['Configuration','Tokens/head (K)','KV (MiB)','Acc. (%)'],
      [[label,f'{R[key]["tokens_per_head"]/1000:.2f}',f'{R[key]["kv_MiB"]:.1f}',f'{R[key]["accuracy"]:.2f}'] for key,label in [('6K_FP16','FP16 baseline'),('6K_INT4','INT4 ranked'),('6K_INT4-random','INT4 random extras'),('6K_FP16-large','FP16 enlarged')]],6.7)
table('S4_duration','Video-MME duration breakdown (%).',['Budget','Method','Short','Medium','Long','All'],
      [[b,'INT2+O' if m=='INT2+O' else m]+[f'{R[f"{b}_{m}"][k]:.2f}' for k in ['short','medium','long','accuracy']] for b in ['3K','6K'] for m in methods],6.8)
(OUT/'tables/tables.json').write_text(json.dumps(tables,ensure_ascii=False,indent=2))
with PdfPages(OUT/'figures/analysis_figures.pdf') as p:
    for fig in figures:p.savefig(fig,bbox_inches='tight')
for fig in figures:plt.close(fig)

previews=[]
for name in ['F2_precision_retention','F3_capacity_accuracy','S1_spatial_temporal_tasks']:
    p=Image.open(OUT/'figures'/f'{name}.png');p.thumbnail((1600,1000));previews.append(p.convert('RGB'))
canvas=Image.new('RGB',(1640,sum(p.height for p in previews)+20*(len(previews)+1)),'white')
y=20
for p in previews:canvas.paste(p,((1640-p.width)//2,y));y+=p.height+20
canvas.save(OUT/'figures/overview.png')
print('Rendered 3 analysis figures and 6 editable tables, with PDF/SVG/600-dpi PNG exports.')
