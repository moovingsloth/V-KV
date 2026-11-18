import json, math, random, csv, os, sys
R='/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro/results/ovu'
OUT=sys.argv[1] if len(sys.argv)>1 else '.'
PAIRS=[('Q2-VL VMME PR#4','Qwen2-VL-7B-Instruct','cmp_fp16_nopool_6kf','cmp_int4_6kf',True),
('Q2.5-VL VMME b46','Qwen2.5-VL-7B-Instruct','gen_q25_vmme_fp16_nopool_b46','gen_q25_vmme_int4_b46',True),
('Q2.5-VL VMME b23','Qwen2.5-VL-7B-Instruct','gen_q25_vmme_fp16_nopool_b23','gen_q25_vmme_int4_b23',True),
('Q2-VL MLVU b46','Qwen2-VL-7B-Instruct','gen_mlvu_fp16_nopool_b46','gen_mlvu_int4_b46',False)]
B=10000; SEED=0
def load(m,t):
    rs=json.load(open(f'{R}/{m}/{t}/results.json'))['results']; d={}
    for r in rs: d[(r['video_name'],r['question'],r['task_type'])]=r
    return d
def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); p=sum(math.comb(n,i) for i in range(k+1))/2**n
    return min(1.0,2*p)
def stats(name,sub,f,q):
    keys=sorted(set(f)&set(q)); n=len(keys)
    a=[int(bool(f[k]['is_correct'])) for k in keys]; z=[int(bool(q[k]['is_correct'])) for k in keys]
    d=[z[i]-a[i] for i in range(n)]
    b=sum(1 for i in range(n) if a[i]==1 and z[i]==0); c=sum(1 for i in range(n) if a[i]==0 and z[i]==1)
    rng=random.Random(SEED); bs=[]
    for _ in range(B): bs.append(100*sum(d[rng.randrange(n)] for _ in range(n))/n)
    bs.sort()
    return dict(pair=name,subset=sub,n=n,n_fp16=len(f),n_int4=len(q),fp16_acc=round(100*sum(a)/n,2),int4_acc=round(100*sum(z)/n,2),
        diff=round(100*sum(d)/n,2),ci_lo=round(bs[int(0.025*B)],2),ci_hi=round(bs[int(0.975*B)-1],2),
        b_fp16only=b,c_int4only=c,mcnemar_p=round(mcnemar(b,c),4))
rows=[]
for name,m,ft,qt,vm in PAIRS:
    f=load(m,ft); q=load(m,qt); rows.append(stats(name,'Overall',f,q))
    if vm:
        for dur in ['short','medium','long']:
            rows.append(stats(name,dur.capitalize(),{k:v for k,v in f.items() if v.get('duration')==dur},{k:v for k,v in q.items() if v.get('duration')==dur}))
os.makedirs(OUT,exist_ok=True)
with open(f'{OUT}/paired_stats_seed0.csv','w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
H=['pair','subset','n','fp16_acc','int4_acc','diff','95% CI','b','c','McNemar p']
L=['# INT4 vs FP16 paired stats (bootstrap 10000, seed 0; match by video,question,task)','','|'+'|'.join(H)+'|','|'+'---|'*len(H)]
for r in rows: L.append(f"|{r['pair']}|{r['subset']}|{r['n']}|{r['fp16_acc']}|{r['int4_acc']}|{r['diff']:+.2f}|[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]|{r['b_fp16only']}|{r['c_int4only']}|{r['mcnemar_p']}|")
open(f'{OUT}/paired_stats_seed0.md','w').write('\n'.join(L)+'\n'); print('\n'.join(L))
