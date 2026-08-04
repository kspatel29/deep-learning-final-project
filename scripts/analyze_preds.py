import numpy as np
d = np.load('/home/hice1/kpatel3009/scratch/rogii/repro/repro_full_preds.npz', allow_pickle=True)
wids = d['wids']; cfgs = d['cfgs']; preds = d['preds']; truths = d['truths']
import collections
by = collections.defaultdict(dict)
for w, c, p, t in zip(wids, cfgs, preds, truths):
    by[w][c] = (np.asarray(p, float), np.asarray(t, float))

def perwell(cfg):
    out = {}
    for w, m in by.items():
        if cfg in m:
            p, t = m[cfg]
            out[w] = float(np.sqrt(np.mean((p - t) ** 2)))
    return out

for cfg in ['P_persistence', 'A_selector', 'B_sel_proj']:
    pw = perwell(cfg)
    v = np.array(list(pw.values()))
    nrows = {w: len(by[w][cfg][1]) for w in pw}
    # pooled
    sse = sum(float(np.sum((by[w][cfg][0]-by[w][cfg][1])**2)) for w in pw)
    n = sum(nrows[w] for w in pw)
    pooled = np.sqrt(sse/n)
    print(f'\n=== {cfg} ===')
    print(f'  pooled={pooled:.3f}  mean={v.mean():.3f}  median={np.median(v):.3f}  p90={np.percentile(v,90):.3f}  p95={np.percentile(v,95):.3f}  max={v.max():.3f}')
    print(f'  n_catastrophic(>20ft)={int((v>20).sum())}  n(>30ft)={int((v>30).sum())}  n(>50)={int((v>50).sum())}')

# how much do the worst wells contribute to pooled SSE for B?
cfg='B_sel_proj'
rows=[]
for w in by:
    if cfg in by[w]:
        p,t=by[w][cfg]; rows.append((w, float(np.sum((p-t)**2)), len(t), float(np.sqrt(np.mean((p-t)**2)))))
rows.sort(key=lambda r:-r[1])
tot_sse=sum(r[1] for r in rows); tot_n=sum(r[2] for r in rows)
print(f'\n=== worst-well SSE concentration (B_sel_proj) ===')
for frac in [10,25,50]:
    k=int(len(rows)*frac/100)
    sse_k=sum(r[1] for r in rows[:k]); n_k=sum(r[2] for r in rows[:k])
    print(f'  top {frac}% wells ({k}) hold {100*sse_k/tot_sse:.1f}% of SSE, {100*n_k/tot_n:.1f}% of rows')
print('  --- top 15 wells by SSE (well, rmse, n_eval) ---')
for w,s,n,r in rows[:15]:
    print(f'    {w}  rmse={r:6.2f}  n_eval={n}')
# counterfactual: cap per-well RMSE (simulate fixing catastrophic wells)
for cap in [30,20,15]:
    sse_c=0.0
    for w,s,n,r in rows:
        rr=min(r,cap); sse_c+=rr*rr*n
    print(f'  if every well RMSE capped at {cap}ft -> pooled={np.sqrt(sse_c/tot_n):.3f}')
