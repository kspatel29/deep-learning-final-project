import os, sys, numpy as np
sys.path.insert(0, os.path.expanduser('~/scratch/rogii/tvt-project/src'))
d = np.load('/home/hice1/kpatel3009/scratch/rogii/repro/repro_full_preds.npz', allow_pickle=True)
B={}; T={}; N={}
for w,c,p,t in zip(d['wids'],d['cfgs'],d['preds'],d['truths']):
    if c=='B_sel_proj':
        B[w]=np.asarray(p,float); T[w]=np.asarray(t,float); N[w]=len(t)
wids=list(B)
def pooled(ws):
    sse=sum(float(np.sum((B[w]-T[w])**2)) for w in ws); n=sum(N[w] for w in ws)
    return np.sqrt(sse/n), n, len(ws)
print('full-773            :', pooled(wids))
# by well size (n_eval)
small=[w for w in wids if N[w]<2000]; mid=[w for w in wids if 2000<=N[w]<4000]; big=[w for w in wids if N[w]>=4000]
print('wells n_eval<2000   :', pooled(small))
print('wells 2000-4000     :', pooled(mid))
print('wells n_eval>=4000  :', pooled(big))
# random 40-well draws (LB is a small subset)
rng=np.random.default_rng(0); draws=[]
for s in range(20):
    ws=list(np.random.default_rng(s).choice(wids,40,replace=False)); draws.append(pooled(ws)[0])
draws=np.array(draws)
print(f'\nrandom 40-well draws: mean={draws.mean():.2f} min={draws.min():.2f} max={draws.max():.2f} (LB is a ~few-well subset)')
# per-well median already known ~5.6; show mean-of-per-well
pw=np.array([np.sqrt(np.mean((B[w]-T[w])**2)) for w in wids])
print(f'per-well RMSE: median={np.median(pw):.2f} mean={pw.mean():.2f}  (unweighted, i.e. equal-weight wells)')
