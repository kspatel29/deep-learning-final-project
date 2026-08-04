import numpy as np
from tvt.io import load_dataset, data_root
from tvt.cv import pad_id, eval_slice

WORST10 = ["1b1eba53","86454a6f","a959858c","2fd68f7b","5f4d2a52",
           "f88ddb26","ba48188d","389ae58f","f6d009f4","43e16325"]
# solver_value RMSE from checkpoint table
SOLVER = {"1b1eba53":320.70,"86454a6f":2102.17,"a959858c":1097.32,"2fd68f7b":964.25,
"5f4d2a52":241.27,"f88ddb26":68.85,"ba48188d":289.57,"389ae58f":587.98,"f6d009f4":517.39,
"43e16325":248.25,"fd8f77fa":1080.04,"55efee7f":18.67,"37d36812":290.73,"a48640d9":277.88,
"c59b6c4a":264.44,"4c3df468":1005.14,"b0d42b0d":1018.17,"2043abc5":1486.73,"5beded95":520.64,
"1a730ac2":545.63,"09441b8d":250.62,"ae069086":10.35,"28f4eda9":500.26,"9426ec1e":141.19,
"d6dd7330":139.95,"e730c32b":999.46,"75c20ec7":1109.47,"20096916":1141.47,"f053a1b9":288.10,
"d9d6d94d":307.60,"ea3a0e38":1522.61,"00e12e8b":139.02,"c1d046f4":35.68,"6ea22614":993.72,
"69e41fa6":1088.81,"ebe69318":541.06,"e149204f":1000.76,"9e3e364d":547.28,"2be5c96a":1098.75,
"10a1281a":61.60}
rng = np.random.default_rng(0)
wells = load_dataset(data_root(), "train")
all_ids = sorted(wells.keys())
hard = [w for w in WORST10 if w in wells]
pool = [w for w in all_ids if w not in hard]; rng.shuffle(pool)
subset = hard + pool[:30]
rows=[]
for w in subset:
    wd = wells[w]; ps = wd.ps_index
    idx = eval_slice(wd.n_rows, ps)
    gr = wd.features["GR"].to_numpy()[idx]
    frac = np.isnan(gr).mean()
    rows.append((w, frac, SOLVER.get(w, np.nan)))
rows.sort(key=lambda z:-z[1])
print(f"{'well':10s} {'nanGRfrac':>9s} {'solverRMSE':>10s}")
for w,f,s in rows:
    print(f"{w:10s} {f:9.3f} {s:10.2f}")
fr=np.array([r[1] for r in rows]); sv=np.array([r[2] for r in rows])
print(f"\nPearson corr(nanGRfrac, solverRMSE) = {np.corrcoef(fr,sv)[0,1]:.3f}")
lo = sv[fr<0.05]; hi = sv[fr>=0.30]
print(f"wells nanfrac<0.05: n={len(lo)} solver mean={lo.mean():.1f} max={lo.max():.1f}")
print(f"wells nanfrac>=0.30: n={len(hi)} solver mean={hi.mean():.1f} min={hi.min():.1f}")
