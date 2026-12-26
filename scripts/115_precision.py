"""상위 10% 적중률(모든 판단 시점의 건을 합산) → results/followup/e16_precision.csv"""
import importlib.util,numpy as np,pandas as pd
s=importlib.util.spec_from_file_location("s","scripts/100_e15_summary.py");S=importlib.util.module_from_spec(s);s.loader.exec_module(S)
o={}
for n,d in S.load().items():
    c={m:[0,0] for m in "WKM"}
    for _,g in d.groupby(["data","tau"]):
        k=int(np.ceil(len(g)*.1))
        for m in "WKM": c[m][0]+=g.y.to_numpy()[np.argsort(-g[m].to_numpy(),kind="stable")[:k]].sum(); c[m][1]+=k
    o[n]={m:a/b for m,(a,b) in c.items()}
r=pd.DataFrame(o).T; r.index.name="set"; r.to_csv("results/followup/e16_precision.csv"); print(r.round(3))
