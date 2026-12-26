"""상위 10% 적중률(판단 시점 평균) → results/followup/e16_precision.csv"""
import importlib.util,numpy as np,pandas as pd
s=importlib.util.spec_from_file_location("s","scripts/100_e15_summary.py");S=importlib.util.module_from_spec(s);s.loader.exec_module(S)
o=[]
for n,d in S.load().items():
    for _,g in d.groupby(["data","tau"]):
        k=int(np.ceil(len(g)*.1)); o.append(dict(set=n,**{m:g.y.to_numpy()[np.argsort(-g[m].to_numpy(),kind="stable")[:k]].mean() for m in "WKM"}))
r=pd.DataFrame(o).groupby("set").mean(); r.to_csv("results/followup/e16_precision.csv"); print(r.round(3))
