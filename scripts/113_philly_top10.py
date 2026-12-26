"""Philadelphia 상위 10% 의 구성(결과를 본 뒤 추가한 기술 통계) → results/followup/philly_top10.csv"""
import importlib.util,numpy as np,pandas as pd
s=importlib.util.spec_from_file_location("s","scripts/100_e15_summary.py");S=importlib.util.module_from_spec(s);s.loader.exec_module(S)
d=S.load()["philly"];o=[]
for t,g in d.groupby("tau"):
    k=int(np.ceil(len(g)*.1))
    for m in "WK":
        i=np.argsort(-g[m].to_numpy(),kind="stable")[:k];q=g.iloc[i];o.append((m,(q.e>=90).mean(),q.y.mean(),q.y[q.e>=90].mean(),q.y[q.e<90].mean()))
r=pd.DataFrame(o,columns="m beyond prec prec_b prec_in".split()).groupby("m").mean(); r.to_csv("results/followup/philly_top10.csv"); print(r)
