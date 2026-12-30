"""E43 보조: DC 에서 민원 유형(SERVICECODEDESCRIPTION)이 담당 기관과 유형 분류를 얼마나 정하는가 → results/tuned/e43_overlap.csv (지연 여부는 쓰지 않는다)"""
import importlib.util
from pathlib import Path
import pandas as pd
s = importlib.util.spec_from_file_location("p121", Path(__file__).parent / "121_dc311_prereg.py"); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
d = P.load(); k = d.SERVICECODEDESCRIPTION.fillna("").astype(str); r = {}
for c in ("ORGANIZATIONACRONYM", "SERVICETYPECODEDESCRIPTION"): n = pd.crosstab(k, d[c].fillna("").astype(str)); r[c] = n.max(axis=1).sum() / len(d)
pd.Series({**r, "n": len(d)}).to_csv("results/tuned/e43_overlap.csv", header=["value"]); print(r, len(d))
