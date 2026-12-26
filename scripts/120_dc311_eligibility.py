"""E23 적격성 확인: 워싱턴 DC 311 (docs/preregistration_E23_dc311.md). 등록 전에 보는 항목만 계산한다.
보는 것: 행 수, 접수 기간, 결측률, 약속 길이 분포, 기한의 시각 단위, 덮어쓰기 신호, 자료의 마지막 갱신일.
보지 않는 것: 해결일과 기한의 앞뒤(지연 여부), 지연률, 모형 성능.
사용: python scripts/120_dc311_eligibility.py → outputs/e23_dc311_eligibility.txt"""
import importlib.util
from pathlib import Path
import pandas as pd
s = importlib.util.spec_from_file_location("p121", Path(__file__).parent / "121_dc311_prereg.py"); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
d = P.read_raw(); out = []; p = out.append
p(f"rows {len(d):,}, unique ids {d.SERVICEREQUESTID.nunique():,}")
p("requests by month\n" + d.ADDDATE.dt.strftime("%Y-%m").value_counts().sort_index().to_string())
p("missing share\n" + d.isna().mean().round(4).to_string())
p("status\n" + d.SERVICEORDERSTATUS.value_counts(dropna=False).head(12).to_string())
q = d.dropna(subset=["ADDDATE", "SERVICEDUEDATE"]); e = (q.SERVICEDUEDATE - q.ADDDATE).dt.total_seconds() / 86400
p("promise length (days)\n" + e.describe(percentiles=[.01, .05, .25, .5, .75, .9, .95, .99]).round(3).to_string())
p(f"due before request {(e < 0).mean():.4f}; promise > 90 days {(e > 90).mean():.4f}")
loc = q.SERVICEDUEDATE.dt.tz_convert(P.TZ); p(f"share of due times at local 00:00: {((loc.dt.hour == 0) & (loc.dt.minute == 0)).mean():.4f}; at UTC 00:00: {((q.SERVICEDUEDATE.dt.hour == 0) & (q.SERVICEDUEDATE.dt.minute == 0)).mean():.4f}")
p(f"overwrite signal: due == resolution exactly {(q.SERVICEDUEDATE == q.RESOLUTIONDATE).mean():.4f}")
p(f"latest request {d.ADDDATE.max()}, latest resolution {d.RESOLUTIONDATE.max()}")
p("top 15 services (count, median promise)\n" + q.assign(e=e).groupby("SERVICECODEDESCRIPTION").e.agg(["size", "median"]).sort_values("size", ascending=False).head(15).round(1).to_string())
t = "\n\n".join(out); (P.OUT / "e23_dc311_eligibility.txt").write_text(t); print(t)
