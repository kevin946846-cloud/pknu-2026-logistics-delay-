"""E7 적격성 확인: Philly311 (docs/preregistration_E7_draft.md 1절). 등록 전에 보는 항목만 계산한다.

보는 것: 열, 접수 기간, 기한(expected_datetime)·종료 시각의 결측률, 약속 길이(기한 − 접수) 분포, 기한이 접수보다 앞선 비율,
         기한이 덮어써졌다는 신호(기한 = 종료 시각 또는 기한 = 갱신 시각과 정확히 같은 비율), service_notice 문구 상위값.
보지 않는 것: 종료 시각과 기한의 앞뒤(지연 여부), 지연률, 모형 성능.
사용: python scripts/80_philly_eligibility.py  →  outputs/e7_philly_eligibility.txt
"""
import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
files = sorted(glob.glob(str(ROOT / "data/external/philly311/public_cases_fc*.csv")))
cols = ["service_request_id", "status", "service_name", "agency_responsible", "service_notice", "requested_datetime",
        "updated_datetime", "expected_datetime", "closed_datetime", "service_type"]
d = pd.concat([pd.read_csv(f, usecols=cols, dtype=str).assign(file=Path(f).name) for f in files], ignore_index=True)
for c in ("requested_datetime", "updated_datetime", "expected_datetime", "closed_datetime"):
    d[c] = pd.to_datetime(d[c], errors="coerce", utc=True)
out = []
p = out.append
p(f"rows {len(d):,}, unique ids {d.service_request_id.nunique():,}")
p(d.groupby("file").requested_datetime.agg(["min", "max", "size"]).to_string())
p("\nmissing share")
p(d[["requested_datetime", "expected_datetime", "closed_datetime", "service_notice", "service_type"]].isna().mean().round(4).to_string())
p("\nservice_type counts\n" + d.service_type.value_counts(dropna=False).head(10).to_string())
p("\nstatus counts\n" + d.status.value_counts(dropna=False).to_string())
e = d.dropna(subset=["expected_datetime", "requested_datetime"])
lead = (e.expected_datetime - e.requested_datetime).dt.total_seconds() / 86400
p(f"\npromise length (days), n={len(lead):,}\n" + lead.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(3).to_string())
p(f"share expected < requested: {(lead < 0).mean():.4f}; share = 0: {(lead == 0).mean():.4f}; share <= 1h: {(lead <= 1/24).mean():.4f}")
p(f"expected time-of-day at 00:00 local-ish (UTC hour counts top 5):\n{e.expected_datetime.dt.hour.value_counts().head(5).to_string()}")
both = e.dropna(subset=["closed_datetime"])
p(f"\noverwrite signals: expected == closed exactly {(both.expected_datetime == both.closed_datetime).mean():.4f}; "
  f"expected == updated exactly {(e.expected_datetime == e.updated_datetime).mean():.4f}")
p("\npromise length median by service_name (top 15 by count)")
top = e.service_name.value_counts().head(15).index
g = e.assign(lead=lead)[e.service_name.isin(top)].groupby("service_name").lead
p(pd.DataFrame({"n": g.size(), "median_days": g.median().round(2), "p90": g.quantile(.9).round(2),
                "share_expected_missing": d[d.service_name.isin(top)].groupby("service_name").expected_datetime.apply(lambda s: s.isna().mean()).round(3)}).sort_values("n", ascending=False).to_string())
p("\nservice_notice top values\n" + d.service_notice.value_counts().head(15).to_string())
txt = "\n".join(out)
(ROOT / "outputs/e7_philly_eligibility.txt").write_text(txt)
print(txt)

# 추가: 정보 요청을 뺀 서비스 요청만, 기한과 service_notice(영업일 수)의 일치
s = d[d.service_type != "Information Request"].copy()
q = []
q.append(f"\n[service requests only] rows {len(s):,}; expected missing {s.expected_datetime.isna().mean():.4f}; notice missing {s.service_notice.isna().mean():.4f}")
s["bd"] = pd.to_numeric(s.service_notice.str.extract(r"(\d+)\s*Business Day")[0], errors="coerce")
m = s.dropna(subset=["bd", "expected_datetime"])
import numpy as np
req_d = m.requested_datetime.dt.tz_convert("America/New_York").dt.date.values.astype("datetime64[D]")
exp_d = m.expected_datetime.dt.date.values.astype("datetime64[D]")
bdays = np.busday_count(req_d, exp_d)
q.append(f"notice parsed n={len(m):,}; |business days(requested→expected) − notice| ≤ 1: {(np.abs(bdays - m.bd.values) <= 1).mean():.4f}; exact: {(bdays == m.bd.values).mean():.4f}")
lead_s = (s.expected_datetime - s.requested_datetime).dt.total_seconds() / 86400
q.append("service-request promise length (days) quantiles: " + lead_s.quantile([.05, .25, .5, .75, .95, .995]).round(2).to_string().replace("\n", "; "))
q.append(f"weekly decision dates possible (Mondays 2022-04-04..2025-12-29 with 90-day window): {len(pd.date_range('2022-04-04', '2025-12-22', freq='W-MON'))}")
extra = "\n".join(q)
with open(ROOT / "outputs/e7_philly_eligibility.txt", "a") as fh:
    fh.write("\n" + extra)
print(extra)
gap = bdays - m.bd.values
gd = pd.DataFrame({"bd": m.bd.values, "gap": gap})
gd["ok1"] = np.abs(gd.gap) <= 1
gd["ok10"] = np.abs(gd.gap) <= np.maximum(1, 0.1 * gd.bd)
t = gd.groupby("bd").agg(n=("gap", "size"), median_gap=("gap", "median"), within1=("ok1", "mean"), within10pct=("ok10", "mean"))
t = t[t.n > 5000]
line = "\nbusiness-day gap by stated SLA (gap = counted business days − stated; holidays not removed)\n" + t.round(3).to_string()
line += f"\noverall within max(1, 10% of SLA): {gd.ok10.mean():.4f}"
with open(ROOT / "outputs/e7_philly_eligibility.txt", "a") as fh:
    fh.write(line)
print(line)
