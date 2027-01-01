"""E44(docs/plan_E44_deadline_revision.md). 접수일에서 기한까지의 영업일 수(미국 연방 공휴일 제외)가 같은 민원 유형, 같은 접수 월의 최빈값과 1일 넘게 다른 건을 가려낸다. 지연 여부는 쓰지 않는다.
사용: python scripts/176_deadline_rule.py {boston|boston2023|philly|dc}  → results/tuned/e44_share_<자료>.csv"""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
HERE = Path(__file__).resolve().parent


def mod(n, f): s = importlib.util.spec_from_file_location(n, HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def keep(kind, a, e, tz=None):
    """kind 유형, a 접수 시각, e 약속 기간(일). 표준에서 1영업일 안이면 True"""
    a = pd.Series(a).reset_index(drop=True); b = a + pd.to_timedelta(np.asarray(e, float), "D")
    if tz: a, b = a.dt.tz_convert(tz), b.dt.tz_convert(tz)
    if a.dt.tz is not None: a, b = a.dt.tz_localize(None), b.dt.tz_localize(None)
    day = lambda s: s.to_numpy().astype("datetime64[D]"); hol = day(pd.Series(USFederalHolidayCalendar().holidays("2015-01-01", "2030-12-31")))
    x = pd.Series(np.busday_count(day(a), day(b), holidays=hol)); g = [pd.Series(np.asarray(kind)).astype(str), a.dt.to_period("M").astype(str)]
    return ((x - x.groupby(g).transform(lambda v: v.mode().iat[0])).abs() <= 1).to_numpy()


def load(name):
    """자료, 유형 열, 접수 시각 열, 시간대"""
    if name == "dc": P = mod("p121", "121_dc311_prereg.py"); return P.load(), "SERVICECODEDESCRIPTION", "ADDDATE", P.TZ
    f = {"boston": "40_boston311.py", "boston2023": "63_boston2023_prereg.py", "philly": "81_philly_prereg.py"}[name]
    return mod("s_" + name, f).load(), *(("service_name", "requested_datetime", "America/New_York") if name == "philly" else ("type", "open_dt", None))


if __name__ == "__main__":
    n = sys.argv[1]; d, k, a, tz = load(n); print(list(d.columns)) if k not in d else None
    q = keep(d[k], d[a], d.e, tz if d[a].dt.tz is not None else None); long = (d.e >= 90).to_numpy()
    t = pd.Series(~q).groupby(d[k].astype(str).to_numpy()).agg(["size", "sum"]).sort_values("sum", ascending=False)
    r = pd.Series({"n": len(d), "within": q.mean(), "within_long": q[long].mean(), "top_type": t.index[0], "top_share": t["sum"].iloc[0] / t["sum"].sum(), "second_type": t.index[1], "second_share": t["sum"].iloc[1] / t["sum"].sum()})
    r.to_csv(f"results/tuned/e44_share_{n}.csv", header=["value"]); print(n, r.to_string())
