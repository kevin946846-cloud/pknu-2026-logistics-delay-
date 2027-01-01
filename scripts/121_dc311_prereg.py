"""E23 확증 검증: 워싱턴 DC 311 (docs/preregistration_E23_dc311.md). 등록 뒤 이 파일 그대로 실행한다.
데이터: data/external/dc311/*.csv (2023~2025 접수분, opendata.dc.gov, CC BY 4.0)
사용: OMP_NUM_THREADS=1 python scripts/121_dc311_prereg.py            → outputs/e23/<tau>.parquet
      SELFTEST=1 ...   → 가짜 자료를 만들어 끝까지 도는지만 확인(실제 자료를 읽지 않음)
      ALL=1 ...        → 민감도(제외 없이)
      DRY_RUN=1 ...    → 실제 자료의 첫 판단 시점 크기만 출력(라벨·성능 출력 없음)"""
import glob, importlib.util, os, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = ROOT / "outputs"; SRC = ROOT / "data/external/dc311"
TZ, W_DAYS, TEST_DAYS, MIN_CLASS, TOPK = "America/New_York", 90, 7, 5, 150
CATS = ["SERVICECODEDESCRIPTION", "SERVICETYPECODEDESCRIPTION", "ORGANIZATIONACRONYM", "WARD", "ZIPCODE"]
DATES = ["ADDDATE", "SERVICEDUEDATE", "RESOLUTIONDATE"]
TAUS = pd.date_range("2023-04-03", "2025-12-22", freq="2W-MON", tz=TZ)
ALL = os.environ.get("ALL") == "1"  # 민감도: 취소·중복·이관 건을 빼지 않음
DRY, TEST = os.environ.get("DRY_RUN") == "1", os.environ.get("SELFTEST") == "1"
s = importlib.util.spec_from_file_location("h57", HERE / "57_deadline_hazard_all.py"); h = importlib.util.module_from_spec(s); s.loader.exec_module(h)


def fake(n=30000):
    r = np.random.default_rng(0); a = pd.Timestamp("2022-12-25", tz="UTC") + pd.to_timedelta(r.uniform(0, 150, n), "D")
    k = r.integers(0, 12, n); e = np.where(k < 2, 120, 3 + 2 * k); T = np.exp(np.log(e * .6) + .6 * r.standard_normal(n))
    d = pd.DataFrame({"SERVICEREQUESTID": np.arange(n).astype(str), "ADDDATE": a, "SERVICEDUEDATE": a + pd.to_timedelta(e, "D"), "RESOLUTIONDATE": a + pd.to_timedelta(T, "D"), "SERVICEORDERSTATUS": "Closed"})
    for c in CATS: d[c] = k.astype(str)
    return d


def read_raw():
    if TEST: return fake()
    fs = sorted(glob.glob(str(SRC / "*.csv"))); assert fs, f"{SRC} 에 CSV 가 없습니다"
    d = pd.concat([pd.read_csv(f, usecols=["SERVICEREQUESTID", "SERVICEORDERSTATUS"] + DATES + CATS, dtype=str, encoding="utf-8-sig") for f in fs], ignore_index=True)
    for c in DATES: d[c] = pd.to_datetime(d[c], errors="coerce", utc=True, format="mixed")
    return d.drop_duplicates("SERVICEREQUESTID", keep="last")


def load():
    d = read_raw(); d = d[d.ADDDATE.notna() & d.SERVICEDUEDATE.notna()]
    if not ALL: d = d[~d.SERVICEORDERSTATUS.fillna("").str.contains("cancel|duplicate|void|transferred", case=False)]
    d["e"] = (d.SERVICEDUEDATE - d.ADDDATE).dt.total_seconds() / 86400; d = d[d.e > 1 / 24]
    d["T"] = (d.RESOLUTIONDATE - d.ADDDATE).dt.total_seconds() / 86400; d.loc[d["T"] < 0, "T"] = np.nan
    return d.sort_values("ADDDATE").reset_index(drop=True)


def features(d):
    X = pd.DataFrame(index=d.index)
    for c in CATS:
        top = d[c].value_counts().index[:TOPK]; X[c] = pd.Categorical(np.where(d[c].isin(top), d[c], "기타"))
    loc = d.ADDDATE.dt.tz_convert(TZ); X["hour"], X["dow"], X["log_e"] = loc.dt.hour, loc.dt.dayofweek, np.log(d.e)
    return X


def main():
    d = load(); X = features(d); T, e, a = d["T"].to_numpy(), d.e.to_numpy(), d.ADDDATE
    END = pd.concat([d.ADDDATE, d.RESOLUTIONDATE]).max().normalize(); Cend = (END - a).dt.total_seconds().to_numpy() / 86400
    dst = OUT / ("e23_selftest" if TEST else "e23_all" if ALL else "e23"); dst.mkdir(parents=True, exist_ok=True)
    for tau in TAUS:
        f = dst / f"{tau.date()}.parquet"
        if f.exists() or (TEST and tau > pd.Timestamp("2023-05-10", tz=TZ)): continue
        t0 = time.time(); win = ((a >= tau - pd.Timedelta(days=W_DAYS)) & (a < tau)).to_numpy(); C = (tau - a).dt.total_seconds().to_numpy() / 86400
        y = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1., np.nan)); te = ((a >= tau) & (a < tau + pd.Timedelta(days=TEST_DAYS))).to_numpy() & np.isfinite(y)
        cl = win & np.isfinite(T) & (T <= C); dur = np.where(cl, T, C).clip(min=1e-3); K, M = win & (cl | (e <= C)), win & (e <= C)
        if DRY: print(f"DRY {tau.date()}: cases {len(d):,} window {win.sum():,} settled {K.sum():,} past {M.sum():,} test {te.sum():,}"); return
        if min(y[te].sum(), (1 - y[te]).sum()) < MIN_CLASS: print(tau.date(), "제외", flush=True); continue
        r = {"data": "dc311", "tau": str(tau.date()), "y": y[te].astype(int), "e": e[te]}
        for nm, s_ in (("Full", win), ("Settled", K), ("Past", M)):
            m, _ = h.fit_dth(X[s_].reset_index(drop=True), dur[s_], cl[s_], e[s_], 1., W_DAYS); r[nm] = h.late_prob(m, X[te], e[te], 1., W_DAYS)
        late = np.where(cl, T > e, True)
        for nm, s_ in (("cSettled", K), ("cPast", M)):
            r[nm] = h.lgbm().fit(X[s_], late[s_].astype(int)).predict_proba(X[te])[:, 1] if len(np.unique(late[s_])) == 2 else np.full(te.sum(), late[s_].mean())
        pd.DataFrame(r).to_parquet(f, index=False); print(tau.date(), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
