"""E40 추가 등록(docs/preregistration_E40_dc311_current.md): 워싱턴 DC 311 에 현재 주 분석의 규칙을 적용한다. 등록 뒤 이 파일 그대로 실행한다.
자료, 제외 규칙, 피처, 판단 시점은 먼저 등록한 scripts/121 의 것을, 모형과 여섯 후보 설정은 scripts/146 의 것을 그대로 불러 쓴다.
사용: OMP_NUM_THREADS=1 python scripts/165_dc311_current_rule.py   → outputs/e40/<tau>.parquet
      SELFTEST=1 ... → 가짜 자료로 끝까지 도는지만 확인(실제 자료를 읽지 않음)     ALL=1 ... → 민감도(제외 없이)"""
import importlib.util, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent


def mod(n, f):
    s = importlib.util.spec_from_file_location(n, HERE / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


P, H = mod("p121", "121_dc311_prereg.py"), mod("m146", "146_tuned_main.py")
DST = P.OUT / ("e40_selftest" if P.TEST else "e40_all" if P.ALL else "e40")


def main():
    d = P.load(); X = P.features(d); T, e, a = d["T"].to_numpy(), d.e.to_numpy(), d.ADDDATE; DST.mkdir(parents=True, exist_ok=True)
    END = pd.concat([d.ADDDATE, d.RESOLUTIONDATE]).max().normalize(); Cend = (END - a).dt.total_seconds().to_numpy() / 86400
    y = np.where(np.isfinite(T), (T > e).astype(float), 1.)
    for tau in P.TAUS:
        f = DST / f"{tau.date()}.parquet"
        if f.exists() or (P.TEST and tau > pd.Timestamp("2023-05-10", tz=P.TZ)): continue
        t0 = time.time(); win = ((a >= tau - pd.Timedelta(days=P.W_DAYS)) & (a < tau)).to_numpy(); C = (tau - a).dt.total_seconds().to_numpy() / 86400
        te = ((a >= tau) & (a < tau + pd.Timedelta(days=P.TEST_DAYS))).to_numpy() & (e < Cend)  # 기한이 관측 끝 이후인 건은 완료 여부와 관계없이 뺀다
        if min(y[te].sum(), (1 - y[te]).sum()) < P.MIN_CLASS: print(tau.date(), "제외", flush=True); continue
        cl = win & np.isfinite(T) & (T <= C); dur = np.where(cl, T, C).clip(min=1e-3); K, M = win & (cl | (e <= C)), win & (e <= C); lab = np.where(cl, T > e, True).astype(float)
        r = {"tau": str(tau.date()), "y": y[te].astype(int), "e": e[te]}
        for nm, S in (("W", win), ("K", K), ("M", M)):
            for i, p in enumerate(H.late(H.fit(X[S], dur[S], cl[S], e[S], 1., P.W_DAYS), X[te], e[te], 1., P.W_DAYS)): r[f"{nm}_{i}"] = p.astype("float32")
        for nm, S in (("cK", K), ("cM", M)):
            ps = [m.predict(X[te], num_iteration=t) for m in H.boosters(X[S].reset_index(drop=True), lab[S]) for t in H.TREES]
            for i, p in enumerate(ps): r[f"{nm}_{i}"] = p.astype("float32")
        pd.DataFrame(r).to_parquet(f, index=False); print(tau.date(), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
