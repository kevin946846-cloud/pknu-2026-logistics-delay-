"""비용 민감 조기 개입 시뮬레이션 (사전 등록 외, 운영 의사결정 연계 분석).

1단계(predict): Boston 311 과 LaDe-P 에서 사전 등록과 같은 판단 시점·창·모형으로 건별 예측을 저장한다.
  - Boston: censored / arrived(AFT), known(LightGBM). (scripts/40_boston311.py 설정)
  - LaDe:   censored / arrived(AFT), known, dth(이산시간 위험), hybrid. (scripts/42·43, L = 24h)
2단계(simulate): 개입 정책별 총기대비용.
  - 비용 모형: 개입 1건 비용 c, 지연 1건 비용 1(정규화). 개입은 지연을 확률 φ 로 막는다.
    건별 비용 = c·1[개입] + y·(1 − φ·1[개입]). 무개입 비용 = 지연률.
  - 정책 A(확률 임계): φ·p > c 이면 개입(예측 확률을 그대로 믿는 결정이론 임계값 → 수준 보정이 중요).
  - 정책 B(예산): 판단 시점마다 예측 위험 상위 q% 를 개입(q = 2·5·10%; 순위만 사용, 테스트 라벨 미사용).
  - 오라클: 실제 지연 건에만 개입.
  비용은 판단 시점별 '무개입 대비 절감률' = 1 − 정책비용/무개입비용 의 평균으로 보고, 판단 시점 단위 부트스트랩 CI.
"""
from __future__ import annotations

import glob
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent


def load_mod(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def predict_boston(cache, out):
    bo = load_mod("bo", "40_boston311.py")
    bo.CACHE = Path(cache)
    d = bo.load()
    X = bo.features(d)
    rows = []
    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="MS"):
        win = ((d.open_dt >= tau - pd.Timedelta(days=bo.W_DAYS)) & (d.open_dt < tau)).to_numpy()
        te = ((d.open_dt >= tau) & (d.open_dt < tau + pd.Timedelta(days=bo.TEST_DAYS))).to_numpy()
        C = (tau - d.open_dt).dt.total_seconds().to_numpy() / 86400
        T, e = d["T"].to_numpy(), d.e.to_numpy()
        closed_before = win & np.isfinite(T) & (T <= C)
        known = win & (closed_before | (e <= C))
        Cend = (bo.END - d.open_dt).dt.total_seconds().to_numpy() / 86400
        yte = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))[te]
        ok = np.isfinite(yte)
        Xte, ete, yte = X[te][ok], e[te][ok], yte[ok].astype(int)
        lo = np.where(closed_before[win], T[win], C[win]).clip(min=1e-3)
        hi = np.where(closed_before[win], T[win], np.inf)
        scale = float(np.std(np.log(np.clip(T[closed_before], 1e-3, None))) * 0.5)
        P = {"censored": bo.aft_late(bo.fit_aft(X[win], lo, hi, scale), Xte, ete, scale)}
        Ta = T[closed_before].clip(min=1e-3)
        P["arrived"] = bo.aft_late(bo.fit_aft(X[closed_before], Ta, Ta, scale), Xte, ete, scale)
        yk = np.where(closed_before, (T > e), True)[known].astype(int)
        P["known"] = bo.clf(X[known], yk, Xte)
        rows.append(pd.DataFrame({"data": "boston", "tau": str(tau.date()), "y": yte, **P}))
        print(tau.date(), len(yte), flush=True)
        pd.concat(rows).to_parquet(out)


def predict_lade(src, out):
    lx = load_mod("lx", "43_lade_explore.py")
    lade = lx.lade
    rows = []
    for f in sorted(glob.glob(str(Path(src) / "pickup_*.parquet"))):
        d = lade.load_city(f)
        X = lade.features(d)
        T, e = d["T"].to_numpy(), d.e.to_numpy()
        y = (T > e).astype(int)
        for day in pd.date_range("2022-05-16", "2022-10-30", freq="2D"):
            tau = day + pd.Timedelta(hours=12)
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            yte = y[te]
            if yte.sum() < 5 or (1 - yte).sum() < 5:
                continue
            Xte, ete = X[te], e[te]
            C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
            closed = (d.p <= tau).to_numpy()
            win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
            cb = win & closed
            known = win & (closed | (e <= C))
            scale = float(np.std(np.log(np.clip(T[cb], 1e-3, None))) * 0.5)
            lo = np.where(closed[win], T[win], C[win]).clip(min=1e-3)
            hi = np.where(closed[win], T[win].clip(min=1e-3), np.inf)
            P = {"censored": lade.aft_late(lade.fit_aft(X[win], lo, hi, scale), Xte, ete, scale)}
            Ta = T[cb].clip(min=1e-3)
            P["arrived"] = lade.aft_late(lade.fit_aft(X[cb], Ta, Ta, scale), Xte, ete, scale)
            P["known"] = lade.clf(X[known], y[known], Xte)
            dur = np.where(closed[win], T[win], C[win])
            P["dth"] = lx.dth_late(X[win], dur, closed[win], Xte, ete)
            P["hybrid"] = lx.level_shift(P["known"], P["dth"].mean())
            rows.append(pd.DataFrame({"data": "lade_" + d.city.iat[0], "tau": str(tau), "y": yte, **P}))
            print(d.city.iat[0], tau, flush=True)
        pd.concat(rows).to_parquet(out)


def policy_cost(y, p, c, phi, kind, q=None):
    if kind == "threshold":
        act = phi * p > c
    elif kind == "budget":
        k = int(round(q * len(y)))
        act = np.zeros(len(y), bool)
        if k > 0:
            act[np.argsort(-p, kind="stable")[:k]] = True
    else:  # oracle
        act = y.astype(bool) if phi > c else np.zeros(len(y), bool)
    return (c * act + y * (1 - phi * act)).mean()


def simulate(pred, models, cs=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5), phis=(0.5, 0.8), B=2000, seed=0):
    out = []
    for (data, tau), g in pred.groupby(["data", "tau"]):
        y = g.y.to_numpy()
        base = y.mean()
        if base == 0:
            continue
        for phi in phis:
            for c in cs:
                for m in models:
                    out.append(dict(data=data, tau=tau, phi=phi, c=c, policy="threshold", model=m,
                                    saving=1 - policy_cost(y, g[m].to_numpy(), c, phi, "threshold") / base))
                    for q in (0.02, 0.05, 0.10):
                        out.append(dict(data=data, tau=tau, phi=phi, c=c, policy=f"budget{int(q*100)}pct", model=m,
                                        saving=1 - policy_cost(y, g[m].to_numpy(), c, phi, "budget", q=q) / base))
                out.append(dict(data=data, tau=tau, phi=phi, c=c, policy="threshold", model="oracle",
                                saving=1 - policy_cost(y, y, c, phi, "oracle") / base))
    return pd.DataFrame(out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "boston":
        predict_boston(sys.argv[2], sys.argv[3])
    elif cmd == "lade":
        predict_lade(sys.argv[2], sys.argv[3])
    elif cmd == "simulate":  # python 44_cost_sim.py simulate pred.parquet out.csv model1,model2,...
        simulate(pd.read_parquet(sys.argv[2]), sys.argv[4].split(",")).to_csv(sys.argv[3], index=False)
