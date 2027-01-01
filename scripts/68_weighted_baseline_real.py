"""E5 실제 데이터 + E3 정리 1 실제 데이터 검정 (docs/plan_E3_E8.md). 사전 등록 외, 탐색.

판단 시점·학습 창·테스트 집합·피처·분류기 설정은 각 데이터의 사전 등록 스크립트(40, 41, 42, 49)와 같다.
같은 판단 시점에서 맞추는 분류기:
  known      : 확정 표본 K(완료 또는 기한 경과) — 사전 등록 분류기와 같은 설정·시드
  mature     : 기한이 지난 건만
  wK_02/01/05: K 에 w = 1/max(P, 하한), P = 창 전체 경과 C 중 min(T, e)(미완료는 e) 이상인 비율
  ipcw_C     : 기존 C 조건부 가중(기한 전 완료 건에 1/F_KM(C), 하한 0.05; scripts/30 과 같음)
정리 1: r_i = P(C ≥ e_i) / {P(C ≥ e_i) + E[F_d(C); C < e_i]}, F_d 는 학습 창의 약속 기간 10분위 d 별 Kaplan–Meier.
         예측 비 = Σ r·p_mature / Σ p_mature, 관측 비 = mean(p_known) / mean(p_mature).

사용: python scripts/68_weighted_baseline_real.py {boston|meituan|lade|olist}
출력: outputs/e5_real_<data>.csv (지표), outputs/e5_pred_<data>.parquet (건별 예측과 e)
"""
from __future__ import annotations

import glob
import importlib.util
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
FLOORS = (0.02, 0.01, 0.05)
# R_ONLY=1: 분류기를 맞추지 않고 정리 1 의 건별 축소비 r 만 저장한다(outputs/e3_r_<data>.parquet; 정리 1 순위 검정용)
import os
R_ONLY = os.environ.get("R_ONLY") == "1"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rq1 = _load("rq1", "30_rq1_semisynthetic.py")


def lgbm(leaves=63, seed=0):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=leaves, min_child_samples=50, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed, n_jobs=1)


def fit_pred(Xtr, ytr, Xte, w=None, leaves=63):
    m = lgbm(leaves)
    m.fit(Xtr, ytr, sample_weight=w)
    return m.predict_proba(Xte)[:, 1]


def thm1_r(Cw, Tw, closed_w, ew, ete):
    """정리 1 의 건별 축소비 r_i (약속 기간 10분위별 KM F, 창의 경험 경과 분포)."""
    dur = np.where(closed_w, Tw, Cw).clip(min=1e-6)
    Fkm = rq1.km_cdf(dur, closed_w.astype(float))
    edges = np.unique(np.quantile(ew, np.linspace(0, 1, 11)))
    dw = np.clip(np.searchsorted(edges, ew, side="right") - 1, 0, len(edges) - 2)
    dt = np.clip(np.searchsorted(edges, ete, side="right") - 1, 0, len(edges) - 2)
    Cq = np.quantile(Cw, (np.arange(1000) + 0.5) / 1000)
    r = np.ones(len(ete))
    for d in np.unique(dt):
        sel = dw == d
        F = rq1.km_cdf(dur[sel], closed_w[sel].astype(float)) if sel.sum() > 30 else Fkm
        FC = F(Cq)
        idx = np.where(dt == d)[0]
        before = Cq[None, :] < ete[idx][:, None]
        PCge = 1 - before.mean(1)
        r[idx] = PCge / np.maximum(PCge + (FC[None, :] * before).mean(1), 1e-12)
    return r


def models_at(Xw, yw, Cw, Tw, closed_w, ew, Xte, ete, leaves=63):
    """창 안 배열(Xw 등)에서 분류기들을 맞추고 테스트 예측과 정리 1 예측 비를 돌려준다."""
    if R_ONLY:
        return {"r": thm1_r(Cw, Tw, closed_w, ew, ete)}, {}, {}
    known = closed_w | (ew <= Cw)
    mature = ew <= Cw
    ylab = np.where(closed_w, Tw > ew, True) if yw is None else yw  # 확정 건의 라벨(미확정 건 값은 쓰지 않음)
    yk = ylab[known].astype(int)
    P = {"known": fit_pred(Xw[known], yk, Xte, leaves=leaves)}
    P["mature"] = fit_pred(Xw[mature], ylab[mature].astype(int), Xte, leaves=leaves)
    C_sorted = np.sort(Cw)
    need = np.where(closed_w, np.minimum(Tw, ew), ew)[known]
    Pc = 1 - np.searchsorted(C_sorted, need, side="left") / len(C_sorted)
    for f in FLOORS:
        P[f"wK_{int(f*100):02d}"] = fit_pred(Xw[known], yk, Xte, w=1 / np.clip(Pc, f, 1), leaves=leaves)
    dur = np.where(closed_w, Tw, Cw).clip(min=1e-6)
    Fkm = rq1.km_cdf(dur, closed_w.astype(float))
    w = np.ones(known.sum())
    only = (ew[known] > Cw[known])  # 기한 전에 완료되어 확정된 건
    w[only] = 1 / np.clip(Fkm(Cw[known][only]), 0.05, 1)
    P["ipcw_C"] = fit_pred(Xw[known], yk, Xte, w=w, leaves=leaves)
    r = thm1_r(Cw, Tw, closed_w, ew, ete)
    pm = P["mature"]
    thm = dict(ratio_obs=float(P["known"].mean() / pm.mean()), ratio_pred=float((r * pm).sum() / pm.sum()),
               mean_r=float(r.mean()))
    return P, thm, dict(n_known=int(known.sum()), n_mature=int(mature.sum()), n_win=int(len(Cw)))


class Sink:
    def __init__(self, data):
        self.data = data
        self.csv, self.pq = OUT / f"e5_real_{data}.csv", OUT / f"e5_pred_{data}.parquet"
        if R_ONLY:
            self.csv, self.pq = OUT / f"e3_r_{data}.csv", OUT / f"e3_r_{data}.parquet"
        self.rows = pd.read_csv(self.csv).to_dict("records") if self.csv.exists() else []
        self.done = {(str(r["group"]), str(r["tau"])) for r in self.rows}
        self.preds = [pd.read_parquet(self.pq)] if self.pq.exists() else []

    def add(self, group, tau, yte, ete, P, thm, info):
        base = dict(data=self.data, group=group, tau=str(tau), n_test=len(yte), late_rate=float(yte.mean()), **info, **thm)
        for k, p in ({} if R_ONLY else P).items():
            self.rows.append({**base, "model": k, "auc": roc_auc_score(yte, p), "brier": brier_score_loss(yte, np.clip(p, 0, 1)),
                              "pcoc": float(p.mean() / yte.mean())})
        self.preds.append(pd.DataFrame({"data": self.data, "group": group, "tau": str(tau), "y": yte, "e": ete, **P}))
        pd.DataFrame(self.rows or [base]).to_csv(self.csv, index=False)
        pd.concat(self.preds).to_parquet(self.pq, index=False)


def run_boston(sk, t0):
    b = _load("b40", "40_boston311.py")
    d = b.load()
    X = b.features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    Cend = (b.END - d.open_dt).dt.total_seconds().to_numpy() / 86400
    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="MS"):
        if ("all", tau.date().isoformat()) in sk.done:
            continue
        win = ((d.open_dt >= tau - pd.Timedelta(days=b.W_DAYS)) & (d.open_dt < tau)).to_numpy()
        te = ((d.open_dt >= tau) & (d.open_dt < tau + pd.Timedelta(days=b.TEST_DAYS))).to_numpy()
        C = (tau - d.open_dt).dt.total_seconds().to_numpy() / 86400
        closed = np.isfinite(T) & (T <= C)
        yte = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))[te]
        ok = np.isfinite(yte)
        Tw = np.where(np.isfinite(T), T, np.inf)[win]
        P, thm, info = models_at(X[win], None, C[win], Tw, closed[win], e[win], X[te][ok], e[te][ok])
        sk.add("all", tau.date().isoformat(), yte[ok].astype(int), e[te][ok], P, thm, info)
        print(f"boston {tau.date()} ({time.time()-t0:.0f}s)", flush=True)


def run_meituan(sk, t0):
    mt = _load("m49", "49_meituan_prereg.py")
    d = mt.load()
    X = mt.features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    y = (T > e).astype(int)
    for day in pd.date_range("2022-10-18", "2022-10-24", freq="D"):
        for h in range(10, 22):
            tau = day + pd.Timedelta(hours=h)
            if ("all", str(tau)) in sk.done:
                continue
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(minutes=mt.TEST_MIN))).to_numpy()
            yte = y[te]
            if yte.sum() < mt.MIN_CLASS or (1 - yte).sum() < mt.MIN_CLASS:
                continue
            C = (tau - d.a).dt.total_seconds().to_numpy() / 60
            closed = (d.p <= tau).to_numpy()
            win = ((d.a >= tau - pd.Timedelta(hours=2)) & (d.a < tau)).to_numpy()
            P, thm, info = models_at(X[win], None, C[win], T[win], closed[win], e[win], X[te], e[te])
            sk.add("all", str(tau), yte, e[te], P, thm, info)
            print(f"meituan {tau} ({time.time()-t0:.0f}s)", flush=True)


def run_lade(sk, t0):
    lade = _load("l42", "42_lade_prereg.py")
    src = ROOT / "data/external/lade"
    for f in sorted(glob.glob(str(src / "pickup_*.parquet"))):
        d = lade.load_city(f)
        X = lade.features(d)
        T, e = d["T"].to_numpy(), d.e.to_numpy()
        y = (T > e).astype(int)
        city = d.city.iat[0]
        for day in pd.date_range("2022-05-16", "2022-10-30", freq="2D"):
            tau = day + pd.Timedelta(hours=12)
            if (city, str(tau)) in sk.done:
                continue
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            yte = y[te]
            if yte.sum() < lade.MIN_CLASS or (1 - yte).sum() < lade.MIN_CLASS:
                continue
            C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
            closed = (d.p <= tau).to_numpy()
            win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
            P, thm, info = models_at(X[win], None, C[win], T[win], closed[win], e[win], X[te], e[te])
            sk.add(city, str(tau), yte, e[te], P, thm, info)
            print(f"lade {city} {tau} ({time.time()-t0:.0f}s)", flush=True)


def run_olist(sk, t0):
    sys.path.insert(0, str(ROOT))
    from src import config
    from src.data import add_label
    from src.external import build_competition_format, load_tables
    from src.features import build_features, feature_lists
    from src.survival import late_threshold_days, survival_targets
    o41 = _load("o41", "41_olist_future_prereg.py")
    df = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03")
    df = add_label(df).sort_values("order_purchase_timestamp").reset_index(drop=True)
    y = df.is_late.values
    sc = "A"
    feats = build_features(df, sc, realtime=True)
    XL = feats[sum(feature_lists(sc, realtime=False, drop=o41.DRIFT), [])]
    dcol = config.DECISION_COL[sc]
    e_all = late_threshold_days(df, dcol)
    for s in pd.date_range("2018-04-02", "2018-08-27", freq="W-MON"):
        if ("A", s.date().isoformat()) in sk.done:
            continue
        wk = ((df.order_purchase_timestamp >= s) & (df.order_purchase_timestamp < s + pd.Timedelta(days=7))).values
        if wk.sum() < o41.MIN_N or y[wk].sum() < o41.MIN_LATE or y[wk].sum() == wk.sum():
            continue
        use, lower, upper, done = survival_targets(df, dcol, s, "censored")
        # Olist 의 기한 경과 판정은 날짜 단위(추정일 < s 의 날짜)이므로 C 를 그 규칙과 맞춘다
        Cw = lower.copy()
        Cw[done] = ((s - df[dcol]).dt.total_seconds() / 86400).values[done]
        Tw = np.where(done, lower, np.inf)
        mature_rule = (df["order_estimated_delivery_date"] < s.normalize()).values
        ew = e_all.copy()
        # 날짜 규칙과 e ≤ C 가 어긋나는 건은 날짜 규칙을 따른다(사전 등록 정의)
        ew = np.where(mature_rule, np.minimum(ew, Cw), np.maximum(ew, Cw + 1e-6))
        ylab = np.where(done, y, True)
        P, thm, info = models_at(XL[use].reset_index(drop=True), ylab[use], Cw[use], Tw[use], done[use], ew[use], XL[wk], e_all[wk],
                                 leaves=31)
        sk.add("A", s.date().isoformat(), y[wk].astype(int), e_all[wk], P, thm, info)
        print(f"olist {s.date()} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    data = sys.argv[1]
    {"boston": run_boston, "meituan": run_meituan, "lade": run_lade, "olist": run_olist}[data](Sink(data), time.time())
