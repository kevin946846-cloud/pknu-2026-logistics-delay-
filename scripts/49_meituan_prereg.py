"""사전 등록 검증 4: Meituan 음식 배달 (docs/preregistration_meituan.md 그대로).

데이터: github.com/meituan/meituan_informs_data 의 all_waybill_info_meituan_0322.csv.zip 을
MEITUAN_DIR(기본 data/external/meituan) 에 둔다. "This research was supported by data provided by Meituan."

실행: python scripts/49_meituan_prereg.py [출력 csv] [L1 L2 ...]   (기본 outputs/meituan_rq1.csv, L = 2 4 시간)
환경변수 MEITUAN_MIN_CLASS(기본 5): 테스트 지연·정시 최소 건수. 민감도 분석에서만 1.
"""
import os
import sys
import time
import warnings
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("MEITUAN_DIR", ROOT / "data/external/meituan"))
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
MIN_CLASS = int(os.environ.get("MEITUAN_MIN_CLASS", 5))
TEST_MIN = 30
PRED_OUT = os.environ.get("MEITUAN_PRED_OUT")  # 주 분석(L = 2h)의 건별 예측 저장(비용 시뮬레이션·층화 분석용)


def load():
    z = zipfile.ZipFile(SRC / "all_waybill_info_meituan_0322.csv.zip")
    w = pd.read_csv(z.open("all_waybill_info_meituan_0322.csv"))
    w = w[w.is_prebook == 0]
    done = w[w.arrive_time > 0].groupby("order_id").arrive_time.max()
    o = w.sort_values("dispatch_time").groupby("order_id").first()  # 주문 속성(접수 시점 정보)은 첫 배차 기록에서
    o = o.join(done.rename("p_unix"), how="inner")  # 완료 기록이 없는 주문(취소) 제외
    tz = "Asia/Shanghai"
    conv = lambda s: pd.to_datetime(s, unit="s", utc=True).dt.tz_convert(tz).dt.tz_localize(None)
    d = pd.DataFrame({"a": conv(o.platform_order_time), "dl": conv(o.estimate_arrived_time), "p": conv(o.p_unix),
                      "da": o.da_id.values, "sx": o.sender_lng.values / 1e6, "sy": o.sender_lat.values / 1e6,
                      "rx": o.recipient_lng.values / 1e6, "ry": o.recipient_lat.values / 1e6,
                      "weekend": o.is_weekend.values,
                      "prep": (o.estimate_meal_prepare_time - o.platform_order_time).values / 60}, index=o.index)
    d["e"] = (d.dl - d.a).dt.total_seconds() / 60
    d["T"] = (d.p - d.a).dt.total_seconds() / 60
    d = d[(d.e > 0) & (d["T"] > 0)].sort_values("a").reset_index()
    load30 = np.zeros(len(d))
    for _, idx in d.groupby("da").indices.items():
        t = d.a.values[idx].astype("int64")
        load30[idx] = np.arange(len(t)) - np.searchsorted(t, t - 30 * 60 * 10**9, side="left")
    d["load30"] = load30
    return d


def features(d):
    X = pd.DataFrame(index=d.index)
    X["da"] = pd.Categorical(d.da)
    X["sx"], X["sy"], X["rx"], X["ry"] = d.sx, d.sy, d.rx, d.ry
    X["dx"], X["dy"] = d.rx - d.sx, d.ry - d.sy
    X["dist"] = np.hypot(X.dx, X.dy)
    X["hour"] = d.a.dt.hour + d.a.dt.minute / 60
    X["weekend"] = d.weekend
    X["log_e"] = np.log(d.e)
    X["prep"] = d.prep
    X["load30"] = d.load30
    return X


def fit_aft(X, lo, hi, scale, seed=0):
    m = xgb.DMatrix(X, enable_categorical=True)
    m.set_float_info("label_lower_bound", lo)
    m.set_float_info("label_upper_bound", hi)
    obs = np.isfinite(hi)
    params = dict(objective="survival:aft", aft_loss_distribution="normal", aft_loss_distribution_scale=scale,
                  tree_method="hist", learning_rate=0.05, max_depth=6, min_child_weight=20, subsample=0.8,
                  colsample_bytree=0.8, seed=seed, nthread=2, max_cat_to_onehot=1,
                  base_score=float(np.exp(np.median(np.log(lo[obs])))))
    return xgb.train(params, m, num_boost_round=300)


def aft_late(b, X, e, scale):
    mu = b.predict(xgb.DMatrix(X, enable_categorical=True), output_margin=True)
    return 1 - norm.cdf((np.log(e) - mu) / scale)


def clf(X, y, Xte, seed=0):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed)
    m.fit(X, y)
    return m.predict_proba(Xte)[:, 1]


def heterogeneity(d, tau):
    done = d.p <= tau
    cur = d[done & (d.a >= tau - pd.Timedelta(hours=1)) & (d.a < tau)]
    prev = d[done & (d.a >= tau - pd.Timedelta(hours=25)) & (d.a < tau - pd.Timedelta(hours=24))]
    a, b = cur.groupby("da")["T"].median(), prev.groupby("da")["T"].median()
    na, nb = cur.groupby("da").size(), prev.groupby("da").size()
    ok = (na.reindex(a.index).fillna(0) >= 30) & (nb.reindex(a.index).fillna(0) >= 30)
    r = np.log((a[ok] / b.reindex(a[ok].index)).dropna())
    return float(r.std()) if len(r) >= 3 else np.nan


def main(out, Ls):
    d = load()
    X = features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    y = (T > e).astype(int)
    rows, preds_all, t0 = [], [], time.time()
    for day in pd.date_range("2022-10-18", "2022-10-24", freq="D"):
        for h in range(10, 22):
            tau = day + pd.Timedelta(hours=h)
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(minutes=TEST_MIN))).to_numpy()
            yte = y[te]
            if yte.sum() < MIN_CLASS or (1 - yte).sum() < MIN_CLASS:
                print(f"{tau} 제외: 테스트 {int(te.sum())}건, 지연 {int(yte.sum())}건", flush=True)
                continue
            Xte, ete = X[te], e[te]
            C = (tau - d.a).dt.total_seconds().to_numpy() / 60
            closed = (d.p <= tau).to_numpy()
            het = heterogeneity(d, tau)
            for L in Ls:
                win = ((d.a >= tau - pd.Timedelta(hours=L)) & (d.a < tau)).to_numpy()
                cb = win & closed
                known = win & (closed | (e <= C))
                scale = float(np.std(np.log(T[cb])) * 0.5)
                lo = np.where(closed[win], T[win], C[win]).clip(min=1e-3)
                hi = np.where(closed[win], T[win], np.inf)
                preds = {"censored": aft_late(fit_aft(X[win], lo, hi, scale), Xte, ete, scale)}
                preds["arrived"] = aft_late(fit_aft(X[cb], T[cb], T[cb], scale), Xte, ete, scale)
                preds["known"] = clf(X[known], y[known], Xte)
                base = dict(day=str(day.date()), tau=str(tau), L=L, n_train=int(win.sum()),
                            n_unres=int((win & ~known).sum()), n_open=int((win & ~closed).sum()), n_test=int(te.sum()),
                            late_rate=float(yte.mean()), het_region=het, scale=scale)
                for k, p in preds.items():
                    rows.append({**base, "model": k, "auc": roc_auc_score(yte, p), "brier": brier_score_loss(yte, p),
                                 "pcoc": float(p.mean() / yte.mean())})
                if PRED_OUT and L == Ls[0]:
                    preds_all.append(pd.DataFrame({"data": "meituan", "tau": str(tau), "y": yte, "e": ete,
                                                   "group": d.da.to_numpy()[te], **preds}))
            print(f"{tau} n_test={int(te.sum())} ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    if PRED_OUT:
        pd.concat(preds_all).to_parquet(PRED_OUT, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else str(OUT / "meituan_rq1.csv")
    main(out, [int(x) for x in sys.argv[2:]] or [2, 4])
