"""정정 재분석 (docs/correction_olist_known.md): Olist 확정 표본 분류기를 등록 정의 K(완료 ∪ 기한 경과)로 다시 학습.

기존 Olist 스크립트(35, 41, 57)는 분류기를 mature(기한 경과만) 표본으로 학습해 등록 정의와 달랐다.
여기서는 같은 판단 시점·피처·LightGBM 설정·시드로 분류기만 K 로 다시 맞춘다. AFT 와 위험 모형은 다시 맞추지 않는다.

  future : 2018-04-02 ~ 08-27 매주 월요일(41 과 같은 제외 규칙), 시나리오 A·B. 출력 outputs/olist_future_K.csv,
           outputs/pred_olist_K.parquet(시나리오 A, 비용 시뮬레이션용, 41 의 pred_olist 와 같은 행 순서)
  janmar : 2018-03 매주 재학습(35 와 같은 설정, 분류기는 32번 clf_fit_predict). 출력 outputs/real_censoring_K.csv

사용: python scripts/65_olist_known_K.py [future|janmar|all]
"""
import importlib.util
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.evaluate import evaluate_within_periods  # noqa: E402
from src.external import build_competition_format, load_tables  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.survival import survival_targets  # noqa: E402
from src.validation import period_mask  # noqa: E402

OUT = ROOT / "outputs"
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / "scripts" / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def lgbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)


def future():
    o41 = _load("o41", "41_olist_future_prereg.py")
    df = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03")
    df = add_label(df).sort_values("order_purchase_timestamp").reset_index(drop=True)
    y = df.is_late.values
    rows, preds, t0 = [], [], time.time()
    for sc in "AB":
        feats = build_features(df, sc, realtime=True)
        XS = feats[sum(feature_lists(sc, realtime=False, drop=DRIFT), [])]
        XL = feats[sum(feature_lists(sc, realtime=(sc == "B"), drop=DRIFT), [])]
        dcol = config.DECISION_COL[sc]
        for s in pd.date_range("2018-04-02", "2018-08-27", freq="W-MON"):
            wk = ((df.order_purchase_timestamp >= s) & (df.order_purchase_timestamp < s + pd.Timedelta(days=7))).values
            if wk.sum() < o41.MIN_N or y[wk].sum() < o41.MIN_LATE or y[wk].sum() == wk.sum():
                continue
            yt = y[wk]
            out = {}
            for tag, sample in (("clf_K", "known"), ("clf_mature", "settled")):
                use, *_ = survival_targets(df, dcol, s, sample)
                out[tag] = lgbm().fit(XL[use], y[use]).predict_proba(XL[wk])[:, 1]
                if sc == "B":
                    out[tag + "_XS"] = lgbm().fit(XS[use], y[use]).predict_proba(XS[wk])[:, 1]
                if tag == "clf_K":
                    nK, nM = int(use.sum()), None
            for k, p in out.items():
                rows.append(dict(scenario=sc, tau=s.date().isoformat(), model=k, n_test=int(wk.sum()),
                                 late_rate=float(yt.mean()), n_train_K=nK, auc=roc_auc_score(yt, p),
                                 brier=brier_score_loss(yt, p), pcoc=float(p.mean() / yt.mean())))
            if sc == "A":
                preds.append(pd.DataFrame({"data": "olist_A", "tau": s.date().isoformat(), "y": yt,
                                           "known_K": out["clf_K"], "known_mature": out["clf_mature"]}))
            print(f"{sc} {s.date()} PCOC K/mature={rows[-1 if sc == 'A' else -3]['pcoc']:.2f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "olist_future_K.csv", index=False)
    pd.concat(preds).to_parquet(OUT / "pred_olist_K.parquet", index=False)


def janmar():
    p32 = _load("p32", "32_rq1_propC_hazard.py")
    df = add_label(load_raw())
    y = df["is_late"].values
    te_all = period_mask(df, config.TEST_START, config.TEST_END).values
    starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
    rows = []
    for sc in "AB":
        feats = build_features(df, sc, realtime=True)
        XS = feats[sum(feature_lists(sc, realtime=False, drop=DRIFT), [])]
        dcol = config.DECISION_COL[sc]
        for tag, sample in (("clf_K", "known"), ("clf_settled", "settled")):
            idx_te = np.where(te_all)[0]
            p = np.full(te_all.sum(), np.nan)
            for s, e in zip(starts[:-1], starts[1:]):
                wk = period_mask(df, s, e).values
                if not wk.sum():
                    continue
                use, *_ = survival_targets(df, dcol, s, sample)
                p[np.isin(idx_te, np.where(wk)[0])] = p32.rq1.clf_fit_predict(XS[use], y[use], XS[wk], seed=0)
            week = pd.cut(df.loc[te_all, "order_purchase_timestamp"], pd.to_datetime(starts), right=False).astype(str).values
            yt, ok = y[te_all], np.isfinite(p)
            r = dict(scenario=sc, model=tag, n=int(ok.sum()), late_rate=float(yt[ok].mean()),
                     brier=brier_score_loss(yt[ok], np.clip(p[ok], 0, 1)), pcoc=float(p[ok].mean() / yt[ok].mean()))
            r.update(evaluate_within_periods(yt[ok], p[ok], week[ok]))
            rows.append(r)
            print(sc, tag, round(r["pcoc"], 3), round(r.get("wk_roc_auc", np.nan), 3), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "real_censoring_K.csv", index=False)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("janmar", "all"):
        janmar()
    if what in ("future", "all"):
        future()
