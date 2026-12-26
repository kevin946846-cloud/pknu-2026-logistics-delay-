"""실제 대회 데이터(Olist 2018-01~03 발췌)에서 같은 분해: 중도절단 효과를 AFT 와 이산시간 생존 각각에서 본다.

대회 설정 그대로: 시나리오 A(승인 시점 판단)·B(택배 인계 시점 판단), 3월 매주 재학습, 주별 AUC 평균.
학습 표본 3종 × 모델 2종:
    censored       : 판단 시점 < T 인 주문 전부, 배송 중이면 중도절단
    delivered_only : T 이전에 수령 완료된 주문만
    settled        : 예정일이 지난 주문만(분류 모델과 같은 표본)
    모델: 대회 AFT(SurvivalDelayModel, 대회 설정) / 이산시간 생존(32번 dth_fit_predict, LightGBM 위험)
추가: LightGBM 분류(settled 표본, 대회 lgb 대신 32번과 같은 분류기)와 기간 분석(W=21).
지표: 주별 ROC-AUC 평균, 전체 Brier, PCOC, ECE.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.evaluate import evaluate, evaluate_within_periods  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.survival import SurvivalDelayModel, late_threshold_days, survival_targets  # noqa: E402
from src.validation import period_mask  # noqa: E402

spec = importlib.util.spec_from_file_location("p32", ROOT / "scripts" / "32_rq1_propC_hazard.py")
p32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p32)

DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def main(out_name="real_censoring_decomp.csv", seeds=(0,), aft_base=False, only_aft=False):
    df = add_label(load_raw())
    y = df["is_late"].values
    te_all = period_mask(df, config.TEST_START, config.TEST_END).values
    starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
    rows = []
    t0 = time.time()
    for sc in "AB":
        feats = build_features(df, sc, realtime=True)
        XS = feats[sum(feature_lists(sc, realtime=False, drop=DRIFT), [])]
        dcol = config.DECISION_COL[sc]
        thr = late_threshold_days(df, dcol)
        for seed in seeds:
            preds = {}
            for s, e in zip(starts[:-1], starts[1:]):
                wk = period_mask(df, s, e).values
                if not wk.sum():
                    continue
                Xte = XS[wk]
                for sample in ("censored", "delivered_only", "settled"):
                    st = config.SURVIVAL_SETTINGS[sc]
                    m = SurvivalDelayModel(dcol, sample=sample, **st)
                    m.params["seed"] = seed
                    use, lo, hi, done = survival_targets(df, dcol, s, sample)
                    tag = "aft"
                    if aft_base:  # 33번 진단: 시작점을 관측 사건 소요시간 중앙값으로
                        m.params["base_score"] = float(np.median(lo[use & done]))
                        tag = "aftbase"
                    m.fit(df, XS, s)
                    preds.setdefault(f"{tag}_{sample}", {})[s] = m.predict_late_proba(df, Xte)
                    if only_aft:
                        continue
                    u, d = lo[use], done[use].astype(int)
                    tw = (df.loc[use, dcol] - pd.Timestamp("2018-01-01")).dt.total_seconds().values / 86400
                    preds.setdefault(f"dth_{sample}", {})[s] = p32.dth_fit_predict(
                        XS[use].reset_index(drop=True), u, d, tw, Xte.reset_index(drop=True), thr[wk], seed=seed)
                    if sample == "censored":
                        T_d = (pd.Timestamp(s) - pd.Timestamp("2018-01-01")).days
                        preds.setdefault("period_censored", {})[s] = p32.dth_fit_predict(
                            XS[use].reset_index(drop=True), u, d, tw, Xte.reset_index(drop=True), thr[wk],
                            seed=seed, period_start=T_d - p32.W_P)
                if only_aft:
                    print(f"{sc} seed={seed} week {s} done ({time.time()-t0:.0f}s)", flush=True)
                    continue
                # 분류(예정일 지난 주문 = settled 표본, 라벨 확정)
                use, *_ = survival_targets(df, dcol, s, "settled")
                preds.setdefault("clf_settled", {})[s] = p32.rq1.clf_fit_predict(XS[use], y[use], Xte, seed=seed)
                print(f"{sc} seed={seed} week {s} done ({time.time()-t0:.0f}s)", flush=True)
            week = pd.cut(df.loc[te_all, "order_purchase_timestamp"], pd.to_datetime(starts), right=False).astype(str).values
            for name, byweek in preds.items():
                p = np.full(te_all.sum(), np.nan)
                idx_te = np.where(te_all)[0]
                for s, e in zip(starts[:-1], starts[1:]):
                    wk = period_mask(df, s, e).values
                    if s in byweek:
                        p[np.isin(idx_te, np.where(wk)[0])] = byweek[s]
                yt = y[te_all]
                ok = np.isfinite(p)
                r = dict(scenario=sc, seed=seed, model=name, n=int(ok.sum()), late_rate=float(yt[ok].mean()))
                r.update(evaluate_within_periods(yt[ok], p[ok], week[ok]))
                r.update(brier=brier_score_loss(yt[ok], np.clip(p[ok], 0, 1)), mean_pred=float(p[ok].mean()),
                         pcoc=float(p[ok].mean() / yt[ok].mean()), ece=evaluate(yt[ok], p[ok], 0.5)["ece"])
                rows.append(r)
                # 주별 원값도 남김(블록 부트스트랩용)
                pd.DataFrame({"order_idx": idx_te[ok], "week": week[ok], "y": yt[ok], "p": p[ok]}).to_csv(
                    OUT / f"real_pred_{sc}_{name}_s{seed}.csv", index=False)
            pd.DataFrame(rows).to_csv(OUT / out_name, index=False)
    res = pd.DataFrame(rows)
    print(res[["scenario", "model", "wk_roc_auc", "wk_pr_auc", "brier", "pcoc", "ece"]].round(3).to_string(index=False))
    return res


if __name__ == "__main__":
    main()
