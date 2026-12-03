"""LightGBM 도 배송 중 주문으로 배울 수 있나: 생존 스태킹 (Craig, Zhong & Tibshirani 2021) — 2월 선택, 3월 보고.

    python scripts/22_survival_stacking.py      # 약 5~10분

현재 LightGBM 은 예정일이 지난(라벨 확정) 주문만 학습한다 (3/1 기준 5,619건). 생존 스태킹은 소요 기간을 2일 구간으로
나누고, 주문마다 '그 구간 시작까지 아직 안 왔는가'인 행을 만들어(배송 중 주문은 경과한 구간까지만) 구간별 도착 확률
(이산 위험)을 보통 분류기로 학습한다. 그러면 배송 중 주문도 '최소 이만큼 걸렸다'는 정보를 분류기에 줄 수 있다.
  지연 확률 = P(소요 ≥ τ) = Π_{k: 구간 k 끝 ≤ τ} (1 − h_k(x))   (τ = 판단 시각부터 예정일 다음날까지)
- 입력: 최종 LightGBM 과 같은 피처 + 구간 번호. 분류기 설정은 최종 LightGBM 그대로 (다시 튜닝하지 않음).
- 학습 표본: 생존 모델과 같다 (판단 시각 < T 인 모든 주문, 워밍업 제외, 배송 중이면 중도절단).
- 채택 규칙(기존과 같음): 2월 3개 폴드 모두에서 라벨 확정 LightGBM 의 PR-AUC 를 넘을 때만 앙상블 교체 후보.
출력: outputs/survival_stacking.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.evaluate import evaluate_within_periods  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.models import lgb_for  # noqa: E402
from src.survival import late_threshold_days, survival_targets  # noqa: E402
from src.validation import period_mask, train_mask_at  # noqa: E402

DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
SETS = {"A": dict(realtime=False, drop=DRIFT), "B": dict(realtime=True, drop=DRIFT)}
BIN = 2.0      # 일
K_MAX = 40     # 80일까지 (그 이후는 마지막 구간에 합침)


def stack(X, lo, hi):
    """주문 → (주문, 구간 k) 행. 구간 k = [kB, (k+1)B). 도착한 구간에서 y=1, 그 전 구간은 y=0.
    배송 중(hi=inf)이면 경과 시간 lo 가 끝나기 전까지의 구간만 y=0 으로 넣는다."""
    done = np.isfinite(hi)
    k_event = np.minimum(np.floor(lo / BIN), K_MAX - 1).astype(int)
    n_rows = np.where(done, k_event + 1, np.minimum(np.floor(lo / BIN), K_MAX).astype(int))
    rep = np.repeat(np.arange(len(X)), n_rows)
    k = np.concatenate([np.arange(n) for n in n_rows])
    y = (done[rep] & (k == k_event[rep])).astype(int)
    Xs = X.iloc[rep].reset_index(drop=True).assign(k_bin=k)
    return Xs, y


def predict_late(model, X, tau):
    """S(τ) = 구간 끝이 τ 이하인 구간들을 모두 '안 왔음'으로 통과할 확률."""
    n = len(X)
    surv = np.ones(n)
    kmax = int(min(np.ceil(np.max(tau) / BIN), K_MAX))
    for k in range(kmax):
        h = model.predict_proba(X.assign(k_bin=k))[:, 1]
        end = (k + 1) * BIN
        surv = np.where(end <= tau, surv * (1 - h), surv)  # 구간 전체가 τ 안에 있을 때만 곱함
    return surv


def main():
    df = add_label(load_raw())
    y = df["is_late"]
    rows = []
    for sc in "AB":
        num, cat = feature_lists(sc, **SETS[sc])
        X = build_features(df, sc, realtime=SETS[sc]["realtime"])[num + cat]
        dcol = config.DECISION_COL[sc]
        plan = [(f"2월 폴드{k + 1}", s, e) for k, (s, e) in enumerate(config.CV_FOLDS)]
        starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
        march = pd.Series(np.nan, index=df.index)
        march_base = pd.Series(np.nan, index=df.index)
        for label, s, e in plan + [("3월", s, e) for s, e in zip(starts[:-1], starts[1:])]:
            ev = period_mask(df, s, e)
            use, lo, hi, _ = survival_targets(df, dcol, s, "censored")
            Xs, ys = stack(X[use], lo[use], hi[use])
            m = lgb_for(sc)(Xs, ys)
            p_stack = predict_late(m, X[ev], late_threshold_days(df.loc[ev], dcol))
            tr = train_mask_at(df, s)
            p_base = lgb_for(sc)(X[tr], y[tr]).predict_proba(X[ev])[:, 1]
            if label == "3월":
                march[ev], march_base[ev] = p_stack, p_base
                continue
            for name, p in [("생존 스태킹 LightGBM", p_stack), ("라벨 확정 LightGBM (현재)", p_base)]:
                rows.append({"시나리오": sc, "기간": label, "모델": name, "PR-AUC": average_precision_score(y[ev], p),
                             "ROC-AUC": roc_auc_score(y[ev], p), "학습 행": len(Xs) if "스태킹" in name else int(tr.sum()),
                             "학습 주문": int(use.sum()) if "스태킹" in name else int(tr.sum())})
            print(sc, label, round(rows[-2]["PR-AUC"], 3), round(rows[-1]["PR-AUC"], 3), rows[-2]["학습 행"], flush=True)
        te = period_mask(df, config.TEST_START, config.TEST_END)
        week = pd.cut(df.loc[te, "order_purchase_timestamp"],
                      pd.to_datetime(config.WEEKLY_RETRAIN_STARTS[:-1] + [config.TEST_END]), right=False).astype(str).values
        for name, p in [("생존 스태킹 LightGBM", march), ("라벨 확정 LightGBM (현재)", march_base)]:
            r = evaluate_within_periods(y[te].values, p[te].values, week)
            rows.append({"시나리오": sc, "기간": "3월 (보고, 주별 평균)", "모델": name, "PR-AUC": r["wk_pr_auc"],
                         "ROC-AUC": r["wk_roc_auc"], "ECE": r.get("wk_ece", np.nan)})
    out = pd.DataFrame(rows)
    feb = out[out["기간"].str.startswith("2월")].pivot_table(index=["시나리오", "기간"], columns="모델", values="PR-AUC")
    wins = (feb["생존 스태킹 LightGBM"] > feb["라벨 확정 LightGBM (현재)"]).groupby("시나리오").sum()
    out["2월 3폴드 모두 우위 (채택 후보)"] = out["시나리오"].map(wins == 3)
    out.to_csv(config.OUTPUT_DIR / "survival_stacking.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
