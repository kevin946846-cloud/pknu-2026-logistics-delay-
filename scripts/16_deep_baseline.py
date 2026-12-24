"""최신 딥러닝 기준 모델과의 비교: FT-Transformer (Gorishniy et al., 2021) — 같은 입력·분할·지표.

    pip install "jax[cpu]" optax                 # 선택 의존성 (이 비교에만 필요)
    python scripts/16_deep_baseline.py           # 약 10~20분 (CPU)

- 입력: 최종 LightGBM 과 같은 피처 (A: 실시간 집계 없음, B: 실시간 집계 포함, 같은 드리프트 피처 제외)
- 분할: 3월 매주 월요일 재학습(5회), 학습 표본은 그 시점에 라벨이 확정된 주문, 평가는 본문과 같은 4개 주 평균
- 설정: 논문 기본 구조를 데이터 크기에 맞게 줄임 (d=32, 2층, 4헤드). 배치 크기(학습 단계 수)는 다른 모델과 같이
  2월 3폴드 롤링 CV의 PR-AUC로만 골랐다. 조기 종료는 학습 주문 중 시간상 마지막 15%로만 판단(미래 정보 없음).
  3월은 보고에만 썼다.
- 시드 3개 평균과 표준편차를 함께 보고한다.
- TFT·N-BEATS 를 쓰지 않은 이유: 둘 다 하나의 시계열의 미래 값을 예측하는 모델이라, 주문 한 건씩 지연 여부를 가리는
  이 과제(표 형태 분류)에 맞지 않는다. 표 데이터용 최신 딥러닝 구조가 FT-Transformer 다.

출력: outputs/deep_baseline.csv, deep_baseline_cv.csv
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from src.evaluate import evaluate_within_periods  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.ft_transformer import FTTransformerClassifier  # noqa: E402
from src.validation import period_mask, train_mask_at  # noqa: E402

OUT = config.OUTPUT_DIR
OUT.mkdir(parents=True, exist_ok=True)
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
SETS = {"A": dict(realtime=False, drop=DRIFT), "B": dict(realtime=True, drop=DRIFT)}
SEEDS = [42, 7, 2024]
GRID = {"batch 512": dict(batch_size=512, max_epochs=40, patience=5),
        "batch 128": dict(batch_size=128, max_epochs=100, patience=10),
        "batch 64": dict(batch_size=64, max_epochs=100, patience=10)}


def main():
    df = add_label(load_raw())
    y = df["is_late"]
    te = period_mask(df, config.TEST_START, config.TEST_END)
    week = pd.cut(df.loc[te, "order_purchase_timestamp"],
                  pd.to_datetime(config.WEEKLY_RETRAIN_STARTS[:-1] + [config.TEST_END]),
                  right=False).astype(str).values  # 본문과 같게 3/29~31 은 마지막 주에 합침
    starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
    rows, cv_rows = [], []
    for sc in "AB":
        num, cat = feature_lists(sc, **SETS[sc])
        X = build_features(df, sc, realtime=SETS[sc]["realtime"])[num + cat]
        dcol = config.DECISION_COL[sc]
        cv = []
        for name, kw in GRID.items():  # 2월 롤링 CV 로 설정 선택
            for k, (fs, fe) in enumerate(config.CV_FOLDS):
                tr, va = train_mask_at(df, fs), period_mask(df, fs, fe)
                m = FTTransformerClassifier(num, cat, seed=SEEDS[0], **kw).fit(X[tr], y[tr], order=df.loc[tr, dcol].values)
                p = m.predict_proba(X[va])[:, 1]
                cv.append({"scenario": sc, "config": name, "fold": k, "cv_pr_auc": average_precision_score(y[va], p),
                           "cv_roc_auc": roc_auc_score(y[va], p)})
                print(sc, name, k, round(cv[-1]["cv_pr_auc"], 3), round(cv[-1]["cv_roc_auc"], 3), flush=True)
        cvd = pd.DataFrame(cv)
        cv_rows.append(cvd)
        best = cvd.groupby("config")["cv_pr_auc"].mean().idxmax()
        print(sc, "선택:", best, flush=True)
        for seed in SEEDS:
            t0 = time.time()
            p = pd.Series(np.nan, index=df.index)
            epochs = []
            for s, e in zip(starts[:-1], starts[1:]):
                wk = period_mask(df, s, e)
                tr = train_mask_at(df, s)
                m = FTTransformerClassifier(num, cat, seed=seed, **GRID[best]).fit(X[tr], y[tr], order=df.loc[tr, dcol].values)
                p[wk] = m.predict_proba(X[wk])[:, 1]
                epochs.append(m.epochs_)
            r = evaluate_within_periods(y[te].values, p[te].values, week)
            rows.append({"scenario": sc, "model": "FT-Transformer", "config": best, "seed": seed, **r,
                         "epochs": "/".join(map(str, epochs)), "minutes": round((time.time() - t0) / 60, 1)})
            print(sc, seed, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, epochs, flush=True)
    out = pd.DataFrame(rows)
    ref = pd.read_csv(OUT / "test_results.csv")
    ref = ref[(ref["protocol"] == "weekly") & ref["model"].isin(["lightgbm", "survival_aft", "ensemble_lgb_survival",
                                                                  "logistic_regression", "random_forest"])]
    out.to_csv(OUT / "deep_baseline.csv", index=False)
    pd.concat(cv_rows).to_csv(OUT / "deep_baseline_cv.csv", index=False)
    print(pd.concat(cv_rows).groupby(["scenario", "config"])[["cv_pr_auc", "cv_roc_auc"]].mean().round(3).to_string())
    summ = out.groupby("scenario")[["wk_roc_auc", "wk_pr_auc", "wk_precision@top10%"]].agg(["mean", "std"]).round(4)
    print(summ.to_string())
    print(ref[["scenario", "model", "wk_roc_auc", "wk_pr_auc", "wk_precision@top10%"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
