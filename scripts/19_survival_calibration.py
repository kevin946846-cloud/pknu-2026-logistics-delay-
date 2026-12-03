"""생존 분포 전체 보정 점검: D-Calibration (Haider 외 2020, JMLR)과 분위 포함률.

    python scripts/19_survival_calibration.py      # 약 2분

예정일 한 시점의 ECE 는 '지연 확률'만 본다. 배송 중 재평가 S(τ)/S(e)와 약속 엔진(임의 분위)은 소요시간 분포 전체를 쓰므로,
분포 전체가 맞는지 따로 확인한다.
- 각 평가 주문의 실제 소요 일수 d (판단 시각 → 수령)에서 예측 생존확률 u = S(d|x) = 1 − Φ((ln d − μ)/σ) 를 구한다.
  분포가 맞으면 u ~ Uniform(0,1) (확률 적분 변환). 10개 구간 히스토그램의 χ² 적합도 검정이 D-Calibration 이다.
- 평가 주문은 모두 수령이 확정된 주문이라 중도절단이 없다 (사후 평가). 학습은 본문과 같이 배송 중 주문을 중도절단으로 포함.
- 분위 포함률: 예측 p 분위 안에 실제로 들어온 비율 (p = 0.1~0.9). 이상적이면 p 와 같다.
- 기간: 2월 3폴드(선택 기간)와 3월 매주 재학습(보고 전용). 설정은 본문 그대로 (σ: A 0.7, B 0.8), 다시 고르지 않는다.
- 표본이 수천 건이면 χ² 검정은 아주 작은 차이도 기각한다. 그래서 최대 구간 편차(%p)와 분위 포함률 오차도 함께 본다.
출력: outputs/survival_dcal.csv (기간·주별 요약), outputs/survival_dcal_bins.csv, outputs/survival_quantile_coverage.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chisquare, norm

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.survival import MIN_DAYS, SurvivalDelayModel  # noqa: E402
from src.validation import period_mask  # noqa: E402

DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
SURV_SET = dict(realtime=False, drop=DRIFT)  # 05_robustness.py 와 같은 생존 모델 입력
PS = np.round(np.arange(0.1, 1.0, 0.1), 1)


def pit(df, X, sc, fit_at, idx):
    dcol = config.DECISION_COL[sc]
    m = SurvivalDelayModel(dcol, **config.SURVIVAL_SETTINGS[sc]).fit(df, X, fit_at)
    mu = m.predict_mu(X.loc[idx])
    sigma = m.params["aft_loss_distribution_scale"]
    d = ((df.loc[idx, "order_delivered_customer_date"] - df.loc[idx, dcol]).dt.total_seconds() / 86400).clip(MIN_DAYS)
    return 1 - norm.cdf((np.log(d.values) - mu) / sigma)


def summarize(u, label):
    counts = np.histogram(u, bins=np.linspace(0, 1, 11))[0]
    freq = counts / counts.sum()
    cover = {f"q{int(p * 100)}": float((u >= 1 - p).mean()) for p in PS}  # d ≤ q_p ⇔ S(d) ≥ 1 − p
    return {"기간": label, "n": int(len(u)), "chi2_p": float(chisquare(counts).pvalue),
            "최대 구간 편차 %p": round(100 * float(np.abs(freq - 0.1).max()), 2),
            "분위 포함률 평균 오차 %p": round(100 * float(np.mean([abs(cover[f'q{int(p * 100)}'] - p) for p in PS])), 2),
            "q80 포함률": round(cover["q80"], 3), "q50 포함률": round(cover["q50"], 3)}, freq, cover


def main():
    df = add_label(load_raw())
    rows, bins, covers = [], [], []
    for sc in "AB":
        X = build_features(df, sc, realtime=True)[sum(feature_lists(sc, **SURV_SET), [])]
        plan = [(f"2월 CV 폴드{k + 1}", s, s, e) for k, (s, e) in enumerate(config.CV_FOLDS)]
        starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
        plan += [(f"3월 {s[5:]} 주", s, s, e) for s, e in zip(starts[:-1], starts[1:])]
        pooled = {"2월 CV": [], "3월": []}
        for label, fit_at, s, e in plan:
            idx = df.index[period_mask(df, s, e)]
            u = pit(df, X, sc, fit_at, idx)
            pooled["2월 CV" if label.startswith("2월") else "3월"].append(u)
            r, f, c = summarize(u, label)
            rows.append({"시나리오": sc, **r})
        for name, us in pooled.items():
            r, f, c = summarize(np.concatenate(us), name + " 전체")
            rows.append({"시나리오": sc, **r})
            bins += [{"시나리오": sc, "기간": name, "구간": f"{k / 10:.1f}~{(k + 1) / 10:.1f}", "비율": round(v, 4)}
                     for k, v in enumerate(f)]
            covers += [{"시나리오": sc, "기간": name, "명목 분위": float(p), "실제 포함률": round(c[f"q{int(p * 100)}"], 4)}
                       for p in PS]
    out = pd.DataFrame(rows)
    out.to_csv(config.OUTPUT_DIR / "survival_dcal.csv", index=False)
    pd.DataFrame(bins).to_csv(config.OUTPUT_DIR / "survival_dcal_bins.csv", index=False)
    pd.DataFrame(covers).to_csv(config.OUTPUT_DIR / "survival_quantile_coverage.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    print(pd.DataFrame(covers).pivot_table(index="명목 분위", columns=["시나리오", "기간"], values="실제 포함률").round(3))


if __name__ == "__main__":
    main()
