"""운영 모니터링 시뮬레이션 (3월을 실제 운영처럼 돌려 보기).

    python scripts/07_monitoring.py      (02 실행 후)

1) 주별 피처 분포 변화(PSI) — 어떤 피처가 언제 흔들렸나
2) 예측 수준 추적 — 3월 말 시점에 확정된 라벨로 본 '예측/실제' 비율
3) 배송 중 주문 재평가 효과 — 판단 시점 확률 vs '아직 안 왔다'를 반영한 확률
출력: outputs/monitor_*.csv, docs/figures/monitor_*.png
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
from src.evaluate import expected_calibration_error  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.monitoring import PSI_ALERT, PSI_WARN, feature_drift, prediction_level_tracking  # noqa: E402
from src.pipeline import DelayRiskModel  # noqa: E402
from src.plotting import COLORS, plt, save  # noqa: E402

OUT, FIG = config.OUTPUT_DIR, config.ROOT / "docs" / "figures"
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")


def main():
    orders = load_raw()
    df = add_label(orders)

    # 1) PSI — 시나리오 B 의 LightGBM 입력 피처 기준 (실시간 피처 포함)
    X = build_features(df, "B", realtime=True)
    n, c = feature_lists("B", realtime=True, drop=DRIFT)
    # 실시간 상태 지표(kn_*, slack_*)는 '지금 운송망 상태' 자체라서 주마다 바뀌는 것이 정상이고
    # (같은 주·경로 주문은 거의 같은 값), PSI 가 수치상 폭증한다 → 분포 비교 대상에서 빼고 시계열로 본다.
    # PSI 는 주문 자체의 속성(지역·상품·약속 기간·인계 소요 등)에만 적용한다.
    n = [f for f in n if not f.startswith(("kn_", "slack_"))]
    t = df["order_delivered_carrier_date"]
    weeks = pd.date_range("2018-02-05", "2018-03-26", freq="7D")
    drift_rows = []
    for w in weeks:
        d = feature_drift(X[n + c], t, w, top=len(n + c))
        d["week"] = w.date()
        drift_rows.append(d)
    drift = pd.concat(drift_rows)
    drift.to_csv(OUT / "monitor_feature_drift.csv", index=False)
    summary = drift.groupby("week").agg(max_psi=("psi", "max"), n_alert=("status", lambda s: (s == "경보").sum()),
                                        n_warn=("status", lambda s: (s == "주의").sum()))
    top = drift.sort_values("psi", ascending=False).groupby("week").head(3)
    print("=== 1) 주별 피처 분포 변화 (B, 직전 4주 대비) ===")
    print(summary.to_string())
    print(top[["week", "feature", "psi", "status"]].round(3).to_string(index=False))

    # 2) 예측 수준 추적 — 02 의 주간 재학습 예측(B 생존 확률) 사용
    p = pd.read_csv(OUT / "predictions_B.csv")
    te = df.index[df["order_purchase_timestamp"] >= config.TEST_START]
    scores = pd.Series(p["p_survival_aft"].values, index=te)
    lvl = prediction_level_tracking(df, scores, config.DECISION_COL["B"], "2018-04-15")
    lvl.round(3).to_csv(OUT / "monitor_prediction_level.csv")
    print("\n=== 2) 예측 수준 추적 (4/15 시점 확정 라벨 기준) ===")
    print(lvl.round(2).to_string())

    # 3) 배송 중 주문 재평가
    rows = []
    for sc in "AB":
        for fit_day, eval_days in [("2018-03-05", ["2018-03-08", "2018-03-12"]),
                                   ("2018-03-19", ["2018-03-22", "2018-03-26"])]:
            m = DelayRiskModel(sc).fit(orders, fit_day)
            for d in eval_days:
                tr = m.predict_in_transit(orders, d)
                tr = tr[~tr["already_overdue"]]  # 이미 예정일이 지난 주문(지연 확정)은 제외하고 평가
                y = df.set_index("order_id").loc[tr["order_id"], "is_late"].values
                rows.append({"scenario": sc, "model_as_of": fit_day, "as_of": d, "orders": len(tr),
                             "late_rate": y.mean(),
                             "auc_at_decision": roc_auc_score(y, tr["late_prob_at_decision"]),
                             "auc_now": roc_auc_score(y, tr["late_prob_now"]),
                             "ap_at_decision": average_precision_score(y, tr["late_prob_at_decision"]),
                             "ap_now": average_precision_score(y, tr["late_prob_now"]),
                             "ece_at_decision": expected_calibration_error(y, tr["late_prob_at_decision"].values),
                             "ece_now": expected_calibration_error(y, tr["late_prob_now"].values)})
    it = pd.DataFrame(rows)
    it.to_csv(OUT / "monitor_in_transit.csv", index=False)
    print("\n=== 3) 배송 중 주문 재평가 (이미 예정일 지난 주문 제외) ===")
    print(it.round(3).to_string(index=False))

    # 그림
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    piv = drift.pivot_table(index="week", columns="feature", values="psi")
    # 달력 효과(공휴일·요일)는 카니발 등으로 예상된 변화라 그림에서 제외하고 본문에서 설명
    calendar = ("holidays_in_window", "handover_dow", "purchase_dow", "purchase_is_weekend")
    shown = [f for f in piv.max().sort_values(ascending=False).index if f not in calendar][:5]
    for f in shown:
        ax[0].plot(pd.to_datetime(piv.index), piv[f], "o-", ms=3, label=f)
    ax[0].axhline(PSI_ALERT, color="r", ls="--", lw=1)
    ax[0].axhline(PSI_WARN, color="orange", ls=":", lw=1)
    ax[0].set(title="주문 속성 분포 변화 (PSI, 직전 4주 대비, 달력 효과 제외)", ylabel="PSI")
    ax[0].text(pd.to_datetime(piv.index).min(), PSI_ALERT + 0.01, "경보 0.25", fontsize=7, color="r")
    ax[0].legend(fontsize=7)
    ax[0].tick_params(axis="x", rotation=30)
    lab = [f"{r.scenario} {r.as_of[5:]}" for r in it.itertuples()]
    xs = np.arange(len(it))
    ax[1].bar(xs - 0.2, it["auc_at_decision"], 0.4, color=COLORS["rule"], label="판단 시점 확률")
    ax[1].bar(xs + 0.2, it["auc_now"], 0.4, color=COLORS["B"], label="'아직 안 왔다' 반영 확률")
    ax[1].set_xticks(xs, lab, fontsize=7, rotation=30)
    ax[1].set_ylim(0.6, 0.85)
    ax[1].set(title="배송 중 주문 재평가 — ROC-AUC", ylabel="ROC-AUC")
    ax[1].legend(fontsize=8)
    save(fig, FIG / "monitor_overview.png")


if __name__ == "__main__":
    main()
