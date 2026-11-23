"""탐색적 분석: 지연율 상승 원인 분해, 예측 시점별 조치 여유.

    python scripts/01_eda.py   → docs/figures/eda_*.png, outputs/eda_weekly.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.plotting import COLORS, plt, save  # noqa: E402

FIG = config.ROOT / "docs" / "figures"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    df = add_label(load_raw())
    p = df["order_purchase_timestamp"]
    d = pd.DataFrame({
        "week": p.dt.to_period("W").dt.start_time,
        "late": df["is_late"],
        "promised": (df["order_estimated_delivery_date"] - p.dt.normalize()).dt.days,
        "handover": (df["order_delivered_carrier_date"] - df["order_approved_at"]).dt.total_seconds() / 86400,
        "transit": (df["order_delivered_customer_date"] - df["order_delivered_carrier_date"]).dt.total_seconds() / 86400,
        "actual": (df["order_delivered_customer_date"] - p).dt.total_seconds() / 86400,
        "sp": np.where(df["customer_state"] == "SP", "SP(상파울루)", "그 외 주"),
    })
    weekly = d.groupby("week").agg(
        orders=("late", "size"), late_rate=("late", "mean"), promised_mean=("promised", "mean"),
        handover_mean=("handover", "mean"), transit_mean=("transit", "mean"), actual_mean=("actual", "mean"))
    weekly.round(3).to_csv(config.OUTPUT_DIR / "eda_weekly.csv")

    # 1) 지연율 상승 원인 분해: 약속 기간 vs 실제 소요 (인계 + 운송)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    w = weekly.index
    ax[0].plot(w, weekly["promised_mean"], "o-", label="약속 배송 기간 (구매→예정일)", color="#555")
    ax[0].plot(w, weekly["actual_mean"], "o-", label="실제 소요 (구매→수령)", color=COLORS["B"])
    ax[0].plot(w, weekly["transit_mean"], "s--", label="  └ 운송 구간 (인계→수령)", color=COLORS["A"])
    ax[0].plot(w, weekly["handover_mean"], "^--", label="  └ 판매자 인계 (승인→인계)", color=COLORS["rule"])
    ax[0].set_title("약속 기간은 28→22일로 짧아지고, 운송은 10→16일로 느려졌다")
    ax[0].set_ylabel("일")
    ax[0].legend(fontsize=8, loc="center right")
    ax[0].tick_params(axis="x", rotation=30)
    for name, g in d.groupby("sp"):
        r = g.groupby("week")["late"].mean()
        ax[1].plot(r.index, r.values * 100, "o-", label=name)
    ax[1].plot(w, weekly["late_rate"] * 100, "k--", lw=1, label="전체")
    ax[1].set_title("주별 지연율(%) — SP 외 지역에서 급등")
    ax[1].legend(fontsize=8)
    ax[1].tick_params(axis="x", rotation=30)
    save(fig, FIG / "eda_delay_decomposition.png")

    # 2) 예측 시점별 조치 여유: 지연 주문의 판단 시점 → 예정일까지 남은 일수
    late = df[df["is_late"] == 1]
    lead_a = (late["order_estimated_delivery_date"] - late["order_approved_at"].dt.normalize()).dt.days
    lead_b = (late["order_estimated_delivery_date"] - late["order_delivered_carrier_date"].dt.normalize()).dt.days
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.arange(-5, 50, 2)
    ax.hist(lead_a, bins=bins, alpha=0.6, label=f"A 승인 직후 (중앙값 {lead_a.median():.0f}일)", color=COLORS["A"])
    ax.hist(lead_b, bins=bins, alpha=0.6, label=f"B 인계 직후 (중앙값 {lead_b.median():.0f}일)", color=COLORS["B"])
    ax.set_xlabel("지연 주문의 판단 시점 → 배송 예정일까지 남은 일수 (조치 가능 기간)")
    ax.set_ylabel("주문 수")
    ax.legend()
    save(fig, FIG / "eda_action_window.png")

    print(weekly.round(2).to_string())
    print(f"\n지연 주문 조치 여유 중앙값: A {lead_a.median():.0f}일, B {lead_b.median():.0f}일")
    print("인계 시점에 이미 예정일을 넘긴 주문 비율: "
          f"{(df['order_delivered_carrier_date'].dt.normalize() > df['order_estimated_delivery_date']).mean():.4f}")


if __name__ == "__main__":
    main()
