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

    # 3) 반사실 분해: 지연율 상승 중 '약속 단축'과 '운송 정체'의 기여 (2요인 Shapley 분해)
    #    지연 ⇔ 실제 소요일(구매일→수령일) > 약속 일수 이므로 두 요인을 1월 수준으로 되돌려 재계산한다.
    #    약속 → 고객 주별 1월 약속 일수 중앙값,  속도 → 고객 주별 월평균 소요일을 1월 평균으로 평행 이동
    month = p.dt.month
    promised = d["promised"]
    actual = (df["order_delivered_customer_date"].dt.normalize() - p.dt.normalize()).dt.days
    assert ((actual > promised).astype(int) == df["is_late"]).all()
    cs = df["customer_state"]
    jan = month == 1
    jan_prom = cs.map(promised[jan].groupby(cs[jan]).median()).fillna(promised[jan].median())
    jan_speed = cs.map(actual[jan].groupby(cs[jan]).mean())
    rows = []
    for m in [1, 2, 3]:
        s_ = month == m
        shift = actual[s_].groupby(cs[s_]).transform("mean") - jan_speed[s_]
        f = {("now", "now"): (actual[s_] > promised[s_]).mean(),
             ("jan", "now"): (actual[s_] > jan_prom[s_]).mean(),
             ("now", "jan"): ((actual[s_] - shift) > promised[s_]).mean(),
             ("jan", "jan"): ((actual[s_] - shift) > jan_prom[s_]).mean()}
        promise_eff = 0.5 * ((f[("now", "jan")] - f[("jan", "jan")]) + (f[("now", "now")] - f[("jan", "now")]))
        speed_eff = 0.5 * ((f[("jan", "now")] - f[("jan", "jan")]) + (f[("now", "now")] - f[("now", "jan")]))
        rows.append({"month": m, "late_rate": f[("now", "now")], "if_jan_promise": f[("jan", "now")],
                     "if_jan_speed": f[("now", "jan")], "if_both_jan": f[("jan", "jan")],
                     "promise_shortening_pp": promise_eff * 100, "transit_slowdown_pp": speed_eff * 100,
                     # 두 요인을 되돌려도 남는 차이 (주문 구성, 소요일 분산 확대, 1월 중앙값 근사 오차)
                     "other_pp": (f[("jan", "jan")] - (actual[jan] > promised[jan]).mean()) * 100,
                     "promised_mean": promised[s_].mean(), "actual_mean": actual[s_].mean()})
    decomp = pd.DataFrame(rows)
    decomp.round(4).to_csv(config.OUTPUT_DIR / "eda_counterfactual_decomposition.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    base = (actual[jan] > promised[jan]).mean() * 100
    xs = np.arange(2)
    sub = decomp[decomp["month"] > 1]
    ax.bar(xs, [base] * 2, color="#d0d0d0", label="1월 수준")
    ax.bar(xs, sub["other_pp"], bottom=base, color="#a0a0a0", label="기타 (주문 구성·분산 변화)")
    b2 = ax.bar(xs, sub["transit_slowdown_pp"], bottom=base + sub["other_pp"], color=COLORS["A"],
                label="운송 정체")
    b3 = ax.bar(xs, sub["promise_shortening_pp"], bottom=base + sub["other_pp"] + sub["transit_slowdown_pp"],
                color=COLORS["B"], label="약속 기간 단축")
    for bars in [b2, b3]:
        ax.bar_label(bars, labels=[f"{v:.1f}%p" for v in bars.datavalues], label_type="center", fontsize=8,
                     color="white")
    ax.set_xticks(xs, ["2월", "3월"])
    ax.set_ylabel("지연율 (%)")
    ax.set_title("지연율 상승의 반사실 분해 — 2월은 운송, 3월은 약속 단축이 주도")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, FIG / "eda_counterfactual.png")

    # 4) 지연 심각도
    late_days = df.loc[df["is_late"] == 1, "delay_days"]
    sev = pd.cut(late_days, [0, 1, 3, 7, 14, 30, 365],
                 labels=["1일", "2~3일", "4~7일", "8~14일", "15~30일", "30일 초과"]).value_counts(
        normalize=True).sort_index()
    sev.round(4).to_csv(config.OUTPUT_DIR / "eda_delay_severity.csv")

    print(weekly.round(2).to_string())
    print("\n반사실 분해 (%p):")
    print(decomp.round(3).to_string(index=False))
    print("\n지연 심각도:", sev.round(3).to_dict(), "| 중앙값", late_days.median(), "일")
    print(f"예정일 당일 수령 비율 (날짜/시각 판정이 갈리는 경계): "
          f"{(df['order_delivered_customer_date'].dt.normalize() == df['order_estimated_delivery_date']).mean():.4f}")
    print(f"최종 수령 시각: {df['order_delivered_customer_date'].max()} (3월 주문 라벨 절단 없음)")
    print(f"\n지연 주문 조치 여유 중앙값: A {lead_a.median():.0f}일, B {lead_b.median():.0f}일")
    print("인계 시점에 이미 예정일을 넘긴 주문 비율: "
          f"{(df['order_delivered_carrier_date'].dt.normalize() > df['order_estimated_delivery_date']).mean():.4f}")


if __name__ == "__main__":
    main()
