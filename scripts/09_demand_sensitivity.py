"""09. 약속 길이 ↔ 수요 반응 민감도 분석 (한계 L3).

데이터에는 '배송된 주문'만 있고 약속을 보고 구매를 포기한 고객은 없다. 그래서 약속을 늘렸을 때
줄어드는 수요는 이 데이터로 추정할 수 없다(식별 불가). 대신 문헌의 수요 탄력성 범위를 가정해서
"약속 엔진이 손익상 이득이 되려면 지연 1건이 미래 수요를 얼마나 깎아야 하는가(손익분기 λ*)"와
"(β, λ) 조합마다 어떤 정시율 목표가 최적인가"를 계산한다.

모형 (주문 i, Olist 약속 일수 d0, 엔진 약속 일수 d1):
  - 수요 유지율 w_i = exp(-β·(d1_i - d0_i))          β = 약속 1일당 수요 감소율
  - 지연 1건의 미래 손실 = λ 주문분 (재구매·리뷰 경로)
  - 순효과(주문 단위, Olist 대비) ΔV = Σw - N - λ·(Σ w·late1 - Σ late0)
  - 손익분기 λ* = (N - Σw) / (Σ late0 - Σ w·late1)   (주문 단위: 모든 주문의 가치가 같다고 봄)
  - 금액 가중 λ*_w = Σ(1-w)·p / Σ p·(late0 - w·late1)  (p = 주문 금액). 지연 비용 시나리오의 순효과(value_money)는
    금액 가중이므로, 시나리오와 비교할 때는 λ*_w 와 시나리오의 가중 λ̄_w 를 쓴다 (발표 자료·보고서 기준)

β 범위 (문헌):
  - Fisher, Gallino & Xu (2019, JMR): 영업일 1일 단축당 온라인 매출 +1.45% (기준 7영업일)
    → 달력일 환산 약 1.0%/일
  - Oblander & Jerath (2025, M&SOM, B2B): 약속 1일 개선당 수요 +1.82%, 1주 초과 구간에서 민감
    (Olist 약속은 평균 20일 이상이라 민감 구간에 해당)
  - Cui, Lu, Sun & Golden (2024, M&SOM 26(1)): 실제 배송 속도는 그대로 두고 '표시 약속'만 바꾼 자연실험.
    1일 빠른 약속 → 매출 +0.73%, 1일 느린 약속은 반대 방향으로 비슷한 효과. 우리 상황(약속만 바꿈)과
    가장 가까운 설계라 β = 0.73%/일 을 별도 시나리오로 둔다. 또 약속을 빠르게 하면 매출·이익은 늘지만
    반품 증가·고객 유지 감소 → λ > 0 의 근거. Deshpande & Pendem (2023, M&SOM): 물류 성과 → 평점 → 매출
λ 방향: 엔진이 지연을 줄이면(avoided>0) λ ≥ λ* 일 때 이득, 약속을 줄여 지연을 늘리면 λ ≤ λ* 일 때 이득.
2월로 목표를 고르고 3월로 보고한다(다른 실험과 동일한 규칙).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.plotting import COLORS, plt, save  # noqa: E402
from src.promise import backtest_engine  # noqa: E402

OUT, FIG = config.OUTPUT_DIR, config.ROOT / "docs" / "figures"
TARGETS = [0.80, 0.83, 0.85, 0.88, 0.90, 0.93, 0.95]
BETAS = {"0 (수요 무반응)": 0.0, "0.5%/일": 0.005, "0.73%/일 (Cui 외 2024, 표시 약속만 변경)": 0.0073,
         "1.0%/일 (Fisher 외 2019 환산)": 0.010,
         "1.8%/일 (Oblander & Jerath 2025)": 0.018}
LAMBDAS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]

# 지연 1건 비용 분해 (우리가 정한 시나리오 가정. 문헌 근거: Gartner 2024 건당 처리비 US$13.50/1.84,
# Ravula 2022 평점 −0.70점, Cabral & Hortaçsu 2010, Nosko & Tadelis 2015/2026, Tapia 외 2024).
# fixed_brl: 지연 1건당 현금 비용(R$) = 문의 처리 + 보상·반품·분쟁. 주문 공헌이익(CM)으로 나누면 배수가 됨
# future_orders: 재구매 상실 + 평점 경로로 잃는 미래 주문 수(주문 1건 CM 단위, CM 가정과 무관)
LAMBDA_SCENARIOS = {
    "보수 (Olist 단일 창구)": {"fixed_brl": 1.00 + 2.00, "future_orders": 0.050 + 0.018},
    "기본 (통합 마켓플레이스)": {"fixed_brl": 3.50 + 6.40, "future_orders": 0.200 + 0.084},
    "공격 (활성 생태계·신규 셀러)": {"fixed_brl": 6.00 + 14.50, "future_orders": 0.600 + 0.211},
}
CM_RATES = [0.15, 0.20, 0.25, 0.30]


def value_money(per, beta, fixed_brl, future_orders, cm_rate):
    """주문별 공헌이익(= 상품가 × cm_rate)으로 환산한 Olist 대비 순효과, 총 공헌이익 대비 %.
    잃은 주문은 그 주문의 공헌이익을, 지연 1건은 (현금 비용 + 미래 주문 × 그 주문 공헌이익)을 잃는다."""
    cm = per["price_total"] * cm_rate
    w = np.exp(-beta * (per["promise_days"] - per["olist_days"]))
    late_cost = fixed_brl + future_orders * cm
    dv = ((w - 1) * cm).sum() - (late_cost * (w * per["late"] - per["olist_late"])).sum()
    return dv / cm.sum() * 100


def value(per, beta, lam):
    """Olist 약속 대비 주문 1건당 순효과(주문 단위). 양수면 엔진이 이득."""
    w = np.exp(-beta * (per["promise_days"] - per["olist_days"]))
    n = len(per)
    dv = w.sum() - n - lam * ((w * per["late"]).sum() - per["olist_late"].sum())
    lost = n - w.sum()
    avoided = per["olist_late"].sum() - (w * per["late"]).sum()
    lam_star = lost / avoided if abs(avoided) > 1e-9 else np.nan
    return dv / n, lost / n, avoided / n, lam_star


def break_even_weighted(per, beta):
    """금액 가중 손익분기 λ*_w. 지연 1건 비용을 '그 주문 공헌이익의 λ배'로 둘 때 순효과가 0이 되는 λ.
    value_money 와 같은 가중(주문 금액)이라, 아래 lambda_weighted 와 바로 비교할 수 있다
    (λ̄_w > λ*_w ⇔ value_money > 0, 지연을 줄이는 경우). 공헌이익률은 분자·분모에서 약분된다."""
    w = np.exp(-beta * (per["promise_days"] - per["olist_days"]))
    p = per["price_total"]
    avoided = (p * (per["olist_late"] - w * per["late"])).sum()
    return ((1 - w) * p).sum() / avoided if abs(avoided) > 1e-9 else np.nan


def lambda_weighted(per, beta, fixed_brl, future_orders, cm_rate):
    """시나리오의 지연 비용을 같은 금액 가중 λ로 환산: Σ c_i Δ_i / Σ cm_i Δ_i (Δ_i = 줄어든 지연)."""
    w = np.exp(-beta * (per["promise_days"] - per["olist_days"]))
    cm = per["price_total"] * cm_rate
    d = per["olist_late"] - w * per["late"]
    return ((fixed_brl + future_orders * cm) * d).sum() / (cm * d).sum()


def wins_if(lost, avoided):
    """엔진이 Olist 약속보다 나은 λ 범위."""
    if avoided > 0:
        return "λ ≥ λ*" if lost > 0 else "항상 이득"
    return "λ ≤ λ*" if lost < 0 else "항상 손해"


def main():
    orders = load_raw()
    periods = {"2월 (선택용)": ("2018-02-12", config.TEST_START), "3월 (평가)": (config.TEST_START, config.TEST_END)}
    cache = OUT / "demand_per_order.csv"
    if cache.exists() and "--rerun" not in sys.argv:          # 백테스트(약 4분) 결과 재사용
        allp = pd.read_csv(cache, index_col=0)
        pers = {(p, t): g.drop(columns=["period", "target"]) for (p, t), g in allp.groupby(["period", "target"])}
    else:
        pers = {}
        for period, (s0, e0) in periods.items():
            for t in TARGETS:
                _, per = backtest_engine(orders, s0, e0, detail=True, target_on_time=t)
                pers[(period, t)] = per
        pd.concat([g.assign(period=p, target=t) for (p, t), g in pers.items()]).to_csv(cache)
    price = orders.set_index("order_id")["price_total"]
    for k in pers:
        pers[k] = pers[k].assign(price_total=price.reindex(pers[k].index).values)
    for (period, t), per in pers.items():
            print(f"{period} 목표 {t:.2f}: 정시율 {1 - per['late'].mean():.3f}, "
                  f"평균 약속 {per['promise_days'].mean():.2f}일 (Olist {per['olist_days'].mean():.2f}일)")

    # ------------------------------------------------ [1] 목표별 손익분기 λ*
    rows = []
    for (period, t), per in pers.items():
        base = {"period": period, "target": t, "on_time": 1 - per["late"].mean(),
                "olist_on_time": 1 - per["olist_late"].mean(), "mean_days": per["promise_days"].mean(),
                "olist_days": per["olist_days"].mean(),
                "share_longer": (per["promise_days"] > per["olist_days"]).mean()}
        for bname, b in BETAS.items():
            _, lost, avoided, lam_star = value(per, b, 0.0)
            rows.append({**base, "beta": bname, "lost_orders_pct": lost * 100,
                         "avoided_late_pct": avoided * 100, "break_even_lambda": lam_star,
                         "break_even_lambda_weighted": break_even_weighted(per, b),
                         "wins_if": wins_if(lost, avoided)})
    be = pd.DataFrame(rows)
    be.to_csv(OUT / "demand_break_even.csv", index=False)

    # ------------------------------------------------ [2] (β, λ)별 최적 목표: 2월로 고르고 3월 성과 보고
    opt = []
    for bname, b in BETAS.items():
        for lam in LAMBDAS:
            def v(period, t):
                return value(pers[(period, t)], b, lam)[0]
            feb = {t: v("2월 (선택용)", t) for t in TARGETS}
            best = max(feb, key=feb.get)
            mar_best = v("3월 (평가)", best)
            # Olist 그대로(ΔV=0)보다 나쁘면 '엔진 미적용'이 최적
            choose = best if feb[best] > 0 else None
            opt.append({"beta": bname, "lambda": lam, "best_target_feb": choose,
                        "feb_value_pct": max(feb[best], 0) * 100,
                        "mar_value_pct": (mar_best if choose else 0.0) * 100,
                        "mar_value_at_0.90_pct": v("3월 (평가)", 0.90) * 100})
    opt = pd.DataFrame(opt)
    opt.to_csv(OUT / "demand_optimal_target.csv", index=False)

    # ------------------------------------------------ [3] 권역별: 현재 채택 목표(0.90)에서 약속 변화와 λ*
    reg_rows = []
    per = pers[("3월 (평가)", 0.90)]
    for r, g in per.groupby("region"):
        _, lost, avoided, lam_star = value(g, BETAS["1.0%/일 (Fisher 외 2019 환산)"], 0.0)
        reg_rows.append({"region": r, "orders": len(g), "olist_days": g["olist_days"].mean(),
                         "engine_days": g["promise_days"].mean(), "olist_on_time": 1 - g["olist_late"].mean(),
                         "engine_on_time": 1 - g["late"].mean(), "lost_orders_pct_beta1": lost * 100,
                         "avoided_late_pct": avoided * 100, "break_even_lambda_beta1": lam_star})
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(OUT / "demand_region.csv", index=False)

    # ------------------------------------------------ [4] 권역별 차등 목표 q_g (2월로 권역마다 선택 → 3월 평가)
    # 근사: 권역 g 의 주문을 '전국 목표 q_g 로 돌린 백테스트'에서 가져온다. ACI 상태가 전국 공통이라
    # 권역별 목표로 엔진을 따로 돌린 결과와 완전히 같지는 않다(민감도 분석용 근사).
    def region_total(period, t, g, b, lam):
        per = pers[(period, t)]
        sub = per[per["region"] == g]
        return value(sub, b, lam)[0] * len(sub)

    regions = sorted(pers[("3월 (평가)", 0.90)]["region"].unique())
    n_mar = len(pers[("3월 (평가)", 0.90)])
    diff_rows = []
    for bname, b in BETAS.items():
        for lam in LAMBDAS:
            pick, mar_total = {}, 0.0
            for g in regions:
                feb = {t: region_total("2월 (선택용)", t, g, b, lam) for t in TARGETS}
                best = max(feb, key=feb.get)
                pick[g] = best if feb[best] > 0 else None      # None = 그 권역은 Olist 예정일 유지
                mar_total += region_total("3월 (평가)", best, g, b, lam) if pick[g] else 0.0
            u = opt[(opt["beta"] == bname) & (opt["lambda"] == lam)].iloc[0]
            diff_rows.append({"beta": bname, "lambda": lam,
                              **{f"q_{g}": pick[g] for g in regions},
                              "mar_value_diff_pct": mar_total / n_mar * 100,
                              "mar_value_uniform_pct": u["mar_value_pct"],
                              "mar_value_at_0.90_pct": u["mar_value_at_0.90_pct"]})
    diff = pd.DataFrame(diff_rows)
    diff.to_csv(OUT / "demand_region_targets.csv", index=False)

    # ------------------------------------------------ [5] 지연 비용 분해 시나리오 × 공헌이익률 × β (실제 주문 금액 사용)
    mar90 = pers[("3월 (평가)", 0.90)]
    lam_rows = []
    for sname, sc in LAMBDA_SCENARIOS.items():
        for cmr in CM_RATES:
            mean_cm = (mar90["price_total"] * cmr).mean()
            lam_eff = sc["fixed_brl"] / mean_cm + sc["future_orders"]      # 평균 주문 기준 배수 (참고용)
            for bname, b in list(BETAS.items())[1:]:
                feb = {t: value_money(pers[("2월 (선택용)", t)], b, sc["fixed_brl"], sc["future_orders"], cmr)
                       for t in TARGETS}
                best = max(feb, key=feb.get)
                best = best if feb[best] > 0 else None
                lam_rows.append({"scenario": sname, "cm_rate": cmr, "beta": bname, "lambda_at_mean_order": lam_eff,
                                 "lambda_weighted": lambda_weighted(mar90, b, sc["fixed_brl"], sc["future_orders"], cmr),
                                 "break_even_weighted_0.90": break_even_weighted(mar90, b),
                                 "mar_value_at_0.90_pct": value_money(mar90, b, sc["fixed_brl"], sc["future_orders"], cmr),
                                 "best_target_feb": best,
                                 "mar_value_best_pct": value_money(pers[("3월 (평가)", best)], b, sc["fixed_brl"],
                                                                   sc["future_orders"], cmr) if best else 0.0})
    lam = pd.DataFrame(lam_rows)
    lam.to_csv(OUT / "demand_lambda_scenarios.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== [1] 손익분기 λ* (3월) — 지연 1건이 미래 주문을 λ* 건 이상 깎아야 엔진이 이득 ===")
    m = be[be["period"] == "3월 (평가)"]
    print(m.pivot(index="target", columns="beta", values="break_even_lambda").round(2).to_string())
    print(m.drop_duplicates("target")[["target", "on_time", "olist_on_time", "mean_days", "olist_days",
                                       "share_longer"]].round(3).to_string(index=False))
    print("\n=== [2] (β, λ)별 2월 최적 목표와 3월 순효과(% 주문) ===")
    print(opt.round(3).to_string(index=False))
    print("\n=== [3] 권역별 (3월, 목표 0.90, β=1%/일) ===")
    print(reg.round(3).to_string(index=False))
    print("\n=== [4] 권역별 차등 목표 (2월 선택 → 3월 순효과 %, 전국 단일 목표와 비교) ===")
    print(diff.round(3).to_string(index=False))
    print(f"\n3월 평균 상품가 R$ {mar90['price_total'].mean():.2f} (중앙값 {mar90['price_total'].median():.2f})")
    print("=== [5] 지연 비용 분해 시나리오: 3월 순효과 (총 공헌이익 대비 %) ===")
    print(lam.round(3).to_string(index=False))

    # ------------------------------------------------ 그림: 목표별 λ* 곡선
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    cols = [COLORS["rule"], COLORS["A"], "#2a9d8f", COLORS["B"], "#7a3e9d"]
    for (bname, _), col in zip(list(BETAS.items())[1:], cols[1:]):
        g = m[m["beta"] == bname].sort_values("target")
        ax[0].plot(g["target"] * 100, g["break_even_lambda"], "o-", color=col, ms=4, label=f"β = {bname}")
    ax[0].set_xlabel("엔진 정시율 목표 (%)")
    ax[0].set_ylabel("손익분기 λ* (지연 1건당 잃는 미래 주문)")
    ax[0].set_title("엔진이 이득이 되려면 필요한 지연 비용 (3월)")
    ax[0].legend(fontsize=8)
    g = m.drop_duplicates("target").sort_values("target")
    ax[1].plot(g["mean_days"], (1 - g["on_time"]) * 100, "o-", color=COLORS["B"], label="엔진 (목표별)")
    ax[1].scatter(g["olist_days"].iloc[0], (1 - g["olist_on_time"].iloc[0]) * 100, color=COLORS["rule"],
                  marker="s", s=50, label="Olist 예정일", zorder=3)
    for _, r in g.iterrows():
        ax[1].annotate(f"{r['target']:.2f}", (r["mean_days"], (1 - r["on_time"]) * 100), fontsize=7,
                       xytext=(3, 3), textcoords="offset points")
    ax[1].set_xlabel("평균 약속 일수")
    ax[1].set_ylabel("지연율 (%)")
    ax[1].set_title("약속 길이와 지연율의 교환 (3월)")
    ax[1].legend(fontsize=8)
    save(fig, FIG / "demand_sensitivity.png")


if __name__ == "__main__":
    main()
