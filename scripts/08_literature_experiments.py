"""공급망·물류·통계 문헌의 방법을 차용한 실험 (docs/literature.md).

    python scripts/08_literature_experiments.py      (약 1분)

[1] Salari, Liu & Shen (2022, M&SOM)  — 분포 예측 기반 약속일 산정 → 약속 기간–정시율 프런티어
[2] Gibbs & Candès (2021, NeurIPS)   — 적응형 컨포멀 추론(ACI)으로 목표 정시율 유지 (결과 확정 지연 반영)
[3] van Houwelingen (2007, SJS)      — 랜드마킹 동적 예측 vs 조건부 생존 (배송 중 재평가)
[4] 운영 백테스트 — 채택한 [1]+[2]를 PromiseEngine 으로 실제 운영처럼: 매주 월요일 재학습, 매일 확정 결과로 분위 갱신
선택 원칙: 조정값(γ, 고정 분위)은 2월로만 정하고 3월로 평가. [3]은 기존 채택 규칙(8개 칸 모두 우위)으로 판정.
출력: outputs/lit_*.csv, docs/figures/lit_*.png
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
from src.landmark import fit_landmark_model, landmark_predict, snapshot  # noqa: E402
from src.pipeline import DelayRiskModel, mask_future, prepare_orders  # noqa: E402
from src.plotting import COLORS, plt, save  # noqa: E402
from src.promise import (aci_promises, backtest_engine, evaluate_promises, promise_dates,  # noqa: E402
                         weekly_duration_params)

OUT, FIG = config.OUTPUT_DIR, config.ROOT / "docs" / "figures"
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
# 구매 시점에 알 수 없는 승인 소요와, Olist 예정일에서 파생된 피처는 제외 → Olist 와 독립적인 약속 엔진
PROMISE_DERIVED = ("approval_hours", "promised_days", "promised_busdays", "holidays_in_window")
WEEKS = ["2018-01-15", "2018-01-22", "2018-01-29", "2018-02-05", "2018-02-12", "2018-02-19", "2018-02-26",
         "2018-03-01", "2018-03-08", "2018-03-15", "2018-03-22", "2018-03-29"]
TARGET = 0.90
GAMMAS = [0.005, 0.01, 0.02, 0.05]


def interp_days_at(late, days, target_late):
    """프런티어에서 지연율 target 을 달성하는 평균 약속 일수 (선형 보간)."""
    o = np.argsort(late)
    return float(np.interp(target_late, np.asarray(late)[o], np.asarray(days)[o]))


def main():
    df = add_label(load_raw())
    P = df["order_purchase_timestamp"]
    feb = (P >= "2018-02-12") & (P < config.TEST_START)
    mar = P >= config.TEST_START
    wk = P.dt.to_period("W").dt.start_time
    reg = df["customer_state"].map(config.REGION)

    X = build_features(df, "A", realtime=False)
    n, c = feature_lists("A", realtime=False, drop=DRIFT)
    cols_ind = [f for f in n + c if f not in PROMISE_DERIVED]
    cols_adj = [f for f in n + c if f != "approval_hours"]

    # ------------------------------------------------------------ [1] 약속 프런티어
    rows = []
    for k in range(-6, 15):
        late, days = evaluate_promises(df, df["order_estimated_delivery_date"] + pd.Timedelta(k, unit="D"))
        rows.append({"policy": "Olist 예정일 + k일", "param": k, "late": late[mar].mean(), "days": days[mar].mean()})
    mus = {}
    for name, cols in [("모델 (독립형)", cols_ind), ("모델 (Olist 예정일 보정형)", cols_adj)]:
        mu, sig = weekly_duration_params(df, X[cols], WEEKS, config.TEST_END)
        mus[name] = (mu, sig)
        for q in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97]:
            late, days = evaluate_promises(df, promise_dates(P, mu, sig, q))
            rows.append({"policy": name, "param": q, "late": late[mar].mean(), "days": days[mar].mean()})
    fr = pd.DataFrame(rows)
    fr.to_csv(OUT / "lit_promise_frontier.csv", index=False)
    eq = []
    for tl in [0.19, 0.15, 0.10, 0.05]:
        r = {"target_late": tl}
        for pol, g in fr.groupby("policy"):
            r[pol] = interp_days_at(g["late"], g["days"], tl)
        eq.append(r)
    eq = pd.DataFrame(eq)
    eq.to_csv(OUT / "lit_promise_equal_late.csv", index=False)
    print("=== [1] 같은 지연율을 달성하는 평균 약속 일수 (3월) ===")
    print(eq.round(2).to_string(index=False))

    # ------------------------------------------------------------ [2] ACI
    mu, sig = mus["모델 (독립형)"]
    res = []

    def summarize(name, gamma, late, days):
        on_reg = (1 - late[mar]).groupby(reg[mar]).mean()
        return {"policy": name, "gamma": gamma,
                "feb_on_time": 1 - late[feb].mean(),
                "feb_max_weekly_dev": (1 - late[feb].groupby(wk[feb]).mean() - TARGET).abs().max(),
                "mar_on_time": 1 - late[mar].mean(),
                "mar_max_weekly_dev": (1 - late[mar].groupby(wk[mar]).mean() - TARGET).abs().max(),
                "mar_days": days[mar].mean(), "worst_region_on_time": on_reg.min(),
                "region_gap": on_reg.max() - on_reg.min(),
                **{f"on_time_{k}": v for k, v in on_reg.items()},
                **{f"days_{k}": v for k, v in days[mar].groupby(reg[mar]).mean().items()}}

    late, days = evaluate_promises(df, df["order_estimated_delivery_date"])
    res.append(summarize("Olist 실제 예정일", np.nan, late, days))
    # Olist + k일: 2월 정시율이 목표에 가장 가까운 k (2월 결과를 사후에 아는 유리한 비교 대상)
    kbest = min(range(15), key=lambda k: abs(1 - evaluate_promises(
        df, df["order_estimated_delivery_date"] + pd.Timedelta(k, unit="D"))[0][feb].mean() - TARGET))
    late, days = evaluate_promises(df, df["order_estimated_delivery_date"] + pd.Timedelta(kbest, unit="D"))
    res.append(summarize(f"Olist +{kbest}일 (2월 사후 보정)", np.nan, late, days))
    qgrid = np.arange(0.80, 0.97, 0.0025)
    qbest = min(qgrid, key=lambda q: abs(1 - evaluate_promises(df, promise_dates(P, mu, sig, q))[0][feb].mean()
                                         - TARGET))
    late, days = evaluate_promises(df, promise_dates(P, mu, sig, qbest))
    res.append(summarize(f"모델 고정 분위 {qbest:.3f} (2월 사후 보정)", np.nan, late, days))
    aci_logs = {}
    for grp_name, grp in [("모델 + ACI", None), ("모델 + ACI (권역별)", reg)]:
        for g in GAMMAS:
            pr, q_used, log = aci_promises(df, mu, sig, TARGET, g, start=WEEKS[0], groups=grp)
            late, days = evaluate_promises(df.loc[pr.index], pr)
            res.append(summarize(grp_name, g, late.reindex(df.index), days.reindex(df.index)))
            aci_logs[(grp_name, g)] = log
    aci = pd.DataFrame(res)
    # γ 는 2월 주별 최대 이탈이 가장 작은 값으로 선택 (3월 미사용)
    aci["selected"] = False
    for name in ["모델 + ACI", "모델 + ACI (권역별)"]:
        sub = aci[aci["policy"] == name]
        aci.loc[sub["feb_max_weekly_dev"].idxmin(), "selected"] = True
    aci.loc[aci["gamma"].isna(), "selected"] = True
    aci.to_csv(OUT / "lit_aci.csv", index=False)
    show = ["policy", "gamma", "feb_max_weekly_dev", "mar_on_time", "mar_max_weekly_dev", "mar_days",
            "worst_region_on_time", "region_gap"]
    print(f"\n=== [2] 목표 정시율 {TARGET:.0%} 유지 (γ 는 2월로 선택) ===")
    print(aci[aci["selected"]][show].round(3).to_string(index=False))
    print(aci[[c for c in aci.columns if c.startswith(("policy", "gamma", "on_time_", "days_"))]][aci["selected"]]
          .round(3).to_string(index=False))

    # ------------------------------------------------------------ [3] 랜드마킹
    orders = load_raw()
    truth = add_label(orders).set_index("order_id")["is_late"]
    lm_rows = []
    for sc in "AB":
        for fit_day, eval_days in [("2018-03-05", ["2018-03-08", "2018-03-12"]),
                                   ("2018-03-19", ["2018-03-22", "2018-03-26"])]:
            m = DelayRiskModel(sc).fit(orders, fit_day)
            dfT = prepare_orders(mask_future(orders, fit_day))
            _, XST = m._features(dfT)
            lm = fit_landmark_model(dfT, XST, m.surv_, m.decision_col, fit_day)
            for d in eval_days:
                dfE = prepare_orders(mask_future(orders, d))
                _, XSE = m._features(dfE)
                F = snapshot(dfE, XSE, m.surv_, m.decision_col, d)
                y = truth.loc[dfE.loc[F.index, "order_id"]].values
                r = {"scenario": sc, "model_as_of": fit_day, "as_of": d, "orders": len(F),
                     "landmark_train_snapshots": lm.n_snapshots_}
                for name, p in [("판단 시점", F["lm_p_decision"].values),
                                ("조건부 생존 (채택)", F["lm_p_conditional"].values),
                                ("랜드마킹", landmark_predict(lm, F))]:
                    r[f"auc|{name}"] = roc_auc_score(y, p)
                    r[f"ap|{name}"] = average_precision_score(y, p)
                    r[f"ece|{name}"] = expected_calibration_error(y, p)
                lm_rows.append(r)
    lmr = pd.DataFrame(lm_rows)
    lmr.to_csv(OUT / "lit_landmark.csv", index=False)
    wins = int((lmr["auc|랜드마킹"] > lmr["auc|조건부 생존 (채택)"]).sum())
    print("\n=== [3] 랜드마킹 vs 조건부 생존 (배송 중, 예정일 미도래 주문) ===")
    print(lmr.round(3).to_string(index=False))
    print(f"랜드마킹 AUC 우위 {wins}/{len(lmr)}칸, 평균 ECE 랜드마킹 {lmr['ece|랜드마킹'].mean():.3f} vs "
          f"조건부 생존 {lmr['ece|조건부 생존 (채택)'].mean():.3f} → "
          f"{'채택' if wins == len(lmr) else '기각 (채택 규칙: 모든 칸 우위)'}")

    # ------------------------------------------------------------ [4] 운영 백테스트 (PromiseEngine)
    # 매주 월요일 재학습, 매일 피드백으로 분위 갱신. 변형은 2월(선택용)로 판정하고 3월로 보고.
    #  - 원형: 그날 확정된 발행 약속 결과로 ACI (Gibbs & Candès 2021)
    #  - 빠른 피드백(채택): 진행 중 약속의 조건부 지연 확률까지 사용
    #  - 권역별 컨포멀 보정(기각): 확정 코호트로 권역 간 상대 분위 보정
    #  - 권역별 σ(채택): 배송 중 주문까지 포함한 중도절단 최대우도로 권역 간 σ 비율 추정
    variants = {"원형 ACI (확정 결과)": dict(soft_feedback_gamma=None, group_scale=False),
                "빠른 피드백 ACI": dict(group_scale=False),
                "+ 권역별 보정 (기각)": dict(soft_feedback_gamma=None, group_calibration=True, group_scale=False),
                "빠른 피드백 + 권역별 σ (채택, 최종)": dict(group_scale=True)}
    bt_rows = []
    for period, (s0, e0) in {"2월 (선택용)": ("2018-02-12", config.TEST_START),
                             "3월 (평가)": (config.TEST_START, config.TEST_END)}.items():
        for name, kw in variants.items():
            r = backtest_engine(orders, s0, e0, **kw)
            r.update(period=period, variant=name)
            bt_rows.append(r)
    backtest = pd.DataFrame(bt_rows)
    backtest.to_csv(OUT / "lit_promise_engine_backtest.csv", index=False)
    print("\n=== [4] PromiseEngine 운영 백테스트 (매주 재학습 + 매일 갱신) ===")
    print(backtest[["period", "variant", "on_time", "max_weekly_dev", "mean_promise_days", "worst_region_on_time",
                    "region_gap"]].round(3).to_string(index=False))
    print(backtest[["period", "variant"] + [c for c in backtest.columns if c.startswith(("on_time_", "days_"))]]
          .round(3).to_string(index=False))

    # ------------------------------------------------------------ 그림
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for pol, col, mk in [("Olist 예정일 + k일", COLORS["rule"], "s"), ("모델 (독립형)", COLORS["B"], "o"),
                         ("모델 (Olist 예정일 보정형)", COLORS["A"], "^")]:
        g = fr[fr["policy"] == pol].sort_values("days")
        ax[0].plot(g["days"], g["late"] * 100, mk + "-", color=col, ms=4, label=pol)
    o = fr[(fr["policy"] == "Olist 예정일 + k일") & (fr["param"] == 0)].iloc[0]
    ax[0].scatter([o["days"]], [o["late"] * 100], s=120, facecolors="none", edgecolors="k", zorder=5)
    ax[0].annotate("Olist 실제 (3월)", (o["days"], o["late"] * 100), xytext=(6, 6), textcoords="offset points",
                   fontsize=8)
    ax[0].set(xlabel="평균 약속 기간 (일)", ylabel="지연율 (%)", xlim=(14, 45), ylim=(0, 40),
              title="[1] 약속 기간–지연율 프런티어 (3월, 왼쪽 아래가 좋음)")
    ax[0].legend(fontsize=8)
    sel = aci[aci["selected"]]
    regions = ["SE", "S", "CO", "NE", "N"]
    xs = np.arange(len(regions))
    picks = [("Olist 실제 예정일", COLORS["rule"]), (sel["policy"].iloc[1], "#a0a0a0"),
             ("모델 + ACI", COLORS["B"])]
    for i, (name, col) in enumerate(picks):
        row = sel[sel["policy"] == name].iloc[0]
        vals = [row[f"on_time_{r}"] * 100 for r in regions]
        lab = f"{name} (평균 {row['mar_days']:.1f}일)"
        ax[1].bar(xs + (i - 1) * 0.27, vals, 0.27, color=col, label=lab)
    ax[1].axhline(TARGET * 100, color="k", ls="--", lw=1)
    ax[1].set_xticks(xs, ["남동(SE)", "남(S)", "중서(CO)", "북동(NE)", "북(N)"])
    ax[1].set(ylim=(55, 100), ylabel="3월 정시율 (%)", title=f"[2] 권역별 약속 신뢰도 (목표 {TARGET:.0%})")
    ax[1].legend(fontsize=7, loc="lower left")
    save(fig, FIG / "lit_promise_policy.png")


if __name__ == "__main__":
    main()
