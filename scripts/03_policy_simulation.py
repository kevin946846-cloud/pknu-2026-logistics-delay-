"""사전 대응 방안 시뮬레이션.

    python scripts/03_policy_simulation.py   (02_train_evaluate.py 실행 후)

1) 점검 비율 K 별 지연 포착 곡선 (모델 A/B vs 경로 규칙 vs 무작위)
2) 고위험 주문 예정일 재안내 정책: K × 추가 일수 그리드
3) 손익분기: 지연 1건 포착 편익 / 점검 1건 비용 비율별 최적 K
4) 운영 경보 규칙: (a) 판매자 인계 지연 경보  (b) 주(州) 단위 운송 정체 경보
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.plotting import COLORS, plt, save  # noqa: E402
from src.policy import capture_curve, eta_revision_sim, net_benefit  # noqa: E402
from src.realtime import known_outcome_features  # noqa: E402

OUT = config.OUTPUT_DIR
OUT.mkdir(parents=True, exist_ok=True)
FIG = config.ROOT / "docs" / "figures"
K_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]


def load_preds(df):
    out = {}
    for sc in "AB":
        p = pd.read_csv(OUT / f"predictions_{sc}.csv")
        p.index = df.index[df["order_id"].isin(p["order_id"])]
        assert (df.loc[p.index, "order_id"].values == p["order_id"].values).all()
        out[sc] = p
    return out


def main():
    df = add_label(load_raw())
    preds = load_preds(df)
    pa, pb = preds["A"], preds["B"]
    merged = pa[["week", "is_late"]].copy()
    # 최종 점수 = LightGBM + 생존분석 순위 앙상블 (롤링 CV 최고). LightGBM 단독은 비교용
    merged["A_ensemble"] = pa["p_ensemble"]
    merged["B_ensemble"] = pb["p_ensemble"]
    merged["B_lightgbm"] = pb["p_lightgbm"]
    merged["rule_lane_rate"] = pa["p_rule_lane_rate"]
    merged["random"] = pa["p_random"]

    # 1) 포착 곡선
    curve = capture_curve(merged, ["A_ensemble", "B_ensemble", "B_lightgbm", "rule_lane_rate", "random"], K_GRID)
    curve.to_csv(OUT / "policy_capture_curve.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    names = {"A_ensemble": ("A 승인 직후 (앙상블)", COLORS["A"]), "B_ensemble": ("B 인계 직후 (앙상블)", COLORS["B"]),
             "rule_lane_rate": ("경로 지연율 규칙", COLORS["rule"]), "random": ("무작위", COLORS["random"])}
    for col, (lab, c) in names.items():
        s = curve[curve["score"] == col]
        ax[0].plot(s["k_rate"] * 100, s["recall"] * 100, "o-", color=c, label=lab)
        ax[1].plot(s["k_rate"] * 100, s["precision"] * 100, "o-", color=c, label=lab)
    ax[0].set(xlabel="매주 점검하는 주문 비율 K (%)", ylabel="전체 지연 주문 중 사전 포착 (%)",
              title="점검 비율별 지연 포착률")
    ax[1].set(xlabel="매주 점검하는 주문 비율 K (%)", ylabel="점검 주문 중 실제 지연 (%)",
              title="점검 효율 (정밀도)")
    ax[1].axhline(merged["is_late"].mean() * 100, color="k", ls=":", lw=1)
    ax[0].legend(fontsize=8)
    save(fig, FIG / "policy_capture_curve.png")

    # 2) 예정일 재안내 정책
    rows = []
    for sc, col, dcol in [("A", "A_ensemble", "order_approved_at"),
                          ("B", "B_ensemble", "order_delivered_carrier_date"),
                          ("B_lgb_only", "B_lightgbm", "order_delivered_carrier_date"),
                          ("rule", "rule_lane_rate", "order_approved_at"),
                          ("random", "random", "order_approved_at")]:
        for k in [0.05, 0.10, 0.20, 0.30]:
            for d in [3, 5, 7]:
                r = eta_revision_sim(merged, df, col, k, d, dcol)
                r["policy"] = sc
                rows.append(r)
    eta = pd.DataFrame(rows)
    eta.to_csv(OUT / "policy_eta_revision.csv", index=False)

    # 3) 손익분기: 편익/비용 비율별 최적 K (모델 B 기준, A 도 함께)
    be_rows = []
    for ratio in [2, 3, 5, 8, 10]:
        for col in ["A_ensemble", "B_ensemble"]:
            nb = net_benefit(curve[curve["score"] == col], ratio, 1.0)
            best = nb.loc[nb["net"].idxmax()]
            be_rows.append({"benefit_cost_ratio": ratio, "score": col, "best_k_rate": best["k_rate"],
                            "net_per_1000_orders": best["net"] / len(merged) * 1000,
                            "precision_at_best": best["precision"]})
    be = pd.DataFrame(be_rows)
    be.to_csv(OUT / "policy_break_even.csv", index=False)

    # 4a) 판매자 인계 지연 경보: 승인 후 N일이 지나도 인계되지 않은 주문
    hd = (df["order_delivered_carrier_date"] - df["order_approved_at"]).dt.total_seconds() / 86400
    alert_rows = []
    for n in [2, 3, 5, 7]:
        m = hd > n
        alert_rows.append({"rule": f"승인 후 {n}일 미인계", "share_of_orders": m.mean(),
                           "late_rate_alerted": df.loc[m, "is_late"].mean(),
                           "late_rate_others": df.loc[~m, "is_late"].mean(),
                           "share_of_all_late": df.loc[m, "is_late"].sum() / df["is_late"].sum()})

    # 4b) 주(州) 운송 정체 경보: 최근 14일 운송일수가 직전 6주 평균보다 X% 이상 길면 경보
    short = known_outcome_features(df, "order_approved_at", "s", window_days=14)
    long_ = known_outcome_features(df, "order_approved_at", "l", window_days=42)
    ratio = short["s_cs_transit_mean"] / long_["l_cs_transit_mean"]
    valid = df["order_purchase_timestamp"] >= "2018-02-01"  # 6주 기준선이 쌓인 뒤
    for x in [1.10, 1.20, 1.30]:
        m = valid & (ratio > x)
        alert_rows.append({"rule": f"주 운송일수 최근 2주 > 6주 평균×{x:.2f}",
                           "share_of_orders": m.sum() / valid.sum(),
                           "late_rate_alerted": df.loc[m, "is_late"].mean(),
                           "late_rate_others": df.loc[valid & ~m, "is_late"].mean(),
                           "share_of_all_late": df.loc[m, "is_late"].sum() / df.loc[valid, "is_late"].sum()})
    alerts = pd.DataFrame(alert_rows)
    alerts.to_csv(OUT / "policy_alert_rules.csv", index=False)

    # 경보 시계열 그림: 주요 주의 정체 지수
    fig, ax = plt.subplots(figsize=(8, 3.6))
    tmp = pd.DataFrame({"t": df["order_approved_at"], "cs": df["customer_state"], "r": ratio})
    tmp = tmp[tmp["t"] >= "2018-02-01"]
    for st in ["RJ", "BA", "CE", "MG", "SP"]:
        s = tmp[tmp["cs"] == st].set_index("t")["r"].resample("D").mean()
        ax.plot(s.index, s.values, label=st)
    ax.axhline(1.2, color="k", ls="--", lw=1)
    ax.text(tmp["t"].min(), 1.22, "경보 기준 1.2", fontsize=8)
    ax.set(ylabel="최근 2주 / 6주 운송일수", title="주(州)별 운송 정체 지수 — 결과가 확정된 주문만으로 실시간 계산")
    ax.legend(fontsize=8, ncol=5)
    ax.tick_params(axis="x", rotation=30)
    save(fig, FIG / "congestion_index.png")

    # 출력
    pd.set_option("display.width", 200)
    print("=== 포착 곡선 (일부) ===")
    print(curve[curve["k_rate"].isin([0.05, 0.10, 0.20, 0.30])].round(3).to_string(index=False))
    print("\n=== 예정일 재안내 (+5일) ===")
    print(eta[eta["extra_days"] == 5][["policy", "k_rate", "flagged", "late_before", "late_after",
                                       "broken_promise_reduction", "late_notified_share",
                                       "median_notice_days_before_eta", "unnecessary_notices",
                                       "promise_kept_per_100_notices"]].round(3).to_string(index=False))
    print("\n=== 손익분기 ===")
    print(be.round(3).to_string(index=False))
    print("\n=== 경보 규칙 ===")
    print(alerts.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
