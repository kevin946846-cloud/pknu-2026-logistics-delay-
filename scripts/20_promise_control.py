"""약속 엔진 제어 확장: Conformal PID(속도형 PI)와 학습률 전문가 평균(AgACI 단순형) — 2월 선택, 3월 보고.

    python scripts/20_promise_control.py      # 약 15~25분

문제: 현재 엔진(빠른 피드백 ACI)은 3월 하순 회복기에 목표 0.90 을 넘어 95.6%까지 올라간다(약속이 불필요하게 길어짐).
- PI 제어 (Angelopoulos, Candès & Tibshirani 2023, Conformal PID Control 의 속도형):
    α ← α + γ·e_t + κ·(e_t − e_{t−1}),   e_t = (1 − 목표) − 추정 지연 비율.  κ 가 오차의 변화(추세)에 미리 반응한다.
- 학습률 전문가 평균 (Zaffran 외 2022 AgACI / Gibbs & Candès 2024 DtACI 의 단순형): γ ∈ {0.02, 0.05, 0.10} 로 α 를
  따로 갱신하고 평균. 학습률 하나를 손으로 고르는 부담을 줄인다.
- 재학습 때 α 이어 쓰기: 월요일 재학습 시 과거 확정 결과로 α 를 다시 데우지 않고 직전 빠른 피드백 α 를 유지.
선택 규칙 (2월 2/12~2/28, 기존 변형 선택과 같은 기간): 주별 목표 이탈 최대값이 현재 엔진보다 작고, 평균 약속 일수가
길어지지 않으며(+0.2일 이내), 최악 권역 정시율이 0.5%p 넘게 나빠지지 않을 때만 채택. 3월은 보고 전용.
출력: outputs/promise_control.csv, outputs/promise_control_weekly.csv
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.promise import PURCHASE, backtest_engine  # noqa: E402

VARIANTS = {
    "현재 엔진 (빠른 피드백 ACI)": dict(),
    "PI 제어 κ=0.05": dict(pid_kappa=0.05),
    "PI 제어 κ=0.10": dict(pid_kappa=0.10),
    "PI 제어 κ=0.20": dict(pid_kappa=0.20),
    "학습률 전문가 평균 {0.02, 0.05, 0.10}": dict(gamma_experts=(0.02, 0.05, 0.10)),
    "재학습 때 α 이어 쓰기": dict(carry_alpha=True),
}
PERIODS = {"2월 (선택용)": ("2018-02-12", config.TEST_START), "3월 (보고)": (config.TEST_START, config.TEST_END)}


def main():
    orders = load_raw()
    purchase = orders.set_index("order_id")[PURCHASE]
    rows, weekly = [], []
    for period, (s0, e0) in PERIODS.items():
        for name, kw in VARIANTS.items():
            summ, per = backtest_engine(orders, s0, e0, detail=True, **kw)
            wk = pd.to_datetime(purchase.loc[per.index]).dt.to_period("W").dt.start_time
            w = (1 - per["late"]).groupby(wk).mean()
            rows.append({"기간": period, "변형": name, "정시율": summ["on_time"],
                         "주별 목표 이탈 최대 %p": 100 * summ["max_weekly_dev"],
                         "주별 목표 이탈 평균 %p": 100 * (w - config.PROMISE_TARGET_ON_TIME).abs().mean(),
                         "평균 약속 일수": summ["mean_promise_days"], "최악 권역 정시율": summ["worst_region_on_time"]})
            weekly += [{"기간": period, "변형": name, "구매 주": str(k.date()), "정시율": v} for k, v in w.items()]
            print(period, name, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
    out = pd.DataFrame(rows)
    base = out[(out["기간"] == "2월 (선택용)") & (out["변형"].str.startswith("현재"))].iloc[0]
    feb = out[out["기간"] == "2월 (선택용)"].set_index("변형")
    ok = ((feb["주별 목표 이탈 최대 %p"] < base["주별 목표 이탈 최대 %p"] - 1e-9)
          & (feb["평균 약속 일수"] <= base["평균 약속 일수"] + 0.2)
          & (feb["최악 권역 정시율"] >= base["최악 권역 정시율"] - 0.005))
    out["2월 규칙 충족"] = out["변형"].map(ok).fillna(False)
    out.to_csv(config.OUTPUT_DIR / "promise_control.csv", index=False)
    pd.DataFrame(weekly).to_csv(config.OUTPUT_DIR / "promise_control_weekly.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))
    print(pd.DataFrame(weekly).pivot_table(index="구매 주", columns=["기간", "변형"], values="정시율").round(3).T)


if __name__ == "__main__":
    main()
