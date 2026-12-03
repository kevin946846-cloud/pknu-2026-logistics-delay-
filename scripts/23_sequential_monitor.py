"""언제 봐도 유효한(anytime-valid) 순차 감시 vs 주별 예측/실제 비율 규칙 (B 물류 인계 직후, 3월).

    python scripts/23_sequential_monitor.py      # 약 1분

주별 비율 규칙(0.8~1.25)은 매주 반복해서 보므로, 확률이 완벽히 맞아도 표본이 작은 주에는 우연히 벗어나 거짓 경보가 날 수
있다. 시간 균일 신뢰 수열(Howard 외 2021, Annals of Statistics; Podkopaev & Ramdas 2022, ICLR 의 순차 위험 감시)은
매일 들여다봐도 전체 기간 거짓 경보율을 α 이하로 묶는다.
- 결과가 확정되는 순서대로(정시 = 수령일, 지연 = 예정일 다음날) 잔차 z = 지연(0/1) − 예측 확률 을 누적한다.
- 경계 (정규 혼합, z 는 폭 1 구간이라 σ = 1/2 인 sub-Gaussian):  |S_t| > σ·sqrt((t+ρ)·ln((t+ρ)/(ρ·α²)))
  허용 오차 ε(평균 잔차 3%p)를 넘는 편향만 경보: S_t − ε·t > 경계 (과소 예측) 또는 S_t + ε·t < −경계 (과대 예측).
- 비교 1 (거짓 경보): 3월 예측 확률을 그대로 두고 결과를 Bernoulli(p) 로 1,000번 다시 뽑아(완벽 보정) 각 규칙이
  한 번이라도 경보를 내는 비율.
- 비교 2 (실제 탐지): 실제 3월 결과에서 처음 경보가 난 날짜와 방향.
- 국면이 바뀌면 월 전체 누적은 앞뒤 편향이 상쇄되므로, 인계 주마다 새로 시작하는 신뢰 수열(α 를 주 수로 나눔)도 비교한다.
- 주문 300건 미만인 경계 주는 두 규칙 모두 판정하지 않는다.
출력: outputs/sequential_monitor.csv, outputs/sequential_monitor_path.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.validation import period_mask  # noqa: E402

ALPHA, EPS, SIGMA, RHO = 0.05, 0.03, 0.5, 500.0
RATIO_BAND = (0.8, 1.25)
N_SIM = 1000


def cs_alarm(z, alpha=ALPHA):
    """누적 잔차 경로에서 처음 경보가 나는 위치와 방향 (+1 과소 예측, −1 과대 예측). 없으면 (None, 0)."""
    t = np.arange(1, len(z) + 1)
    s = np.cumsum(z)
    bound = SIGMA * np.sqrt((t + RHO) * np.log((t + RHO) / (RHO * alpha ** 2)))
    up, dn = s - EPS * t > bound, s + EPS * t < -bound
    hit = np.where(up | dn)[0]
    if not len(hit):
        return None, 0
    i = hit[0]
    return i, (1 if up[i] else -1)


MIN_WEEK = 300  # 주문이 이보다 적은 주(3월 경계의 자투리 주)는 두 규칙 모두 판정하지 않음


def weekly_cs_alarms(z_by_week):
    """인계 주마다 새로 시작하는 신뢰 수열 (주 수로 α 를 나눔). 경보가 난 주와 방향."""
    out = []
    for w, z in z_by_week.items():
        i, sign = cs_alarm(z, ALPHA / len(z_by_week))
        if i is not None:
            out.append((w, sign, i + 1, len(z)))
    return out


def ratio_alarms(p, y, week):
    """주별 (예상 지연 건수 ÷ 실제 지연 건수) 가 대역 밖인 주 목록."""
    out = []
    for w in np.unique(week):
        m = week == w
        if m.sum() < MIN_WEEK:
            continue
        actual = y[m].sum()
        ratio = p[m].sum() / actual if actual > 0 else np.inf
        if not RATIO_BAND[0] <= ratio <= RATIO_BAND[1]:
            out.append((w, ratio))
    return out


def main():
    df = add_label(load_raw())
    te = period_mask(df, config.TEST_START, config.TEST_END)
    o = df.loc[te].reset_index(drop=True)
    pr = pd.read_csv(config.OUTPUT_DIR / "predictions_B.csv")
    assert (pr["order_id"].values == o["order_id"].values).all()
    p = pr["p_survival_aft"].values  # 확률 출력은 생존 모델 (본문과 같음)
    y = o["is_late"].values.astype(float)
    reveal = np.where(y == 1, o["order_estimated_delivery_date"] + pd.Timedelta(1, unit="D"),
                      o["order_delivered_customer_date"].dt.normalize())
    reveal = pd.to_datetime(reveal)
    order = np.argsort(reveal.values, kind="stable")
    handover_week = o["order_delivered_carrier_date"].dt.to_period("W").dt.start_time.astype(str).values

    big = [w for w in np.unique(handover_week) if (handover_week == w).sum() >= MIN_WEEK]

    def by_week(yy):
        return {w: (yy - p)[order][handover_week[order] == w] for w in big}

    rng = np.random.default_rng(config.SEED)
    fa_cs = fa_ratio = fa_wcs = 0
    for _ in range(N_SIM):
        ys = (rng.random(len(p)) < p).astype(float)
        fa_cs += cs_alarm((ys - p)[order])[0] is not None
        fa_ratio += len(ratio_alarms(p, ys, handover_week)) > 0
        fa_wcs += len(weekly_cs_alarms(by_week(ys))) > 0
    i, sign = cs_alarm((y - p)[order])
    real_ratio = ratio_alarms(p, y, handover_week)
    real_wcs = weekly_cs_alarms(by_week(y))
    rows = [
        {"규칙": "주별 예측/실제 비율 0.8~1.25", "거짓 경보율 (완벽 보정 모의 1,000회)": fa_ratio / N_SIM,
         "실제 3월 첫 경보": real_ratio[0][0] + " 주 (주 결과 확정 후)" if real_ratio else "없음",
         "실제 3월 경보 주": ", ".join(f"{w} ({r:.2f})" for w, r in real_ratio)},
        {"규칙": f"시간 균일 신뢰 수열 (α={ALPHA}, 허용 {int(EPS * 100)}%p)", "거짓 경보율 (완벽 보정 모의 1,000회)": fa_cs / N_SIM,
         "실제 3월 첫 경보": (str(reveal.values[order][i])[:10] + (" 과소 예측" if sign > 0 else " 과대 예측")) if i is not None else "없음",
         "실제 3월 경보 주": f"확정 {i + 1:,}건째" if i is not None else ""},
        {"규칙": f"인계 주별 신뢰 수열 (주마다 재시작, α={ALPHA}를 주 수로 나눔)",
         "거짓 경보율 (완벽 보정 모의 1,000회)": fa_wcs / N_SIM,
         "실제 3월 첫 경보": (real_wcs[0][0] + f" 주, 그 주 확정 {real_wcs[0][2]:,}/{real_wcs[0][3]:,}건째") if real_wcs else "없음",
         "실제 3월 경보 주": ", ".join(f"{w} ({'과소' if sg > 0 else '과대'} 예측, {k:,}/{n:,}건째)" for w, sg, k, n in real_wcs)},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(config.OUTPUT_DIR / "sequential_monitor.csv", index=False)
    z = (y - p)[order]
    t = np.arange(1, len(z) + 1)
    path = pd.DataFrame({"확정일": reveal.values[order], "누적 건수": t, "평균 잔차": np.cumsum(z) / t})
    path.iloc[::50].to_csv(config.OUTPUT_DIR / "sequential_monitor_path.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
