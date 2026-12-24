"""10. 국면 전환기 확률 수준 보정 — 축소·게이트형 재보정 재실험 (한계 L2).

배경: 최근 14일 나우캐스트로 로짓을 옮기는 보정(§5.6)은 정체기엔 이득, 평시엔 약간 손해라 기각됐다.
가설: 평시에도 유한 표본 잡음을 축소 없이 그대로 보정량으로 넣었기 때문 (Feng 외 2022 온라인 재보정, Biswas & Kalbfleisch 2008 CUSUM 게이트).
→ 보정량을 표준오차 대비 축소(소프트 임계)하거나, 유의할 때만 켜는(게이트) 방식을 시험한다.

평가: 롤링 CV 3폴드, 생존 모델 확률(운영 확률의 출처). 폴드 시작일에 학습한 모델로,
폴드 안의 각 날 d 에 그날까지의 정보로 보정량을 다시 계산해 그날 판단 주문에 적용(실운영과 같은 방식).

변형 (실행 전에 고정, 튜닝 없음)
  R0  나우캐스트 로짓 이동, 축소 없음 (§5.6 기각안 — 일별 재계산으로 재평가)
  R1  R0 + 소프트 임계: b' = sign(b)·max(|b| − κ·se, 0), κ = 2
  R2  시간 절편 δ: 최근 14일 판단 주문(수령분 = 사건, 배송 중 = 중도절단)의 로그 소요시간에
      μ(x)·σ 를 고정하고 δ 하나만 중도절단 최대우도로 추정 → 소요시간 exp(δ)배 (Gamerman 1991 아이디어 경량화)
  R3  R2 + 소프트 임계 κ = 2 (Carvalho·Polson·Scott 2010 의 '작은 신호는 0으로, 큰 신호는 통과' 근사)
  R4  R2 + 게이트: |δ/se| > 3 일 때만 적용 (CUSUM 식 감지-후-보정, Biswas & Kalbfleisch 2008 의 발상)

판정 규칙
  S (기존, 엄격): 3개 폴드 모두 로그 손실 개선, 평균 ROC-AUC 하락 ≤ 0.005
  N (게이트형용, 이 실험 실행 전에 선언): 어느 폴드도 악화 없음(완전 동률 허용),
     최소 1개 폴드에서 0.001 이상 개선, 평균 ROC-AUC 하락 ≤ 0.005
     — 평시엔 '아무것도 하지 않는' 방법은 규칙 S 를 정의상 통과할 수 없어서 추가. R0(기존 기각안)은
       규칙 N 으로도 기각된다(평시 폴드 악화).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.metrics import log_loss, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.evaluate import expected_calibration_error as ece  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.survival import SurvivalDelayModel, late_threshold_days, survival_targets  # noqa: E402
from src.validation import period_mask  # noqa: E402

OUT = config.OUTPUT_DIR
OUT.mkdir(parents=True, exist_ok=True)
WINDOW, KAPPA, GATE_Z = 14, 2.0, 3.0
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")


def soft_threshold(b, se, k=KAPPA):
    return np.sign(b) * max(abs(b) - k * se, 0.0)


def nowcast_offset(df, y, mu, sig, tau, dcol, T):
    """최근 WINDOW일 판단 주문의 현재 추정 지연율 vs 판단 시점 예측 평균의 로짓 차이와 표준오차."""
    t = df[dcol]
    rec = ((t >= T - pd.Timedelta(WINDOW, unit="D")) & (t < T)).values
    m, s_, ta = mu[rec], sig, tau[rec]
    p_dec = 1 - norm.cdf((np.log(ta) - m) / s_)
    e = ((T - t[rec]).dt.total_seconds() / 86400).clip(lower=0.05).values
    s_e = 1 - norm.cdf((np.log(e) - m) / s_)
    cond = np.clip(p_dec / np.maximum(s_e, 1e-9), 0, 1)
    deliv = df.loc[rec, "order_delivered_customer_date"]
    est = df.loc[rec, "order_estimated_delivery_date"]
    done = (deliv < T).values
    overdue = (~done) & (T.normalize() > est).values
    est_late = np.where(done, y[rec], np.where(overdue, 1.0, cond))
    pe = np.clip(est_late.mean(), 1e-3, 1 - 1e-3)
    b = logit(pe) - logit(np.clip(p_dec.mean(), 1e-3, 1 - 1e-3))
    se = 1 / np.sqrt(len(est_late) * pe * (1 - pe))
    return b, se


def time_shift(df, mu, sig, dcol, T):
    """μ(x)·σ 고정, 최근 WINDOW일 판단 주문에서 시간 절편 δ 의 중도절단 MLE 와 표준오차."""
    use, lo, hi, done = survival_targets(df, dcol, T)
    rec = use & (df[dcol] >= T - pd.Timedelta(WINDOW, unit="D")).values
    z0 = (np.log(lo[rec]) - mu[rec]) / sig
    d = done[rec]

    def nll(delta):
        z = z0 - delta / sig
        return -(norm.logpdf(z[d]).sum() + norm.logsf(z[~d]).sum())

    r = minimize_scalar(nll, bounds=(-1.5, 1.5), method="bounded")
    h = 1e-3
    info = (nll(r.x + h) - 2 * nll(r.x) + nll(r.x - h)) / h ** 2
    return r.x, 1 / np.sqrt(max(info, 1e-9))


def main():
    df = add_label(load_raw())
    y = df["is_late"].values
    rows, trace = [], []
    for sc in "AB":
        dcol = config.DECISION_COL[sc]
        Xf = build_features(df, sc, realtime=True)
        n, c = feature_lists(sc, realtime=False, drop=DRIFT)
        X = Xf[n + c]
        tau = late_threshold_days(df, dcol)
        for s, e in config.CV_FOLDS:
            m = SurvivalDelayModel(dcol, **config.SURVIVAL_SETTINGS[sc]).fit(df, X, s)
            mu = m.predict_mu(X)
            sig = m.params["aft_loss_distribution_scale"]
            va = period_mask(df, s, e).values
            preds = {k: np.full(len(df), np.nan) for k in ["base", "R0", "R1", "R2", "R3", "R4"]}
            # 검증 주문(구매일 기준)의 판단일 전체를 돈다. 각 주문은 자기 판단일 0시까지의 정보만 쓴다
            for day in sorted(df.loc[va, dcol].dt.normalize().unique()):
                day = pd.Timestamp(day)
                today = va & (df[dcol].dt.normalize() == day).values
                if not today.any():
                    continue
                z = (np.log(tau[today]) - mu[today]) / sig
                p = 1 - norm.cdf(z)
                b, bse = nowcast_offset(df, y, mu, sig, tau, dcol, day)
                dl, dse = time_shift(df, mu, sig, dcol, day)
                lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
                preds["base"][today] = p
                preds["R0"][today] = expit(lp + b)
                preds["R1"][today] = expit(lp + soft_threshold(b, bse))
                for k, dd in [("R2", dl), ("R3", soft_threshold(dl, dse)),
                              ("R4", dl if abs(dl / dse) > GATE_Z else 0.0)]:
                    preds[k][today] = 1 - norm.cdf(z - dd / sig)
                trace.append({"scenario": sc, "fold": s, "day": day, "nowcast_b": b, "nowcast_se": bse,
                              "delta": dl, "delta_se": dse, "delta_z": dl / dse,
                              "actual_late": y[today].mean(), "base_pred": p.mean()})
            ok = va & ~np.isnan(preds["base"])
            for k, pp in preds.items():
                pk = np.clip(pp[ok], 1e-4, 1 - 1e-4)
                rows.append({"scenario": sc, "fold": s, "variant": k, "logloss": log_loss(y[ok], pk),
                             "auc": roc_auc_score(y[ok], pk), "ece": ece(y[ok], pk),
                             "mean_pred": pk.mean(), "actual": y[ok].mean()})
            print(sc, s, "done", flush=True)
    r = pd.DataFrame(rows)
    tr = pd.DataFrame(trace)
    r.to_csv(OUT / "regime_recalibration_cv.csv", index=False)
    tr.to_csv(OUT / "regime_recalibration_trace.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== 폴드별 로그 손실 ===")
    print(r.pivot_table(index=["scenario", "variant"], columns="fold", values="logloss").round(4).to_string())
    print("\n=== 평균 ===")
    print(r.groupby(["scenario", "variant"])[["logloss", "auc", "ece", "mean_pred", "actual"]].mean().round(4).to_string())

    verdict = []
    for sc in "AB":
        base = r[(r.scenario == sc) & (r.variant == "base")].set_index("fold")
        for k in ["R0", "R1", "R2", "R3", "R4"]:
            v = r[(r.scenario == sc) & (r.variant == k)].set_index("fold")
            d = v["logloss"] - base["logloss"]
            dauc = v["auc"].mean() - base["auc"].mean()
            rule_s = bool((d < 0).all() and dauc >= -0.005)
            rule_n = bool((d <= 0).all() and (d <= -0.001).any() and dauc >= -0.005)
            verdict.append({"scenario": sc, "variant": k, **{f"d_ll_{f}": x for f, x in d.items()},
                            "d_auc": dauc, "rule_S": rule_s, "rule_N": rule_n})
    vd = pd.DataFrame(verdict)
    vd.to_csv(OUT / "regime_recalibration_verdict.csv", index=False)
    print("\n=== 판정 (Δ로그 손실 < 0 이 개선) ===")
    print(vd.round(4).to_string(index=False))
    print("\n=== 보정량 추이 (폴드별 평균) ===")
    print(tr.groupby(["scenario", "fold"])[["nowcast_b", "nowcast_se", "delta", "delta_se", "delta_z",
                                            "actual_late", "base_pred"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
