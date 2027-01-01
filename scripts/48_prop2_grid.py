"""명제 2(이질적 드리프트의 순위 압축)의 모집단 수치 검증.

설정(3.4절): log T = ℓ + d_c + ε, ε ~ N(0, σ²), 학습 창의 코호트 경과 c ~ U(0, W], 판단 시점에 T ≤ c 이면 완료.
그룹 A 는 드리프트 없음(d_c = 0), 그룹 B 는 최근 R 일 코호트만 d_c = log m. 테스트 시점의 참 위치 차는 log m.

  완료 건만 학습(XGBoost AFT 를 중도절단 없이 학습한 것의 모집단 목표, 보조정리 1): ĥ = E[log T | 완료]
  중도절단 최대우도(같은 고정 척도 σ): 기대 점수 함수의 근

둘 다 적분을 닫힌 꼴(절단 정규)로 계산하고 c 는 2,000 점 중점 규칙으로 적분한다(표본 오차 없음).
실행: python scripts/48_prop2_grid.py  → outputs/prop2_grid.csv
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
W, NC = 60.0, 2000
C = (np.arange(NC) + 0.5) * W / NC
B_ = np.log(C)


def shifts(R, m, group):
    return np.where((group == "B") & (C <= R), np.log(m), 0.0)


def completed_only(ell, sigma, d):
    nu = ell + d
    a = (B_ - nu) / sigma
    pa = norm.cdf(a)
    mean_trunc = nu - sigma * norm.pdf(a) / np.clip(pa, 1e-300, None)
    return float((pa * mean_trunc).sum() / pa.sum())


def censored_mle(ell, sigma, d):
    nu = ell + d
    a = (B_ - nu) / sigma
    pa = norm.cdf(a)
    ey = nu - sigma * norm.pdf(a) / np.clip(pa, 1e-300, None)

    def score(mu):
        k = (B_ - mu) / sigma
        haz = np.exp(norm.logpdf(k) - norm.logsf(k))
        return float((pa * (ey - mu) / sigma**2 + (1 - pa) * haz / sigma).sum())

    return brentq(score, ell - 5, ell + 5)


def main():
    rows = []
    for sigma, ell, m, R in product((0.3, 0.45, 0.6), np.log([5, 10, 20]), (1.25, 1.5, 2, 3), (7, 14, 28)):
        dA, dB = shifts(R, m, "A"), shifts(R, m, "B")
        comp = completed_only(ell, sigma, dB) - completed_only(ell, sigma, dA)
        cens = censored_mle(ell, sigma, dB) - censored_mle(ell, sigma, dA)
        rows.append(dict(sigma=sigma, median_days=np.exp(ell), m=m, R=R, true_gap=np.log(m),
                         gap_completed=comp, gap_censored=cens))
    r = pd.DataFrame(rows)
    r["ratio_completed"] = r.gap_completed / r.true_gap
    r["ratio_censored"] = r.gap_censored / r.true_gap
    r["censored_closer"] = (r.gap_censored - r.true_gap).abs() < (r.gap_completed - r.true_gap).abs()
    r.to_csv(OUT / "prop2_grid.csv", index=False)
    print(f"격자 {len(r)}칸: 중도절단 쪽이 참 차에 더 가까운 칸 {int(r.censored_closer.sum())}")
    print("완료 건만 비율 범위", r.ratio_completed.min().round(3), r.ratio_completed.max().round(3),
          "/ 중도절단 비율 범위", r.ratio_censored.min().round(3), r.ratio_censored.max().round(3))
    ex = r[(r.sigma == 0.45) & np.isclose(r.median_days, 10) & (r.m == 2) & (r.R == 14)]
    print(ex.round(3).to_string())
    return r


if __name__ == "__main__":
    main()


def censored_mle_scale(ell, sigma, sigma_fit):
    """참 척도 σ 의 자료에 척도를 σ_fit 으로 고정한 중도절단 정규 AFT 를 맞출 때의 모집단 위치 목표(드리프트 없음)."""
    a = (B_ - ell) / sigma
    pa = norm.cdf(a)
    ey = ell - sigma * norm.pdf(a) / np.clip(pa, 1e-300, None)

    def score(mu):
        k = (B_ - mu) / sigma_fit
        haz = np.exp(norm.logpdf(k) - norm.logsf(k))
        return float((pa * (ey - mu) / sigma_fit**2 + (1 - pa) * haz / sigma_fit).sum())

    return brentq(score, ell - 5, ell + 5)


def scale_table():
    """보조정리 1(c): 척도를 잘못 고정하면 위치 목표와 꼬리 확률이 함께 어긋난다. 참 지연률 2% 인 기한에서."""
    rows = []
    for sigma in (0.45, 0.8):
        ell = np.log(10)
        e = np.exp(ell + sigma * norm.ppf(0.98))  # 참 P(T > e) = 0.02
        for f in (0.5, 0.75, 1.0, 1.5):
            mu = censored_mle_scale(ell, sigma, f * sigma)
            p = norm.sf((np.log(e) - mu) / (f * sigma))
            rows.append(dict(sigma=sigma, scale_ratio=f, loc_bias=mu - ell, p_hat=p, pcoc=p / 0.02))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "lemma1_scale.csv", index=False)
    print(t.round(3).to_string())
    return t


if __name__ == "__main__":
    scale_table()


def local_slopes(ell, sigma, R):
    """정리 4(국소): 드리프트 δ = log m → 0 에서 그룹 간 추정 차의 기울기.
    A_c: 완료 건만 추정의 코호트별 기여, B_c = σ²·I_c: 중도절단 우도의 코호트별 피셔 정보(σ² 배).
    기울기(완료 건만) = Σ_R A / Σ Φ, 기울기(중도절단) = Σ_R B / Σ B."""
    a = (B_ - ell) / sigma
    Phi, phi = norm.cdf(a), norm.pdf(a)
    lam = phi / np.clip(Phi, 1e-300, None)
    m = ell - sigma * lam
    h = float((Phi * m).sum() / Phi.sum())
    tau = 1 - a * lam - lam**2
    A = Phi * tau + phi * (h - m) / sigma
    B = Phi - a * phi + phi**2 / np.clip(norm.sf(a), 1e-300, None)
    rec = C <= R
    slope_comp = A[rec].sum() / Phi.sum()
    slope_cens = B[rec].sum() / B.sum()
    dh = A.sum() / Phi.sum()
    pi_A = A[rec].sum() / A.sum()  # 최근 코호트의 몫(완료 건만 추정의 민감도)
    pi_B = slope_cens              # 최근 코호트의 몫(중도절단 피셔 정보)
    return slope_comp, slope_cens, dh, pi_A, pi_B, bool((A > 0).all())


def local_table():
    rows = []
    for sigma, ell, R in product((0.3, 0.45, 0.6), np.log([5, 10, 20]), (7, 14, 28)):
        sc, sn, dh, pi_A, pi_B, apos = local_slopes(ell, sigma, R)
        # 유한차분 확인(δ = 0.01)
        d = 0.01
        fd_comp = (completed_only(ell, sigma, shifts(R, np.exp(d), "B")) - completed_only(ell, sigma, shifts(R, np.exp(d), "A"))) / d
        fd_cens = (censored_mle(ell, sigma, shifts(R, np.exp(d), "B")) - censored_mle(ell, sigma, shifts(R, np.exp(d), "A"))) / d
        rows.append(dict(sigma=sigma, median_days=np.exp(ell), R=R, slope_completed=sc, slope_censored=sn,
                         fd_completed=fd_comp, fd_censored=fd_cens, kappa=dh, pi_A=pi_A, pi_B=pi_B, A_positive=apos))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "theorem4_local.csv", index=False)
    print(t.round(4).to_string())
    print("κ 범위", t.kappa.min().round(3), t.kappa.max().round(3), "· π_B ≥ π_A 칸", int((t.pi_B >= t.pi_A).sum()),
          "· 중도절단 기울기가 더 큰 칸", int((t.slope_censored > t.slope_completed).sum()), "/", len(t),
          "· 해석 기울기와 유한차분의 최대 차", float(np.max(np.abs(np.r_[t.slope_completed - t.fd_completed, t.slope_censored - t.fd_censored]))).__round__(4))
    return t


if __name__ == "__main__":
    local_table()
