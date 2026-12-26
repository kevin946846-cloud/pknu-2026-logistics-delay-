"""따름정리 3.1(건마다 다른 약속 기간) 수치 확인.

드리프트 없음, 경과 C ~ U(0, W], log T = ℓ + σε. 완료 건만 학습한 위치 ĥ(ℓ) = E[log T | T ≤ C] 를
2,000점 중점 규칙으로 정확히 계산하고, 약속 기간 log e = log 10 + b(ℓ − log 10) + σ + ν 에서
참 점수 ℓ − log e 와 완료 건 점수 ĥ(ℓ) − log e 의 AUC 와 뒤바뀐 쌍의 비율을 비교한다.

사용: python scripts/59_variable_e_corollary.py  →  outputs/variable_e_corollary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

W, SIG = 60.0, 0.45
CS = (np.arange(2000) + 0.5) / 2000 * W


def hhat(l):
    a = (np.log(CS) - l) / SIG
    w = norm.cdf(a)
    lam = norm.pdf(a) / np.maximum(w, 1e-300)
    return float((w * (l - SIG * lam)).sum() / w.sum())


def main():
    L = np.linspace(np.log(3), np.log(40), 400)
    H = np.array([hhat(l) for l in L])
    kap = np.gradient(H, L)
    inside = (L >= np.log(5)) & (L <= np.log(30))  # 본문 3.5절의 위치 범위
    print(f"kappa on [log 5, log 30] (text): {kap[inside].min():.3f}-{kap[inside].max():.3f}; "
          f"on the interpolation grid [log 3, log 40]: {kap.min():.3f}-{kap.max():.3f}")
    rng = np.random.default_rng(0)
    n, rows = 400_000, []
    for b, nu in [(0.0, 0.3), (0.5, 0.3), (1.0, 0.3), (1.0, 0.15)]:
        l = rng.uniform(np.log(5), np.log(30), n)
        loge = np.log(10) + b * (l - np.log(10)) + SIG + nu * rng.standard_normal(n)
        y = (l + SIG * rng.standard_normal(n) > loge).astype(int)
        h = np.interp(l, L, H)
        i, j = rng.integers(0, n, 200_000), rng.integers(0, n, 200_000)
        flip = np.sign((l[i] - loge[i]) - (l[j] - loge[j])) != np.sign((h[i] - loge[i]) - (h[j] - loge[j]))
        rows.append(dict(b=b, nu=nu, late_rate=y.mean(), auc_true=roc_auc_score(y, l - loge),
                         auc_closed=roc_auc_score(y, h - loge), flipped_pairs=flip.mean()))
    s = pd.DataFrame(rows)
    s["auc_loss"] = s.auc_true - s.auc_closed
    s.to_csv(Path(__file__).resolve().parents[1] / "outputs" / "variable_e_corollary.csv", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
