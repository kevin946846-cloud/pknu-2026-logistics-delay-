"""정리 1 의 순위 예측 검정 (E3 추가, 사전 등록 외).

정리 1 은 무드리프트에서 확정 표본 K 가 학습하는 지연 확률을 q(x) = r(e)·p(x) 로 준다. mature(기한 경과 건만) 분류기를 p 의 추정으로 두면,
K 분류기의 순위 손실의 예측은 AUC(r·p_mature) − AUC(p_mature), 관측은 AUC(p_K) − AUC(p_mature) 이다.
r 은 68번 R_ONLY 모드(약속 기간 10분위별 KM, 창의 경험 경과 분포), 분류기 예측은 68번 결과.
수준도 함께: 예측 평균 비 Σ r·p_mature / Σ p_mature 대 관측 mean(p_K)/mean(p_mature).

사용: python scripts/75_thm1_rank.py  →  outputs/e3_thm1_rank.csv, outputs/e3_thm1_rank_by_tau.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

O = Path(__file__).resolve().parents[1] / "outputs"


def main():
    rows = []
    for d in ("boston", "olist", "meituan", "lade"):
        a = pd.read_parquet(O / f"e5_pred_{d}.parquet")
        r = pd.read_parquet(O / f"e3_r_{d}.parquet")
        for (grp, tau), g in a.groupby(["group", "tau"], sort=True):
            h = r[(r.group == grp) & (r.tau == tau)]
            assert len(h) == len(g) and np.array_equal(h.y.to_numpy(), g.y.to_numpy()), (d, grp, tau)
            y, pk, pm, rr = g.y.to_numpy(), g.known.to_numpy(), g.mature.to_numpy(), h.r.to_numpy()
            rows.append(dict(data=d, group=grp, tau=tau, auc_K=roc_auc_score(y, pk), auc_M=roc_auc_score(y, pm),
                             auc_rM=roc_auc_score(y, rr * pm), level_obs=pk.mean() / pm.mean(), level_pred=(rr * pm).sum() / pm.sum(),
                             r_sd=float(rr.std())))
    bt = pd.DataFrame(rows)
    bt["loss_obs"] = bt.auc_K - bt.auc_M
    bt["loss_pred"] = bt.auc_rM - bt.auc_M
    bt.to_csv(O / "e3_thm1_rank_by_tau.csv", index=False)
    s = bt.groupby("data").agg(n=("tau", "size"), loss_obs=("loss_obs", "mean"), loss_pred=("loss_pred", "mean"),
                               level_obs=("level_obs", "median"), level_pred=("level_pred", "median"))
    s["share_explained"] = s.loss_pred / s.loss_obs
    s["corr_by_tau"] = bt.groupby("data").apply(lambda g: g.loss_obs.corr(g.loss_pred))
    s = s.reset_index()
    s.to_csv(O / "e3_thm1_rank.csv", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
