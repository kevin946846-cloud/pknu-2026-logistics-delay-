"""DC 311 의 기한 경과 - 확정(위험 모형)과 고른 설정의 횟수 → results/tuned/e41_dc_mk.csv, e41_dc_choice.csv. 2차의 차이는 등록에 없던 서술 통계다."""
import numpy as np, pandas as pd
t = pd.read_csv("results/tuned/e40_by_tau.csv"); x = (t.auc_M - t.auc_K).to_numpy(); n = len(x); r = np.random.default_rng(20261228); ix = (r.integers(0, n - 6, (4000, int(np.ceil(n / 7))))[..., None] + np.arange(7)).reshape(4000, -1)[:, :n]; v = x[ix].mean(1)
o = pd.DataFrame([dict(est=x.mean(), lo=np.quantile(v, .025), hi=np.quantile(v, .975))]); o.to_csv("results/tuned/e41_dc_mk.csv", index=False); print(o.round(4))
c = pd.read_csv("results/tuned/e40_choice.csv"); c = c[c.rule == "logloss"]; k = pd.DataFrame({a: c[a].value_counts().reindex(range(6), fill_value=0) for a in ("W", "M", "K", "cK", "cM")}); k.index = ["63/50/100", "63/50/300", "15/200/100", "15/200/300", "7/500/100", "7/500/300"]; k.to_csv("results/tuned/e41_dc_choice.csv"); print(k)
import glob
d = pd.concat([pd.read_parquet(f) for f in glob.glob("outputs/e23/*.parquet")]); q = d[d.e >= 90]; o = pd.DataFrame([dict(item="P3", n=len(q), mean_pred_settled=q.Settled.mean(), criterion=.005)]); o.to_csv("results/tuned/e41_dc_p3.csv", index=False); print(o)
