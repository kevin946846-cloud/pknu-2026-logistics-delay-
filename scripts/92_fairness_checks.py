"""심사 대응 점검(등록 외, 재학습 없음): 기존 결과 CSV 만으로 계산한다.
1) Meituan: 시각(hour) 피처를 뺀 분류기(77 의 e5_meituan_nohour.csv)와 hour 를 뺀 위험 모형(57)의 공정 비교.
2) E10·E11 분해를 같은 판단 시점에서 다시 계산(e11_by_tau.csv 의 판단 시점).
출력: results/followup/fairness_checks.csv
"""
import numpy as np
import pandas as pd

R = 'results/followup'
rng = np.random.default_rng(20261226)


def mbb(x, block, B=4000):
    x = np.asarray(x, float)
    n = len(x)
    nb = int(np.ceil(n / block))
    st = rng.integers(0, max(n - block + 1, 1), size=(B, nb))
    idx = np.minimum((st[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n], n - 1)
    m = x[idx].mean(1)
    return x.mean(), np.quantile(m, .025), np.quantile(m, .975), n


rows = []
h = pd.read_csv(f'{R}/deadline_hazard_meituan.csv')
h = h[h.model == 'dth_dl'].set_index('tau')['auc'].rename('dth')
nh = pd.read_csv(f'{R}/e5_meituan_nohour.csv').pivot_table(index='tau', columns='model', values='auc').join(h, how='inner')
for ref in ['known_nohour', 'mature_nohour']:
    rows.append(('meituan', f'dth_dl - {ref}', *mbb(nh.dth - nh[ref], 3)))
e = pd.read_csv(f'{R}/e11_by_tau.csv')
for d, g in e.groupby('data'):
    for name, a, b in [('dl - closed', 'dth_dl', 'dth_closed'), ('dl - K', 'dth_dl', 'dth_K'), ('K - closed', 'dth_K', 'dth_closed')]:
        rows.append((d, name + ' (E11 dates)', *mbb(g[a] - g[b], 1)))
out = pd.DataFrame(rows, columns=['data', 'comparison', 'est', 'lo', 'hi', 'n_dates'])
print(out.round(4).to_string())
out.to_csv(f'{R}/fairness_checks.csv', index=False)
