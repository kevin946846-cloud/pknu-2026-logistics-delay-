"""E11 요약(docs/plan_E11_sample_decomp.md). e11_<data>.csv 의 dth_K·dth_M 을 E10 의 판단 시점별 표(e10_by_tau.csv:
dth_dl, dth_closed, mature)와 판단 시점으로 맞춘다.
비교 1 = dth_dl − dth_K(기한 전 진행 중 건), 비교 2 = dth_K − dth_closed(기한이 지난 미완료 건), 비교 3 = dth_M − mature(모형 형태).
출력: results/followup/e11_summary.csv, e11_by_tau.csv
"""
import os
import numpy as np
import pandas as pd

OUT = 'results/followup'
SETS = {'olist2017': 1, 'olist': 1, 'meituan': 1, 'boston': 1, 'boston2023': 1}
B, SEED = 4000, 20261226


def mbb(x, block, rng):
    x = np.asarray(x, float)
    n = len(x)
    nb = int(np.ceil(n / block))
    st = rng.integers(0, max(n - block + 1, 1), size=(B, nb))
    idx = np.minimum((st[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n], n - 1)
    m = x[idx].mean(1)
    return x.mean(), np.quantile(m, .025), np.quantile(m, .975)


def main():
    rng = np.random.default_rng(SEED)
    e10 = pd.read_csv(f'{OUT}/e10_by_tau.csv')
    e10['tau'] = e10['tau'].astype(str)
    rows, by = [], []
    for name, block in SETS.items():
        f = f'outputs/e11_{name}.csv'
        if not os.path.exists(f):
            print('missing', f)
            continue
        d = pd.read_csv(f)
        d['tau'] = d['tau'].astype(str)
        w = d.pivot_table(index='tau', columns='model', values='auc')[['dth_K', 'dth_M']]
        p = d.pivot_table(index='tau', columns='model', values='pcoc')[['dth_K', 'dth_M']].add_prefix('pcoc_')
        base = e10[e10.data == name].set_index('tau')[['dth_dl', 'dth_closed', 'mature']]
        m = w.join(base, how='inner').join(p, how='left')
        r = dict(data=name, n_tau=len(m))
        for k, (a, b) in {'dl_K': ('dth_dl', 'dth_K'), 'K_closed': ('dth_K', 'dth_closed'),
                          'M_mature': ('dth_M', 'mature'), 'dl_M': ('dth_dl', 'dth_M')}.items():
            x = (m[a] - m[b]).dropna()
            est, lo, hi = mbb(x.values, block, rng)
            r.update({k: est, k + '_lo': lo, k + '_hi': hi, k + '_wins': int((x > 0).sum())})
        for c in ['dth_dl', 'dth_K', 'dth_closed', 'dth_M', 'mature']:
            r['auc_' + c] = m[c].mean()
        r['pcoc_K'] = m['pcoc_dth_K'].mean()
        r['pcoc_M'] = m['pcoc_dth_M'].mean()
        rows.append(r)
        by.append(m.reset_index().assign(data=name))
    s = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(s.round(4).to_string())
    c1 = int((s.dl_K_lo > 0).sum())
    c1n = int((s.dl_K_lo <= 0).sum())
    c2 = int((s.K_closed_lo > 0).sum())
    verdict = ('in-progress-before-deadline cases raise ranking' if c1 >= 3 else
               'keep past-deadline open cases' if (c1n >= 3 and c2 >= 3) else 'differs by data')
    print(f'comparison 1 CI>0: {c1}/{len(s)}; comparison 2 CI>0: {c2}/{len(s)}; verdict: {verdict}')
    s.to_csv(f'{OUT}/e11_summary.csv', index=False)
    pd.concat(by).to_csv(f'{OUT}/e11_by_tau.csv', index=False)


if __name__ == '__main__':
    main()
