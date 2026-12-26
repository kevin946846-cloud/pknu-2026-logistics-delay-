"""E10 summary: closed-only hazard decomposition (docs/plan_E10_closed_hazard.md).

Primary: mean over decision dates of AUC(dth_dl) - AUC(dth_closed), moving-block bootstrap 95% CI.
Secondary: AUC(dth_closed) - AUC(mature); median PCOC.
mature for boston / olist / meituan comes from results/followup/e5_by_tau.csv (same dates).
Output: results/followup/e10_summary.csv, results/followup/e10_by_tau.csv
"""
import os
import numpy as np
import pandas as pd

OUT = 'results/followup'
OLD_DL = {'boston': 'deadline_hazard_boston.csv', 'meituan': 'deadline_hazard_meituan.csv',
          'boston2023': 'boston2023_prereg.csv', 'philly': 'philly_prereg.csv'}
SETS = {  # name: (e10 file, e5 set or None, block)
    # boston, meituan, boston2023, philly: non-overlapping date subsets (THIN=1) -> block 1
    'boston': ('outputs/e10_boston.csv', 'boston', 1),
    'olist': ('outputs/e10_olist.csv', 'olist_A', 5),
    'meituan': ('outputs/e10_meituan.csv', 'meituan', 1),
    'boston2023': ('outputs/e10_boston2023.csv', None, 1),
    'philly': ('outputs/e10_philly.csv', None, 1),
    'olist2017': ('outputs/e10_olist2017.csv', None, 3),
}
B, SEED = 4000, 20261225


def mbb(x, block, rng):
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block + 1, 1), size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    idx = np.minimum(idx, n - 1)
    m = x[idx].mean(1)
    return x.mean(), np.quantile(m, .025), np.quantile(m, .975)


def main():
    rng = np.random.default_rng(SEED)
    e5 = pd.read_csv(f'{OUT}/e5_by_tau.csv')
    rows, by = [], []
    for name, (f, e5set, block) in SETS.items():
        if not os.path.exists(f):
            print('missing', f)
            continue
        d = pd.read_csv(f)
        d['tau'] = d['tau'].astype(str)
        w = d.pivot_table(index='tau', columns='model', values='auc')
        p = d.pivot_table(index='tau', columns='model', values='pcoc')
        if name in OLD_DL and np.allclose(w['dth_dl'].dropna(), 0.5):  # SKIP_DL run: take dth_dl from registered run
            o = pd.read_csv(f'{OUT}/{OLD_DL[name]}')
            o['tau'] = o['tau'].astype(str)
            o = o[o.model == 'dth_dl'].set_index('tau')
            w['dth_dl'] = o['auc'].reindex(w.index)
            p['dth_dl'] = o['pcoc'].reindex(p.index)
            print(name, 'dth_dl taken from', OLD_DL[name], 'matched', int(w['dth_dl'].notna().sum()), 'of', len(w))
        e5['tau'] = e5['tau'].astype(str)
        if 'mature' not in w and e5set is not None:
            m = e5[(e5.set == e5set) & (e5.model == 'mature')].set_index('tau')
            w['mature'] = m['auc'].reindex(w.index)
            # reproducibility check for dth_dl against the earlier run
            old = e5[(e5.set == e5set) & (e5.model == 'dth_dl')].set_index('tau')['auc'].reindex(w.index)
            if old.notna().any():
                print(name, 'dth_dl max |diff| vs e5:', float(np.nanmax(np.abs(w['dth_dl'] - old))))
        w = w.dropna(subset=['dth_dl', 'dth_closed'])
        d1 = w['dth_dl'] - w['dth_closed']
        mean1, lo1, hi1 = mbb(d1.values, block, rng)
        ww = w.dropna(subset=['mature'])
        d2 = ww['dth_closed'] - ww['mature']
        mean2, lo2, hi2 = mbb(d2.values, block, rng)
        rows.append(dict(data=name, n_tau=len(w), auc_dth_dl=w['dth_dl'].mean(),
                         auc_dth_closed=w['dth_closed'].mean(), auc_mature=ww['mature'].mean(),
                         d_dl_closed=mean1, lo=lo1, hi=hi1, wins=int((d1 > 0).sum()),
                         d_closed_mature=mean2, lo2=lo2, hi2=hi2,
                         pcoc_dl=p['dth_dl'].median(), pcoc_closed=p['dth_closed'].median()))
        t = w.reset_index()[['tau', 'dth_dl', 'dth_closed'] + (['mature'] if 'mature' in w else [])]
        t.insert(0, 'data', name)
        by.append(t)
    s = pd.DataFrame(rows)
    v = s[s.data != 'philly']  # Philly stopped at 2 dates (change log 2): reference only
    pos = int((v.lo > 0).sum())
    nul = int((v.lo <= 0).sum())
    verdict = ('in-progress cases raise the hazard ranking' if pos >= 4 else
               'mainly model form' if nul >= 4 else 'differs by data')
    print(s.round(4).to_string())
    print('CI>0:', pos, ' CI<=0:', nul, ' verdict:', verdict, '(5 data; Philly reference only)')
    s.to_csv(f'{OUT}/e10_summary.csv', index=False)
    pd.concat(by).to_csv(f'{OUT}/e10_by_tau.csv', index=False)


if __name__ == '__main__':
    main()
