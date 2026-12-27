"""E34 준비(docs/plan_E33_tuned_main.md): fixed/scripts 의 복사본에만 E33 의 1~3을 적용한다. 원본 scripts/ 는 바꾸지 않는다.
설정은 환경 변수 TUNE_CFG(0~5)로 준다. 사용: python scripts/148_patch_fixed.py (147 다음에)"""
from pathlib import Path
R = Path("fixed/scripts")


def sub(f, *pairs):
    p = next(R.glob(f)); t = p.read_text()
    for a, b in pairs: assert t.count(a) >= 1, (f, a); t = t.replace(a, b)
    p.write_text(t)


CAP = '''
_CFG = [(63, 50, 100), (63, 50, 300), (15, 200, 100), (15, 200, 300), (7, 500, 100), (7, 500, 300)][int(os.environ["TUNE_CFG"])]


class _Capped(lgb.LGBMClassifier):
    def fit(self, X, y, **k):
        self.set_params(min_child_samples=min(_CFG[1], max(20, len(y) // 50))); return super().fit(X, y, **k)


def lgbm(seed=0):
    return _Capped(n_estimators=_CFG[2], learning_rate=0.05, num_leaves=_CFG[0], min_child_samples=_CFG[1], subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed, n_jobs=1)


def _old'''
sub("57_*.py", ("\ndef lgbm(seed=0):", CAP + "(seed=0):"), ("    m.fit(P, y)\n    return m, int(len(rep))", "    w = np.ones(len(rep)); c = ~np.asarray(event, bool) & (dur <= MAXB * BIN); w[last[c]] = np.clip(dur[c] / BIN - (nb[c] - 1), 1e-6, 1)\n    m.fit(P, y, sample_weight=w)\n    return m, int(len(rep))"))
sub("46_*.py", ("    m.fit(P, y)\n    return m\n", "    w = np.ones(len(rep)); c = ~np.asarray(event, bool); w[(np.cumsum(nb) - 1)[c]] = np.clip(np.asarray(dur)[c] / BIN - (nb[c] - 1), 1e-6, 1)\n    m.fit(P, y, sample_weight=w)\n    return m\n"), ("BIN, MAXB = lx.BIN, lx.MAXB", "BIN, MAXB = lx.BIN, int(round(24 / lx.BIN))"))
sub("98_*.py", ("W, H, maxb = o.W_DAYS, o.TEST_DAYS, 60", "W, H, maxb = o.W_DAYS, o.TEST_DAYS, 90"), ("W, H, maxb = o.b.W_DAYS, o.b.TEST_DAYS, 60", "W, H, maxb = o.b.W_DAYS, o.b.TEST_DAYS, 90"), ("te = te & np.isfinite(y)", "te = te & np.isfinite(y) & (e < Cend)"), ("te, y, 1.0, 60, K, M", "te, y, 1.0, (s - pd.Timestamp('2018-01-01')).days, K, M"))
sub("106_*.py", ("mb = L if name == \"philly\" else min(L, 60)", "mb = L"), ("to_numpy() & np.isfinite(y)", "to_numpy() & np.isfinite(y) & (e < Cend)"), ('"2022-07-04"', '"2022-07-11"'))
for f in ("109_*.py", "111_*.py"):
    sub(f, ("def fit(self, P, y):", "def fit(self, P, y, sample_weight=1.):"), ("sample_weight=self.w[np.cumsum(P[\"k\"].to_numpy() == 0) - 1]", "sample_weight=sample_weight * self.w[np.cumsum(P[\"k\"].to_numpy() == 0) - 1]"))
sub("109_*.py", ('"2022-07-04"', '"2022-07-11"'))
sub("107_*.py", ('.split("__")[1].split("_") for', '.split("__")[1].split("_")[:2] for'))
print("patched")
