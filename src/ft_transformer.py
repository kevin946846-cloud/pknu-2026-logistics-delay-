"""FT-Transformer (Gorishniy et al., 2021, NeurIPS "Revisiting Deep Learning Models for Tabular Data") — JAX 구현.

표(주문 단위) 데이터용 최신 딥러닝 기준 모델. 비교 실험(scripts/16_deep_baseline.py)에만 쓰고 운영 모델에는 쓰지 않는다.
  - 피처 토크나이저: 수치 피처 j → x_j · W_j + b_j,  범주 피처 j → E_j[code] + b_j  (각 d차원 토큰)
  - [CLS] 토큰 + Transformer 블록 L개 (pre-norm, 멀티헤드 자기 주의, ReGLU 피드포워드)
  - [CLS] 출력 → LayerNorm → ReLU → 선형 → 지연 로짓
  - 수치 피처는 학습 구간 기준 분위 정규화(QuantileTransformer, 논문과 같음), 결측은 학습 구간 중앙값
  - 학습: AdamW, 시간상 마지막 15% 학습 주문을 검증으로 조기 종료 (미래 정보 없음)
"""
import numpy as np
import pandas as pd

try:  # 선택 의존성: 비교 실험에서만 필요
    import jax
    import jax.numpy as jnp
    import optax
except ImportError:  # pragma: no cover
    jax = None


def _ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * g + b


def _init(key, n_num, cards, d, n_layers, n_heads):
    ks = iter(jax.random.split(key, 8 + 8 * n_layers + len(cards)))
    s = 1 / np.sqrt(d)
    u = lambda k, shape, sc=s: jax.random.uniform(k, shape, minval=-sc, maxval=sc)  # noqa: E731
    p = {"num_w": u(next(ks), (n_num, d)), "num_b": u(next(ks), (n_num, d)),
         "cls": u(next(ks), (1, d)),
         "cat_e": [u(next(ks), (c + 1, d)) for c in cards],
         "cat_b": u(next(ks), (max(len(cards), 1), d)),
         "head_g": jnp.ones(d), "head_b0": jnp.zeros(d), "head_w": u(next(ks), (d, 1)), "head_b": jnp.zeros(1),
         "layers": []}
    f = int(d * 4 / 3)
    for _ in range(n_layers):
        p["layers"].append({
            "ln1_g": jnp.ones(d), "ln1_b": jnp.zeros(d), "ln2_g": jnp.ones(d), "ln2_b": jnp.zeros(d),
            "wq": u(next(ks), (d, d)), "wk": u(next(ks), (d, d)), "wv": u(next(ks), (d, d)), "wo": u(next(ks), (d, d)),
            "w1": u(next(ks), (d, 2 * f)), "b1": jnp.zeros(2 * f), "w2": u(next(ks), (f, d), 1 / np.sqrt(f)),
            "b2": jnp.zeros(d)})
    return p


def _forward(p, xn, xc, n_heads):
    B = xn.shape[0]
    tok = xn[:, :, None] * p["num_w"][None] + p["num_b"][None]                      # (B, n_num, d)
    cats = [p["cat_e"][j][xc[:, j]] + p["cat_b"][j] for j in range(len(p["cat_e"]))]
    parts = [jnp.broadcast_to(p["cls"], (B, 1, tok.shape[-1])), tok]
    if cats:
        parts.append(jnp.stack(cats, axis=1))
    h = jnp.concatenate(parts, axis=1)                                               # (B, T, d)
    d = h.shape[-1]
    hd = d // n_heads
    for L in p["layers"]:
        z = _ln(h, L["ln1_g"], L["ln1_b"])
        q = (z @ L["wq"]).reshape(B, -1, n_heads, hd).transpose(0, 2, 1, 3)
        k = (z @ L["wk"]).reshape(B, -1, n_heads, hd).transpose(0, 2, 1, 3)
        v = (z @ L["wv"]).reshape(B, -1, n_heads, hd).transpose(0, 2, 1, 3)
        a = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd), axis=-1)
        h = h + (a @ v).transpose(0, 2, 1, 3).reshape(B, -1, d) @ L["wo"]
        z = _ln(h, L["ln2_g"], L["ln2_b"]) @ L["w1"] + L["b1"]
        g1, g2 = jnp.split(z, 2, axis=-1)
        h = h + (g1 * jax.nn.relu(g2)) @ L["w2"] + L["b2"]                          # ReGLU
    c = jax.nn.relu(_ln(h[:, 0], p["head_g"], p["head_b0"]))
    return (c @ p["head_w"] + p["head_b"])[:, 0]


class FTTransformerClassifier:
    def __init__(self, num_cols, cat_cols, d=32, n_layers=2, n_heads=4, lr=1e-3, weight_decay=1e-5,
                 batch_size=512, max_epochs=40, patience=5, val_frac=0.15, seed=42):
        if jax is None:
            raise ImportError("FT-Transformer 비교 실험에는 jax, optax 가 필요합니다: pip install 'jax[cpu]' optax")
        self.num_cols, self.cat_cols = list(num_cols), list(cat_cols)
        self.kw = dict(d=d, n_layers=n_layers, n_heads=n_heads)
        self.lr, self.wd, self.bs = lr, weight_decay, batch_size
        self.max_epochs, self.patience, self.val_frac, self.seed = max_epochs, patience, val_frac, seed

    # ---------------------------------------------------------------- 전처리 (학습 구간 기준)
    def _prep_fit(self, X):
        from sklearn.preprocessing import QuantileTransformer
        Xn = X[self.num_cols].astype(float)
        self.med_ = Xn.median()
        self.qt_ = QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution="normal",
                                       subsample=10**9, random_state=self.seed).fit(Xn.fillna(self.med_))
        self.cats_ = {c: {v: i + 1 for i, v in enumerate(pd.Series(X[c].astype(str)).unique())} for c in self.cat_cols}

    def _prep(self, X):
        xn = self.qt_.transform(X[self.num_cols].astype(float).fillna(self.med_)).astype(np.float32)
        xc = np.stack([X[c].astype(str).map(self.cats_[c]).fillna(0).astype(np.int32).values
                       for c in self.cat_cols], axis=1) if self.cat_cols else np.zeros((len(X), 0), np.int32)
        return xn, xc

    # ---------------------------------------------------------------- 학습
    def fit(self, X, y, order=None):
        """order: 시간 순서(판단 시각). 마지막 val_frac 를 조기 종료용 검증으로 쓴다."""
        y = np.asarray(y, np.float32)
        idx = np.argsort(np.asarray(order)) if order is not None else np.arange(len(y))
        n_val = max(1, int(len(y) * self.val_frac))
        tr, va = idx[:-n_val], idx[-n_val:]
        self._prep_fit(X.iloc[tr])
        xn, xc = self._prep(X)
        nh = self.kw["n_heads"]
        params = _init(jax.random.PRNGKey(self.seed), len(self.num_cols),
                       [len(self.cats_[c]) for c in self.cat_cols], self.kw["d"], self.kw["n_layers"], nh)
        opt = optax.adamw(self.lr, weight_decay=self.wd)
        state = opt.init(params)

        def loss_fn(p, a, b, t):
            return optax.sigmoid_binary_cross_entropy(_forward(p, a, b, nh), t).mean()

        @jax.jit
        def step(p, s, a, b, t):
            l, g = jax.value_and_grad(loss_fn)(p, a, b, t)
            upd, s = opt.update(g, s, p)
            return optax.apply_updates(p, upd), s, l

        eval_loss = jax.jit(loss_fn)
        rng = np.random.default_rng(self.seed)
        best, best_p, wait = np.inf, params, 0
        for epoch in range(self.max_epochs):
            perm = rng.permutation(tr)
            for i in range(0, len(perm) - self.bs + 1, self.bs):  # 마지막 자투리 배치는 버림 (jit 재컴파일 방지)
                b = perm[i:i + self.bs]
                params, state, _ = step(params, state, xn[b], xc[b], y[b])
            vl = float(eval_loss(params, xn[va], xc[va], y[va]))
            if vl < best - 1e-4:
                best, best_p, wait = vl, params, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.params_, self.best_val_loss_, self.epochs_ = best_p, best, epoch + 1
        self._fwd = jax.jit(lambda p, a, b: _forward(p, a, b, nh))
        return self

    def predict_proba(self, X):
        xn, xc = self._prep(X)
        z = np.concatenate([np.asarray(self._fwd(self.params_, xn[i:i + 4096], xc[i:i + 4096]))
                            for i in range(0, len(xn), 4096)])
        p = 1 / (1 + np.exp(-z))
        return np.stack([1 - p, p], axis=1)
