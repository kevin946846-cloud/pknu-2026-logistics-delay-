"""평가 지표.

지연은 소수 클래스(약 13%)이고, 운영 담당자는 '상위 몇 % 주문을 점검할지'를 정하므로
ROC-AUC 외에 PR-AUC, 상위 K% 정밀도/재현율(=점검 효율)을 함께 본다.
"""
import numpy as np
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_score,
    recall_score, roc_auc_score,
)

from . import config


def best_f1_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def top_k_metrics(y, p, rate):
    y = np.asarray(y)
    k = max(1, int(round(len(p) * rate)))
    idx = np.argsort(-p)[:k]
    hit = y[idx].sum()
    return {
        f"precision@top{int(rate*100)}%": float(hit / k),
        f"recall@top{int(rate*100)}%": float(hit / max(1, y.sum())),
        f"lift@top{int(rate*100)}%": float((hit / k) / max(1e-9, y.mean())),
    }


def evaluate(y, p, threshold):
    y = np.asarray(y)
    pred = (p >= threshold).astype(int)
    out = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": threshold,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "base_rate": float(y.mean()),
    }
    for r in config.TOP_K_RATES:
        out.update(top_k_metrics(y, p, r))
    return out
