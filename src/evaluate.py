"""평가 지표.

지연은 소수 클래스(약 13%)이고, 운영 담당자는 '상위 몇 % 주문을 점검할지'를 정하므로
ROC-AUC 외에 PR-AUC, 상위 K% 정밀도/재현율(=점검 효율)을 함께 본다.
"""
import numpy as np
import pandas as pd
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


def expected_calibration_error(y, p, n_bins=10):
    """동일 개수 구간 기준 ECE: 예측 확률 평균과 실제 지연율의 가중 평균 차이."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    ece = 0.0
    for b in np.array_split(order, n_bins):
        if len(b):
            ece += len(b) / len(p) * abs(p[b].mean() - y[b].mean())
    return float(ece)


def evaluate(y, p, threshold):
    y = np.asarray(y)
    pred = (p >= threshold).astype(int)
    out = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "mean_pred": float(np.mean(p)),
        "threshold": threshold,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "base_rate": float(y.mean()),
    }
    for r in config.TOP_K_RATES:
        out.update(top_k_metrics(y, p, r))
    return out


def evaluate_within_periods(y, p, periods, k_rate=0.10):
    """기간(주)별로 따로 평가한 뒤 평균. 운영은 '이번 주 주문 중 상위 K%'를 고르므로 이 방식이 실제 조건에 맞다.
    (기간마다 지연 수준이 달라 전체를 한꺼번에 줄 세우면 보정 오차가 순위 지표에 섞인다)"""
    y, p, periods = np.asarray(y), np.asarray(p), np.asarray(periods)
    rows = []
    for g in np.unique(periods):
        m = periods == g
        yy, pp = y[m], p[m]
        k = max(1, int(round(len(pp) * k_rate)))
        top = np.argsort(-pp)[:k]
        rows.append({
            "roc_auc": roc_auc_score(yy, pp), "pr_auc": average_precision_score(yy, pp),
            f"precision@top{int(k_rate*100)}%": yy[top].mean(),
            f"recall@top{int(k_rate*100)}%": yy[top].sum() / max(1, yy.sum()),
            f"lift@top{int(k_rate*100)}%": yy[top].mean() / max(1e-9, yy.mean()),
        })
    return {f"wk_{k}": float(v) for k, v in pd.DataFrame(rows).mean().items()}
