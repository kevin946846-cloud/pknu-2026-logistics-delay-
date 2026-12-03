"""세그먼트 안에서도 모델이 변별하는가: 같은 세그먼트 안 주별-백분위 ROC-AUC 를 모델별로 비교 (B 물류 인계 직후, 3월).

    python scripts/17_segment_models.py      # 수 초 (02_train_evaluate.py 의 predictions_B.csv 필요)

전체 AUC 가 지연율이 다른 지역 집단(SP 9% vs SP 외 26%)을 가르는 데서만 나온 것이라면, 집단 안에서는
경로 규칙과 모델의 차이가 사라져야 한다. 05_robustness.py 의 세그먼트 정의·계산(segment_auc)을 그대로 쓴다.
출력: outputs/review_segment_models.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.features import build_features  # noqa: E402
from src.robustness import segment_auc, within_week_percentile  # noqa: E402
from src.validation import period_mask  # noqa: E402

MODELS = {"p_rule_lane_rate": "경로 규칙", "p_lightgbm": "LightGBM", "p_survival_aft": "생존 모델", "p_ensemble": "앙상블"}


def main():
    df = add_label(load_raw())
    te = period_mask(df, config.TEST_START, config.TEST_END)
    o = df.loc[te]
    week = pd.cut(o["order_purchase_timestamp"], pd.to_datetime(config.WEEKLY_RETRAIN_STARTS[:-1] + [config.TEST_END]),
                  right=False).astype(str).values
    same = build_features(df, "A", realtime=False).loc[te, "same_state"].values == 1
    segs = {"고객 지역": np.where(o["customer_state"] == "SP", "SP", "SP 외"),
            "배송 범위": np.where(same, "같은 주", "다른 주"),
            "상품 수": np.where(o["order_item_count"] > 1, "2개 이상", "1개"),
            "상품 금액": pd.qcut(o["price_total"], 4, labels=["하위25%", "25~50%", "50~75%", "상위25%"]).astype(str)}
    p = pd.read_csv(config.OUTPUT_DIR / "predictions_B.csv")
    assert (p["order_id"].values == o["order_id"].values).all()
    out = None
    for col, name in MODELS.items():
        s = segment_auc(p["is_late"], within_week_percentile(p[col], week), segs).rename(columns={"auc": name})
        out = s if out is None else out.merge(s[["segment", "value", name]], on=["segment", "value"])
    out.to_csv(config.OUTPUT_DIR / "review_segment_models.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
