"""DAG 반사실의 관측 공변량 벤치마킹: 관측된 교란 묶음을 하나씩 빼면 약속 단축 효과가 얼마나 움직이는가.

    python scripts/21_dag_sensitivity.py      # 약 2~4분 (CPU 2코어)

A11의 가정 2(관측 안 된 공통 원인 없음)는 데이터로 검증할 수 없다. 대신 Altonji·Elder·Taber(2005), Oster(2019),
Cinelli & Hazlett(2020)의 '관측 공변량 벤치마킹' 발상을 따라, 이미 통제한 변수 묶음 하나를 일부러 빼고 같은 교차적합
추정을 다시 해 본다. 관측 묶음 하나를 빼서 생기는 효과 변화가 작다면, 관측되지 않은 교란이 결론(약속 단축 효과 > 0)을
뒤집으려면 가장 강한 관측 묶음보다 몇 배는 강해야 한다는 뜻이다. 엄밀한 편향 경계가 아니라 정량적 참고치다.
- 추정량: scripts/15_counterfactual_dag.py 의 주 블록 교차적합 점추정 (3월, 2월)
- 지리 변수는 서로 겹치므로 묶음 전체를 빼는 경우도 함께 본다.
- 결과의 '필요 배수' = 효과 크기 ÷ 가장 큰 변화량 (같은 방향으로 그만큼 강한 교란이 있어야 효과가 0이 된다는 뜻)
출력: outputs/dag_sensitivity.csv
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.features import build_features  # noqa: E402

spec = importlib.util.spec_from_file_location("dag", ROOT / "scripts" / "15_counterfactual_dag.py")
dag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dag)

GROUPS = {
    "고객 지역": ["customer_state", "customer_region"],
    "판매자 지역·경로": ["seller_state_main", "seller_region_main", "lane_region", "multi_seller_state"],
    "거리·배송 범위": ["distance_km", "same_state", "same_region"],
    "상품 (범주·무게·크기)": ["category_main", "product_weight_g_total", "weight_per_item", "dim_sum_max"],
    "금액·운임": ["price_total", "freight_value_total", "freight_ratio"],
    "주문 구성": ["order_item_count", "seller_count"],
    "구매 요일·시각": ["purchase_dow", "purchase_hour"],
}
# 지리 변수끼리는 서로 정보를 겹쳐 가지므로(고객 주 ↔ 거리 ↔ 경로), 하나씩 빼면 영향이 작게 보일 수 있다 → 묶어서도 뺀다
COMBINED = {"지리 전체 (고객·판매자·거리)": GROUPS["고객 지역"] + GROUPS["판매자 지역·경로"] + GROUPS["거리·배송 범위"]}


def main():
    df = add_label(load_raw())
    Xall = build_features(df, "A", realtime=False)[dag.X_COLS]
    day0 = df["order_purchase_timestamp"].dt.normalize()
    P = (df["order_estimated_delivery_date"] - day0).dt.days.values
    D = (df["order_delivered_customer_date"].dt.normalize() - day0).dt.days.values
    logD = np.log1p(D.astype(float))
    late = (D > P).astype(float)
    month = df["order_purchase_timestamp"].dt.month.values
    week = df["order_purchase_timestamp"].dt.isocalendar().week.values.astype(int)
    jan = np.where(month == 1)[0]
    rows = []
    for name, drop in {"전체 (본문)": [], **GROUPS, **COMBINED}.items():
        X = Xall.drop(columns=drop)
        for m, mname in [(3, "3월"), (2, "2월")]:
            e = dag.crossfit_effects(X, P, D, logD, late, month, week, jan, np.where(month == m)[0], late[jan].mean())
            rows.append({"뺀 묶음": name, "월": mname, "약속 단축 %p": round(100 * e["promise_effect"], 2),
                         "운송 정체 %p": round(100 * e["congestion_effect"], 2),
                         "주문 구성 %p": round(100 * e["composition_effect"], 2)})
        print(rows[-2], flush=True)
    out = pd.DataFrame(rows)
    base = out[out["뺀 묶음"] == "전체 (본문)"].set_index("월")
    for col in ["약속 단축 %p", "운송 정체 %p"]:
        out[col.replace(" %p", " 변화 %p")] = out.apply(lambda r: round(r[col] - base.loc[r["월"], col], 2), axis=1)
    summ = []
    for mname in ["3월", "2월"]:
        g = out[(out["월"] == mname) & (out["뺀 묶음"] != "전체 (본문)") & ~out["뺀 묶음"].isin(COMBINED)]
        for col in ["약속 단축", "운송 정체"]:
            mx = g[f"{col} 변화 %p"].abs().max()
            eff = base.loc[mname, f"{col} %p"]
            summ.append({"월": mname, "효과": col, "본문 추정 %p": eff, "관측 묶음 하나를 뺄 때 최대 변화 %p": mx,
                         "가장 큰 묶음": g.loc[g[f"{col} 변화 %p"].abs().idxmax(), "뺀 묶음"],
                         "필요 배수 (효과 ÷ 최대 변화)": round(abs(eff) / mx, 1) if mx > 0 else np.inf,
                         "지리 전체를 뺄 때 변화 %p": float(out[(out["월"] == mname) & out["뺀 묶음"].isin(COMBINED)]
                                                    [f"{col} 변화 %p"].iloc[0])})
    out.to_csv(config.OUTPUT_DIR / "dag_sensitivity.csv", index=False)
    pd.DataFrame(summ).to_csv(config.OUTPUT_DIR / "dag_sensitivity_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
