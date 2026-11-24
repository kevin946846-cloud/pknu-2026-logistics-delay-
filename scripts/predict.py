"""운영용 예측 CLI — 학습·저장·불러오기·채점을 한 번에.

    # 1) 기준 시각까지의 주문으로 학습하고 모델 저장
    python scripts/predict.py train --data data/raw/PKNU_2026_logistics.csv --as-of 2018-03-12 --scenario B \\
        --model models/B_2018-03-12.joblib

    # 2) 저장한 모델로 그날 판단 시점이 도래한 주문 채점 (A: 승인, B: 인계)
    python scripts/predict.py score --data orders.csv --model models/B_2018-03-12.joblib --day 2018-03-12

    # 3) 배송 중 주문 재평가: '아직 안 왔다'는 정보로 지연 확률 갱신
    python scripts/predict.py in-transit --data orders.csv --model models/B_2018-03-12.joblib --as-of 2018-03-14

    # 4) 신규 주문의 배송 예정일(약속일) 산정 — 목표 정시율을 지키는 가장 짧은 약속 (보고서 §5)
    python scripts/predict.py promise --data orders.csv --as-of 2018-03-12 [--target 0.9] [--save models/promise.joblib]

--data 는 대회 데이터와 같은 컬럼의 CSV. 아직 인계·수령되지 않은 주문은 해당 시각을 비워 두면 된다.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.pipeline import DelayRiskModel  # noqa: E402
from src.promise import PromiseEngine  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--as-of", required=True)
    t.add_argument("--scenario", choices=["A", "B"], required=True)
    t.add_argument("--model", required=True)
    s = sub.add_parser("score")
    s.add_argument("--data", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--day", help="채점할 날 (기본: 모델 기준일)")
    s.add_argument("--out")
    r = sub.add_parser("in-transit")
    r.add_argument("--data", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--as-of", required=True)
    r.add_argument("--out")
    p = sub.add_parser("promise")
    p.add_argument("--data", required=True)
    p.add_argument("--as-of", required=True, help="이 시각까지의 정보로 학습·보정")
    p.add_argument("--day", help="약속일을 산정할 구매일 (기본: as-of 날짜)")
    p.add_argument("--target", type=float, help="목표 정시율 (기본 config.PROMISE_TARGET_ON_TIME)")
    p.add_argument("--cost-ratio", type=float, help="지연 비용/약속 1일 비용 비율을 주면 ACI 대신 비용 기반 분위")
    p.add_argument("--save")
    p.add_argument("--out")
    a = ap.parse_args()

    orders = pd.read_csv(a.data)
    if a.cmd == "promise":
        eng = PromiseEngine(target_on_time=a.target, cost_ratio=a.cost_ratio).fit(orders, a.as_of)
        out = eng.promise(orders, eng.orders_purchased_on(orders, a.day))
        if a.save:
            eng.save(a.save)
        path = Path(a.out or config.OUTPUT_DIR / "predictions" / f"promise_{a.day or eng.as_of.date()}.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False, encoding="utf-8-sig")
        print(json.dumps({"orders": len(out), "quantile_used": round(eng.quantile, 4), "target": eng.target,
                          "mean_promise_days": round(float(out["promise_days"].mean()), 1),
                          "mean_vs_olist_days": round(float(out["vs_olist_days"].mean()), 1), "saved": a.save,
                          "out": str(path)}, ensure_ascii=False, indent=1))
        print(out.head(10).to_string(index=False))
        return
    if a.cmd == "train":
        m = DelayRiskModel(a.scenario).fit(orders, a.as_of)
        m.save(a.model)
        print(json.dumps({"saved": a.model, "scenario": a.scenario, "as_of": str(m.as_of), **m.train_info_},
                         ensure_ascii=False, indent=1))
        return
    m = DelayRiskModel.load(a.model)
    if a.cmd == "score":
        ids = m.orders_decided_on(orders, a.day)
        out = m.predict(orders, ids)
        default = config.OUTPUT_DIR / "predictions" / f"{m.scenario}_{a.day or m.as_of.date()}.csv"
    else:
        out = m.predict_in_transit(orders, a.as_of)
        default = config.OUTPUT_DIR / "predictions" / f"{m.scenario}_in_transit_{a.as_of}.csv"
    path = Path(a.out or default)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"{len(out)}건 → {path}")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
