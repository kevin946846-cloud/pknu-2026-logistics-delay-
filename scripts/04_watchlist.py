"""운영 담당자용 일일 점검 리스트 생성.

    python scripts/04_watchlist.py --date 2018-03-12               # A(승인)·B(인계) 둘 다
    python scripts/04_watchlist.py --date 2018-03-12 --scenario B --top 0.1

기준일까지 알 수 있는 정보만으로 모델을 학습해, 그날 승인(A)·인계(B)된 주문의 위험 순위,
예상 수령일, 보수적 안내일(80% 분위), 권장 조치, 위험 사유 상위 3개를 출력한다.
판매자 인계 지연 경보(승인 후 5일 미인계)도 함께 만든다.
출력: outputs/watchlist/{date}_{A|B}.csv, {date}_stalled_handover.csv
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.watchlist import build_watchlist, stalled_handover_alerts  # noqa: E402

DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
LGB_SETS = {"A": dict(realtime=False, drop=DRIFT), "B": dict(realtime=True, drop=DRIFT)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--scenario", choices=["A", "B", "both"], default="both")
    ap.add_argument("--top", type=float, default=0.20, help="목록에 올릴 상위 비율")
    a = ap.parse_args()

    out_dir = config.OUTPUT_DIR / "watchlist"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = add_label(load_raw())
    for sc in (["A", "B"] if a.scenario == "both" else [a.scenario]):
        Xf = build_features(df, sc, realtime=True)
        nl, cl = feature_lists(sc, **LGB_SETS[sc])
        ns, cs = feature_lists(sc, realtime=False, drop=DRIFT)
        wl, summary = build_watchlist(df, Xf[nl + cl], Xf[ns + cs], sc, a.date, a.top)
        wl.to_csv(out_dir / f"{a.date}_{sc}.csv", index=False, encoding="utf-8-sig")
        # 사후 확인용 (운영 시에는 알 수 없음): 목록 주문의 실제 지연율
        summary["(사후확인) 목록 실제 지연율"] = round(float(df.loc[wl.index, "is_late"].mean()), 3)
        summary["(사후확인) 당일 전체 실제 지연율"] = round(float(
            df.loc[(df[config.DECISION_COL[sc]].dt.normalize() == a.date), "is_late"].mean()), 3)
        print(f"\n=== {sc} {'승인' if sc == 'A' else '인계'} 주문 점검 리스트 ({a.date}) ===")
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        print(wl.head(5)[["order_id", "customer_state", "late_prob", "estimated_delivery", "safe_eta_80pct",
                          "action", "top_reasons"]].to_string(index=False))

    st = stalled_handover_alerts(df, a.date)
    st.to_csv(out_dir / f"{a.date}_stalled_handover.csv", index=False, encoding="utf-8-sig")
    print(f"\n판매자 인계 지연 경보 (승인 후 5일 미인계): {len(st)}건 → {out_dir}")


if __name__ == "__main__":
    main()
