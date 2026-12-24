#!/usr/bin/env bash
# 후속 연구(논문) 결과 재현. 원자료 위치:
#   data/raw/          대회 Olist CSV (반합성·1~3월 분석)
#   data/external/olist/      Olist 원본 CSV (Kaggle)
#   data/external/boston311/  Boston 311 연도별 CSV (BOSTON311_DIR 로 바꿀 수 있음)
#   data/external/lade/       LaDe-P pickup_*.parquet 5개
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/repro; mkdir -p "$OUT"
python scripts/34_rq1_hetero_drift.py                 # 반합성 지역 드리프트 (Figure 1 아래 줄)
python scripts/35_real_censoring_decomp.py            # Table 3
python scripts/40_boston311.py                        # Table 4, Figure 2 (outputs/boston311_rq1.csv)
python scripts/41_olist_future_prereg.py              # Table 4 Olist
python scripts/42_lade_prereg.py data/external/lade "$OUT/lade_rq1.csv" 24 72   # Table 5
python scripts/43_lade_explore.py data/external/lade "$OUT/lade_explore.csv"    # 5.5 탐색
python scripts/44_cost_sim.py boston outputs/boston311_clean.pkl "$OUT/pred_boston.parquet"
python scripts/44_cost_sim.py lade data/external/lade "$OUT/pred_lade.parquet"
python scripts/44_cost_sim.py simulate "$OUT/pred_boston.parquet" "$OUT/cost_sim_boston.csv" censored,arrived,known   # Figure 3a
python scripts/44_cost_sim.py simulate "$OUT/pred_lade.parquet" "$OUT/cost_sim_lade.csv" censored,arrived,known,dth,hybrid   # Figure 3b
python scripts/45_stress_test.py "$OUT/stress_test.csv"                          # Table 7
python scripts/46_lade_deadline_hazard.py data/external/lade "$OUT/lade_deadline_hazard.csv"   # 5.5 기한 상대 위험
echo "완료: $OUT 와 outputs/ 의 결과를 results/followup/ 의 파일과 대조하세요."
