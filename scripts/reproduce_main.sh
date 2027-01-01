#!/usr/bin/env bash
# 본문의 표를 만든다. 저장소 최상위에서
#   bash scripts/reproduce_main.sh all      원자료부터(2코어에서 약 12시간)
#   bash scripts/reproduce_main.sh tables   원자료 없이 results/tuned 의 CSV 로 본문 표의 값을 다시 출력
set -euo pipefail; cd "$(dirname "$0")/.."; PY=${PY:-python}; export PY OMP_NUM_THREADS=1
if [ "${1:-tables}" = tables ]; then $PY scripts/156_print_tables.py; $PY scripts/164_checks.py; $PY scripts/180_print_supp_tables.py; mkdir -p outputs/figs; for f in concept decomp year; do $PY scripts/101_short_figs.py $f outputs/figs; done; $PY scripts/187_main_figs.py outputs/figs; exit; fi   # 표, t 구간, 그림
$PY scripts/98_full_decomp.py lade   # LaDe의 평가 시점 목록(146번이 이 산출물의 이름을 읽는다)
for d in boston boston2023 meituan olist2018 olist2017 lade philly; do $PY scripts/146_tuned_main.py $d; done   # 여섯 후보 설정으로 네 표본과 분류기 학습
$PY scripts/147_tuned_select.py                     # 시간순 설정 선택, 작업 폴더 tuned/ fixed/ (Table P13, P1, P4)
$PY scripts/148_patch_fixed.py                      # 보조 실험용 사본에 새 구간 처리 적용
$PY scripts/140_weight_diag.py; $PY scripts/141_e31_summary.py   # Table P15 의 모형 없는 지연률
bash scripts/150_run_e34.sh A; bash scripts/152_run_lade.sh; bash scripts/150_run_e34.sh B; bash scripts/150_run_e34.sh C
cp scripts/154_long_path_sim.py fixed/scripts/; (cd fixed; TUNE_CFG=3 $PY scripts/154_long_path_sim.py)          # Table P24 의 긴 약속
cp scripts/107_proxy_removal.py scripts/157_drop_routing.py scripts/158_lade_2x2.py fixed/scripts/
(cd fixed; ALL84=1 TUNE_CFG=4 $PY scripts/107_proxy_removal.py meituan; TUNE_CFG=4 $PY scripts/157_drop_routing.py boston; TUNE_CFG=0 $PY scripts/157_drop_routing.py boston2023; TUNE_CFG=4 $PY scripts/157_drop_routing.py philly
 for c in 12 24; do for w in all part; do TUNE_CFG=5 $PY scripts/158_lade_2x2.py $c $w; done; done)          # E36
cp scripts/162_unexplained.py fixed/scripts/
(cd fixed; TUNE_CFG=4 $PY scripts/162_unexplained.py olist2017; TUNE_CFG=2 $PY scripts/162_unexplained.py lade; TUNE_CFG=4 $PY scripts/162_unexplained.py olist2017 fast; TUNE_CFG=2 $PY scripts/162_unexplained.py lade fast
 TUNE_CFG=0 $PY scripts/157_drop_routing.py boston2023 all; TUNE_CFG=4 $PY scripts/157_drop_routing.py boston all; TUNE_CFG=4 $PY scripts/157_drop_routing.py philly all)          # E38
bash scripts/151_tuned_tables.sh all                # results/tuned/main, results/tuned/fixed
$PY scripts/155_review_checks.py; $PY scripts/159_e36_summary.py; $PY scripts/160_loss_theory.py; $PY scripts/161_cost_grid.py; $PY scripts/163_e38_summary.py; $PY scripts/164_checks.py; $PY scripts/156_print_tables.py
$PY scripts/121_dc311_prereg.py; $PY scripts/122_dc311_tests.py; $PY scripts/165_dc311_current_rule.py; $PY scripts/166_dc311_current_tests.py; $PY scripts/167_dc311_describe.py; $PY scripts/168_dc311_extra.py   # 등록한 검증(워싱턴 DC, 본문 5.8절)
$PY scripts/173_dc311_no_routing.py; $PY scripts/174_dc311_no_routing_tests.py; $PY scripts/175_dc311_routing_overlap.py   # 담당 피처를 뺀 점검(E43, 등록에 없음)
for d in dc philly boston2023 boston; do $PY scripts/176_deadline_rule.py $d; done; $PY scripts/177_deadline_check.py dc; cp scripts/176_deadline_rule.py scripts/177_deadline_check.py fixed/scripts/
(cd fixed; TUNE_CFG=0 $PY scripts/177_deadline_check.py boston2023; TUNE_CFG=4 $PY scripts/177_deadline_check.py boston; TUNE_CFG=4 $PY scripts/177_deadline_check.py philly); $PY scripts/178_deadline_tests.py   # 표준 기한에서 벗어난 건을 뺀 점검(E44, 등록에 없음)
for d in olist2017 olist2018 meituan lade boston2023 boston dc philly; do PYTHONPATH=. $PY scripts/169_clf_baselines.py $d; done; $PY scripts/170_clf_baselines_summary.py; $PY scripts/171_e42_meta.py; $PY scripts/172_e42_cost_t.py   # 분류기 기준선(본문 5.6절, Table P30, P17)
$PY scripts/179_reviewer_checks.py   # 이질성, 표본과 설정의 분리, Brier 분해(E46)
for d in boston2023 boston dc philly; do $PY scripts/181_simple_alternatives.py $d; PYTHONPATH=. $PY scripts/182_imputation_sensitivity.py $d; done; PYTHONPATH=. $PY scripts/182_imputation_sensitivity.py lade; $PY scripts/183_simple_alternatives_summary.py; $PY scripts/184_order_preserving_calibration.py   # 단순한 대안(본문 5.2절, Table P31, P22), 대입 모형의 설정(Table P23)
for d in boston2023 dc lade boston philly; do PYTHONPATH=. $PY scripts/185_windows.py $d; done; PYTHONPATH=. $PY scripts/186_split_hybrid_capacity.py; PYTHONPATH=. $PY scripts/188_window_summary.py; PYTHONPATH=. $PY scripts/190_recal_decomp.py; PYTHONPATH=. $PY scripts/189_lade72.py 0; PYTHONPATH=. $PY scripts/189_lade72.py 1; PYTHONPATH=. $PY scripts/191_lade72_summary.py   # 보정과 표본의 몫(Table 2, 5, P34), 학습 창(본문 5.5절)
ALL=1 $PY scripts/121_dc311_prereg.py; ALL=1 $PY scripts/122_dc311_tests.py; ALL=1 $PY scripts/165_dc311_current_rule.py; ALL=1 $PY scripts/166_dc311_current_tests.py   # 민감도
mkdir -p outputs/figs; for f in concept decomp year; do $PY scripts/101_short_figs.py $f outputs/figs; done; $PY scripts/187_main_figs.py outputs/figs   # Figure 1~4, P2, 보충자료 Figure P1
