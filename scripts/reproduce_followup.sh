#!/usr/bin/env bash
# 후속 연구(논문) 결과 재현. 원자료 위치:
#   data/raw/          대회 Olist CSV (반합성·1~3월 분석)
#   data/external/olist/      Olist 원본 CSV (Kaggle)
#   data/external/boston311/  Boston 311 연도별 CSV (BOSTON311_DIR 로 바꿀 수 있음)
#   data/external/lade/       LaDe-P pickup_*.parquet 5개
# 표 번호: 이 줄부터 "본문(2단 원고)의 실험" 앞까지의 주석은 보충자료의 번호, 그 뒤는 처음 설정의 표(보충자료 제1부)다. 현재 본문의 표는 이 파일 끝의 reproduce_main.sh 가 만든다.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/repro; mkdir -p "$OUT"
# --- 반합성 초기 실험(5.1 Table 2, 6.1~6.4): 대회 Olist CSV(data/raw/) 필요 ---
python scripts/30_rq1_semisynthetic.py                # 5.1 Table 2 균일 드리프트 본실험
python scripts/31_rq1_baselines.py                    # 5.1 광고식 기준선(FSIW, 의사 라벨)
python scripts/32_rq1_propC_hazard.py                 # 5.2 위상도(균일), 6.1 달력 시각 피처
python scripts/33_rq1_aft_diag.py                     # 6.2 부스팅 AFT 시작점
python scripts/36_rq1_fsiw_dthfix.py                  # 5.1 FSIW·이산시간 위험 보정
python scripts/37_rq1_hybrid.py                       # 6.3 Table 7 하이브리드
python scripts/38_rq1_recency_aft.py                  # 6.3 Table 7 최근 가중 AFT
python scripts/39_rq1_delayed_aci.py                  # 6.4 지연 ACI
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
python scripts/45_stress_test.py "$OUT/stress_test.csv"                          # Table 6
python scripts/46_lade_deadline_hazard.py data/external/lade "$OUT/lade_deadline_hazard.csv"   # 5.5 기한 상대 위험
python scripts/47_phase_tests.py                                                  # 5.2 위상도 검정(기본·시드 군집), Holm
python scripts/47_phase_tests.py prereg                                           # 5.4~5.5 사전 등록 가설 검정(부트스트랩)
python scripts/48_prop2_grid.py                                                   # 3.4 명제 2 격자, 보조정리 1(c) 표
OLIST_MIN_N=1 OLIST_MIN_LATE=1 python scripts/41_olist_future_prereg.py olist_future_noexcl.csv   # 제외 규칙 없는 민감도 + 같은 피처 분류기
LADE_MIN_CLASS=1 LADE_SKIP_CSV=results/followup/lade_rq1.csv python scripts/42_lade_prereg.py data/external/lade outputs/lade_excluded_dates.csv 24   # 제외된 판단 시점만
python scripts/49_meituan_prereg.py outputs/meituan_rq1.csv                       # 5.6 Meituan 사전 등록 검증 (data/external/meituan)
python scripts/50_cox_check.py boston outputs/cox_boston.csv                     # 6.7 Cox 강건성
python scripts/50_cox_check.py lade outputs/cox_lade.csv data/external/lade
python scripts/50_cox_check.py meituan outputs/cox_meituan.csv
python scripts/51_informative_censoring.py outputs/informative_censoring.csv      # 6.7 정보적 중도절단
python scripts/52_phi_sensitivity.py "$OUT/pred_boston.parquet" outputs/phi_boston.csv censored,arrived,known   # 6.7 φ 민감도
MEITUAN_PRED_OUT=outputs/pred_meituan.parquet python scripts/49_meituan_prereg.py outputs/meituan_rerun.csv 2   # 건별 예측(비용·분해용)
python scripts/44_cost_sim.py simulate outputs/pred_meituan.parquet outputs/cost_sim_meituan.csv censored,arrived,known   # 6.5 Meituan
python scripts/53_scale_diag.py outputs/scale_diag.csv                            # 6.8 척도 진단
python scripts/54_gain_decomposition.py                                           # 5.7 Table 6 (pred_boston, pred_lade, pred_meituan 필요)

# --- 통일 프로토콜(시작점 = 관측 중앙값, 척도 = 참 σ) 반합성 재실행: 5.2 위상도, 표 8, 6.7, 6.8 ---
python scripts/55_semisynthetic_unified.py outputs/semi_unified_phase.csv phase
python scripts/55_semisynthetic_unified.py outputs/semi_unified_other.csv stress infcens scale
python scripts/56_semi_unified_summary.py outputs/semi_unified_phase.csv outputs/semi_unified_other.csv
python scripts/47_phase_tests.py block                                             # 겹치는 학습 창: 이동 블록 부트스트랩
# Olist 비용 모의실험(6.5): 시나리오 A 예측 저장 후
OLIST_SCENARIOS=A OLIST_PRED_OUT=outputs/pred_olist.parquet python scripts/41_olist_future_prereg.py olist_rerun_A.csv
python scripts/44_cost_sim.py simulate outputs/pred_olist.parquet outputs/cost_sim_olist.csv censored,arrived,known
# --- 3차 심사 대응: 기한 상대 위험 모형 네 데이터(5.5·7절, Table 9), 척도 규칙 점검(4절), 따름정리 3.1 ---
python scripts/57_deadline_hazard_all.py boston outputs/deadline_hazard_boston.csv outputs/pred_dth_boston.parquet
python scripts/134_merge_boston_preds.py                                            # outputs/pred_all_boston.parquet
python scripts/57_deadline_hazard_all.py meituan outputs/deadline_hazard_meituan.csv outputs/pred_dth_meituan.parquet
python scripts/57_deadline_hazard_all.py olist outputs/deadline_hazard_olist.csv outputs/pred_dth_olist.parquet
python scripts/60_deadline_hazard_summary.py
for d in boston meituan olist; do python scripts/44_cost_sim.py simulate outputs/pred_dth_$d.parquet outputs/cost_sim_dth_$d.csv known,dth_dl; done
python scripts/58_scale_rule_check.py
python scripts/59_variable_e_corollary.py
python scripts/55_semisynthetic_unified.py outputs/semi_unified_other.csv scale   # 척도 0.6σ 추가 칸
python scripts/55_semisynthetic_unified.py outputs/semi_mech.csv mech            # 3.5 기제 분리(공통/건별 e × 드리프트)
python scripts/62_mech_tests.py outputs/semi_mech.csv                             # 기제 분리 검정
python scripts/61_figures.py                                                      # Figure 1~4 (results/followup 만으로)
BOSTON2023_DIR=data/external/boston311_2023 python scripts/63_boston2023_prereg.py   # 5.8 Boston 2023~2025 (자료 확보 전 등록)
python scripts/64_boston2023_tests.py                                             # 5.8 G1~G4
python scripts/65_olist_known_K.py all                                            # Olist 분류기 K 정정 재분석
python scripts/66_boston_yearly.py                                                # 5.8 연도별 분류기 대비
# 4차 심사 후속(E3~E8, docs/plan_E3_E8.md)
python scripts/67_theory_vs_observed.py && python scripts/67_theory_vs_observed.py thm1   # E3
for d in boston olist meituan lade; do python scripts/68_weighted_baseline_real.py $d; R_ONLY=1 python scripts/68_weighted_baseline_real.py $d; done
python scripts/75_thm1_rank.py                                                    # 정리 1 수준·순위 검정
python scripts/69_finite_sample.py outputs/e4_finite_sample.csv                   # E4
PERMUTE_T=1 N_SEEDS=10 python scripts/69_finite_sample.py outputs/e4_permuted.csv 1 8
python scripts/76_e4_summary.py
python scripts/70_weighted_baseline_semi.py && python scripts/79_e5_semi_summary.py  # E5 반합성
python scripts/77_meituan_nohour.py
python scripts/71_prop2_test.py pop && python scripts/71_prop2_test.py exp && python scripts/78_e6_summary.py  # E6
python scripts/73_lade_dth_preds.py cq && python scripts/73_lade_dth_preds.py         # LaDe 위험 모형 건별 예측(부분집합)
python scripts/72_recalibration.py && python scripts/74_e5_summary.py               # E8, E5 요약
# E7 제3자 등록 확증(OSF osf.io/62dqc): Philly311
python scripts/80_philly_eligibility.py && python scripts/81_philly_prereg.py && python scripts/82_philly_tests.py
python scripts/83_philly_block_sensitivity.py                                    # 사후 블록 길이 민감도(등록 외)
# E9 배송 도메인 확증(OSF osf.io/3h95d): Olist 2017
python scripts/84_olist2017_eligibility.py && python scripts/85_olist2017_prereg.py && python scripts/86_olist2017_tests.py
python scripts/87_olist2017_sensitivity.py                                       # 사후 블록 길이·분기 민감도(등록 외)
# E10 원인 분해(등록 외, docs/plan_E10_closed_hazard.md): 완료 건만 학습한 위험 모형
python scripts/88_closed_hazard.py olist && python scripts/88_closed_hazard.py olist2017
for d in boston meituan boston2023 philly; do THIN=1 SKIP_DL=1 python scripts/88_closed_hazard.py $d; done
for d in boston meituan boston2023 olist2017 olist; do THIN=1 python scripts/90_sample_decomp.py $d; done
python scripts/91_e11_summary.py
python scripts/89_e10_summary.py
echo "완료: $OUT 와 outputs/ 의 결과를 results/followup/ 의 파일과 대조하세요."
for d in boston meituan; do python scripts/93_clock_proxy.py $d; cp outputs/e12_$d.csv results/followup/; done
python scripts/94_e12_summary.py
python scripts/95_value_zone.py
for d in boston meituan; do python scripts/96_equal_tuning.py $d; done
python scripts/97_e14_summary.py
# 처음 설정의 표본 비교 E15~E21(보충자료 제1부 1.3절). 2코어에서 약 8시간.
export OMP_NUM_THREADS=1; ALL="boston boston2023 meituan olist2018 olist2017 philly lade"
python scripts/99_theory_check.py; python scripts/102_e17_summary.py                                          # Table 2
python scripts/111_mechanism_sim.py                                                                           # Table 3
for d in $ALL; do python scripts/98_full_decomp.py $d; done
python scripts/103_clf_and_check.py $ALL; python scripts/112_clf_recall.py $ALL                               # Table 9, S2 의 분류기
python scripts/100_e15_summary.py; python scripts/104_support.py; python scripts/105_beyond_window.py         # Table 4, 5, 9, S1~S3
python scripts/132_brier.py; python scripts/137_holm.py   # Table S4, 5.2절 Holm 보정
for d in boston boston2023 philly; do python scripts/106_window_length.py $d; done                            # Table 6
for d in lade meituan; do python scripts/107_proxy_removal.py $d; done; python scripts/108_e18_e19_summary.py
for f in hour dow load2h; do python scripts/107_proxy_removal.py lade $f; done; python scripts/116_e22_summary.py # Table 7
for d in $ALL; do python scripts/109_size_ipcw.py $d; done; python scripts/110_e20_summary.py                 # Table 8
python scripts/114_e21_summary.py; python scripts/113_philly_top10.py; python scripts/115_precision.py                                         # Table 9
for f in concept decomp; do python scripts/101_short_figs.py $f results/figures 2>/dev/null || python scripts/101_short_figs.py $f .; done
python scripts/123_long_promise_calib.py; python scripts/124_ipcw_check.py; python scripts/125_auc_loss.py
for d in boston boston2023 philly; do python scripts/127_window_same_n.py $d; done; for d in meituan olist2017; do python scripts/126_incomplete_orders.py $d; done
python scripts/128_calib_all.py; python scripts/129_e27_summary.py
# 사전 등록 검증(DC 311, 등록 뒤 실행): scripts/120~122, docs/preregistration_E23_dc311.md
for d in boston boston2023 meituan olist2017 olist2018 lade; do python scripts/130_seeds_condG.py $d; done; python scripts/131_e28_summary.py  # 난수·조건부 G·한계 민감도(5.2, 5.5절)
for d in boston boston2023 olist2018 lade w180_boston w180_boston2023; do python scripts/133_bin_cap.py $d; done; for d in olist2018 lade; do python scripts/135_exclusion.py $d; done; python scripts/136_e29_summary.py  # Table S5
for d in meituan olist2018; do python scripts/138_censored_bin.py $d; done; python scripts/139_e30_summary.py  # Table S6, S7
bash scripts/reproduce_main.sh all   # 현재 본문의 주 분석과 보조 실험(E33~E35)
