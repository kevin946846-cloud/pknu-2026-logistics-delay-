# 결과 파일 목록과 발표 숫자 대조표

`python scripts/12_export_results.py` 가 `make all` 결과(`outputs/`)에서 만든 파일입니다. 주문 단위 파일과 점검 리스트는 대회 데이터의 행을 담고 있어 올리지 않았습니다.

## 발표 자료 숫자 → 결과 파일

아래 마지막 열은 이 스크립트가 CSV에서 다시 읽어 계산한 값입니다.

| 발표 위치        | 발표 자료의 숫자                                   | 결과 파일                                | 조건                            | CSV에서 다시 계산한 값          |
|:-------------|:--------------------------------------------|:-------------------------------------|:------------------------------|:------------------------|
| 2·7·15쪽      | B 주별 ROC-AUC 0.753                          | test_results.csv                     | weekly, ensemble, B           | 0.753                   |
| 7쪽           | A 주별 ROC-AUC 0.723                          | test_results.csv                     | weekly, ensemble, A           | 0.723                   |
| 6쪽           | LightGBM 매주 재학습 B 0.737                     | test_results.csv                     | weekly, lightgbm, B           | 0.737                   |
| 2·6쪽·A16     | 앙상블 미래 라벨 상한 B 0.760                        | review_oracle.csv                    | 앙상블, 미래 라벨 (상한), B            | 0.760                   |
| 7쪽           | 단순 4-피처 B 0.690                             | review_simple_baseline.csv           | B, simple_logistic            | 0.690                   |
| 2·7쪽         | 상위 10% 정밀도 B 51.5% (주별 평균)                  | test_results.csv                     | weekly, ensemble, B           | 51.5%                   |
| 9·15쪽        | 상위 10% 점검 시 포착 356건                         | policy_capture_curve.csv             | B_ensemble, k=0.10            | 356                     |
| 9·15쪽        | 무작위 129건 / 경로 규칙 236건                       | policy_capture_curve.csv             | random / rule, k=0.10         | 129 / 236               |
| 2·3쪽         | 3월 약속 단축 기여 +5.7%p                          | eda_counterfactual_decomposition.csv | 3월, promise_shortening_pp     | 5.7                     |
| 2·11쪽        | 운송 평소 속도로 막는 지연 111건 (무작위 80건)              | review_levers.csv                    | B, 운송 평소 속도                   | 111 / 80                |
| 11쪽          | 허브 용량 제약: 절반을 떠안으면 순감소 82~92건, 제로섬이면 47~67건 | capacity_sensitivity.csv             | 앙상블, 떠안는 비율 0.5 / 1.0 (몰림~분산) | 82~92 / 47~67           |
| 2·13·15쪽     | 같은 정시율 엔진: 정시율 90.8%, 평균 27.7일, 최악 권역 89.7% | review_promise_matched.csv           | target 0.87                   | 90.8%, 27.7일, 89.7%     |
| A20          | λ* (금액 가중, 목표 0.90) 0.44 / 0.58             | demand_break_even.csv                | 3월, β 0.73% / 1.0%            | 0.44 / 0.58             |
| A20·A6       | 기본 시나리오 가중 λ 0.56, 순효과 +1.6% / −0.2%        | demand_lambda_scenarios.csv          | 기본, CM 25%                    | 0.56, +1.6% / -0.2%     |
| 10쪽·A19      | 배송 중 재평가 AUC 0.715 → 0.826                  | monitor_in_transit.csv               | B, 3/19 → 3/26                | 0.715 → 0.826           |
| A17          | 앙상블 − LightGBM B AUC +0.015 [0.008, 0.023]  | robust_bootstrap_pairs.csv           | B, auc                        | +0.015 [0.008, 0.023]   |
| A15          | 생존 분포 80%·90% 분위 포함률 77%·89%                | survival_quantile_coverage.csv       | B, 3월                         | 77.1% · 88.9%           |
| A11·A15      | 지리 전체를 빼도 약속 효과 +1.0%p, 약 6.5배              | dag_sensitivity_summary.csv          | 3월                            | +1.0%p, 6.5배            |
| A14          | 금액순 대비 +6.4%p [4.0, 9.6]                    | value_weighted_gate.csv              | B, 3월, 상위 10%                 | +6.4 [4.0, 9.6]         |
| A18          | SP 고객 앙상블 0.646 / 규칙 0.605                  | review_segment_models.csv            | B, 3월                         | 0.646 / 0.605           |
| A11          | DAG 반사실 (교차적합) 3월 약속 +6.7 / 정체 +5.2%p       | dag_crossfit.csv                     | 3월, crossfit_pp               | +6.7 / +5.2             |
| A12          | FT-Transformer 주별 ROC-AUC (시드 3개 평균) A / B  | deep_baseline.csv                    | 3월 매주 재학습                     | 0.682 / 0.695           |
| 2·15쪽·A17·A9 | 4~8월 미래 기간 검증 B 앙상블 0.810 / 경로 규칙 0.600     | ext_validation.csv                   | 2018-04~08, B                 | 0.810 / 0.600           |
| A9           | 4~8월 A 생존 0.703 / 앙상블 0.691                 | ext_validation.csv                   | 2018-04~08, A                 | 0.703 / 0.691           |
| A9           | 상위 10% 점검 포착 692 / 182 / 134건               | ext_validation_capture.csv           | B, ensemble / rule / random   | 692 / 182 / 134         |
| 3쪽·A10       | 1~2점 리뷰 70% vs 11%, 층 안 차이 +58%p            | impact_summary.json                  | 2018-01~03                    | 70.3% vs 10.8%, +58.5%p |
| 11·15쪽       | A/B 그룹당 약 1,560건, 약 9주                      | impact_pilot.csv                     | 지연율 50→45%                    | 1,562건, 8.9주            |

## 파일 목록 (행 수, SHA-256 앞 16자리)

| 파일                                   |   행 수 | SHA-256          |
|:-------------------------------------|------:|:-----------------|
| ablation.csv                         |     8 | f99deb00ca28c1e1 |
| capacity_sensitivity.csv             |     8 | 16bc93b0ba51564a |
| condition_tables.xlsx                |       | 1e1ad935105607ba |
| cv_results.csv                       |    54 | fe5f5762a05b8e32 |
| dag_counterfactual.csv               |    16 | 09a6bb8f2b2c0cbf |
| dag_crossfit.csv                     |    16 | f31790a7c2b25f23 |
| dag_policy_fit.json                  |       | 8881d140b1f74caf |
| dag_sensitivity.csv                  |    18 | 9347470264259195 |
| dag_sensitivity_summary.csv          |     4 | 879f13b821d5ccda |
| deep_baseline.csv                    |     6 | 0906c5a6a630fb0e |
| deep_baseline_cv.csv                 |    18 | a205037f70d54f25 |
| demand_break_even.csv                |    70 | d0d5a6d3ee5da518 |
| demand_lambda_scenarios.csv          |    48 | 5ae456359bbcd92e |
| demand_log.txt                       |       | ebe2a428cc4ced4d |
| demand_optimal_target.csv            |    30 | 13969e16545d3218 |
| demand_region.csv                    |     5 | de9f3d9a4cddc8df |
| demand_region_targets.csv            |    30 | b01a830c700c1b3c |
| eda_counterfactual_decomposition.csv |     3 | 586de01976f2b601 |
| eda_delay_severity.csv               |     6 | f9066113d51b702c |
| eda_log.txt                          |       | 3abe3abd2ff9b14a |
| eda_weekly.csv                       |    13 | 95ab6e0806689d36 |
| ext_summary.json                     |       | f50a2ff6d5572819 |
| ext_validation.csv                   |    20 | fc912ea8955fb075 |
| ext_validation_capture.csv           |    12 | 1d6224e5c473ce23 |
| ext_validation_weekly.csv            |    42 | ba044cc7b2a46c3d |
| impact_pilot.csv                     |     2 | 2f51f469b00ca507 |
| impact_review_by_delay.csv           |     6 | 4a1665831fe8dd23 |
| impact_summary.json                  |       | 936865158279137a |
| lit_aci.csv                          |    11 | 40ec8ed64f93ee36 |
| lit_landmark.csv                     |     8 | 2dac1203f7f2dc1a |
| lit_log.txt                          |       | fdc11616b3e3121c |
| lit_promise_engine_backtest.csv      |     8 | c3234fc3a44c1391 |
| lit_promise_equal_late.csv           |     4 | 79b64f7f2d2260cf |
| lit_promise_frontier.csv             |    41 | 7c2511c6d707d18b |
| monitor_feature_drift.csv            |   296 | d6effdacfab48539 |
| monitor_in_transit.csv               |     8 | 411524b56b8a278c |
| monitor_log.txt                      |       | a7ae2bf1ba657188 |
| monitor_prediction_level.csv         |     9 | 2c309fc1eb2a4fac |
| policy_alert_rules.csv               |     7 | a901da3754359edd |
| policy_break_even.csv                |    10 | aad2fcde5beac85d |
| policy_capture_curve.csv             |    40 | 3f62f01b54114ebb |
| policy_eta_revision.csv              |    60 | 67d6aa50fd443c30 |
| policy_log.txt                       |       | 4a33df9b8dea01bf |
| promise_control.csv                  |    12 | 4d0563b078e5ed52 |
| promise_control_weekly.csv           |    48 | 8f2f3a7719ed96fa |
| regime_recalibration_cv.csv          |    36 | f9171050b4d278ca |
| regime_recalibration_trace.csv       |   114 | 227f5e61e0cfd337 |
| regime_recalibration_verdict.csv     |    10 | cc5981aeafe77107 |
| review_handover_speed.csv            |    10 | bf42c75cf5df351c |
| review_levers.csv                    |     8 | 50311c27f0a33c4a |
| review_log.txt                       |       | 945097c63002cc06 |
| review_oracle.csv                    |    10 | b084d7a342506cb3 |
| review_percentile_daily_share.csv    |    35 | 39f56004ea39718e |
| review_percentile_rank.csv           |     6 | f362035f425c0463 |
| review_promise_matched.csv           |     3 | b7b8765bc6d0950e |
| review_promise_weekly.csv            |     5 | d20166c5ebff777c |
| review_rescue.csv                    |    18 | 4efd648bedff91e9 |
| review_rescue_ranking.csv            |     5 | d1237f0f14985698 |
| review_segment_models.csv            |    10 | 97bdb4301c7d6ec2 |
| review_simple_baseline.csv           |     4 | ef1992e1a08ea79d |
| review_simple_baseline_cv.csv        |    12 | f7c1c04a4459ddfe |
| review_weekly_calibration.csv        |    10 | 02c1930aca4f1595 |
| robust_bootstrap_ci.csv              |    16 | 139d3435e5554082 |
| robust_bootstrap_pairs.csv           |    16 | f66fb50569a9ad3f |
| robust_hparam_search.csv             |    84 | 5355c42ae2aa627e |
| robust_label_sensitivity.csv         |    12 | dd1ea6b38d1f6ff6 |
| robust_log.txt                       |       | ba8503072e8c4136 |
| robust_missed_late.csv               |     4 | 137bcc79c9849c5b |
| robust_seeds.csv                     |    30 | a8c090219d2fc834 |
| robust_segments.csv                  |    28 | 01a95f15c871a3c1 |
| robust_survival_ablation.csv         |     6 | 175881141673f823 |
| robust_weekly_series.csv             |    16 | 438925fb4fbb214f |
| sequential_monitor.csv               |     3 | 9f943179e6ede34c |
| sequential_monitor_path.csv          |   141 | 825fb11cf6b90d42 |
| shap_importance_A.csv                |    31 | 1765e9d7eb89f506 |
| shap_importance_B.csv                |    55 | c5ea52f2b2fe3096 |
| summary.json                         |       | 17f446e5448079be |
| survival_dcal.csv                    |    20 | 10d17c57ef10b381 |
| survival_dcal_bins.csv               |    40 | e29e88a2923b1d9a |
| survival_quantile_coverage.csv       |    36 | cfc8c741f8f95d2a |
| survival_stacking.csv                |    16 | 1870fef1b7cf7af8 |
| test_results.csv                     |    26 | 1d745aa3e826fb3e |
| train_log.txt                        |       | d2cd296c903a254d |
| value_weighted_capture.csv           |     6 | c31bc50f16ff3500 |
| value_weighted_gate.csv              |    12 | d6080c28942cc6fe |
| watchlist_log.txt                    |       | 3edcb402d4259496 |
| weekly_expected_late_B.csv           |     4 | 92aeb8f661b754be |

올리지 않은 파일: demand_per_order.csv (주문 단위), done.txt, done2.txt, done3.txt, done4.txt, predictions_A.csv (주문 단위), predictions_B.csv (주문 단위), watchlist/
