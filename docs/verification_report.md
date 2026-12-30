# 재현성 점검 기록 (2026-12-25)

심사 의견(코드·결과 CSV 직접 검증)에 따라 요약 스크립트를 다시 실행해 저장소의 결과 파일과 대조하고,
등록·결과 커밋의 순서를 GitHub 서버 기록과 맞춰 보았다. 점검은 저장소의 followup-rq1 가지에서 했다.

## 1. 요약 스크립트 재실행

각 스크립트를 그대로 실행해 outputs/ 에 새로 쓴 파일을 results/followup/ 의 커밋된 파일과 비교했다
(숫자 열은 최대 절대 차이, 글자 열은 값 일치 여부).

| 스크립트 | 결과 파일 | 행 × 열 | 숫자 열 최대 차이 | 글자 열 |
|---|---|---|---|---|
| 47_phase_tests.py | phase_tests.csv | 96 × 11 | 0 | 같음 |
| 47_phase_tests.py | prereg_tests.csv | 72 × 8 | 0 | 같음 |
| 47_phase_tests.py | prereg_tests_block.csv | 42 × 8 | 0 | 같음 |
| 48_prop2_grid.py | prop2_grid.csv | 108 × 10 | 0 | 같음 |
| 48_prop2_grid.py | lemma1_scale.csv | 8 × 5 | 0 | 같음 |
| 48_prop2_grid.py | theorem4_local.csv | 27 × 11 | 0 | 같음 |
| 56_semi_unified_summary.py | semi_unified_summary.csv | 54 × 17 | 0 | 같음(빈칸 표기만 다름) |
| 59_variable_e_corollary.py | variable_e_corollary.csv | 4 × 7 | 0 | 같음 |
| 60_deadline_hazard_summary.py | deadline_hazard_summary.csv | 4 × 12 | 0 | 같음 |

56 은 입력 파일 두 개(outputs/semi_unified_phase.csv, outputs/semi_unified_other.csv)를 인자로 받는다(reproduce_followup.sh 50행).
반합성 원자료를 만드는 55(시드별 학습, 수 시간)는 이번에 다시 돌리지 않았다. 대신 E10 실험(scripts/88)이 등록 스크립트
85 를 그대로 다시 실행했을 때 Olist 2017 의 판단 시점 39회 모두에서 위험 모형과 기한 경과 분류기의 AUC 가 등록 결과와
소수점 끝자리까지 같았다(최대 차이 0).

## 2. 등록과 결과의 순서 (GitHub 서버 push 시각, KST)

docs/push_log_github.txt 는 GitHub 저장소 Activity API 에서 다시 받았다(2026-12-26 기준 63건, 강제 push 없음).

| 검증 | 등록·계획 커밋 | push | 결과 커밋 | push |
|---|---|---|---|---|
| Boston 311·Olist 미래 기간 | 2e5f8d6 | 12-24 11:12:16 | 1cee84e | 12-24 11:20:15 |
| LaDe-P | b9c5f9e | 12-24 11:52:30 | 8017ff7 | 12-24 12:09:31 |
| Meituan | 9448bd7 | 12-24 17:04:58 | 87fed66 | 12-24 17:34:15 |
| Boston 311 2023~2025 | 406a73e | 12-24 23:34:11 | 425a3a6 | 12-25 00:35:11 |
| 후속 실험 E3~E8 | 2398ff8 | 12-25 01:13:36 | 47a97f8 | 12-25 03:51:31 |
| Philly311 (OSF 62dqc, 01:27:51 UTC 업로드) | d986587 | 12-25 10:13:57 | dda51c6 | 12-25 12:31:40 |
| Olist 2017 (OSF 3h95d, 16:47 KST 제출) | e6aa722 | 12-25 14:07:21 | 5289607 | 12-25 16:55:54 |
| E10 분해 실험 | 90d56c8 | 12-25 21:04:57 | (실행 후 추가) | |

모든 쌍에서 등록·계획이 결과보다 먼저 공개되었고, 원고의 Table A3 시각과 일치한다.
Philly311 의 등록 뒤 수정(fde15bd, 10:41:31)은 결과 커밋보다 앞서며 docs/registration_E7_record.md 에 기록되어 있다.

## 3. 원고 서술과 코드의 대응 점검

- 판단 시점 제외 규칙: Olist(scripts/41 MIN_N·MIN_LATE), LaDe(scripts/42), Philly·Olist 2017(MIN_CLASS = 5)의 상수가 원고와 같다.
  제외 없이 다시 계산한 민감도는 prereg_tests_block.csv 와 원고 부록 B.14~B.16 에 있다.
- 반합성 프로토콜: scripts/55 의 시작점(완료 건 소요시간 중앙값)과 척도(참 σ) 규칙이 Table B3 설명과 같다.
- 정보 누수: 모든 등록 스크립트에서 학습 창은 판단 시점 이전 접수 건, 라벨은 판단 시점까지 관측된 완료·기한 경과만 쓴다.
  테스트 라벨은 성능 계산에만 쓰고, 수준 보정(scripts/72)은 기한이 모두 지난 과거 코호트만 쓴다.

## 4. E10 원인 분해(등록 외)

- 계획과 판정 규칙: docs/plan_E10_closed_hazard.md (커밋 90d56c8), 결과를 보기 전 변경 기록 두 번(a54f5df, c194cde).
- 스크립트: scripts/88_closed_hazard.py (등록 스크립트 57·63·81·85 를 문자열 치환으로만 바꿔 실행), scripts/89_e10_summary.py.
- dth_dl 재현: Olist 2018(20개), Olist 2017(39개) 판단 시점에서 다시 적합한 dth_dl AUC 가 등록 결과와 최대 차 0.
- 결과: results/followup/e10_summary.csv, e10_by_tau.csv, e10_<data>.csv.

## 5. E11 표본 분해(등록 외)
- 계획: docs/plan_E11_sample_decomp.md (3095c57), 결과 전 변경 기록 두 번(620b73b, 65ebfce). 스크립트 scripts/90, 91.
- 결과: results/followup/e11_summary.csv, e11_by_tau.csv. 비교 1(전체 − K) 구간 하한 > 0: 5곳 중 3곳(Boston, Boston 2023~2025, Meituan), 비교 2(K − 완료 건만): 4곳.

## 7. E12 접수 시각 주입·대리 피처 제거(등록 외)
- 계획과 예측: docs/plan_E12_clock_proxy.md (bac0e6c, 실행 전). 스크립트 scripts/93, 94. 결과 9c70091.
- 결과: results/followup/e12_summary.csv. 주입 시 완료 건만 위험 모형의 평균 AUC: Boston 0.764 → 0.499, Meituan 0.575 → 0.518;
  간극 변화 Boston +0.252 [+0.230, +0.272], Meituan +0.066 [+0.057, +0.075]; 대리 피처 제거(Boston) −0.015 [−0.023, −0.010].

## 8. E13 예측의 운영 가치 구간(등록 외)
- 식과 판정 규칙: docs/plan_E13_value_zone.md (9a7460a, 계산 전). 스크립트 scripts/95. 결과 9c70091, 판단 시점별 기술 통계 b9cec1f(결과 뒤 추가).
- 결과: results/followup/e13_value_zone.csv (28칸), e13_per_date.csv. Spearman(V_bin, V_obs) = 0.940, MAE 0.0075; V_bin < 0.005 인 10칸 중 8칸에서 V_obs < 0.01(LaDe 두 칸 불일치).

## 9. E14 같은 예산의 시간순 튜닝(등록 외)
- 계획과 판정 규칙: docs/plan_E14_equal_tuning.md (b8c0084, 실행 전). 스크립트 scripts/96, 97. 결과 12dc779.
- 결과: results/followup/e14_summary.csv. 튜닝 뒤 위험 모형 − 기한 경과 분류기 AUC: Boston +0.008 [+0.004, +0.011](17회), Meituan +0.005 [−0.000, +0.011](41회).

## 6. 범위의 한계(심사 지적)
이 보고서가 다시 실행한 것은 요약·검정 스크립트(47, 48, 56, 59, 60, 89, 91, 92)이며, 모형 학습 스크립트(예: 55 반합성 통합 실행, 40~42·49 실데이터 학습)는 다시 실행하지 않았다. 학습 단계의 재현은 저장된 예측과 결과 CSV 에 기댄다.

## 10. 본문 실험 E15~E30 (2026-12-27 추가)
- 원자료 없이 다시 계산되는 요약(102, 108, 110, 116, 131, 132)은 실행해 저장된 CSV 와 대조했다. 점추정은 모두 같다. 출력은 심사용 사본의 docs/run_log.txt 에 있다.
- 건별 예측이 있어야 하는 요약(100, 103~105, 112~115, 123, 125, 128, 129, 136, 139)은 저자 환경에서만 돌아간다.
- E29(구간 상한, 제외 규칙): 계획 docs/plan_E29_bin_cap.md 를 실행 전에 커밋했다. Full − Settled 는 네 데이터 모두 유지, Full − Past 는 Olist 2018 이 '다름'에서 '판정 불가'로 바뀌었다.
- 134 는 Boston 2018~2022 의 예측 파일 두 개를 합친다. 저장된 pred_all_boston.parquet 와 값이 모두 같음을 확인했다.
- 모형 학습 전체를 처음부터 다시 돌린 기록은 없다.

## 11. 현재 본문의 실험 E31~E44 (2026-12-30 추가)
- 본문과 보충자료 제1부의 표는 `bash scripts/reproduce_main.sh tables` 로 저장된 CSV 에서 다시 출력된다. 출력은 심사용 사본의 docs/run_log.txt 에 있다.
- 워싱턴 DC 의 등록 코드(57, 120~122, 146, 165, 166)는 등록한 뒤 바꾸지 않았다. 앞의 네 파일은 SHA-256 을 1차 등록에 적힌 값과 대조할 수 있다.
- E43(담당 피처 제외)과 E44(표준 기한에서 벗어난 건 제외)는 등록에 없는 점검이며, 계획을 실행 전에 커밋했다.
- 모형 학습 전체를 처음부터 다시 돌린 기록은 없다.
