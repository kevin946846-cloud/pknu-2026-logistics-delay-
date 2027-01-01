# E7 등록 기록

- 등록소: OSF Registries, 제목 "Confirmatory test of deadline-miss prediction under label delay: Philly311 2022–2025"
- 등록 문서 파일 업로드 시각(OSF 알림): 2026-12-25 01:27:51 UTC (10:27:51 KST)
- 등록 제출·승인: 2026-12-25 10:28~10:38 KST, 상태 'Public registration'(10:38 KST 화면 확인)
- 데이터에 대해 고른 사전 지식 수준: 일부 데이터를 열람했으나 분석 결정에 영향을 줄 만한 증거는 보지 않음(적격성 항목만)
- 등록 URL: https://osf.io/62dqc (공개, 2026-12-25 10:44 KST 사용자 확인)
- 등록 문서 SHA-256 30f360f0e84e3674643772881d71b2d0a711f4b5a1e8ae538e0d5ba1bdbbd49d, 코드 scripts/81 SHA-256 ff967de6189ed07fd64af08e415334c8106d0153f83038d7929b82d2584d40e3 (커밋 d986587)
- 실행: 이 기록을 커밋한 뒤 scripts/81 을 고치지 않고 실행한다.

## 등록 뒤 변경 (결과 전)

- 2026-12-25 10:40 KST: 등록한 코드로 실행하자 첫 판단 시점에서 중도절단 AFT 예측이 모두 NaN 이 되어 지표 계산 단계에서 멈췄다(지표·결과는 하나도 계산되지 않았다; logs/e7_philly.log).
  원인은 접수와 동시에 종료된 건(T = 0)의 구간 하한만 1e-3 으로 자르고 상한은 0 으로 두어 하한 > 상한이 된 것이다(Boston 에는 T = 0 인 건이 없었다).
  scripts/81 에서 상한도 같은 값(1e-3)으로 자르는 한 줄만 고쳤다. 다른 모형, 데이터, 판정 규칙은 바꾸지 않았다.

## 결과 (등록대로 실행, scripts/81 → scripts/82)

판단 시점 195회 모두 사용(제외 없음, 따라서 제외 규칙 민감도는 같은 값). 평균 지연률 0.504.
- P1 AUC(dth_dl) − AUC(mature): +0.031 [+0.022, +0.039], 195회 중 163회 → 지지(미리 적은 예측 +0.005~+0.015 보다 큼)
- S1 AUC(dth_dl) − AUC(known): +0.102 [+0.085, +0.118] → 지지
- S2 Brier(mature) − Brier(dth_dl): +0.013 [+0.008, +0.018] → 지지
- S3 비용 절감 dth_dl − mature (c = 0.05): −0.0019 [−0.0029, −0.0009] → 반대 방향(Holm 유의, 크기는 0.2%p)
- S4 AUC(censored) − AUC(arrived): +0.181 [+0.159, +0.202] → 지지
결과 파일: results/followup/philly_prereg.csv, philly_tests.csv
