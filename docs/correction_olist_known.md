# 정정 재분석 계획: Olist 확정 표본 분류기 (실행 전 커밋)

## 발견된 이탈
사전 등록(docs/preregistration_rq1.md 8행)은 known 분류기의 학습 표본을 "완료 또는 기한 경과 건(K)"으로 정했다.
그러나 Olist 스크립트(scripts/35, 41, 57)는 src/survival.py 의 "settled" 표본, 곧 예정일이 지난 주문만(mature) 썼다.
Boston(40), LaDe(42), Meituan(49), Boston 2023(63)은 등록대로 K 를 썼다. 심사에서 지적되어 확인했다.

## 정정 재분석 (이탈 정정 재분석으로 표기, 결과와 무관하게 보고)
- src/survival.py 에 sample="known" 추가: K = (판단 시점 전 수령 완료) ∪ (예정일 경과). 다른 표본 정의는 그대로.
- scripts/41: 같은 20개 판단 시점 × 시나리오 A·B 에서 clf_K(등록 정의)를 추가로 학습한다. clf_mature(기존 값)는 그대로 둔다.
  LightGBM 설정·시드 0·창·제외 규칙·피처는 바꾸지 않는다. B 는 피처를 맞춘 판(XS)도 K 로 함께 계산한다.
- scripts/35(Olist 1~3월): 분류기를 K 로 다시 학습한 값을 추가한다.
- 판정: 사전 등록 H1(known PCOC < 1) 을 clf_K 로 다시 판정한다(판단 시점 쌍체 부트스트랩 4,000회, 블록 5 도 함께).
  - clf_K 의 PCOC − 1 구간 상한 < 0 이면 "정정 후 H1 지지", 하한 > 0 이면 "정정 후에도 기각(반대 방향)", 그 밖은 "판정 불가".
- 같은 판단 시점에서 censored AFT − clf_K, 기한 상대 위험 − clf_K 의 AUC 차와, 확률 임계 비용(φ = 0.5, c = 0.05)을 다시 계산해
  Table 4·9, Figure 3d·4d 를 clf_K 기준으로 바꾸고 기존 mature 값은 병기한다.

## Boston 분류기 대비 전면 보고 (재학습 없음, 사후 분석)
- boston311_rq1.csv, deadline_hazard_boston.csv, boston2023_prereg.csv 로 연도별 censored − known, dth_dl − known 의 AUC·Brier 평균과
  블록 3 이동 블록 부트스트랩 구간을 보고한다. 2023~2025 의 censored − known AUC 차와 진 횟수를 5.8절에 G1 과 나란히 적는다.
