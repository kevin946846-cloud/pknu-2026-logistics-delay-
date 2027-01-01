# OSF 추가 등록: 입력할 내용

기존 등록(osf.io/7kcvj)은 고치거나 지우지 않습니다. 같은 프로젝트에서 새 등록을 하나 더 만듭니다.

1. OSF 프로젝트의 Files에 아래 파일 일곱 개를 올립니다.
   preregistration_E40_dc311_current.md, 165_dc311_current_rule.py, 166_dc311_current_tests.py, 146_tuned_main.py, 121_dc311_prereg.py, 98_full_decomp.py, 57_deadline_hazard_all.py
2. Registrations → New registration → 양식은 지난번과 같은 "OSF Preregistration"을 고릅니다.
3. 아래 글을 칸에 붙여 넣고, 파일을 첨부하는 칸에 일곱 개를 첨부합니다.
4. 지난번처럼 비공개(Embargo)로 제출하고, 메일이 오면 승인합니다.
5. 등록 주소와 등록 시각을 채팅에 알려 주세요. 비밀번호나 인증 번호는 적지 마세요.

이름이 조금 다른 칸이 있으면 뜻이 가장 가까운 글을 넣으면 됩니다. 자세한 내용은 첨부 문서가 기준입니다.

## 칸별 내용

**Title**
학습 표본의 선택이 기한 초과 예측의 순위에 미치는 영향: 워싱턴 DC 311, 현재 분석 규칙(추가 등록)

**Description**
osf.io/7kcvj에 덧붙이는 두 번째 등록이다. 1차 등록 뒤 이미 본 일곱 자료의 분석 규칙(설정을 과거 자료로 고르기, 중도절단 구간을 관찰한 비율만큼 세기)을 바꾸었으므로, 바뀐 규칙을 같은 DC 자료에 적용하는 계획을 결과를 보기 전에 따로 등록한다. 1차 등록은 그대로 실행하고 두 결과를 모두 보고한다.

**Hypotheses**
N1: 위험 모형에서 AUC(전체 창) − AUC(확정 표본) > 0. N2: 위험 모형에서 AUC(전체 창) − AUC(기한 경과 표본) > −0.01(비열등). N3: 이진 분류기에서 AUC(기한 경과 표본) − AUC(확정 표본) > 0.

**Study type / Blinding / Randomization**
이미 있는 행정 자료를 쓰는 관찰 연구(Observational Study). 눈가림과 무작위 배정은 없다.

**Study design**
2023-04-03부터 2025-12-22까지 2주 간격의 판단 시점 72회. 시점마다 앞선 90일의 접수 건으로 학습하고 뒤 7일의 접수 건으로 평가한다. 학습 표본을 전체 창, 확정, 기한 경과의 세 가지로 바꾸어 같은 평가 건에서 비교한다.

**Existing data**
Registration prior to analysis of the data(자료를 분석하기 전의 등록).

**Explanation of existing data**
자료는 2026-12-26에 내려받았다. 본 것은 행 수, 월별 접수, 결측률, 처리 상태, 약속 길이 분포, 기한의 시각 단위, 기한과 해결일이 같은 비율, 마지막 시각이다. 지연 여부, 지연률, 모형 성능은 계산하지 않았고 1차 등록의 코드도 실행하지 않았다.

**Data collection procedures / Sample size / Stopping rule**
Open Data DC의 311 City Service Requests 2023, 2024, 2025년 파일(CC BY 4.0) 1,288,164건을 쓴다. 표본 크기는 공개된 자료로 정해졌고, 추가 수집이나 중단 규칙은 없다.

**Manipulated variables / Measured variables / Indices**
조작한 변수는 없다. 비교하는 것은 학습 표본의 정의다. 결과는 기한 초과 여부(완료 시각 > 기한)이고, 주 지표는 판단 시점별 AUC의 평균이다.

**Statistical models**
LightGBM 이산시간 위험 모형(1일 구간, 90구간)과 LightGBM 이진 분류기. 설정 후보 6개 가운데 과거의 확정된 평가 건에서 로그 손실이 가장 작은 것을 표본별로 고른다. 판단 시점별 차이의 평균을 이동 블록 부트스트랩(블록 7, 4,000회)으로 추론한다.

**Inference criteria**
N1~N3에 Holm 보정을 하고 양측 5%로 판정한다. 평균이 기준값(0, −0.01, 0)보다 크고 보정 p < 0.05이면 지지, 작으면 반대 방향, 그 밖은 판정 불가로 적는다.

**Data exclusion / Missing data**
접수나 기한이 없는 건, 약속이 1시간 이하인 건, 취소·중복·무효·이관 건, 기한이 자료의 마지막 시각 이후인 건을 뺀다. 취소·중복·무효·이관 건을 빼지 않은 결과를 민감도로 적는다. 해결일이 없고 기한이 지난 건은 지연으로 센다.

**Exploratory analysis / Other**
보조 분석 M1~M5와 결과를 적는 방법은 첨부 문서 4~5절에 있다. 등록 뒤 더한 분석은 탐색으로 표시한다. 생성형 AI(Anthropic Claude)를 설계 검토, 코드와 문서 초안의 작성, 실행에 썼으며 책임은 저자에게 있다.
