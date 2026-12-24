# PKNU 2026 물류 트랙 — 배송 지연 예측 및 사전 대응

Olist 주문·배송 데이터(2018-01 ~ 2018-03, 20,627건)로 **배송 예정일을 넘길 주문을 사전에 예측**하고, 지연 조건을 분석해 **사전 대응 방안과 그 효과**를 제시합니다.

📄 **분석 보고서: [docs/report.md](docs/report.md)**  
📊 **발표 자료: [docs/배송지연예측_발표자료.pptx](docs/배송지연예측_발표자료.pptx)** (결선 영상용 본문 16장 + 부록 20장, 생성 스크립트 `slides/`)  
🎬 **결선 영상 대본 (10분): [docs/결선_영상_대본.md](docs/결선_영상_대본.md)**  
🌐 **English code review guide: [docs/code_review_guide_en.md](docs/code_review_guide_en.md)**  
🔬 **후속 연구 (진행 중): [docs/followup_rq1.md](docs/followup_rq1.md)** — 라벨 지연·드리프트 하에서 배송 중 주문(중도절단) 학습의 이득 조건, 반합성 위상도와 실제 데이터 재현 (스크립트 30~39, 결과 `results/followup/`, 슬라이드 [docs/후속연구_발표자료.pptx](docs/후속연구_발표자료.pptx) R1~R6)

   - 논문 재현: `bash scripts/reproduce_followup.sh` (원자료 필요), 원자료 없이 그림 1~4 는 `python scripts/61_figures.py`, 검정은 `scripts/47`·`48`·`56`·`59`·`60`·`62` 로 다시 계산할 수 있다.
   - `scripts/45_stress_test.py`, `scripts/53_scale_diag.py` 는 구버전 진단이며 `scripts/55_semisynthetic_unified.py` 가 대체한다.

## 빠른 실행 (Windows / macOS / Linux 공용, `make` 불필요)

```bash
# 1) 대회 제공 CSV(2018년 1~3월, 20,627건)를 data/raw/PKNU_2026_logistics.csv 에 둡니다 (저장소 미포함)
# 2) 패키지 설치 (검증된 정확한 버전)
pip install -r requirements-lock.txt
# 3) 테스트 34개 (시간 누수·경계·대시보드 포함, 대회 데이터 없으면 누수 테스트 3개는 건너뜀으로 표시)
python -m pytest -q
# 4) 전체 재현: make all 과 같은 순서 (약 13분) → 발표 숫자 대조표 results/MANIFEST.md 갱신
python scripts/run_all.py            # 핵심만 빠르게: python scripts/run_all.py --quick (약 2분)
# 5) 운영 대시보드
streamlit run app/streamlit_app.py
```


## 핵심 결과 (v1.3, 2018년 3월 테스트, 매주 재학습)

> 버전: 분석·문서 v1.3 · 모델 파일 0.8 (`src/pipeline.py` `MODEL_VERSION`, [모델 카드](docs/model_card.md)와 동일)

> **미래 기간 검증 (v1.3)**: 원본 Olist 공개 데이터로 같은 원천의 처음 보는 기간(2018년 4~8월 21주)에 같은 모델을 재튜닝 없이 적용 (다른 회사 데이터의 독립 검증은 아님) → B 주별 ROC-AUC **0.810** (경로 규칙 0.600), 21주 중 20주 규칙보다 높음 — [보고서 §2.10](docs/report.md)
>
> **지연의 비용 (v1.3)**: 같은 원본 데이터의 리뷰를 붙이면 지연 주문의 1~2점 리뷰 비율 **70%** (정시 11%), 같은 주·같은 달끼리 비교해도 +58%p. 90일 재구매 차이는 검출되지 않음 — [보고서 §1.6](docs/report.md)
>
> **추가 검증 (v1.3)**: 인과 그래프(DAG) 기반 반사실(주 블록 교차적합, 가정 기반 추정)로도 3월 상승분은 약속 단축 +6.7%p, 운송 정체 +5.2%p로 비슷한 크기 ([§1.1b](docs/report.md)). 최신 딥러닝 FT-Transformer는 같은 조건에서 B 0.695로 앙상블(0.753)보다 낮음 ([§2.3b](docs/report.md)). 운영 절차는 [decision_policy.md](docs/decision_policy.md)
>
> 재현: 실제 대회 데이터로 새 환경에서 `make all` 약 13분, 테스트 34개 모두 통과(건너뜀 없음), 발표 자료 주요 숫자가 결과 파일과 일치 — [재현 기록](docs/reproducibility.md), [숫자 대조표](results/MANIFEST.md)

| | A 결제 승인 직후 | B 물류 인계 직후 |
|---|---|---|
| 주별 ROC-AUC (LightGBM + 생존분석 앙상블) | **0.723** | **0.753** |
| 참고: 같은 앙상블을 미래 라벨로 학습한 상한 (실제 운영 불가) | 0.730 | 0.760 |
| 매주 상위 10% 점검 시 실제 지연 비율 (주별 평균) | 45.3% (무작위 19%) | 51.5% |
| 평균 예측 지연 확률 (실제 0.19), ECE | 0.19, 0.019 | 0.18, 0.025 |
| 배송 중 주문 재평가 ROC-AUC | 0.66~0.72 → **0.67~0.82** | 0.65~0.73 → **0.68~0.83** |

- **원인 (반사실 분해)**: 지연율 상승 가운데 2월에는 운송 정체가 +2.8%p로 가장 컸고, 3월에는 약속 기간 단축이 +5.7%p로 가장 컸습니다.
- **방법론**
  - 분류 모델은 예정일이 지난 주문만 학습하고, 생존분석 모델은 배송 중인 주문을 중도절단 자료로 함께 학습합니다.
  - 성능 향상(AUC +0.04~0.05)은 중도절단 활용에서 나온다는 것을 학습 표본만 바꾼 비교 실험으로 확인했습니다.
  - 모든 모델은 같은 입력·분할·지표를 씁니다. 설정은 2월 CV로만 골랐고(3개 폴드 모두 우위 + 로그 손실 개선), 3월은 보고에만 썼습니다. 기각: 주문별 불확실성 모델(NGBoost), LightGBM 단조 제약.
  - 피처 4개짜리 단순 모델(B 주별 AUC 0.690)과 비교해도 최종 앙상블(0.753)이 상위 10% 점검에서 지연을 약 1.2배 더 찾습니다.
- **신뢰성**
  - 블록 부트스트랩에서 앙상블 − LightGBM 차이가 A +0.018, B +0.015로 둘 다 p<0.001입니다.
  - 8주 롤링 평가에서 8주 모두 앙상블이 우위였고, 시드 변동은 0.002 이하입니다.
- **대응 효과** (보고서 §4.3)
  - 약속 변경 효과: 고위험 10%에 +7일 수정 예정일을 안내하면 안내 100건당 22.6건이 약속을 지킨 것으로 바뀝니다(무작위 9.4건). 실제 배송은 그대로입니다.
  - 운영 효과 시나리오: 조치로 배송을 3일 당길 수 있다면 상위 10% 점검으로 지연 71건, 5일이면 114건을 구제합니다(무작위 10%: 35건, 48건).
  - 데이터 기반 상한: 점검 대상 지연의 운송을 같은 경로·같은 주의 평소 속도로만 맞춰도 356건 중 111건을 막습니다(무작위 80건). 실제 효과는 A/B 테스트로 재야 합니다.
- **문헌 차용** ([관련 연구](docs/literature.md))
  - Salari 외(2022, *M&SOM*)의 분포 기반 약속일 산정과 Gibbs·Candès(2021, *NeurIPS*)의 적응형 컨포멀 추론을 결합했습니다.
  - 이를 운영용 `PromiseEngine`으로 적용했습니다. 결과 확정을 기다리지 않고 배송 중 약속의 조건부 지연 확률로 매일 조정합니다(빠른 피드백, 2월 규칙으로 채택).
  - 권역별 분산(σ)을 중도절단 최대우도로 추정해 먼 권역의 과잉 약속을 줄였습니다(2월 규칙으로 채택).
  - 3월 백테스트 결과, Olist +7일보다 평균 0.4일 긴 약속(30.1일)으로 정시율 93.0%를 냈습니다.
  - **같은 정시율(90.8%)로 맞추면 Olist +7일보다 약속이 평균 2.0일 짧고, 가장 나쁜 권역 정시율이 74.2% → 89.7%**입니다.
  - **모든 권역 정시율이 92.3% 이상, 권역 간 격차 4.0%p**입니다. Olist +7일은 북부 74%에 그칩니다.
  - 약속 연장의 수요 손실은 문헌 탄력성(Fisher 외 2019, Oblander & Jerath 2025)으로 손익분기를 계산했습니다: β = 1%/일이면 지연 1건의 비용이 그 주문 공헌이익의 0.58배 이상일 때 이득입니다(금액 가중, 보고서 §5.7).
  - 같은 지연율을 0.3~1.5일 더 짧은 약속으로 달성합니다.
  - 랜드마킹(van Houwelingen, 2007)은 규칙에 따라 기각했습니다.
- **운영 완성도**
  - `DelayRiskModel`로 학습·채점·저장을 한곳에서 처리합니다. 배송 중 주문은 매일 재평가합니다.
  - 일일 점검 리스트를 만들고, 분포 변화(PSI)를 감시합니다. 약속 기간 단축을 지연 급증 2주 전에 경보했습니다.
  - 위험 순위는 최근 14일 주문의 점수 분포 대비 백분위라 주문 한 건만 채점해도 나옵니다.
  - 테스트 34개(대시보드 실행 포함)와 자동 테스트(CI)를 갖췄습니다. 자세한 내용은 [모델 카드](docs/model_card.md)에 있습니다.

## 외부 공개 데이터

대회 규정에 따라 밝힙니다. 모든 비교 모델에 같은 입력으로 사용했습니다.

- **브라질 2018년 공휴일·임시 휴무일**: 연방 기획부 고시 Portaria MP nº 468/2017 → 예정 기간의 영업일·공휴일 수 (`src/config.py` `BR_HOLIDAYS_2018`)
- **27개 주도의 위경도**: 공개 지리 정보 → 판매자–고객 거리 근사 (`src/config.py` `STATE_COORDS`)
- **Olist 원본 공개 데이터** ([Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), CC BY-NC-SA 4.0): **미래 기간 검증과 리뷰 영향 추정에만** 사용. 대회 형식으로 2018년 1~8월을 재구성(1~3월은 대회 데이터 20,627건과 17개 열 전부 일치)하고, 처음 보는 4~8월 21주 성능을 측정했습니다. 학습·모델 선택에는 쓰지 않았습니다.

  ```bash
  bash scripts/00_fetch_olist.sh   # data/external/olist/ 에 원본 받기 (저장소에는 올리지 않음)
  make external                    # 약 2분 → 미래 기간 검증(13) + 리뷰·재구매 영향(14), results/ 갱신
  ```

## 실행

```bash
pip install -r requirements-lock.txt    # 검증된 정확한 버전 (범위 지정: requirements.txt)
# 대회 데이터를 data/raw/PKNU_2026_logistics.csv 에 둡니다 (저장소 미포함)
python scripts/01_eda.py              # 원인 분해, 조치 여유
python scripts/02_train_evaluate.py   # 롤링 CV, 3월 테스트, 피처 비교, SHAP (~2분)
python scripts/03_policy_simulation.py
python scripts/04_watchlist.py --date 2018-03-12   # 일일 점검 리스트
python scripts/05_robustness.py       # 부트스트랩, 중도절단 효과 분리, 8주·시드·라벨·하이퍼파라미터·세그먼트 (~5분)
python scripts/07_monitoring.py       # 운영 모니터링 시뮬레이션 (PSI, 예측/실제 비율, 배송 중 재평가)
python scripts/08_literature_experiments.py   # 문헌 차용 실험: 약속일 산정·ACI·랜드마킹·PromiseEngine 백테스트
python scripts/09_demand_sensitivity.py       # 약속 연장의 수요 반응 민감도·손익분기·권역별 차등 목표 (~4분, 이후 캐시)
python scripts/10_regime_recalibration.py     # 국면 전환기 수준 보정 재실험 (축소·게이트·시간 절편, ~10초)
python scripts/11_review_checks.py            # 검토 대응: 단순 기준 모델, 백분위 순위, 운영 효과 시나리오, 같은 정시율 비교 (~1분)
python -m pytest -q                   # 테스트 34개 (대회 데이터 없으면 누수 테스트는 자동 건너뜀, 대시보드는 합성 데이터로 실행)
# 또는 한 번에: make all 또는 python scripts/run_all.py   (약 13분. 실제 데이터 실행 기록과 발표 숫자 대조표: docs/reproducibility.md, results/MANIFEST.md)

# 운영용 CLI
python scripts/predict.py train --data data/raw/PKNU_2026_logistics.csv --as-of 2018-03-12 --scenario B --model models/B.joblib
python scripts/predict.py score --data data/raw/PKNU_2026_logistics.csv --model models/B.joblib --day 2018-03-12
python scripts/predict.py in-transit --data data/raw/PKNU_2026_logistics.csv --model models/B.joblib --as-of 2018-03-19
python scripts/predict.py promise --data data/raw/PKNU_2026_logistics.csv --as-of 2018-03-12 --target 0.9   # 신규 주문 약속일
```

## 운영 대시보드 (Streamlit)

```bash
streamlit run app/streamlit_app.py
```

- 화면 4개: 일일 점검 리스트(내려받기 포함) · 배송 중 재평가 · 약속일 계산기(목표 정시율 슬라이더) · 점검 인력 what-if(주당 점검 가능 건수, 편익/비용 비율).
- 대회 CSV가 `data/raw/`에 없으면 합성 데이터(`tests/synthetic.py`)로 대신 실행됩니다(대회 데이터는 공유하지 않습니다).
- 점검 리스트 화면은 `scripts/04_watchlist.py`와 같은 함수(`build_watchlist`)를 불러 숫자가 같습니다. 2018-03-12 기준 각 화면은 4초 안팎으로 뜹니다.
- '사후 확인' 칸은 백테스트에서만 보이는 실제 결과입니다. 앱은 모델 출력을 보여 줄 뿐 검증된 사업 효과가 아닙니다.

![app](docs/figures/app_tab1.png)

점검 리스트 아래 **주문 한 건 설명**: 예정일 대비 예상 수령일(시간 여유)과, 소요시간을 늘린 요인(생존 모델 TreeSHAP)을 막대로 보여 줍니다.

![order explanation](docs/figures/app_order_explain.png)

## 구조

```
├── docs/report.md · docs/figures/   # 보고서와 그림
├── docs/model_card.md               # 모델 카드 (용도·성능·편향·한계·운영 가이드)
├── docs/decision_policy.md          # 운영 의사결정 절차 (매일·매주·매월, 하지 않는 것, 도입 단계)
├── docs/배송지연예측_발표자료.pptx    # 예선 발표 자료 (slides/build.js 로 생성, 부록 포함)
├── app/streamlit_app.py             # 운영 대시보드
├── results/                         # 집계 결과 (주문 단위 제외) + MANIFEST.md 발표 숫자 대조표
├── docs/reproducibility.md          # 실제 데이터 재현 기록
├── docs/literature.md               # 관련 연구와 차용한 방법, 참고문헌
├── scripts/
│   ├── 01_eda.py                    # 지연 원인 분해
│   ├── 02_train_evaluate.py         # 모델 선택 · 테스트 · 요인 분석
│   ├── 03_policy_simulation.py      # 대응 방안 효과 시뮬레이션
│   ├── 04_watchlist.py              # 운영용 일일 점검 리스트
│   ├── 05_robustness.py             # 방법론 검증 (통계적 신뢰성·강건성)
│   ├── 07_monitoring.py             # 운영 모니터링 시뮬레이션
│   ├── 08_literature_experiments.py # 문헌 차용 실험 (약속일·ACI·랜드마킹)
│   ├── 09_demand_sensitivity.py     # 약속 연장의 수요 반응 민감도 (손익분기 λ*, 권역별 차등 목표)
│   ├── 10_regime_recalibration.py   # 국면 전환기 수준 보정 재실험 (모두 기각)
│   ├── 11_review_checks.py          # 검토 대응 점검 (단순 기준 모델·백분위 순위·운영 효과·같은 정시율 비교)
│   ├── 12_export_results.py         # 집계 결과를 results/ 로 공개, 발표 숫자 대조표
│   ├── 13_external_validation.py    # (선택) 원본 공개 데이터로 4~8월 21주 미래 기간 검증
│   ├── 14_business_impact.py        # (선택) 지연과 리뷰 점수·재구매, 파일럿 표본 크기
│   ├── 15_counterfactual_dag.py     # 인과 그래프(DAG) 기반 반사실: 약속 단축·운송 정체 효과
│   ├── 16_deep_baseline.py          # (선택) 최신 딥러닝 비교: FT-Transformer, 같은 입력·분할·지표
│   ├── 17_segment_models.py         # 세그먼트 안 모델별 AUC (지역 가르기만의 효과인지 점검)
│   ├── 18_value_weighted.py         # 금액 가중 노출 기준: 금액순 정렬(VALUE_ONLY) 대비 검증
│   ├── 19_survival_calibration.py   # 생존 분포 전체 보정 (D-Calibration, 분위 포함률)
│   ├── 20_promise_control.py        # (선택, 약 25분) 약속 엔진 PID 제어·학습률 평균 (기각 기록)
│   ├── 21_dag_sensitivity.py        # DAG 반사실 관측 변수 벤치마크 (숨은 교란 민감도)
│   ├── 22_survival_stacking.py      # LightGBM 생존 스태킹 (배송 중 주문 활용, 기각 기록)
│   ├── 23_sequential_monitor.py     # 시간 균일 신뢰 수열 감시 vs 주별 비율 규칙
│   ├── 24_capacity_sensitivity.py   # 허브 용량 제약 시 운송 개입 순감소 (결선 11쪽)
│   ├── 00_fetch_olist.sh            # (선택) 원본 Olist 공개 데이터 받기
│   └── predict.py                   # 운영용 CLI (train / score / in-transit / promise)
├── src/
│   ├── config.py                    # 분할 기준일, 폴드, 공휴일, 권역·좌표
│   ├── data.py                      # 로드, 라벨, 품질 점검
│   ├── features.py                  # 시나리오 A/B 피처
│   ├── realtime.py                  # 실시간 경로 상태 피처, 라벨 확정 기준
│   ├── pipeline.py                  # DelayRiskModel — 학습·채점·배송 중 재평가·저장
│   ├── survival.py                  # 중도절단 반영 생존분석 모델 (XGBoost AFT, 단조 제약)
│   ├── monitoring.py                # PSI 분포 변화, 예측/실제 비율 추적
│   ├── promise.py                   # PromiseEngine — 분포 기반 약속일 + 적응형 컨포멀 추론 (Salari 2022, Gibbs·Candès 2021)
│   ├── landmark.py                  # 랜드마킹 동적 예측 (van Houwelingen 2007, 실험 — 기각)
│   ├── validation.py                # 롤링 CV, oracle/static/weekly 학습 방식, 앙상블
│   ├── watchlist.py                 # 점검 리스트 · 위험 사유 · 인계 지연 경보
│   ├── robustness.py                # 블록 부트스트랩, 주간 롤링 평가, 세그먼트 성능
│   ├── external.py                  # 원본 공개 데이터 → 대회 형식 재구성, 대회 데이터와 일치 검증
│   ├── ft_transformer.py            # FT-Transformer (Gorishniy 외 2021) JAX 구현, 비교 실험 전용
│   ├── models.py · evaluate.py · explain.py · policy.py · plotting.py
├── tests/                           # test_unit.py · test_boundaries.py(합성 데이터, CI) · test_no_leakage.py(실제 데이터) · synthetic.py
├── .github/workflows/ci.yml         # 자동 테스트
├── Makefile · pytest.ini · requirements-lock.txt
├── data/raw/                        # (gitignore) 대회 데이터
└── outputs/                         # (gitignore) 실행 결과 CSV
```

## 일정 · 심사 기준 대응

| 날짜 | 일정 |
|---|---|
| 12.4(금) | **예선 발표자료·코드 제출** |
| 12.10(목) | 결선 진출팀 최종 자료 제출 |
| 12.11(금) | 결선 발표 및 시상 |

| 심사 항목 | 보고서 위치 |
|---|---|
| 문제 이해 및 정의 (25) | §1 반사실 원인 분해, 지연 심각도·라벨 정의, 의사결정 정형화, 라벨 확정 지연, 데이터 범위 점검 |
| 방법론의 적절성 (25) | §2 학습 방식·6개 모델 비교, 중도절단 효과 분리, 하이퍼파라미터 선택 규칙, 부트스트랩·8주·시드, 라벨 민감도, 세그먼트·오류 분석 |
| 실무적 시사점·적용 가능성 (20) | §4 운영 플레이북, 점검 효율, 약속 변경 효과와 운영 효과 시나리오, A/B 테스트 설계, 운영 대시보드, 손익분기, 일일 점검 리스트, 배송 중 재평가, 운영 모니터링 / §5 권역별 신뢰도를 보장하는 약속일 산정 |
| 독창성 (15) | 중도절단 생존분석으로 라벨 확정 지연 해결, 배송 중 조건부 재평가, 문헌 기반 약속일 산정(ACI), 실시간 경로 피처 |

데이터 출처: Olist Brazilian E-Commerce Public Dataset (대회 제공 가공본)
