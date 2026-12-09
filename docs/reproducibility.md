# 재현 기록

저장소에는 대회 데이터가 없어서(대회 규정상 공유 불가), 코드만으로는 보고 수치를 바로 확인할 수 없습니다. 그래서 실제 대회 데이터로 처음부터 다시 실행한 기록과 그 결과를 함께 남깁니다.

## 실행 환경과 명령

| 항목 | 값 |
|---|---|
| 실행일 | 2026-12-02 |
| 파이썬 | 3.13.18 |
| 주요 패키지 (`requirements-lock.txt`) | pandas 2.3.3, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, xgboost 3.4.1, streamlit 1.68.0 |
| 데이터 | 대회 제공 `PKNU_2026_logistics.csv` (20,627행)를 `data/raw/`에 둠 |
| 명령 | 새 가상환경 → `pip install -r requirements-lock.txt` → `make all` |
| 소요 시간 | 약 13분 (CPU) |

## 결과

- **테스트**: 실제 데이터로 `34 passed, 0 skipped`. 데이터가 없을 때 건너뛰는 미래 정보 누수 테스트도 모두 실행되어 통과했습니다. (CI는 데이터 없이 합성 데이터로 돌기 때문에 누수 테스트 일부를 건너뜁니다.)
- **같은 결과가 나오는지**: 저장소를 새로 클론해 위 명령으로 다시 실행한 결과 CSV 53개를 기존 결과와 비교했고, 값이 모두 같았습니다(허용 오차 1e-6).
- **결과 공개**: 집계 결과 61개 파일(외부 데이터 분석 포함 시 68개)을 [`results/`](../results/)에 올렸습니다. 주문 단위 파일(예측값, 주문별 약속일)과 점검 리스트는 대회 데이터의 행을 담고 있어 제외했습니다.
- **발표 숫자 대조**: [`results/MANIFEST.md`](../results/MANIFEST.md)에 발표 자료의 주요 숫자 15개(외부 검증을 돌리면 20개)가 어느 파일·조건에서 나왔는지, 그리고 CSV에서 다시 계산한 값을 적었습니다. 모두 일치합니다. 파일별 SHA-256도 함께 있습니다.

## 외부 공개 데이터 분석 (선택, v1.3)

| 항목 | 값 |
|---|---|
| 데이터 | Olist 원본 공개 데이터 (Kaggle `olistbr/brazilian-ecommerce`, CC BY-NC-SA 4.0) → `data/external/olist/` (저장소에 올리지 않음) |
| 명령 | `bash scripts/00_fetch_olist.sh` → `make external` (13 미래 기간 검증 + 14 리뷰·재구매 영향) |
| 소요 시간 | 약 2분 |
| 원천 확인 | 재구성한 1~3월이 대회 데이터 20,627건과 17개 열 모두 정확히 일치 (`outputs/ext_summary.json`) |
| 확인 실행 | 같은 코드·같은 주 구분으로 3월: 경로 규칙 0.643, 규칙 포착 236건은 본문과 동일, 앙상블 B 0.752 / A 0.722 (보고 0.753 / 0.723, 앙상블 순위 계산 경로 차이) |
| 결과 | 4~8월 21주 B 앙상블 0.810, 경로 규칙 0.600 (`results/ext_validation.csv`). 지연 주문 1~2점 리뷰 70.3% vs 정시 10.8% (`results/impact_summary.json`). MANIFEST 대조 행 5개 |

모델·피처·설정·앙상블 가중치는 대회 제출 그대로이며, 외부 데이터로 다시 튜닝하거나 고르지 않았습니다.

## 추가 실험 (v1.3)

| 실험 | 명령 | 데이터 | 소요 | 결과 파일 |
|---|---|---|---|---|
| 인과 그래프(DAG) 반사실 + 주 블록 교차적합 | `make dag` | 대회 데이터 | 약 30분 (CPU 2코어, 재학습 부트스트랩 100회) | `dag_counterfactual.csv`(표본 내), `dag_crossfit.csv`(교차적합, 최종), `dag_policy_fit.json` |
| 추가 검증 5종 (부록 A15) + 허브 용량 제약 (결선 11쪽) | `make extra` 또는 `python scripts/run_all.py --extra` | 대회 데이터 | 약 5분 | `survival_dcal*.csv`, `dag_sensitivity*.csv`, `survival_stacking.csv`, `sequential_monitor.csv`, `capacity_sensitivity.csv` |
| 약속 엔진 제어 확장 (기각 기록) | `make promise-control` | 대회 데이터 | 약 25분 | `promise_control*.csv` |
| FT-Transformer 비교 | `pip install "jax[cpu]" optax` → `make deep` | 대회 데이터 | 약 40분 (CPU 2코어) | `deep_baseline.csv`, `deep_baseline_cv.csv` |

DAG(시간)와 FT-Transformer(선택 의존성 jax)는 `make all`에서 뺐습니다. 시드 3개 결과를 그대로 `results/`에 올렸습니다.

## 실제 데이터 테스트와 CI 테스트의 구분

| 검증 | 커밋 | 환경 | 결과 | 기록 |
|---|---|---|---|---|
| 실제 데이터 전체 테스트 | `17e4b70` | Python 3.13.18 · pandas 2.3.3 · numpy 2.5.3 · scikit-learn 1.9.1 · LightGBM 4.7.0 · XGBoost 3.4.1, 대회 CSV 있음 | **34 passed, 0 skipped** | 2026-12-03 로컬 실행 `python -m pytest -q -rs` |
| CI (GitHub Actions) | `17e4b70` | 합성 데이터, 대회 CSV 없음 | **31 passed, 3 skipped** (실제 데이터 누수 테스트) | 실행 번호 48296242734, 성공 (Actions 로그로 확인) |

`17e4b70`은 마지막 코드·발표 자료 변경 커밋입니다. 이 기록을 넣은 뒤의 커밋은 문서만 바꿨습니다(커밋은 자기 자신의 SHA를 담을 수 없어 한 단계 앞 커밋을 기록).

새 커밋마다 CI가 자동으로 돌고, 결과는 저장소의 Actions 탭에서 확인할 수 있습니다.

- **실제 데이터**(이 기록): 대회 CSV가 있는 환경에서 전체 테스트를 돌리면 건너뛰는 테스트 없이 모두 통과합니다.
- **CI**(GitHub Actions): 대회 데이터를 올릴 수 없어 합성 데이터로 돕니다. 실제 데이터가 필요한 누수 테스트(`test_no_leakage.py`)는 CI에서 **건너뜀(skip)으로 표시**되며, 통과로 세지 않습니다. 같은 성질의 경계 테스트(`test_boundaries.py`)는 합성 데이터로 CI에서도 실행됩니다.

## 다시 확인하는 법

```bash
pip install -r requirements-lock.txt
# data/raw/PKNU_2026_logistics.csv 를 둔 뒤
make all                      # 01~12 스크립트 + 테스트, 약 13분
python scripts/run_all.py     # make 없는 환경(Windows)용, 같은 순서. 2026-12-03 실행: 12단계 9.7분, 33 passed, 대조표 값 전부 동일 (차이는 1e-16 부동소수점뿐)
cat results/MANIFEST.md       # 발표 숫자 대조표
python -m pytest -q -rs       # 33 passed, 건너뛴 테스트 없음
```

## 핵심 규칙 요약 (학습 시점 T)

| 규칙 | 내용 | 코드 |
|---|---|---|
| 분류 모델 학습 표본 | 판단 시각이 T 이전이고 **예정일이 T 이전에 지난** 주문 (라벨이 모두 확정됨). 첫 주 워밍업 제외 | `src/validation.py` `train_mask_at` |
| 생존 모델 학습 표본 | 판단 시각이 T 이전인 주문 전체. T까지 수령했으면 소요시간을 정확히, 아직 배송 중이면 "T까지 걸린 시간보다 오래 걸림"(오른쪽 중도절단) | `src/survival.py` `survival_targets` |
| 실시간 피처 | 같은 경로·지역의 최근 14일 실적 중 **판단 시각 이전에 확정된** 주문만 사용 | `src/realtime.py` |
| 평가 | 2월 3주 롤링 CV로만 설정을 고르고, 3월은 매주 월요일 재학습해 보고만 함 | `src/validation.py` |
| 누수 검사 | 미래 사건을 지워도 예측이 같아야 하고, 자기 수령 시각은 피처에 쓰지 않음 | `tests/test_no_leakage.py` |
