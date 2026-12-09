# 전체 재현: make all  (대회 데이터를 data/raw/PKNU_2026_logistics.csv 에 둔 뒤)
PY ?= python

.PHONY: all eda train policy robust monitor lit demand regime review dag results extra promise-control external deep watchlist app test lint clean

all: eda train policy robust monitor lit demand regime review results test

eda:
	$(PY) scripts/01_eda.py
train:
	$(PY) scripts/02_train_evaluate.py
policy: train
	$(PY) scripts/03_policy_simulation.py
robust: train
	$(PY) scripts/05_robustness.py
monitor: train
	$(PY) scripts/07_monitoring.py
lit:
	$(PY) scripts/08_literature_experiments.py
demand:
	$(PY) scripts/09_demand_sensitivity.py --rerun
regime:
	$(PY) scripts/10_regime_recalibration.py
review: train demand
	$(PY) scripts/11_review_checks.py --rerun
# DAG 반사실 (교차적합 재학습 부트스트랩 포함, 약 30분)
dag:
	$(PY) scripts/15_counterfactual_dag.py
	$(PY) scripts/12_export_results.py
results: review
	$(PY) scripts/17_segment_models.py
	$(PY) scripts/18_value_weighted.py
	$(PY) scripts/12_export_results.py
# 외부 검증 (선택): 원본 Olist 공개 데이터 필요 → bash scripts/00_fetch_olist.sh
external:
	$(PY) scripts/13_external_validation.py
	$(PY) scripts/14_business_impact.py
	$(PY) scripts/12_export_results.py
# 추가 검증 (부록 A15): 약 5분. 약속 엔진 제어 확장은 약 25분이라 따로
extra: train
	$(PY) scripts/19_survival_calibration.py
	$(PY) scripts/21_dag_sensitivity.py
	$(PY) scripts/22_survival_stacking.py
	$(PY) scripts/23_sequential_monitor.py
	$(PY) scripts/24_capacity_sensitivity.py
	$(PY) scripts/12_export_results.py
promise-control:
	$(PY) scripts/20_promise_control.py
# 최신 딥러닝 비교 (선택): pip install "jax[cpu]" optax
deep: train
	$(PY) scripts/16_deep_baseline.py
watchlist:
	$(PY) scripts/04_watchlist.py --date $(or $(DATE),2018-03-12)
test:
	$(PY) -m pytest -q
lint:
	$(PY) -m pyflakes src scripts tests
clean:
	rm -rf outputs
