"""프로젝트 전역 설정."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "PKNU_2026_logistics.csv"
OUTPUT_DIR = ROOT / "outputs"

SEED = 42

DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_estimated_delivery_date",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
]

# ---------------------------------------------------------------------------
# 시간 기반 분할 (지연율이 1월 5.7% → 2월 14% → 3월 19%로 변하므로 랜덤 분할 금지)
#   train : 2018-01-01 ~ 2018-02-14 구매
#   valid : 2018-02-15 ~ 2018-02-28 구매  (조기 종료 · 임계값 선택)
#   test  : 2018-03-01 ~ 2018-03-31 구매  (최종 성능 보고용, 학습에 사용하지 않음)
# ---------------------------------------------------------------------------
VALID_START = "2018-02-15"
TEST_START = "2018-03-01"

# 데이터가 1/1 구매분부터 시작하므로 첫 주는 '최근 실적' 피처가 빠른 배송 위주로만 채워진다.
# → 학습에서 제외(워밍업). 평가 구간에는 영향 없음.
WARMUP_END = "2018-01-08"

# 기간 이동(확장 윈도) 검증 폴드: (검증 시작, 검증 종료). 학습은 시작 시점에 라벨이 확정된 주문만.
# 겹치지 않는 주 단위 4개 폴드 → 3월 주간 재학습 운영 방식과 동일한 구조
# (예정일이 지난 주문만 학습에 쓰므로 1월 말 이전 폴드는 학습 표본이 너무 적어 제외)
CV_FOLDS = [
    ("2018-02-05", "2018-02-12"),
    ("2018-02-12", "2018-02-19"),
    ("2018-02-19", "2018-03-01"),
]
# 3월 주간 재학습 시뮬레이션 기준일
WEEKLY_RETRAIN_STARTS = ["2018-03-01", "2018-03-08", "2018-03-15", "2018-03-22", "2018-03-29"]
TEST_END = "2018-04-01"

# 운영 시나리오: 상위 K% 주문을 '우선 점검 대상'으로 지정한다고 가정
TOP_K_RATES = [0.05, 0.10, 0.20]

# [외부 공개 데이터] 브라질 2018년 공휴일·임시 휴무일. 출처: 연방 기획부 고시 Portaria MP nº 468/2017
# (2017-12-26 관보). 카니발(2/12~13)과 재의 수요일(2/14 오전)은 임시 휴무일(ponto facultativo).
# 배송 예정 기간 내 영업일 계산에 사용.
BR_HOLIDAYS_2018 = [
    "2018-01-01", "2018-02-12", "2018-02-13", "2018-02-14",  # 신정, 카니발(+재의 수요일 오전)
    "2018-03-30", "2018-04-21", "2018-05-01", "2018-05-31",
    "2018-09-07", "2018-10-12", "2018-11-02", "2018-11-15", "2018-12-25",
]

# 주(state) → 권역
REGION = {
    **dict.fromkeys(["AC", "AM", "AP", "PA", "RO", "RR", "TO"], "N"),
    **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "NE"),
    **dict.fromkeys(["DF", "GO", "MS", "MT"], "CO"),
    **dict.fromkeys(["ES", "MG", "RJ", "SP"], "SE"),
    **dict.fromkeys(["PR", "RS", "SC"], "S"),
}

# [외부 공개 데이터] 주도(州都) 좌표 (위도, 경도, 공개 지리 정보) — 판매자↔고객 거리 근사용
STATE_COORDS = {
    "AC": (-9.97, -67.81), "AL": (-9.67, -35.74), "AP": (0.03, -51.07), "AM": (-3.12, -60.02),
    "BA": (-12.97, -38.50), "CE": (-3.72, -38.54), "DF": (-15.79, -47.88), "ES": (-20.32, -40.34),
    "GO": (-16.68, -49.25), "MA": (-2.53, -44.30), "MT": (-15.60, -56.10), "MS": (-20.47, -54.62),
    "MG": (-19.92, -43.94), "PA": (-1.46, -48.50), "PB": (-7.12, -34.86), "PR": (-25.43, -49.27),
    "PE": (-8.05, -34.88), "PI": (-5.09, -42.80), "RJ": (-22.91, -43.17), "RN": (-5.79, -35.21),
    "RS": (-30.03, -51.23), "RO": (-8.76, -63.90), "RR": (2.82, -60.67), "SC": (-27.59, -48.55),
    "SP": (-23.55, -46.63), "SE": (-10.91, -37.07), "TO": (-10.18, -48.33),
}

# ---------------------------------------------------------------------------
# 하이퍼파라미터 (선택 절차는 docs/report.md §2.6)
#   1차: 수작업 그리드 (생존: σ·반복·깊이 16조합, 롤링 CV 로그 손실 최소)
#   2차: 랜덤 탐색 20개 설정 → "3개 폴드 모두에서 PR-AUC 우위 & 평균 로그 손실 개선"일 때만 교체
#        → A LightGBM, A·B 생존 모델 교체 / B LightGBM 유지
#   3차: 이분산 생존(NGBoost), 단조 제약, 앙상블 가중치 → A 생존 단조 제약, B 가중치 0.4 채택
# ---------------------------------------------------------------------------
# 단조 제약: 도메인 지식상 방향이 분명한 피처 (+1 = 클수록 배송 소요 증가). 3차 실험(§2.6)에서
# A 생존 모델만 채택 규칙 충족 → A 에만 적용. LightGBM·B 생존 모델에는 미적용 (폴드별 우열 엇갈림)
MONOTONE_FEATURES = {"distance_km": 1, "same_state": -1, "same_region": -1, "holidays_in_window": 1}

SURVIVAL_SETTINGS = {
    "A": dict(n_rounds=150, params={"aft_loss_distribution_scale": 0.7, "max_depth": 3,
                                    "min_child_weight": 10}, monotone=MONOTONE_FEATURES),
    "B": dict(n_rounds=150, params={"aft_loss_distribution_scale": 0.8, "max_depth": 4,
                                    "learning_rate": 0.03, "min_child_weight": 50}),
}
# 순위 앙상블에서 LightGBM 가중치 (나머지는 생존 모델). 7개 후보 중 B 0.4 만 채택 규칙 충족
# 위험 백분위의 기준 분포: 학습 시점 직전 이 일수 동안 판단 시점이 온 주문을 현재 모델로 채점한 점수
RANK_REF_DAYS = 14
ENSEMBLE_LGB_WEIGHT = {"A": 0.5, "B": 0.4}

LGB_SETTINGS = {
    "A": dict(n_estimators=100, params={"num_leaves": 31, "reg_lambda": 20.0}),
    "B": dict(n_estimators=200, params={}),
}
DECISION_COL = {"A": "order_approved_at", "B": "order_delivered_carrier_date"}

# ---------------------------------------------------------------------------
# 약속일 엔진 (src/promise.py, 보고서 §5) — Salari et al. (2022) + Gibbs & Candès (2021)
#   목표 정시율과 ACI 조정 속도 γ 는 2월 데이터로 선택 (scripts/08_literature_experiments.py)
# ---------------------------------------------------------------------------
PROMISE_TARGET_ON_TIME = 0.90
PROMISE_ACI_GAMMA = 0.05
PROMISE_Q_BOUNDS = (0.5, 0.995)
PROMISE_ACI_LOOKBACK_DAYS = 60   # 운영 시작 시 ACI 상태를 데우는 과거 기간
# 구매 시점에 알 수 없는 정보(승인 소요)와 Olist 예정일 파생 피처는 제외 → Olist 와 독립적인 약속
PROMISE_EXCLUDED_FEATURES = ("approval_hours", "promised_days", "promised_busdays", "holidays_in_window")
# 권역별(Mondrian) 컨포멀 보정 — 결과가 확정된 과거 코호트(구매 30~75일 전)로 권역별 분위 보정
PROMISE_GROUP_CALIBRATION = False   # 2월 백테스트 규칙 미충족으로 기각 (보고서 §5.5) — 옵션으로만 유지
PROMISE_GROUP_COHORT_DAYS = (30, 75)
PROMISE_GROUP_SHRINK = 200          # 주문 수가 적은 권역은 전체 분위 쪽으로 수축
# 배송 중 약속의 조건부 지연 확률을 쓰는 빠른 피드백 (결과 확정 2~4주 지연 대응). 2월 백테스트로 채택·γ 선택
PROMISE_FEEDBACK = "soft"           # "soft" (채택) | "settled" (확정 결과만, Gibbs & Candès 원형)
PROMISE_SOFT_GAMMA = 0.05
PROMISE_SOFT_WINDOW_DAYS = 14
# 권역별 scale(σ_g) — 중도절단 최대우도로 권역 간 상대 비율 추정 (배송 중 주문 포함 → 최신 정보 사용)
PROMISE_GROUP_SCALE = True           # 2월 백테스트 규칙 충족으로 채택: 평균 약속 29.3→28.7일, 최악 권역 −0.2%p (보고서 §5.5)
PROMISE_GROUP_SCALE_SHRINK = 300     # 확정 사건 수가 적은 권역은 비율 1 쪽으로 수축
