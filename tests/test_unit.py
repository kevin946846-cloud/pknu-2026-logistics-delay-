"""단위 테스트 (합성 데이터 — 대회 데이터 없이 CI에서 실행).

    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config  # noqa: E402
from src.data import add_label  # noqa: E402
from src.evaluate import evaluate, evaluate_within_periods  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.pipeline import DelayRiskModel, mask_future, prepare_orders  # noqa: E402
from src.policy import capture_curve, flag_top_k  # noqa: E402
from src.robustness import day_block_bootstrap  # noqa: E402
from src.survival import SurvivalDelayModel  # noqa: E402
from src.validation import rank_average  # noqa: E402
from synthetic import make_orders  # noqa: E402

AS_OF = pd.Timestamp("2018-03-05 00:00")


@pytest.fixture(scope="module")
def orders():
    return make_orders()


@pytest.fixture(scope="module")
def labeled(orders):
    return add_label(orders.sort_values("order_purchase_timestamp").reset_index(drop=True))


# ---------------------------------------------------------------- 라벨
def test_label_is_date_based():
    df = pd.DataFrame({
        "order_estimated_delivery_date": pd.to_datetime(["2018-03-10"] * 3),
        "order_delivered_customer_date": pd.to_datetime(["2018-03-10 23:59", "2018-03-11 00:01",
                                                         "2018-03-09 10:00"]),
    })
    assert add_label(df)["is_late"].tolist() == [0, 1, 0]  # 예정일 당일 밤 수령은 정시


# ---------------------------------------------------------------- 피처 누수
@pytest.mark.parametrize("scenario", ["A", "B"])
def test_own_delivery_never_used_as_feature(labeled, scenario):
    """주문 자신의 수령 시각을 바꿔도 그 주문의 피처는 변하지 않아야 한다."""
    base = build_features(labeled, scenario, realtime=True)
    i = labeled.index[len(labeled) // 2]
    mod = labeled.copy()
    mod.loc[i, "order_delivered_customer_date"] += pd.Timedelta(30, unit="D")
    mod = add_label(mod)
    changed = build_features(mod, scenario, realtime=True)
    pd.testing.assert_series_equal(base.loc[i], changed.loc[i], check_names=False)


def test_future_invariance_of_model(orders):
    """as_of 이후 사건을 직접 지운 데이터로 학습해도 결과가 같아야 한다 (미래 정보 미사용 보장)."""
    m_full = DelayRiskModel("A").fit(orders, AS_OF)
    m_trunc = DelayRiskModel("A").fit(mask_future(orders, AS_OF), AS_OF)
    ids = m_full.orders_decided_on(orders, "2018-03-05")
    a = m_full.predict(orders, ids, reasons=False).set_index("order_id")
    b = m_trunc.predict(mask_future(orders, AS_OF + pd.Timedelta(1, unit="D")), ids, reasons=False).set_index("order_id")
    np.testing.assert_allclose(a.loc[ids, "late_prob"], b.loc[ids, "late_prob"], rtol=1e-6)


# ---------------------------------------------------------------- 모델
def test_monotone_constraint_distance(labeled):
    X = build_features(labeled, "A", realtime=False)
    n, c = feature_lists("A", realtime=False, drop=("orders_prev_7d", "orders_prev_7d_to_customer_state"))
    X = X[n + c]
    m = SurvivalDelayModel("order_approved_at", **config.SURVIVAL_SETTINGS["A"]).fit(labeled, X, AS_OF)
    row = X.iloc[[100]]
    grid = pd.concat([row] * 6, ignore_index=True)
    grid["distance_km"] = np.linspace(0, 3000, 6)
    mu = m.predict_mu(grid)
    assert np.all(np.diff(mu) >= -1e-9), "거리가 늘면 예상 소요시간이 줄어들면 안 된다"


def test_save_load_roundtrip(orders, tmp_path):
    m = DelayRiskModel("B").fit(orders, AS_OF)
    ids = m.orders_decided_on(orders, "2018-03-05")
    p1 = m.predict(orders, ids, reasons=False)
    path = m.save(tmp_path / "m.joblib")
    p2 = DelayRiskModel.load(path).predict(orders, ids, reasons=False)
    pd.testing.assert_frame_equal(p1.reset_index(drop=True), p2.reset_index(drop=True))


def test_predict_outputs_are_sane(orders):
    m = DelayRiskModel("A").fit(orders, AS_OF)
    out = m.predict(orders, m.orders_decided_on(orders, "2018-03-05"))
    assert out["late_prob"].between(0, 1).all()
    assert out["risk_rank_pct"].between(0, 1).all()
    assert (pd.to_datetime(out["safe_eta_80pct"]) >= pd.to_datetime(out["expected_delivery_median"])).all()
    assert out["top_reasons"].str.len().gt(0).any()


def test_in_transit_rescoring(orders):
    m = DelayRiskModel("B").fit(orders, AS_OF)
    t = m.predict_in_transit(orders, AS_OF + pd.Timedelta(4, unit="D"))
    assert len(t) > 0
    assert t["late_prob_now"].between(0, 1).all()
    assert (t.loc[t["already_overdue"], "late_prob_now"] == 1).all()


def test_prepare_marks_missing_events_as_not_yet(orders):
    o = orders.copy()
    o.loc[o.index[-5:], ["order_delivered_carrier_date", "order_delivered_customer_date"]] = pd.NaT
    df = prepare_orders(o)
    assert (~df["delivered_known"]).sum() == 5
    assert df["order_delivered_customer_date"].notna().all()


# ---------------------------------------------------------------- 평가·정책 도구
def test_rank_average_weights():
    a, b = np.array([1, 2, 3]), np.array([3, 2, 1])
    assert np.allclose(rank_average(a, b), [2 / 3] * 3)
    assert np.allclose(rank_average(a, b, weights=[1, 0]), [1 / 3, 2 / 3, 1])


def test_evaluate_and_within_periods():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = y * 0.6 + rng.random(400) * 0.4
    r = evaluate(y, p, 0.5)
    assert 0.5 < r["roc_auc"] <= 1 and 0 <= r["ece"] <= 1
    w = evaluate_within_periods(y, p, np.repeat(["w1", "w2"], 200))
    assert 0.5 < w["wk_roc_auc"] <= 1


def test_weekly_top_k_flags():
    pred = pd.DataFrame({"week": np.repeat(["w1", "w2"], 50), "s": np.arange(100), "is_late": 0})
    f = flag_top_k(pred, "s", 0.1)
    assert f.sum() == 10 and f[:50].sum() == 5
    assert capture_curve(pred.assign(is_late=1), ["s"], [0.1])["recall"].iloc[0] == pytest.approx(0.1)


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 600)
    s = y + rng.normal(0, 1, 600)
    b, _ = day_block_bootstrap(y, {"m": s}, np.repeat(["w"], 600), np.repeat(np.arange(30), 20), n_boot=100)
    row = b[b["metric"] == "auc"].iloc[0]
    assert row["ci_low"] <= row["estimate"] <= row["ci_high"]


# ---------------------------------------------------------------- 문헌 차용 모듈 (promise / landmark)
def test_aci_uses_only_revealed_outcomes(labeled):
    """ACI: 어떤 날 d 의 분위는 d 이전에 확정된 결과에만 의존해야 한다."""
    from src.promise import aci_promises
    mu = pd.Series(np.log(10.0), index=labeled.index)
    _, q1, _ = aci_promises(labeled, mu, 0.6, 0.9, 0.05)
    d = pd.Timestamp("2018-02-20")
    mod = labeled.copy()
    late_after = mod["order_purchase_timestamp"] >= d - pd.Timedelta(3, unit="D")  # 이후 결과를 크게 바꿈
    mod.loc[late_after, "order_delivered_customer_date"] += pd.Timedelta(40, unit="D")
    _, q2, _ = aci_promises(mod, mu, 0.6, 0.9, 0.05)
    early = labeled["order_purchase_timestamp"] < d - pd.Timedelta(3, unit="D")
    pd.testing.assert_series_equal(q1[early], q2[early])


def test_aci_moves_toward_target(labeled):
    from src.promise import aci_promises, evaluate_promises
    mu = pd.Series(np.log(3.0), index=labeled.index)  # 일부러 너무 짧게 예측
    pr, q, _ = aci_promises(labeled, mu, 0.5, 0.9, 0.05)
    late, _ = evaluate_promises(labeled.loc[pr.index], pr)
    first, last = q.iloc[: len(q) // 4].mean(), q.iloc[-len(q) // 4:].mean()
    assert last > first  # 지연이 많으면 분위를 올려 약속을 늘린다


def test_landmark_state_ignores_future(labeled):
    from src.landmark import state_at
    at = pd.Timestamp("2018-03-01")
    qi = labeled.index[(labeled["order_purchase_timestamp"] < at)][:50]
    s1 = state_at(labeled, pd.Series(at, index=qi))
    mod = labeled.copy()
    fut = mod["order_delivered_customer_date"] >= at
    mod.loc[fut, "order_delivered_customer_date"] += pd.Timedelta(20, unit="D")
    s2 = state_at(mod, pd.Series(at, index=qi))
    pd.testing.assert_frame_equal(s1, s2)


def test_promise_engine_future_invariance_and_roundtrip(orders, tmp_path):
    """약속일 엔진: as_of 이후 사건을 지워도 같은 약속, 저장·불러오기 동일, 확정 결과로 분위 갱신."""
    from src.promise import PromiseEngine
    e1 = PromiseEngine().fit(orders, AS_OF)
    e2 = PromiseEngine().fit(mask_future(orders, AS_OF), AS_OF)
    assert e1.quantile == pytest.approx(e2.quantile)
    ids = e1.orders_purchased_on(orders, "2018-03-05")
    p1 = e1.promise(orders, ids)
    p2 = PromiseEngine.load(e1.save(tmp_path / "p.joblib")).promise(orders, ids)
    pd.testing.assert_frame_equal(p1, p2)
    assert (pd.to_datetime(p1["promise_date"]) >= pd.to_datetime(p1["purchase_date"])).all()
    q0 = e1.quantile
    assert e1.update([1, 1, 1, 0]) > q0  # 지연이 많이 확정되면 분위를 올려 약속을 늘린다


def test_results_do_not_depend_on_input_row_order(orders):
    from src.promise import PromiseEngine
    shuffled = orders.sample(frac=1.0, random_state=7)
    m1, m2 = DelayRiskModel("A").fit(orders, AS_OF), DelayRiskModel("A").fit(shuffled, AS_OF)
    ids = m1.orders_decided_on(orders, "2018-03-05")
    a = m1.predict(orders, ids, reasons=False).set_index("order_id").sort_index()
    b = m2.predict(shuffled, ids, reasons=False).set_index("order_id").sort_index()
    np.testing.assert_allclose(a["late_prob"], b["late_prob"])
    assert PromiseEngine().fit(orders, AS_OF).quantile == pytest.approx(PromiseEngine().fit(shuffled, AS_OF).quantile)


def test_unseen_category_at_prediction(orders):
    """학습 때 없던 범주(새 지역 판매자 등)가 들어와도 예측이 멈추지 않아야 한다."""
    from src.promise import PromiseEngine
    o = orders.copy()
    new = o["order_purchase_timestamp"] >= "2018-03-05"
    o.loc[new, "seller_states"] = "PB"          # 학습 기간에는 없는 판매자 지역
    o.loc[new, "product_categories"] = "pc_gamer"
    m = DelayRiskModel("A").fit(o, AS_OF)
    out = m.predict(o, m.orders_decided_on(o, "2018-03-05"))
    assert out["late_prob"].notna().all()
    e = PromiseEngine().fit(o, AS_OF)
    assert e.promise(o, e.orders_purchased_on(o, "2018-03-05"))["promise_date"].notna().all()


def test_soft_feedback_reacts_to_in_transit_orders(orders):
    """빠른 피드백: 약속일 전이라도 '오래 미수령'이면 추정 지연이 올라 분위가 오른다."""
    from src.promise import PromiseEngine
    e = PromiseEngine().fit(orders, AS_OF)
    out = e.promise(orders, e.orders_purchased_on(orders, "2018-03-05"))
    ts = orders.set_index("order_id").loc[out["order_id"], "order_purchase_timestamp"]
    rec = e.promise_record(out, ts)
    q0 = e.quantile
    never = {o: pd.NaT for o in out["order_id"]}           # 아무것도 도착하지 않음
    q_slow = e.update_soft(rec, never, "2018-03-15")
    assert q_slow > q0


def test_group_scale_ratios_and_usage(orders):
    """권역별 σ: 비율이 추정되고, 약속 산정에 주문별 σ 가 쓰인다."""
    from src.promise import PromiseEngine
    e = PromiseEngine(group_scale=True).fit(orders, AS_OF)
    assert e.scale_ratio_ and all(0.3 < v < 3 for v in e.scale_ratio_.values())
    out = e.promise(orders, e.orders_purchased_on(orders, "2018-03-05"))
    assert out["sigma_used"].nunique() > 1
    rec = e.promise_record(out, orders.set_index("order_id").loc[out["order_id"], "order_purchase_timestamp"])
    assert len(rec[0]) == 5


def test_single_order_gets_rank(orders):
    """주문 한 건만 채점해도 백분위 순위가 나오고, 묶음으로 채점할 때와 같은 값이어야 한다."""
    m = DelayRiskModel("A").fit(orders, AS_OF)
    ids = m.orders_decided_on(orders, "2018-03-05")
    batch = m.predict(orders, ids, reasons=False).set_index("order_id")
    one = m.predict(orders, ids.iloc[:1], reasons=False).set_index("order_id")
    assert one["risk_rank_pct"].notna().all()
    assert np.isclose(one["risk_rank_pct"].iloc[0], batch.loc[one.index[0], "risk_rank_pct"])
