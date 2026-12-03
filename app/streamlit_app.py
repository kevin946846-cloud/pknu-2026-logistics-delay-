"""배송 지연 운영 대시보드 (Streamlit).

    pip install -r requirements.txt
    streamlit run app/streamlit_app.py

대회 CSV(data/raw/PKNU_2026_logistics.csv)가 있으면 그것을, 없으면 합성 데이터(tests/synthetic.py)를 쓴다.
모든 화면은 '기준일까지 알 수 있는 정보'로만 학습·채점한다. 데이터에 실제 수령 결과가 있으므로
'사후 확인' 칸은 백테스트용이며, 실제 운영에서는 비어 있다.

화면 4개: 일일 점검 리스트 / 배송 중 재평가 / 약속일 계산기 / 점검 인력 what-if
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.pipeline import DelayRiskModel  # noqa: E402
from src.promise import PromiseEngine  # noqa: E402
from src.watchlist import build_watchlist, reason_items, stalled_handover_alerts  # noqa: E402

st.set_page_config(page_title="배송 지연 운영 대시보드", layout="wide")
SC_LABEL = {"A": "A 결제 승인 직후", "B": "B 물류 인계 직후"}


# ------------------------------------------------------------------ 데이터와 모델 (캐시)
@st.cache_data(show_spinner=False)
def load_orders():
    if config.RAW_PATH.exists():
        from src.data import load_raw
        return load_raw(), "대회 데이터"
    from tests.synthetic import make_orders
    return make_orders(n=4000, seed=1), "합성 데이터 (대회 CSV 없음)"


@st.cache_resource(show_spinner=False)
def risk_model(scenario, as_of):
    orders, _ = load_orders()
    return DelayRiskModel(scenario).fit(orders, as_of)


@st.cache_resource(show_spinner=False)
def promise_engine(target, as_of):
    orders, _ = load_orders()
    return PromiseEngine(target_on_time=target).fit(orders, as_of)


@st.cache_data(show_spinner=False)
def watchlist(scenario, as_of, top_rate):
    orders, _ = load_orders()
    return build_watchlist(orders, scenario, as_of, top_rate=top_rate)


def outcome(orders, ids):
    """사후 확인용 실제 결과 (백테스트에서만 존재)."""
    d = orders.set_index("order_id").loc[ids]
    late = d["order_delivered_customer_date"].dt.normalize() > d["order_estimated_delivery_date"]
    return late.astype(int).values


orders, source = load_orders()
t_min = orders["order_purchase_timestamp"].min().date()
t_max = orders["order_purchase_timestamp"].max().date()

with st.sidebar:
    st.header("설정")
    st.caption(f"데이터: {source}, {len(orders):,}건 ({t_min} ~ {t_max})")
    default = pd.Timestamp("2018-03-12").date()
    as_of = st.date_input("기준일", value=default if t_min < default < t_max else t_max, min_value=t_min, max_value=t_max)
    scenario = st.radio("판단 시점", ["A", "B"], index=1, format_func=SC_LABEL.get)
    st.divider()
    st.caption("모델은 기준일 0시까지 확정된 정보만으로 학습합니다. '사후 확인' 값은 백테스트용입니다.")
as_of = pd.Timestamp(as_of)

st.title("배송 지연 운영 대시보드")
tabs = st.tabs(["일일 점검 리스트", "배송 중 재평가", "약속일 계산기", "점검 인력 what-if"])

# ------------------------------------------------------------------ 1. 일일 점검 리스트
with tabs[0]:
    st.subheader(f"{as_of.date()} {SC_LABEL[scenario]} 점검 리스트")
    top = st.slider("목록에 올릴 상위 비율", 0.05, 0.30, 0.20, 0.05, format="%.2f")
    t0 = time.time()
    try:
        wl, summ = watchlist(scenario, as_of, top)
    except ValueError as e:
        st.warning(str(e))
        st.stop()
    c = st.columns(4)
    c[0].metric("당일 판단 대상 주문", f"{summ['orders_today']:,}건")
    c[1].metric("점검 목록", f"{summ['listed']:,}건")
    c[2].metric("예상 지연 (당일 전체)", f"{summ['expected_late_today']:.0f}건")
    if len(wl):
        y = outcome(orders, wl["order_id"])
        ids_today = DelayRiskModel(scenario).orders_decided_on(orders, as_of)
        base = outcome(orders, ids_today).mean()
        c[3].metric("사후 확인: 목록의 실제 지연율", f"{y.mean():.0%}", f"당일 전체 {base:.0%}", delta_color="off")
    show = wl[["order_id", "customer_state", "risk_rank_pct", "late_prob", "estimated_delivery",
               "safe_eta_80pct", "action", "top_reasons"]].rename(columns={
        "order_id": "주문 ID", "customer_state": "고객 주", "seller_states": "판매자 주", "risk_rank_pct": "위험 백분위",
        "late_prob": "지연 확률", "estimated_delivery": "현재 예정일", "safe_eta_80pct": "80% 예상 완료일(내부 참고)",
        "action": "권장 조치", "top_reasons": "위험 사유"})
    show["위험 사유"] = show["위험 사유"].str.replace("판매자–고객 거리", "거리(km)", regex=False)
    show["주문 ID"] = show["주문 ID"].str[:8] + "…"   # 화면에서는 줄여 보이고, 전체 ID·판매자 주는 CSV 내려받기에 있음
    st.dataframe(show.style.format({"위험 백분위": "{:.3f}", "지연 확률": "{:.2f}"}), width="stretch", height=380, hide_index=True)
    st.download_button("CSV 내려받기", wl.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"watchlist_{scenario}_{as_of.date()}.csv", mime="text/csv")
    if len(wl):
        st.markdown("**주문 한 건 설명** — 왜 위험한지 운영자가 바로 읽을 수 있게")
        pick = st.selectbox("주문 선택", wl["order_id"].tolist(), format_func=lambda x: x[:8] + "…")
        r = wl.set_index("order_id").loc[pick]
        gap = (pd.Timestamp(r["expected_delivery_median"]) - pd.Timestamp(r["estimated_delivery"])).days
        cc = st.columns(4)
        cc[0].metric("현재 예정일", str(r["estimated_delivery"]))
        cc[1].metric("예상 수령일 (중앙값)", str(r["expected_delivery_median"]), f"예정일보다 {gap:+d}일",
                     delta_color="inverse")
        cc[2].metric("80% 예상 완료일 (내부 참고)", str(r["safe_eta_80pct"]))
        cc[3].metric("지연 확률", f"{r['late_prob']:.2f}")
        fx = reason_items(r["top_reasons"])
        fx["요인"] = fx["요인"].str.replace("판매자–고객 거리", "거리(km)", regex=False)
        if len(fx):
            st.bar_chart(fx, x="요인", y="예상 소요시간 증가(%)", horizontal=True, height=170, sort=False, x_label="", y_label="예상 소요시간 증가(%)")
        st.caption("요인은 생존 모델의 TreeSHAP 기여를 '예상 소요시간 몇 % 증가'로 바꾼 값입니다. "
                   "예상 수령일이 예정일보다 늦을수록 지연 확률이 높아집니다. "
                   "80% 예상 완료일은 심각도 판단용 내부 참고값이고, 고객에게 안내하는 날짜는 약속일 계산기(PromiseEngine) 값을 씁니다.")
    if scenario == "A":
        from src.pipeline import mask_future, prepare_orders
        alerts = stalled_handover_alerts(prepare_orders(mask_future(orders, as_of)), as_of)
        st.markdown(f"**인계 지연 경보** (승인 후 5일 넘게 미인계): {len(alerts):,}건")
        st.dataframe(alerts.head(20), width="stretch", height=220)
    st.caption(f"처리 시간 {time.time() - t0:.1f}초. 위험 백분위는 학습 주문 점수 분포 대비 값이라 주문 한 건도 채점됩니다.")

# ------------------------------------------------------------------ 2. 배송 중 재평가
with tabs[1]:
    st.subheader(f"{as_of.date()} 현재 배송 중인 주문 재평가")
    st.caption("P(지연 | 지금까지 미수령) = S(τ) / S(경과 시간). 판단 시점 이후 '아직 안 왔다'는 사실로 위험을 갱신합니다.")
    m = risk_model(scenario, as_of)
    it = m.predict_in_transit(orders, as_of)
    if it.empty:
        st.info("배송 중인 주문이 없습니다.")
    else:
        it = it[~it["already_overdue"]]
        window = st.slider("예정일까지 남은 일수 (재안내 대상 범위)", 0, 15, (2, 5))
        sel = it[(it["days_to_eta"] >= window[0]) & (it["days_to_eta"] <= window[1])]
        c = st.columns(3)
        c[0].metric("예정일 전 배송 중 주문", f"{len(it):,}건")
        c[1].metric("재안내 범위 안", f"{len(sel):,}건")
        c[2].metric("그중 재평가 확률 0.5 이상", f"{(sel['late_prob_now'] >= 0.5).sum():,}건")
        st.dataframe(sel.drop(columns="already_overdue").head(200).rename(columns={
            "order_id": "주문 ID", "days_in_stage": "경과 일수", "days_to_eta": "예정일까지", "late_prob_at_decision":
            "판단 시점 확률", "late_prob_now": "재평가 확률"}),
            width="stretch", height=380, hide_index=True)

# ------------------------------------------------------------------ 3. 약속일 계산기
with tabs[2]:
    st.subheader("약속일 계산기 (PromiseEngine)")
    st.caption("목표 정시율을 정하면, 기준일부터 1주일 동안 구매된 주문에 줄 약속일을 계산합니다. "
               "Salari 외(2022) 분포 기반 약속 + Gibbs & Candès(2021) ACI, 빠른 피드백·권역별 σ는 직접 확장.")
    target = st.select_slider("목표 정시율", options=[0.80, 0.85, 0.87, 0.90, 0.93, 0.95], value=0.90)
    eng = promise_engine(target, as_of)
    t = pd.to_datetime(orders["order_purchase_timestamp"])
    ids = orders.loc[(t >= as_of) & (t < as_of + pd.Timedelta(7, unit="D")), "order_id"]
    if not len(ids):
        st.info("기준일 이후 1주일 동안 구매된 주문이 없습니다.")
    else:
        pr = eng.promise(orders, ids)
        pr["region"] = pr["customer_state"].map(config.REGION)
        olist_days = (pd.to_datetime(pr["olist_estimate"]) - pd.to_datetime(pr["purchase_date"])).dt.days
        late = outcome(orders, pr["order_id"])
        deliv = orders.set_index("order_id").loc[pr["order_id"], "order_delivered_customer_date"].dt.normalize().values
        eng_late = (deliv > pd.to_datetime(pr["promise_date"]).values).astype(int)
        c = st.columns(4)
        c[0].metric("평균 약속 (엔진)", f"{pr['promise_days'].mean():.1f}일", f"{pr['promise_days'].mean() - olist_days.mean():+.1f}일 vs Olist")
        c[1].metric("사용한 분위 q", f"{eng.quantile:.3f}")
        c[2].metric("사후 확인: 엔진 정시율", f"{1 - eng_late.mean():.1%}")
        c[3].metric("사후 확인: Olist 정시율", f"{1 - late.mean():.1%}")
        reg = pd.DataFrame({"권역": pr["region"], "엔진 약속(일)": pr["promise_days"], "Olist 약속(일)": olist_days,
                            "엔진 정시": 1 - eng_late, "Olist 정시": 1 - late}).groupby("권역").mean()
        reg.insert(0, "주문 수", pr.groupby("region").size())
        st.dataframe(reg.style.format({"엔진 약속(일)": "{:.1f}", "Olist 약속(일)": "{:.1f}",
                                       "엔진 정시": "{:.0%}", "Olist 정시": "{:.0%}"}), width="stretch")
        st.bar_chart(reg[["엔진 약속(일)", "Olist 약속(일)"]], stack=False)
        st.caption("주중에는 ACI 피드백을 갱신하지 않은 단순화된 계산입니다. 매일 갱신하는 백테스트는 scripts/08_literature_experiments.py.")

# ------------------------------------------------------------------ 4. 점검 인력 what-if
with tabs[3]:
    st.subheader("점검 인력 what-if")
    st.caption("기준일부터 1주일 동안 판단 시점이 오는 주문을 위험 순으로 점검한다고 할 때, 점검 가능 건수에 따라 "
               "잡는 지연과 낭비되는 점검을 계산합니다. 예상치는 모델의 지연 확률 합입니다.")
    m = risk_model(scenario, as_of)
    dcol = config.DECISION_COL[scenario]
    td = pd.to_datetime(orders[dcol])
    ids = orders.loc[(td >= as_of) & (td < as_of + pd.Timedelta(7, unit="D")), "order_id"]
    if not len(ids):
        st.info("해당 주에 판단 대상 주문이 없습니다.")
    else:
        sc = m.predict(orders, ids, reasons=False).sort_values("risk_rank_pct", ascending=False)
        y = outcome(orders, sc["order_id"])
        n_all = len(sc)
        c = st.columns(2)
        cap = c[0].slider("주당 점검 가능 건수", 10, int(n_all), int(min(n_all, round(n_all * 0.1))), 10)
        ratio = c[1].slider("지연 1건을 미리 잡는 가치 ÷ 점검 1건 비용", 1.0, 10.0, 3.0, 0.5)
        exp_caught = sc["late_prob"].values[:cap].sum()
        act = y[:cap].sum()
        k = st.columns(4)
        k[0].metric("이번 주 판단 대상", f"{n_all:,}건")
        k[1].metric("예상 포착 지연", f"{exp_caught:.0f}건", f"낭비 점검 {cap - exp_caught:.0f}건", delta_color="off")
        k[2].metric("예상 순편익 (점검 비용 = 1)", f"{ratio * exp_caught - cap:.0f}")
        k[3].metric("사후 확인: 실제 포착", f"{act}건", f"무작위 기대 {y.mean() * cap:.0f}건", delta_color="off")
        grid = np.unique(np.linspace(1, n_all, 40).astype(int))
        cum = np.cumsum(sc["late_prob"].values)
        curve = pd.DataFrame({"점검 건수": grid, "예상 포착 지연": cum[grid - 1],
                              "예상 순편익": ratio * cum[grid - 1] - grid}).set_index("점검 건수")
        st.line_chart(curve)
        best = int(grid[np.argmax(ratio * cum[grid - 1] - grid)])
        st.markdown(f"이 가치 비율에서는 **주당 약 {best:,}건({best / n_all:.0%})** 점검이 순편익이 가장 큽니다. "
                    "가치 비율은 회사의 상담·보상 비용 자료로 정해야 합니다.")
