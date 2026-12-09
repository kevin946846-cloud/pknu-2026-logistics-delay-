"""집계 결과를 저장소에 공개하고, 발표 자료의 숫자가 어느 파일에서 나왔는지 대조표를 만든다.

    python scripts/12_export_results.py

- outputs/ 의 집계 CSV·로그를 results/ 로 복사한다. 주문 단위 파일(order_id 열이 있는 파일)과
  점검 리스트(outputs/watchlist/)는 대회 데이터의 행을 담고 있어 제외한다.
- results/MANIFEST.md: 파일별 행 수와 SHA-256, 그리고 '발표 자료 숫자 → 파일·조건 → 재계산 값' 대조표.
  대조표의 값은 이 스크립트가 CSV에서 다시 읽어 계산하므로, 숫자가 어긋나면 바로 드러난다.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SRC, DST = ROOT / "outputs", ROOT / "results"
KEEP_SUFFIX = {".csv", ".txt", ".json", ".xlsx"}
SKIP_NAMES = {"done.txt", "done2.txt", "done3.txt", "done4.txt"}


def is_per_order(path):
    if path.suffix != ".csv":
        return False
    return "order_id" in pd.read_csv(path, nrows=0).columns


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def r(path):
    return pd.read_csv(SRC / path)


def checks():
    """(발표 위치, 숫자, 파일, 조건, 재계산 값) — 값은 CSV에서 다시 계산."""
    t = r("test_results.csv")
    wk = t[(t["protocol"] == "weekly")]
    ens = wk[wk["model"] == "ensemble_lgb_survival"].set_index("scenario")
    lgb = wk[wk["model"] == "lightgbm"].set_index("scenario")
    orc = r("review_oracle.csv").set_index(["scenario", "model"])
    sb = r("review_simple_baseline.csv")
    cap = r("policy_capture_curve.csv").set_index(["score", "k_rate"])
    dec = r("eda_counterfactual_decomposition.csv")
    lev = r("review_levers.csv")
    pm = r("review_promise_matched.csv").set_index("target")
    be = r("demand_break_even.csv")
    be = be[(be["period"] == "3월 (평가)") & (be["target"] == 0.90)].set_index("beta")["break_even_lambda_weighted"]
    ls = r("demand_lambda_scenarios.csv")
    ls = ls[(ls["cm_rate"] == 0.25) & ls["scenario"].str.startswith("기본")].set_index("beta")
    mit = r("monitor_in_transit.csv").set_index(["scenario", "model_as_of", "as_of"])
    bp = r("robust_bootstrap_pairs.csv")
    bp = bp[(bp["scenario"] == "B") & (bp["metric"] == "auc") & bp["comparison"].str.startswith("ensemble − lightgbm")].iloc[0]
    k = lambda s: [b for b in be.index if s in b][0]  # noqa: E731
    rows = [
        ("2·7·15쪽", "B 주별 ROC-AUC 0.753", "test_results.csv", "weekly, ensemble, B", f"{ens.loc['B', 'wk_roc_auc']:.3f}"),
        ("7쪽", "A 주별 ROC-AUC 0.723", "test_results.csv", "weekly, ensemble, A", f"{ens.loc['A', 'wk_roc_auc']:.3f}"),
        ("6쪽", "LightGBM 매주 재학습 B 0.737", "test_results.csv", "weekly, lightgbm, B", f"{lgb.loc['B', 'wk_roc_auc']:.3f}"),
        ("2·6쪽·A16", "앙상블 미래 라벨 상한 B 0.760", "review_oracle.csv", "앙상블, 미래 라벨 (상한), B",
         f"{orc.loc[('B', '앙상블, 미래 라벨 (상한)'), 'wk_roc_auc']:.3f}"),
        ("7쪽", "단순 4-피처 B 0.690", "review_simple_baseline.csv", "B, simple_logistic",
         f"{sb[(sb.scenario == 'B') & (sb.model == 'simple_logistic')]['wk_roc_auc'].iloc[0]:.3f}"),
        ("2·7쪽", "상위 10% 정밀도 B 51.5% (주별 평균)", "test_results.csv", "weekly, ensemble, B",
         f"{ens.loc['B', 'wk_precision@top10%']:.1%}"),
        ("9·15쪽", "상위 10% 점검 시 포착 356건", "policy_capture_curve.csv", "B_ensemble, k=0.10",
         f"{int(cap.loc[('B_ensemble', 0.10), 'late_caught'])}"),
        ("9·15쪽", "무작위 129건 / 경로 규칙 236건", "policy_capture_curve.csv", "random / rule, k=0.10",
         f"{int(cap.loc[('random', 0.10), 'late_caught'])} / {int(cap.loc[('rule_lane_rate', 0.10), 'late_caught'])}"),
        ("2·3쪽", "3월 약속 단축 기여 +5.7%p", "eda_counterfactual_decomposition.csv", "3월, promise_shortening_pp",
         f"{dec.iloc[-1]['promise_shortening_pp']:.1f}"),
        ("2·11쪽", "운송 평소 속도로 막는 지연 111건 (무작위 80건)", "review_levers.csv", "B, 운송 평소 속도",
         f"{lev[(lev.scenario == 'B') & (lev.policy == '앙상블')]['rescued'].iloc[0]} / "
         f"{lev[(lev.scenario == 'B') & (lev.policy == '무작위')]['rescued'].iloc[0]}"),
    ] + ([] if not (SRC / "capacity_sensitivity.csv").exists() else [
        ("11쪽", "허브 용량 제약: 절반을 떠안으면 순감소 82~92건, 제로섬이면 47~67건", "capacity_sensitivity.csv",
         "앙상블, 떠안는 비율 0.5 / 1.0 (몰림~분산)",
         (lambda c: f"{c.loc[0.5, 'net_concentrated']:.0f}~{c.loc[0.5, 'net_even']:.0f} / "
                    f"{c.loc[1.0, 'net_concentrated']:.0f}~{c.loc[1.0, 'net_even']:.0f}")(
             r("capacity_sensitivity.csv").query("policy == '앙상블'").set_index("displaced_share"))),
    ]) + [
        ("2·13·15쪽", "같은 정시율 엔진: 정시율 90.8%, 평균 27.7일, 최악 권역 89.7%", "review_promise_matched.csv", "target 0.87",
         f"{pm.loc[0.87, 'on_time']:.1%}, {pm.loc[0.87, 'mean_promise_days']:.1f}일, {pm.loc[0.87, 'worst_region_on_time']:.1%}"),
        ("A20", "λ* (금액 가중, 목표 0.90) 0.44 / 0.58", "demand_break_even.csv", "3월, β 0.73% / 1.0%",
         f"{be[k('0.73')]:.2f} / {be[k('1.0%')]:.2f}"),
        ("A20·A6", "기본 시나리오 가중 λ 0.56, 순효과 +1.6% / −0.2%", "demand_lambda_scenarios.csv", "기본, CM 25%",
         f"{ls.loc[k('0.73'), 'lambda_weighted']:.2f}, {ls.loc[k('0.73'), 'mar_value_at_0.90_pct']:+.1f}% / "
         f"{ls.loc[k('1.0%'), 'mar_value_at_0.90_pct']:+.1f}%"),
        ("10쪽·A19", "배송 중 재평가 AUC 0.715 → 0.826", "monitor_in_transit.csv", "B, 3/19 → 3/26",
         f"{mit.loc[('B', '2018-03-19', '2018-03-26'), 'auc_at_decision']:.3f} → "
         f"{mit.loc[('B', '2018-03-19', '2018-03-26'), 'auc_now']:.3f}"),
        ("A17", "앙상블 − LightGBM B AUC +0.015 [0.008, 0.023]", "robust_bootstrap_pairs.csv", "B, auc",
         f"{bp['diff']:+.3f} [{bp['ci_low']:.3f}, {bp['ci_high']:.3f}]"),
    ]
    if (SRC / "survival_quantile_coverage.csv").exists():
        qc = r("survival_quantile_coverage.csv")
        q = qc[(qc["시나리오"] == "B") & (qc["기간"] == "3월")].set_index("명목 분위")["실제 포함률"]
        rows.append(("A15", "생존 분포 80%·90% 분위 포함률 77%·89%", "survival_quantile_coverage.csv", "B, 3월",
                     f"{q.loc[0.8]:.1%} · {q.loc[0.9]:.1%}"))
    if (SRC / "dag_sensitivity_summary.csv").exists():
        ds = r("dag_sensitivity_summary.csv")
        d = ds[(ds["월"] == "3월") & (ds["효과"] == "약속 단축")].iloc[0]
        rows.append(("A11·A15", "지리 전체를 빼도 약속 효과 +1.0%p, 약 6.5배", "dag_sensitivity_summary.csv", "3월",
                     f"{d['지리 전체를 뺄 때 변화 %p']:+.1f}%p, {d['본문 추정 %p'] / abs(d['지리 전체를 뺄 때 변화 %p']):.1f}배"))
    if (SRC / "value_weighted_gate.csv").exists():
        vg = r("value_weighted_gate.csv")
        v = vg[(vg["정렬 기준"] == "앙상블 백분위 × 금액") & (vg["점검 비율"] == "10%")].iloc[0]
        rows.append(("A14", "금액순 대비 +6.4%p [4.0, 9.6]", "value_weighted_gate.csv", "B, 3월, 상위 10%",
                     f"{v['VALUE_ONLY 대비 %p']:+.1f} [{v['95% 하한']}, {v['95% 상한']}]"))
    if (SRC / "review_segment_models.csv").exists():
        sg = r("review_segment_models.csv").set_index("value")
        rows.append(("A18", "SP 고객 앙상블 0.646 / 규칙 0.605", "review_segment_models.csv", "B, 3월",
                     f"{sg.loc['SP', '앙상블']:.3f} / {sg.loc['SP', '경로 규칙']:.3f}"))
    if (SRC / "dag_counterfactual.csv").exists():
        dg = r("dag_crossfit.csv").set_index(["month", "quantity"])
        rows.append(("A11", "DAG 반사실 (교차적합) 3월 약속 +6.7 / 정체 +5.2%p", "dag_crossfit.csv", "3월, crossfit_pp",
                     f"{dg.loc[('3월', 'promise_effect'), 'crossfit_pp']:+.1f} / {dg.loc[('3월', 'congestion_effect'), 'crossfit_pp']:+.1f}"))
    if (SRC / "deep_baseline.csv").exists():
        dp = r("deep_baseline.csv").groupby("scenario")["wk_roc_auc"].mean()
        rows.append(("A12", "FT-Transformer 주별 ROC-AUC (시드 3개 평균) A / B", "deep_baseline.csv", "3월 매주 재학습",
                     f"{dp['A']:.3f} / {dp['B']:.3f}"))
    if (SRC / "ext_validation.csv").exists():  # 외부 검증(make external)을 돌린 경우에만
        ev = r("ext_validation.csv")
        ev = ev[ev["period"].str.startswith("2018-04")].set_index(["scenario", "model"])
        ec = r("ext_validation_capture.csv")
        ec = ec[(ec["scenario"] == "B") & ec["period"].str.startswith("2018-04")].set_index("policy")
        rows += [
            ("2·15쪽·A17·A9", "4~8월 미래 기간 검증 B 앙상블 0.810 / 경로 규칙 0.600", "ext_validation.csv", "2018-04~08, B",
             f"{ev.loc[('B', '앙상블 (최종)'), 'wk_roc_auc']:.3f} / {ev.loc[('B', '경로 규칙'), 'wk_roc_auc']:.3f}"),
            ("A9", "4~8월 A 생존 0.703 / 앙상블 0.691", "ext_validation.csv", "2018-04~08, A",
             f"{ev.loc[('A', '생존 모델'), 'wk_roc_auc']:.3f} / {ev.loc[('A', '앙상블 (최종)'), 'wk_roc_auc']:.3f}"),
            ("A9", "상위 10% 점검 포착 692 / 182 / 134건", "ext_validation_capture.csv", "B, ensemble / rule / random",
             f"{int(ec.loc['ensemble', 'late_caught'])} / {int(ec.loc['rule_lane_rate', 'late_caught'])} / "
             f"{int(ec.loc['random', 'late_caught'])}"),
        ]
    if (SRC / "impact_summary.json").exists():  # 리뷰 영향(14)을 돌린 경우에만
        im = json.loads((SRC / "impact_summary.json").read_text(encoding="utf-8"))["2018-01~03 (대회 기간)"]
        pl = r("impact_pilot.csv")
        rows += [
            ("3쪽·A10", "1~2점 리뷰 70% vs 11%, 층 안 차이 +58%p", "impact_summary.json", "2018-01~03",
             f"{im['bad_rate_late']:.1%} vs {im['bad_rate_on_time']:.1%}, {im['stratified_bad_gap'] * 100:+.1f}%p"),
            ("11·15쪽", "A/B 그룹당 약 1,560건, 약 9주", "impact_pilot.csv", "지연율 50→45%",
             f"{int(pl.iloc[0]['그룹당 표본']):,}건, {pl.iloc[0]['상위 20% 전 권역 기준 주 수']}주"),
        ]
    return pd.DataFrame(rows, columns=["발표 위치", "발표 자료의 숫자", "결과 파일", "조건", "CSV에서 다시 계산한 값"])


def main():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir()
    kept, skipped = [], []
    for p in sorted(SRC.iterdir()):
        if p.is_dir() or p.suffix not in KEEP_SUFFIX or p.name in SKIP_NAMES:
            skipped.append(p.name + ("/" if p.is_dir() else ""))
            continue
        if is_per_order(p):
            skipped.append(p.name + " (주문 단위)")
            continue
        shutil.copy2(p, DST / p.name)
        n = len(pd.read_csv(p)) if p.suffix == ".csv" else ""
        kept.append((p.name, n, sha(p)))
    tab = checks()
    lines = ["# 결과 파일 목록과 발표 숫자 대조표", "",
             "`python scripts/12_export_results.py` 가 `make all` 결과(`outputs/`)에서 만든 파일입니다. "
             "주문 단위 파일과 점검 리스트는 대회 데이터의 행을 담고 있어 올리지 않았습니다.", "",
             "## 발표 자료 숫자 → 결과 파일", "",
             "아래 마지막 열은 이 스크립트가 CSV에서 다시 읽어 계산한 값입니다.", "",
             tab.to_markdown(index=False), "",
             "## 파일 목록 (행 수, SHA-256 앞 16자리)", "",
             pd.DataFrame(kept, columns=["파일", "행 수", "SHA-256"]).to_markdown(index=False), "",
             "올리지 않은 파일: " + ", ".join(skipped), ""]
    (DST / "MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    print(tab.to_string(index=False))
    print(f"\n{len(kept)}개 파일 → results/, 제외 {len(skipped)}개")


if __name__ == "__main__":
    main()
