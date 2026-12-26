"""E11 표본 분해(docs/plan_E11_sample_decomp.md, 등록 외 탐색).

E10 의 '완료 건만' 위험 모형은 진행 중 건과 함께 '기한이 지났지만 끝나지 않은 건'(지연으로 확정)도 뺐다.
두 몫을 가르기 위해 같은 기한 상대 위험 모형을 두 표본으로 더 학습한다.
  dth_K : 확정 표본 K = 완료 건 + 기한이 지난 미완료 건(경과 시간에서 중도절단). 기한 전 진행 중 건만 뺀다.
  dth_M : 기한 경과 표본 = 판단 시점에 기한이 지난 건(완료·미완료). 기한 경과 분류기와 같은 표본.
비교: dth_dl − dth_K = 기한 전 진행 중 건의 몫, dth_K − dth_closed = 기한이 지난 미완료 건의 몫,
      dth_M − mature 분류기 = 같은 표본에서 모형 형태의 몫.

등록된 57, 63, 85 는 고치지 않고 88 과 같은 방식(문자열 치환 후 실행)으로 돌린다. dth_dl 은 다시 적합하지 않는다
(값은 등록 실행에서 가져온다, 88 과 같음). 출력: outputs/e11_<data>.csv
사용: THIN=1 python scripts/90_sample_decomp.py {olist2017|olist|meituan|boston|boston2023}
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"
THIN = os.environ.get("THIN") == "1"
STUB = ("\nimport numpy as _np\nb.fit_aft = lambda *a, **k: None\n"
        "b.aft_late = lambda m, X, e, s: _np.zeros(len(X))\n")


def patch(src, pairs):
    for old, new in pairs:
        if src.count(old) != 1:
            raise SystemExit(f"patch failed ({src.count(old)} matches): {old[:70]!r}")
        src = src.replace(old, new)
    return src


def two(ind, fit, late, X, dur, ev, e, mk, mm, BIN, MAXB, Xte, ete):
    out = ""
    for nm, mask in (("K", mk), ("M", mm)):
        out += (f"\n{ind}_s = {mask}\n"
                f"{ind}_mm, _ = {fit}({X}[_s].reset_index(drop=True), {dur}[_s], {ev}[_s], {e}[_s], {BIN}, {MAXB})\n"
                f"{ind}preds['dth_{nm}'] = {late}(_mm, {Xte}, {ete}, {BIN}, {MAXB})")
    return out


def run57(data):
    src = (HERE / "57_deadline_hazard_all.py").read_text(encoding="utf-8")
    I8, I12 = " " * 8, " " * 12
    zero = "__import__('numpy').zeros(len({}))"
    pairs = {
        "boston": [("        m, n_pp = fit_dth(X[win], dur, closed_before[win], e[win], 1.0, 60)\n"
                    '        preds["dth_dl"] = late_prob(m, Xte, ete, 1.0, 60)',
                    "        n_pp = 0\n" f'        preds["dth_dl"] = {zero.format("Xte")}'
                    + two(I8, "fit_dth", "late_prob", "X[win]", "dur", "closed_before[win]", "e[win]",
                          "known[win]", "(win & (e <= C))[win]", 1.0, 60, "Xte", "ete"))],
        "meituan": [("            m, n_pp = fit_dth(Xh[win], dur, closed[win], e[win], 5.0, 36)\n"
                     '            preds["dth_dl"] = late_prob(m, Xh[te], ete, 5.0, 36)',
                     "            n_pp = 0\n" f'            preds["dth_dl"] = {zero.format("ete")}'
                     + two(I12, "fit_dth", "late_prob", "Xh[win]", "dur", "closed[win]", "e[win]",
                           "known[win]", "(win & (e <= C))[win]", 5.0, 36, "Xh[te]", "ete"))],
        "olist": [("        m, n_pp = fit_dth(XS[use], lower[use], done[use], e_all[use], 1.0, 60)\n"
                   '        preds["dth_dl"] = late_prob(m, XS[wk], e_all[wk], 1.0, 60)',
                   "        n_pp = 0\n" f'        preds["dth_dl"] = {zero.format("XS[wk]")}\n'
                   "        _uK = survival_targets(df, dcol, s, 'known')[0]\n"
                   "        for _nm, _s in (('K', _uK), ('M', use_k)):\n"
                   "            _mm, _ = fit_dth(XS[_s], lower[_s], done[_s], e_all[_s], 1.0, 60)\n"
                   "            preds['dth_' + _nm] = late_prob(_mm, XS[wk], e_all[wk], 1.0, 60)")],
    }[data]
    if THIN and data == "boston":
        pairs.append(('    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="MS"):',
                      '    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="MS")[::3]:'))
    if THIN and data == "olist":  # 변경 기록 1: 4주 간격(계산 시간)
        pairs.append(('    for s in pd.date_range("2018-04-02", "2018-08-27", freq="W-MON"):',
                      '    for s in pd.date_range("2018-04-02", "2018-08-27", freq="W-MON")[::4]:'))
    if THIN and data == "meituan":
        pairs.append(("        for h in range(10, 22):", "        for h in range(10, 22, 2):"))
    src = patch(src, pairs)
    sys.argv = ["57", data, str(OUT / f"e11_{data}.csv")]
    os.environ["DTH_ONLY"] = "1"
    exec(compile(src, "57_patched_e11", "exec"), {"__name__": "__main__", "__file__": str(HERE / "57_deadline_hazard_all.py")})


def run_registered(data):
    file, maxb, name = {"boston2023": ("63_boston2023_prereg.py", "60", "boston2023"),
                        "olist2017": ("85_olist2017_prereg.py", "W_DAYS", "olist2017")}[data]
    src = (HERE / file).read_text(encoding="utf-8")
    I8 = " " * 8
    fit = f"        m, _ = h.fit_dth(X[win], lo, closed_before[win], e[win], 1.0, {maxb})" if data == "boston2023" else None
    dth = f'        preds["dth_dl"] = h.late_prob(m, Xte, ete, 1.0, {maxb})'
    xw = "X[win].reset_index(drop=True)" if data == "olist2017" else "X[win]"
    add = two(I8, "h.fit_dth", "h.late_prob", xw, "lo", "closed_before[win]", "e[win]",
              "known[win]", "(win & (e <= C))[win]", "1.0", maxb, "Xte", "ete")
    pairs = [('b = _load("b40", "40_boston311.py")', 'b = _load("b40", "40_boston311.py")' + STUB),
             (dth, "        preds['dth_dl'] = __import__('numpy').zeros(len(Xte))" + add),
             (f'OUT / "{name}_prereg.csv"', f'OUT / "e11_{name}.csv"'),
             (f'OUT / "pred_{name}.parquet"', f'OUT / "e11_pred_{name}.parquet"')]
    if fit:
        pairs.append((fit, "        m = None"))
    else:  # olist2017
        pairs.append(("        m, _ = h.fit_dth(X[win].reset_index(drop=True), lo, closed_before[win], e[win], 1.0, W_DAYS)",
                      "        m = None"))
    if THIN and data == "olist2017":  # 변경 기록 2: 4주 간격, 이미 끝난 판단 시점은 이어 쓴다
        pairs += [('    for tau in pd.date_range("2017-04-03", "2017-12-25", freq="W-MON"):',
                   '    for tau in pd.date_range("2017-04-03", "2017-12-25", freq="W-MON")[::4]:\n'
                   '        if tau.date().isoformat() in _DONE:\n            continue'),
                  ("    rows, preds_all, t0 = [], [], time.time()",
                   "    rows, preds_all, t0 = [], [], time.time()\n"
                   "    _prev = OUT / 'e11_olist2017.csv'\n"
                   "    if _prev.exists():\n"
                   "        _p = pd.read_csv(_prev)\n"
                   "        _p = _p[pd.to_datetime(_p.tau).isin(pd.date_range('2017-04-03', '2017-12-25', freq='W-MON')[::4])]\n"
                   "        rows = _p.to_dict('records')\n"
                   "    _DONE = {str(pd.Timestamp(r['tau']).date()) for r in rows}")]
    if data == "boston2023":
        pairs += [("        a = {r[\"model\"]: r[\"auc\"] for r in rows[-4:]}\n", ""),
                  ("        print(f\"{tau.date()} late={yte.mean():.3f} AUC c/a/k/h={a['censored']:.3f}/{a['arrived']:.3f}/\"\n"
                   "              f\"{a['known']:.3f}/{a['dth_dl']:.3f} ({time.time()-t0:.0f}s)\", flush=True)",
                   "        print(f\"{tau.date()} done ({time.time()-t0:.0f}s)\", flush=True)")]
        if THIN:
            pairs.append(('    for tau in pd.date_range("2023-04-01", "2025-12-01", freq="MS"):',
                          '    for tau in pd.date_range("2023-04-01", "2025-12-01", freq="MS")[::3]:'))
    src = patch(src, pairs)
    exec(compile(src, file + "_patched_e11", "exec"), {"__name__": "__main__", "__file__": str(HERE / file)})


if __name__ == "__main__":
    d = sys.argv[1]
    run57(d) if d in ("boston", "meituan", "olist") else run_registered(d)
