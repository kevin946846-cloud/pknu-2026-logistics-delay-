"""E10 분해 실험(docs/plan_E10_closed_hazard.md, 등록 외 탐색): 완료 건만으로 학습한 기한 상대 위험 모형(dth_closed).

등록된 원본 스크립트(57, 63, 81, 85)는 고치지 않는다. 원본 소스를 읽어 아래 문자열 치환만 한 뒤 실행한다.
  - dth_dl 예측 줄 바로 뒤에 같은 설정의 dth_closed(판단 시점 전에 완료된 건만, 모든 학습 건이 사건)를 더한다.
  - AFT 는 이 질문에 필요 없어 계산하지 않는다(0 을 돌려주는 대역). 분류기·위험 모형은 원본 그대로.
  - Boston 2023~2025 에는 기한 경과 분류기(mature)를 더한다(원본에는 없음).
  - 출력 파일 이름을 바꿔 등록 결과를 덮어쓰지 않는다. 치환이 하나라도 실패하면 멈춘다.

SKIP_DL=1 이면 dth_dl 을 다시 적합하지 않고 0 을 넣는다(시간 절약). 이때 요약(scripts/89)은 dth_dl 의 판단 시점별
AUC 를 등록 실행의 결과 파일에서 가져온다. Olist·Olist 2017 에서는 다시 적합해 등록 결과와 같음(최대 차 0)을 확인했다.

사용: python scripts/88_closed_hazard.py {boston|meituan|olist|boston2023|philly|olist2017}
출력: outputs/e10_<data>.csv (판단 시점 × 모형 지표), outputs/e10_pred_<data>.parquet
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"

STUB = ("\nimport numpy as _np\nb.fit_aft = lambda *a, **k: None\n"
        "b.aft_late = lambda m, X, e, s: _np.zeros(len(X))\n")


def patch(src, pairs):
    for old, new in pairs:
        if src.count(old) != 1:
            raise SystemExit(f"patch failed ({src.count(old)} matches): {old[:70]!r}")
        src = src.replace(old, new)
    return src


def closed_line(ind, X, dur, cb, e, BIN, MAXB, Xte, ete):
    return (f"\n{ind}_cb = {cb}\n"
            f"{ind}_m2, _ = fit_dth({X}[_cb].reset_index(drop=True), {dur}[_cb], _cb[_cb], {e}[_cb], {BIN}, {MAXB})\n"
            f"{ind}preds['dth_closed'] = late_prob(_m2, {Xte}, {ete}, {BIN}, {MAXB})")


SKIP = __import__("os").environ.get("SKIP_DL") == "1"
# THIN=1: 학습 창이 겹치지 않는 판단 시점 부분집합만 계산(계산 시간 때문, docs/plan_E10_closed_hazard.md 변경 기록).
THIN = __import__("os").environ.get("THIN") == "1"
THIN57 = [('    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="MS"):',
           '    for tau in pd.date_range("2018-07-01", "2022-12-01", freq="MS")[::3]:'),
          ("        for h in range(10, 22):", "        for h in range(10, 22, 2):")]
THINREG = {"boston2023": ('    for tau in pd.date_range("2023-04-01", "2025-12-01", freq="MS"):',
                          '    for tau in pd.date_range("2023-04-01", "2025-12-01", freq="MS")[::3]:'),
           "philly": ('freq="W-MON", tz="UTC"):', 'freq="W-MON", tz="UTC")[::13]:')}


def skip57():
    return [("        m, n_pp = fit_dth(X[win], dur, closed_before[win], e[win], 1.0, 60)", "        m, n_pp = None, 0"),
            ("            m, n_pp = fit_dth(Xh[win], dur, closed[win], e[win], 5.0, 36)", "            m, n_pp = None, 0"),
            ("        m, n_pp = fit_dth(XS[use], lower[use], done[use], e_all[use], 1.0, 60)", "        m, n_pp = None, 0")]


def run57(data):
    src = (HERE / "57_deadline_hazard_all.py").read_text(encoding="utf-8")
    I8, I12 = " " * 8, " " * 12
    src = patch(src, [
        ('        preds["dth_dl"] = late_prob(m, Xte, ete, 1.0, 60)',
         '        preds["dth_dl"] = late_prob(m, Xte, ete, 1.0, 60)'
         + closed_line(I8, "X[win]", "dur", "closed_before[win]", "e[win]", 1.0, 60, "Xte", "ete")),
        ('            preds["dth_dl"] = late_prob(m, Xh[te], ete, 5.0, 36)',
         '            preds["dth_dl"] = late_prob(m, Xh[te], ete, 5.0, 36)'
         + closed_line(I12, "Xh[win]", "dur", "closed[win]", "e[win]", 5.0, 36, "Xh[te]", "ete")),
        ('        preds["dth_dl"] = late_prob(m, XS[wk], e_all[wk], 1.0, 60)',
         '        preds["dth_dl"] = late_prob(m, XS[wk], e_all[wk], 1.0, 60)'
         + f"\n{I8}_u2 = use & done\n"
         f"{I8}_m2, _ = fit_dth(XS[_u2].reset_index(drop=True), lower[_u2], done[_u2], e_all[_u2], 1.0, 60)\n"
         f"{I8}preds['dth_closed'] = late_prob(_m2, XS[wk], e_all[wk], 1.0, 60)"),
    ])
    if THIN:
        src = patch(src, THIN57[:1] if data == "boston" else THIN57[1:] if data == "meituan" else [])
    if SKIP:
        src = patch(src, skip57())
        src = src.replace('preds["dth_dl"] = late_prob(m, ', 'preds["dth_dl"] = _zero(m, ')
        src = src.replace("def fit_dth(", "def _zero(m, X, e, *a):\n    return __import__('numpy').zeros(len(X))\n\n\ndef fit_dth(", 1)
    sys.argv = ["57", data, str(OUT / f"e10_{data}.csv"), str(OUT / f"e10_pred_{data}.parquet")]
    import os
    os.environ["DTH_ONLY"] = "1"
    exec(compile(src, "57_patched", "exec"), {"__name__": "__main__", "__file__": str(HERE / "57_deadline_hazard_all.py")})


def run_registered(data):
    file, bin_, maxb, name = {"boston2023": ("63_boston2023_prereg.py", "1.0", "60", "boston2023"),
                              "philly": ("81_philly_prereg.py", "1.0", "W_DAYS", "philly"),
                              "olist2017": ("85_olist2017_prereg.py", "1.0", "W_DAYS", "olist2017")}[data]
    src = (HERE / file).read_text(encoding="utf-8")
    I8 = " " * 8
    dth = f'        preds["dth_dl"] = h.late_prob(m, Xte, ete, {bin_}, {maxb})'
    xw = "X[win].reset_index(drop=True)" if data == "olist2017" else "X[win]"
    add = (f"\n{I8}_cb = closed_before[win]\n"
           f"{I8}_m2, _ = h.fit_dth({xw}[_cb].reset_index(drop=True), lo[_cb], _cb[_cb], e[win][_cb], {bin_}, {maxb})\n"
           f"{I8}preds['dth_closed'] = h.late_prob(_m2, Xte, ete, {bin_}, {maxb})")
    pairs = [('b = _load("b40", "40_boston311.py")', 'b = _load("b40", "40_boston311.py")' + STUB),
             (dth, dth + add),
             (f'OUT / "{name}_prereg.csv"', f'OUT / "e10_{name}.csv"'),
             (f'OUT / "pred_{name}.parquet"', f'OUT / "e10_pred_{name}.parquet"')]
    if data == "boston2023":
        pairs += [('        preds["known"] = b.clf(X[known], yk, Xte)',
                   '        preds["known"] = b.clf(X[known], yk, Xte)\n'
                   '        _mat = win & (e <= C)\n'
                   '        preds["mature"] = b.clf(X[_mat], np.where(closed_before, (T > e), True)[_mat].astype(int), Xte)'),
                  ("        a = {r[\"model\"]: r[\"auc\"] for r in rows[-4:]}\n", ""),
                  ("        print(f\"{tau.date()} late={yte.mean():.3f} AUC c/a/k/h={a['censored']:.3f}/{a['arrived']:.3f}/\"\n"
                   "              f\"{a['known']:.3f}/{a['dth_dl']:.3f} ({time.time()-t0:.0f}s)\", flush=True)",
                   "        print(f\"{tau.date()} done ({time.time()-t0:.0f}s)\", flush=True)")]
    if SKIP:
        fitl = {"boston2023": "        m, _ = h.fit_dth(X[win], lo, closed_before[win], e[win], 1.0, 60)",
                "philly": "        m, _ = h.fit_dth(X[win], lo, closed_before[win], e[win], 1.0, W_DAYS)"}.get(data)
        if fitl:
            pairs += [(fitl, "        m = None"), (dth + add, dth.replace("h.late_prob(m, Xte, ete", "__import__('numpy').zeros(len(Xte)) if True else (Xte, ete") + add)]
    if THIN and data in THINREG:
        pairs.append(THINREG[data])
    src = patch(src, pairs)
    exec(compile(src, file + "_patched", "exec"), {"__name__": "__main__", "__file__": str(HERE / file)})


if __name__ == "__main__":
    d = sys.argv[1]
    run57(d) if d in ("boston", "meituan", "olist") else run_registered(d)
