#!/bin/bash
# E33·E34 표 만들기. 저장소 최상위에서. 결과: results/tuned/main (고른 설정), results/tuned/fixed (보조 실험)
PY=${PY:-python}; R=$PWD
cd $R/tuned; sed -i 's/for n in ("lade", "meituan"):/for n in ():/' scripts/114_e21_summary.py
for f in 100_e15_summary 104_support 105_beyond_window 132_brier 137_holm 115_precision 113_philly_top10 123_long_promise_calib 128_calib_all 114_e21_summary; do echo "== tuned $f"; $PY scripts/$f.py > /tmp/t_$f.txt 2>&1 || { echo FAIL $f; tail -3 /tmp/t_$f.txt; }; done
if [ "$1" = all ]; then cd $R/fixed; for f in 100_e15_summary 104_support 105_beyond_window 102_e17_summary 108_e18_e19_summary 116_e22_summary 110_e20_summary 114_e21_summary; do echo "== fixed $f"; $PY scripts/$f.py > /tmp/f_$f.txt 2>&1 || { echo FAIL $f; tail -3 /tmp/f_$f.txt; }; done; fi
cd $R; mkdir -p results/tuned/main results/tuned/fixed; cp tuned/results/followup/*.csv results/tuned/main/; cp fixed/results/followup/*.csv results/tuned/fixed/ 2>/dev/null; true
