#!/bin/bash
# E34 보조 실험 실행. 저장소 최상위에서: bash scripts/150_run_e34.sh A|B|C  (147, 148 다음에)
PY=${PY:-python}; export OMP_NUM_THREADS=1; R=$PWD; mode() { tail -1 $R/results/tuned/e33_mode_$1.csv | cut -d, -f2; }
cd fixed; r() { export TUNE_CFG=$1; shift; echo "== cfg $TUNE_CFG $*"; $PY scripts/"$@" || echo "FAIL $*"; }
case $1 in
A) c=$(mode lade); r $c 107_proxy_removal.py lade; for f in hour dow load2h; do r $c 107_proxy_removal.py lade $f; done; r $c 109_size_ipcw.py lade
   c=$(mode meituan); r $c 107_proxy_removal.py meituan; r $c 109_size_ipcw.py meituan; r $c 149_inject.py meituan
   r $(mode olist2017) 109_size_ipcw.py olist2017; r $(mode olist2018) 109_size_ipcw.py olist2018; r 3 111_mechanism_sim.py; r 3 99_theory_check.py ;;
B) c=$(mode boston); r $c 109_size_ipcw.py boston; r $c 149_inject.py boston; r $c 106_window_length.py boston; r $(mode boston2023) 109_size_ipcw.py boston2023; r $(mode boston2023) 106_window_length.py boston2023 ;;
C) c=$(mode philly); r $c 109_size_ipcw.py philly; r $c 106_window_length.py philly ;;
esac
