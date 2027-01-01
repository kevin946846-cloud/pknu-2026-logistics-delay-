#!/bin/bash
# E34 의 Boston 부분을 자료별로 나누어 실행: bash scripts/153_run_boston.sh boston|boston2023
PY=${PY:-python}; export OMP_NUM_THREADS=1 TUNE_CFG=$(tail -1 results/tuned/e33_mode_$1.csv | cut -d, -f2); cd fixed
$PY scripts/109_size_ipcw.py $1; [ $1 = boston ] && $PY scripts/149_inject.py boston; $PY scripts/106_window_length.py $1
