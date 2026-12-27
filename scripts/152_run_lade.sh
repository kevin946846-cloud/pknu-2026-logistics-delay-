#!/bin/bash
# E34 가운데 LaDe 부분(파일 이름 형식 때문에 따로 다시 실행)
PY=${PY:-python}; export OMP_NUM_THREADS=1 TUNE_CFG=$(tail -1 results/tuned/e33_mode_lade.csv | cut -d, -f2); cd fixed
$PY scripts/107_proxy_removal.py lade; for f in hour dow load2h; do $PY scripts/107_proxy_removal.py lade $f; done; $PY scripts/109_size_ipcw.py lade
