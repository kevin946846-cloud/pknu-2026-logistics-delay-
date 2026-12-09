"""make 없이 전체 재현 (Windows / macOS / Linux 공용). `make all` 과 같은 순서·옵션이다.

    python scripts/run_all.py            # 약 13분: 01~12 핵심 파이프라인 + 결과 대조표 + 테스트
    python scripts/run_all.py --quick    # 약 2분: 테스트 + 핵심 학습·평가(02)만
    python scripts/run_all.py --extra    # 전체 + 부록 A15 추가 검증 (약 5분 더)

대회 데이터: data/raw/PKNU_2026_logistics.csv (저장소 미포함)
선택 실험(외부 공개 데이터, DAG 교차적합, FT-Transformer)은 README '추가 실험' 참고.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = [
    ["scripts/01_eda.py"],
    ["scripts/02_train_evaluate.py"],
    ["scripts/03_policy_simulation.py"],
    ["scripts/05_robustness.py"],
    ["scripts/07_monitoring.py"],
    ["scripts/08_literature_experiments.py"],
    ["scripts/09_demand_sensitivity.py", "--rerun"],
    ["scripts/10_regime_recalibration.py"],
    ["scripts/11_review_checks.py", "--rerun"],
    ["scripts/17_segment_models.py"],
    ["scripts/18_value_weighted.py"],
    ["scripts/12_export_results.py"],
    ["-m", "pytest", "-q"],
]
QUICK = [["-m", "pytest", "-q"], ["scripts/02_train_evaluate.py"]]
EXTRA = [["scripts/19_survival_calibration.py"], ["scripts/21_dag_sensitivity.py"], ["scripts/22_survival_stacking.py"],
         ["scripts/23_sequential_monitor.py"], ["scripts/24_capacity_sensitivity.py"],
         ["scripts/12_export_results.py"]]


def main():
    if not (ROOT / "data" / "raw" / "PKNU_2026_logistics.csv").exists():
        sys.exit("대회 데이터가 없습니다: data/raw/PKNU_2026_logistics.csv 에 두고 다시 실행하세요.")
    steps = QUICK if "--quick" in sys.argv else FULL
    if "--extra" in sys.argv:  # 부록 A15 추가 검증 (약 5분)
        steps = steps + EXTRA
    t0 = time.time()
    for i, args in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] python {' '.join(args)}", flush=True)
        r = subprocess.run([sys.executable, *args], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"실패: python {' '.join(args)} (종료 코드 {r.returncode})")
    print(f"\n완료: {len(steps)}단계, {(time.time() - t0) / 60:.1f}분. 발표 숫자 대조표: results/MANIFEST.md")


if __name__ == "__main__":
    main()
