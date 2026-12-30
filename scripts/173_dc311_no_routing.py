"""E43(docs/plan_E43_dc_routing.md). 담당 기관과 유형 분류를 뺀 DC. 165번의 main 과 같은 계산, 출력만 outputs/e43.
사용: OMP_NUM_THREADS=1 python scripts/173_dc311_no_routing.py [0|1]  (0, 1 은 판단 시점을 둘로 나누어 동시에 돌릴 때)"""
import importlib.util, sys
from pathlib import Path
s = importlib.util.spec_from_file_location("m165", Path(__file__).parent / "165_dc311_current_rule.py"); R = importlib.util.module_from_spec(s); s.loader.exec_module(R)
f0 = R.P.features; R.P.features = lambda d: f0(d).drop(columns=["ORGANIZATIONACRONYM", "SERVICETYPECODEDESCRIPTION"]); R.DST = R.P.OUT / "e43"
if len(sys.argv) > 1: R.P.TAUS = R.P.TAUS[int(sys.argv[1])::2]
if __name__ == "__main__": R.main()
