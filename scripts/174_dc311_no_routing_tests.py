"""E43 판정: 166번의 계산을 그대로 쓰고 입력 폴더와 출력 이름만 바꾼다 → results/tuned/e43_tests.csv, e43_by_tau.csv, e43_choice.csv"""
from pathlib import Path
p = Path(__file__).parent / "166_dc311_current_tests.py"; x = p.read_text(); a, b = '"e40/*"', 'f"e40{s}'; assert x.count(a) == 1 and x.count(b) == 3
exec(compile(x.replace(a, '"e43/*"').replace(b, 'f"e43{s}'), str(p), "exec"), {"__file__": str(p), "__name__": "__main__"})
