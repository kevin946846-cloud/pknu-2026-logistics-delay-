"""보충자료 제1부 Table P1~P37 의 값을 results/ 의 CSV 에서 표 번호별로 출력한다(원자료 불필요).
사용: python scripts/180_print_supp_tables.py [P2 P5 ...]     Table P10 은 수치가 아니라 예측과 판정의 기록이므로 docs/plan_E*.md 를 본다."""
import sys
import pandas as pd
O, M, F, T = "results/followup/", "results/tuned/main/", "results/tuned/fixed/", "results/tuned/"
TAB = {"P1": [T + "e33_choice.csv", T + "e33_choice_philly.csv"], "P2": [M + "e15_brier.csv"], "P3": [M + "e15_support.csv"], "P4": [T + "e33_sens.csv", T + "e33_sens_philly.csv", T + "e36_levels.csv"],
       "P5": [O + "e15_summary.csv"], "P6": [O + "e18_summary.csv"], "P7": [O + "e19_summary.csv", O + "e22_summary.csv"], "P8": [O + "e20_summary.csv"], "P9": [O + "e16_capacity.csv", O + "e15_classifier.csv", O + "e21_recall_clf.csv"],
       "P11": [T + "e37_loss_summary.csv", T + "e37_loss_sim.csv"], "P12": [T + "e37_cost.csv"], "P13": [T + "e33_sens.csv", T + "e33_sens_philly.csv"], "P14": [F + "e17_summary.csv"], "P15": [F + "e20_summary.csv", O + "e31_rates.csv"],
       "P16": [O + "e23_tests.csv", O + "e23_all_tests.csv", T + "e40_tests.csv", T + "e40_all_tests.csv"], "P17": [T + "e42_summary.csv"], "P18": [T + "e42_cost.csv", T + "e42_t.csv"],
       "P19": [T + "e46_het.csv", T + "e38_blocks.csv"], "P20": [T + "e46_split.csv"], "P21": [T + "e46_brier.csv"], "P22": [T + "e49_summary.csv"], "P27": [T + "e49_diff.csv", T + "e49_slope.csv"], "P23": [T + "e48_summary.csv"], "P24": [F + "e21_sim_summary.csv", F + "e35_sim_summary.csv"], "P26": [F + "e18_summary.csv"], "P25": [F + "e19_summary.csv", F + "e22_summary.csv"]}
TAB.update({"P28": [M + "e15_summary.csv"], "P29": [M + "e15_beyond.csv"], "P30": [T + "e42_summary.csv"], "P31": [T + "e49_summary.csv", T + "e49_diff.csv"], "P32": [M + "e16_capacity.csv", M + "e21_recall_clf.csv"], "P33": [T + "e37_cost.csv"], "P34": [T + "e50_diff.csv"], "P37": [T + "e52_summary.csv", T + "e52_diff.csv"], "P36": [T + "e53_summary.csv"], "P35": [T + "e51_summary.csv", T + "e51_diff.csv"]})
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
for k in sys.argv[1:] or TAB:
    print(f"\n==== Table {k}")
    for f in TAB[k]:
        d = pd.read_csv(f); print("--", f, d.shape)
        if k == "P1": print({a: d.groupby("set")["c_" + a].agg(lambda x: f"{x.mode().iat[0]} ({100 * (x == x.mode().iat[0]).mean():.0f}%)").to_dict() for a in "WMKD"})
        else: print(d.round(4).to_string(index=False))
