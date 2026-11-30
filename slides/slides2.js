const { COL, FONT, t, frame, msg, card, circle, navyBox, stat, table, chartOpts } = require("./lib");

function s11(pres) {
  const s = frame(pres, {
    num: "3-2", section: "지연 요인", title: "어디서 잘 맞고 어디서 틀리는가", page: 11,
    msg: msg(["놓친 지연은 ", { b: "짧고(중앙값 6일) 저위험 지역(SP · 같은 주)에 몰려" }, " 있다   ·   판매자 · 운송사 정보가 없어서 생기는 한계"]),
    notes: "모델이 어디서 약한지도 확인했습니다. 구분력은 주로 지리에서 나옵니다. 그래서 SP 안이나 같은 주 안 배송처럼 지리 정보가 같은 주문끼리는 구분력이 떨어집니다. 매주 상위 20%로 점검했을 때 놓친 지연 739건을 보면, 지연일이 6일로 포착분 9일보다 짧고, SP 고객과 같은 주 배송 비중이 훨씬 높습니다. 이런 지연은 판매자나 운송사 사정에서 생길 가능성이 큰데, 데이터에 판매자 ID와 운송사 정보가 없어 잡을 수 없습니다. 품목 수나 금액 구간별로는 0.72~0.77로 고르게 나와 특정 주문 유형에서 무너지지는 않습니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 6.0, h: 3.85, title: "세그먼트별 성능", note: "B 앙상블 · 3월" });
  table(s, [
    ["세그먼트", "주문 수", "지연율", "세그먼트 내 AUC"],
    ["SP 외 고객", "4,032", "26.0%", "0.692"],
    ["SP 고객", "2,971", "9.4%", "0.646"],
    ["다른 주로 배송", "4,417", "25.1%", "0.694"],
    ["같은 주 안 배송", "2,586", "8.4%", "0.632"],
    ["상품 1개 / 2개 이상", "6,298 / 705", "19.7% / 12.6%", "0.741 / 0.737"],
    ["금액 하위 / 상위 25%", "1,754 / 1,746", "18.1% / 19.6%", "0.769 / 0.721"],
  ], { x: 0.8, y: 2.55, w: 5.65, colW: [1.75, 1.2, 1.3, 1.4], rowH: 0.4, size: 10.5, redCells: [[2, 3], [4, 3]] });
  t(s, "지리가 같은 주문끼리는 구분력이 약하다 · 품목 · 금액 구간에서는 고르게 유지", { x: 0.8, y: 5.4, w: 5.7, h: 0.28, fontSize: 9.5, color: COL.mute });

  card(pres, s, { x: 6.8, y: 1.9, w: 5.91, h: 3.85, title: "포착한 지연 vs 놓친 지연", note: "매주 상위 20% 점검 기준" });
  t(s, [{ text: "포착 589건", options: { color: COL.navy, bold: true } }, { text: "   지연 중앙값 9일", options: { color: COL.sub } }], { x: 7.0, y: 2.55, w: 2.8, h: 0.3, fontSize: 11 });
  t(s, [{ text: "놓침 739건", options: { color: COL.red, bold: true } }, { text: "   지연 중앙값 6일", options: { color: COL.sub } }], { x: 9.8, y: 2.55, w: 2.8, h: 0.3, fontSize: 11 });
  s.addChart(pres.charts.BAR, [
    { name: "포착", labels: ["3일 이하 경미 지연", "SP 고객", "같은 주 배송"], values: [20, 7, 5] },
    { name: "놓침", labels: ["3일 이하 경미 지연", "SP 고객", "같은 주 배송"], values: [27, 32, 26] },
  ], chartOpts({ x: 6.9, y: 2.9, w: 5.7, h: 2.75, barDir: "col", chartColors: [COL.navy, COL.red], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0\"%\"", valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 40, barGapWidthPct: 60 }));

  navyBox(pres, s, { x: 0.62, y: 5.9, w: 12.09, h: 0.95, label: "보완 방향", body: ["판매자 ID · 운송사 추적 데이터가 있으면 판매자 이력 피처로 SP · 같은 주 지연을 잡을 수 있다.  현재는 ", { b: "판매자 인계 지연 경보(승인 후 5일)" }, "로 일부 보완"] });
}

function s12(pres) {
  const s = frame(pres, {
    num: "4-1", section: "사전 대응", title: "점검 비율별 효과", page: 12,
    msg: msg(["같은 인력으로 ", { b: "무작위보다 2.8배, 경로 규칙보다 1.5배" }, " 많은 지연 주문을 찾는다 (B 인계 직후, 상위 10%)"]),
    notes: "이제 실무 효과입니다. 3월에 매주 점검 비율 K를 바꿔 가며, 점검 목록 안에 실제 지연이 몇 건 있었는지 셌습니다. 상위 10%, 700건을 점검하면 B 앙상블로 고를 때 356건, 경로 규칙 236건, 무작위 129건입니다. 무작위보다 2.8배, 규칙보다 1.5배입니다. 몇 %를 점검할지는 지연 1건을 미리 잡는 편익이 점검 1건 비용의 몇 배인지에 따라 달라집니다. 2배 이하라면 상위 5%만 집중하는 것이 맞고, 5배라면 40%까지 넓히는 것이 순편익이 큽니다. 이 비율은 실제 상담, 보상 비용 자료로 보정해야 합니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 6.6, h: 4.95, title: "점검 목록 안의 실제 지연 건수", note: "3월 · 매주 재학습 · 지연 총 1,328건" });
  const ks = ["5%", "10%", "20%", "30%"];
  s.addChart(pres.charts.LINE, [
    { name: "B 앙상블", labels: ks, values: [206, 356, 589, 766] },
    { name: "A 앙상블", labels: ks, values: [170, 307, 541, 735] },
    { name: "경로 규칙", labels: ks, values: [120, 236, 449, 632] },
    { name: "무작위", labels: ks, values: [60, 129, 265, 415] },
  ], chartOpts({ x: 0.72, y: 2.45, w: 6.4, h: 4.3, chartColors: [COL.navy, COL.blue, COL.gray, COL.red], lineSize: 2.25, lineDataSymbolSize: 6, valAxisMaxVal: 800, valAxisMajorUnit: 200, catAxisTitle: "매주 점검 비율", showCatAxisTitle: true, catAxisTitleFontSize: 10, catAxisTitleColor: COL.mute, catAxisTitleFontFace: FONT }));

  card(pres, s, { x: 7.4, y: 1.9, w: 5.31, h: 2.7, title: "점검 비율별 포착", note: "건 (정밀도)" });
  table(s, [
    ["점검 비율", "점검 건수", "B 앙상블", "경로 규칙", "무작위"],
    ["5%", "350", "206 (59%)", "120", "60"],
    ["10%", "700", "356 (51%)", "236", "129"],
    ["20%", "1,401", "589 (42%)", "449", "265"],
    ["30%", "2,101", "766 (36%)", "632", "415"],
  ], { x: 7.58, y: 2.55, w: 4.95, colW: [0.95, 1.0, 1.2, 0.95, 0.85], rowH: 0.36, size: 10.5, hl: [2], first: "center" });

  card(pres, s, { x: 7.4, y: 4.75, w: 5.31, h: 2.1, title: "몇 %를 점검할까", note: "손익분기 · B 앙상블" });
  table(s, [
    ["편익 / 비용", "2배", "3배", "5배", "8배 이상"],
    ["적정 점검 비율", "5%", "15%", "40%", "50%"],
    ["1,000건당 순편익", "9", "56", "260", "688"],
  ], { x: 7.58, y: 5.38, w: 4.95, colW: [1.55, 0.8, 0.8, 0.8, 1.0], rowH: 0.34, size: 10.5, first: "left" });
  t(s, "편익 = 지연 1건을 미리 잡는 가치, 비용 = 점검 1건 (실제 상담 · 보상 비용으로 보정 필요)", { x: 7.6, y: 6.43, w: 4.95, h: 0.35, fontSize: 9.5, color: COL.mute });
}

function s13(pres) {
  const s = frame(pres, {
    num: "4-2", section: "사전 대응", title: "대응 시나리오", page: 13,
    msg: msg(["주문 생애주기의 ", { b: "다섯 시점" }, "에 맞춘 조치   ·   고위험 고객에 +7일 사전 안내 시 ", { b: "100건당 22.6건" }, "이 약속 준수로 전환"]),
    notes: "예측을 언제 어떻게 쓰는지입니다. 결제 승인 직후 A 점수 상위 고객에게는 수정 예정일을 미리 안내하고 판매자에게 당일 출고를 요청합니다. 승인 후 5일이 지나도 인계되지 않으면 자동 경보로 판매자를 독촉합니다. 이 경보 대상의 지연율은 20.1%로 나머지 11.5%의 두 배입니다. 인계 직후 B 점수 상위는 운송사에 우선 처리를 요청합니다. 배송 중에는 매일 재평가로 재안내 대상을 갱신하고, 주 단위로는 정체 지역의 예정일 기준을 올립니다. 아래 그래프는 사전 안내 정책 시뮬레이션입니다. 실제 배송은 바뀌지 않는다고 보수적으로 가정해도, 상위 10%에 7일 늦춘 날짜를 미리 안내하면 100건당 22.6건이 약속 위반에서 준수로 바뀝니다. 무작위로 고르면 9.4건입니다. 다만 안내 700건 중 344건은 원래 정시였던 주문이라는 비용도 함께 보고합니다.",
  });
  const steps = [
    ["결제 승인 직후", "A 상위 5~10%", "수정 예정일(80% 분위) 사전 안내 · 판매자 당일 출고 요청"],
    ["승인 후 5일 미인계", "자동 경보 · 전체 16%", "판매자 독촉 · 재배정\n경보 대상 지연율 20.1% vs 11.5%"],
    ["물류 인계 직후", "B 상위 5~10%", "운송사 우선 처리 · 추적, 고객 재안내\n상위 5% 정밀도 59%"],
    ["배송 중 매일", "조건부 재평가", "예정일 2~5일 전 재안내 대상 갱신 (4-3)"],
    ["주간 · 신규 주문", "고객 주별 예상 지연", "정체 지역 예정일 기준 상향 → PromiseEngine (Ⅴ)"],
  ];
  const w = 2.3, gap = 0.147;
  steps.forEach(([h, who, what], i) => {
    const x = 0.62 + i * (w + gap);
    card(pres, s, { x, y: 1.9, w, h: 2.15 });
    circle(pres, s, x + 0.15, 2.02, i + 1, 0.34);
    t(s, h, { x: x + 0.55, y: 2.02, w: w - 0.65, h: 0.34, fontSize: 11.5, bold: true, color: COL.navy, valign: "middle" });
    t(s, who, { x: x + 0.15, y: 2.5, w: w - 0.3, h: 0.28, fontSize: 10, bold: true, color: COL.red });
    t(s, what, { x: x + 0.15, y: 2.82, w: w - 0.3, h: 1.15, fontSize: 10, color: COL.ink });
  });

  card(pres, s, { x: 0.62, y: 4.2, w: 7.2, h: 2.65, title: "예정일 사전 안내 정책 시뮬레이션", note: "K = 10%, +7일 · 실제 배송은 그대로라고 가정" });
  s.addChart(pres.charts.BAR, [{ name: "안내 100건당 약속 준수 전환", labels: ["B 앙상블", "B LightGBM", "A 앙상블", "경로 규칙", "무작위"], values: [22.6, 20.7, 17.7, 11.6, 9.4] }],
    chartOpts({ x: 0.72, y: 4.72, w: 7.0, h: 2.05, barDir: "bar", chartColors: [COL.navy, COL.blue, COL.blue, COL.gray, COL.red], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"건\"", valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 28, barGapWidthPct: 35 }));

  card(pres, s, { x: 8.0, y: 4.2, w: 4.71, h: 2.65, title: "효과와 비용을 함께 본다" });
  t(s, [
    { text: "약속 위반 −11.9% (B 앙상블, +7일) · 무작위 대비 효율 약 2.4배", options: { bullet: true, breakLine: true } },
    { text: "+3일 안내는 효과 작음 (지연 중앙값 7일)", options: { bullet: true, breakLine: true } },
    { text: "비용: 안내 700건 중 344건은 원래 정시 주문 → 불필요하게 늦은 날짜 안내", options: { bullet: true, breakLine: true } },
    { text: "적정 K는 편익 / 비용 비율로 결정 (4-1)", options: { bullet: true } },
  ], { x: 8.15, y: 4.82, w: 4.45, h: 1.95, fontSize: 10.5, color: COL.ink, paraSpaceAfter: 5 });
}

function s14(pres) {
  const s = frame(pres, {
    num: "4-3", section: "사전 대응", title: "배송 중 재평가와 운영 모니터링", page: 14,
    msg: msg([{ b: "‘아직 안 왔다’도 정보다" }, "   ·   배송 중 주문을 매일 다시 줄 세우고, 모델을 믿으면 안 되는 때를 감지한다"]),
    notes: "생존 모델의 장점을 운영에 하나 더 씁니다. 판단 시점 이후 e일이 지나도 도착하지 않았다면, 지연 확률을 S(τ)/S(e)로 갱신할 수 있습니다. 재학습이 필요 없습니다. 이미 예정일이 지나 지연이 확정된 주문은 빼고 평가했는데도, 8개 비교 모두에서 순위가 좋아졌고 B의 3월 19일 모델을 26일에 재평가하면 0.715에서 0.826이 됩니다. 오른쪽은 운영 모니터링입니다. 주문 속성 분포 변화를 PSI로 보면, 약속 기간 PSI가 2월 19일 주에 0.25로 경보가 울립니다. 3월 지연 급증의 주원인을 약 2주 먼저 감지한 것입니다. 또 예측 대비 실제 지연 건수 비율이 3월 초 0.5에서 말 1.35로 움직이며 국면 전환을 보여 줍니다. 이 비율이 0.8~1.25를 벗어나면 확률을 재보정하고, 순위 기반 점검은 그대로 유지합니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 6.3, h: 4.95, title: "배송 중 재평가  P(지연 | 미수령) = S(τ) / S(e)", note: "B · 예정일 미도래 주문" });
  const lab = ["3/5 → 3/8", "3/5 → 3/12", "3/19 → 3/22", "3/19 → 3/26"];
  s.addChart(pres.charts.BAR, [
    { name: "판단 시점 확률", labels: lab, values: [0.655, 0.647, 0.730, 0.715] },
    { name: "재평가 확률", labels: lab, values: [0.680, 0.692, 0.795, 0.826] },
  ], chartOpts({ x: 0.72, y: 2.45, w: 6.1, h: 3.3, barDir: "col", chartColors: [COL.gray, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: ".000", valAxisMinVal: 0.5, valAxisMaxVal: 0.9, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", barGapWidthPct: 55, catAxisTitle: "모델 기준일 → 재평가일 (ROC-AUC)", showCatAxisTitle: true, catAxisTitleFontSize: 9.5, catAxisTitleColor: COL.mute, catAxisTitleFontFace: FONT }));
  t(s, [
    { text: "8개 비교 모두 AUC +0.01~0.11 · ECE 8개 중 7개 개선 (0.06~0.17 → 0.04~0.08)", options: { bold: true, color: COL.navy, breakLine: true } },
    { text: "재학습 없이 매일 갱신 → 예정일 2~5일 전에 재안내 대상 업데이트", options: { color: COL.ink } },
  ], { x: 0.85, y: 5.95, w: 5.9, h: 0.8, fontSize: 10.5 });

  card(pres, s, { x: 7.1, y: 1.9, w: 5.61, h: 3.5, title: "운영 모니터링", note: "3월 시뮬레이션" });
  circle(pres, s, 7.3, 2.65, 1, 0.34);
  t(s, "주문 속성 분포 변화 (PSI, 직전 4주 대비)", { x: 7.75, y: 2.63, w: 4.8, h: 0.3, fontSize: 11.5, bold: true, color: COL.navy });
  t(s, [{ text: "약속 기간 PSI 2/19 주 0.25 (경보)", options: { bold: true, color: COL.red } }, { text: "  →  3월 급증의 주원인(약속 단축)을 약 2주 먼저 감지", options: { color: COL.ink } }], { x: 7.75, y: 2.95, w: 4.8, h: 0.55, fontSize: 10.5 });
  circle(pres, s, 7.3, 3.7, 2, 0.34);
  t(s, "예측 / 실제 지연 건수 비율", { x: 7.75, y: 3.68, w: 4.8, h: 0.3, fontSize: 11.5, bold: true, color: COL.navy });
  const r = [["3/5 주", 0.51], ["3/12 주", 0.64], ["3/19 주", 1.11], ["3/26 주", 1.35]];
  r.forEach(([w, v], i) => {
    const x = 7.75 + i * 1.18;
    const bad = v < 0.8 || v > 1.25;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.1, w: 1.08, h: 0.95, fill: { color: bad ? COL.redL : COL.fillB }, line: { color: bad ? COL.red : COL.fillB, width: 1 }, rectRadius: 0.05 });
    t(s, v.toFixed(2), { x, y: 4.13, w: 1.08, h: 0.5, fontSize: 17, bold: true, color: bad ? COL.red : COL.navy, align: "center", valign: "middle" });
    t(s, w, { x, y: 4.65, w: 1.08, h: 0.3, fontSize: 9.5, color: COL.mute, align: "center" });
  });
  navyBox(pres, s, { x: 7.1, y: 5.55, w: 5.61, h: 1.3, label: "운영 규칙", body: "비율이 0.8~1.25를 벗어나면 확률 재보정 · 순위 기반 점검은 유지.  실시간 상태 지표는 PSI에서 빼고 시계열로 감시", size: 10.5 });
}

function s15(pres) {
  const s = frame(pres, {
    num: "4-4", section: "사전 대응", title: "운영 도구", page: 15,
    msg: msg(["기준일만 넣으면 ", { b: "그날까지의 정보로 학습 → 점검 리스트" }, "   ·   재현 · 테스트 · CI를 갖춘 코드"]),
    notes: "현장에서 바로 쓸 수 있게 도구로 만들었습니다. 기준일을 넣으면 그날까지 알 수 있는 정보만으로 모델을 학습하고, 그날 승인되거나 인계된 주문의 점검 목록을 만듭니다. 목록에는 위험 순위, 지연 확률, 80% 확률 안내일, 권장 조치, 그리고 위험 사유 상위 3개가 들어갑니다. 3월 12일 예시에서 상위 20% 목록의 실제 지연율은 57~60%로 당일 전체 29~30%의 두 배였습니다. 코드는 테스트 24개와 GitHub Actions 자동 테스트를 갖췄고, 미래 사건을 지워도 예측이 같은지, 입력 순서가 바뀌어도 같은지, 자기 수령 시각을 쓰지 않는지를 검사합니다. 버전을 고정하고 make all 한 번으로 전체를 재현합니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 6.7, h: 4.95, title: "일일 점검 리스트", note: "scripts/04_watchlist.py" });
  table(s, [
    ["항목", "내용"],
    ["위험 순위", "앙상블 점수 (당일 주문 내 백분위)"],
    ["확률 · 날짜", "지연 확률 · 예상 수령일 · 80% 안내일 (생존 분포)"],
    ["권장 조치", "상위 5% 최우선 / 10% 우선 / 20% 관찰"],
    ["위험 사유 3개", "예) 다른 주로 배송 (+26% 소요) / 고객 지역 = RJ (+16% 소요)"],
    ["인계 지연 경보", "승인 후 5일이 지나도 인계되지 않은 주문"],
  ], { x: 0.8, y: 2.55, w: 6.35, colW: [1.45, 4.9], rowH: 0.4, size: 10.5 });
  t(s, "3월 12일 예시 (사후 확인)", { x: 0.85, y: 5.05, w: 6.0, h: 0.28, fontSize: 11, bold: true, color: COL.navy });
  table(s, [
    ["", "당일 주문", "목록 (상위 20%)", "목록의 실제 지연율", "당일 전체 지연율"],
    ["A 승인", "186건", "37건", "57%", "29%"],
    ["B 인계", "339건", "67건", "60%", "30%"],
  ], { x: 0.8, y: 5.4, w: 6.35, colW: [1.0, 1.15, 1.4, 1.5, 1.3], rowH: 0.36, size: 10.5, first: "center", redCells: [[1, 3], [2, 3]] });

  card(pres, s, { x: 7.5, y: 1.9, w: 5.21, h: 4.95, title: "코드 · 재현성" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.68, y: 2.6, w: 4.85, h: 1.15, fill: { color: COL.fillL }, line: { color: COL.lineL, width: 0.75 }, rectRadius: 0.04 });
  t(s, [
    { text: "python scripts/04_watchlist.py --date 2018-03-12", options: { breakLine: true } },
    { text: "python scripts/predict.py promise --target 0.9", options: { breakLine: true } },
    { text: "make all     # 전체 재현", options: {} },
  ], { x: 7.82, y: 2.66, w: 4.6, h: 1.05, fontFace: "Courier New", fontSize: 9, color: COL.navy, valign: "middle", lineSpacingMultiple: 1.25 });
  const items = [
    ["테스트 24개", "미래 불변성 · 입력 순서 무관 · 자기 수령 시각 미사용 · 단조성 · 실제 데이터 누수 검증"],
    ["자동 테스트 (CI)", "합성 데이터로 코드 변경마다 실행 (대회 데이터 없이)"],
    ["CLI 4종", "train / score / in-transit / promise"],
    ["문서", "분석 보고서 · 모델 카드 · 참고문헌 22건 (인용 원문 확인)"],
  ];
  items.forEach(([h, b], i) => {
    const y = 3.95 + i * 0.7;
    circle(pres, s, 7.68, y, i + 1, 0.3);
    t(s, h, { x: 8.1, y: y - 0.02, w: 4.45, h: 0.27, fontSize: 11, bold: true, color: COL.navy });
    t(s, b, { x: 8.1, y: y + 0.25, w: 4.45, h: 0.42, fontSize: 9.5, color: COL.ink });
  });
}

function s16(pres) {
  const s = frame(pres, {
    num: "5-1", section: "약속일 재설계", title: "PromiseEngine", page: 16,
    msg: msg(["지연 증가의 주원인이 약속 단축이었다면   →   ", { b: "약속일 자체를 다시 정한다" }, "   ·   모든 권역에서 정시율 90% 이상"]),
    notes: "독창성의 핵심입니다. 1-1에서 3월 지연 증가의 주원인이 약속 단축이었습니다. 그렇다면 개별 주문을 사후에 잡는 것보다 약속을 처음부터 잘 정하는 것이 근본 대응입니다. 공급망 문헌의 두 방법을 차용하고 두 가지를 확장했습니다. 첫째, Salari 외 2022처럼 구매 시점 생존 분포의 분위로 약속을 정합니다. 둘째, Gibbs와 Candès의 적응형 컨포멀 추론으로 매일 분위를 조정해 정시율 90%를 지킵니다. 여기에 결과 확정이 2~4주 늦다는 문제를 풀기 위해, 아직 도착하지 않은 약속의 조건부 지연 확률로 즉시 갱신하는 빠른 피드백을 더했고, 먼 권역의 과잉 약속을 줄이려고 권역별 분산을 중도절단 최대우도로 추정했습니다. 3월 결과, Olist에 7일을 일괄로 더한 것과 평균 길이는 거의 같은데, 가장 나쁜 권역 정시율이 74%에서 92%로 올라가고 권역 간 격차는 19%p에서 4%p로 줄었습니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 5.5, h: 4.95, title: "구성: 문헌 2개 차용 + 자체 확장 2개" });
  const steps = [
    ["분포 기반 약속", "Salari, Liu & Shen (2022, M&SOM)", "구매 시점 생존 분포의 분위 q로 약속일 산정"],
    ["목표 정시율 유지 (ACI)", "Gibbs & Candès (2021, NeurIPS)", "매일 분위를 조정해 정시율 90% 추종"],
    ["빠른 피드백", "자체 확장", "확정 전 약속의 조건부 지연 확률 S(τ)/S(e)로 즉시 갱신 → 2월 주별 이탈 4.0 → 2.9%p"],
    ["권역별 σ", "자체 확장", "중도절단 최대우도 + 축소로 권역별 흩어짐 추정 → 북부 약속 −3.7일"],
  ];
  steps.forEach(([h, src, b], i) => {
    const y = 2.6 + i * 1.05;
    circle(pres, s, 0.82, y, i + 1, 0.36, i < 2 ? COL.navy : COL.red);
    t(s, [{ text: h, options: { bold: true, color: COL.navy } }, { text: `   ${src}`, options: { color: i < 2 ? COL.mute : COL.red, fontSize: 9.5, bold: i >= 2 } }], { x: 1.3, y: y - 0.01, w: 4.7, h: 0.3, fontSize: 11.5 });
    t(s, b, { x: 1.3, y: y + 0.3, w: 4.65, h: 0.6, fontSize: 10, color: COL.ink });
  });
  t(s, "운영 방식: 매주 월요일 재학습 · 매일 피드백 · 변형은 2월로 판정, 3월로 보고", { x: 0.82, y: 6.45, w: 5.2, h: 0.3, fontSize: 9.5, color: COL.mute });

  card(pres, s, { x: 6.3, y: 1.9, w: 6.41, h: 2.05, title: "3월 백테스트 (7,003건)" });
  table(s, [
    ["약속 방식", "평균 약속", "정시율", "최악 권역", "권역 격차"],
    ["Olist 실제 예정일", "22.7일", "81.0%", "63.3% (북)", "19.9%p"],
    ["Olist + 7일 (사후 보정)", "29.7일", "90.7%", "74.2% (북)", "18.8%p"],
    ["PromiseEngine (최종)", "30.1일", "93.0%", "92.3% (남동)", "4.0%p"],
  ], { x: 6.45, y: 2.52, w: 6.1, colW: [2.0, 1.0, 0.9, 1.2, 1.0], rowH: 0.34, size: 10.5, hl: [3] });

  card(pres, s, { x: 6.3, y: 4.1, w: 6.41, h: 2.75, title: "권역별 정시율", note: "3월 · 목표 90%" });
  const regs = ["북 (N)", "북동 (NE)", "중서 (CO)", "남 (S)", "남동 (SE)"];
  s.addChart(pres.charts.BAR, [
    { name: "Olist 실제", labels: regs, values: [63.3, 67.1, 77.1, 82.9, 83.3] },
    { name: "Olist + 7일", labels: regs, values: [74.2, 80.9, 90.2, 93.0, 92.0] },
    { name: "PromiseEngine", labels: regs, values: [93.3, 92.8, 94.5, 96.3, 92.3] },
  ], chartOpts({ x: 6.4, y: 4.6, w: 6.2, h: 2.2, barDir: "col", chartColors: [COL.gray, COL.blue, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelFontSize: 8, valAxisMinVal: 50, valAxisMaxVal: 100, valAxisMajorUnit: 10, barGapWidthPct: 45, legendFontSize: 9 }));
}

function s17(pres) {
  const s = frame(pres, {
    num: "5-2", section: "약속일 재설계", title: "손익 검토: 약속이 길어지면", page: 17,
    msg: msg(["약속이 길면 구매가 줄 수 있다   →   ", { b: "문헌 탄력성으로 손익분기를 계산" }, "   ·   기본 가정에서 목표 90%는 최적 부근"]),
    notes: "약속이 평균 22.7일에서 30.1일로 길어지면 구매를 포기하는 고객이 생길 수 있습니다. 이 데이터에는 배송된 주문만 있어 그 반응을 직접 잴 수 없습니다. 그래서 문헌의 효과 크기를 빌렸습니다. 약속 하루당 수요 감소율 β를 Fisher 외 2019, 표시 약속만 바꾼 자연실험인 Cui 외 2024, Oblander와 Jerath 2025에서 가져왔습니다. 왼쪽 표의 λ*는 엔진이 이득이 되려면 지연 1건이 주문 몇 건분의 손실을 내야 하는지입니다. 오른쪽은 지연 비용을 문의 처리, 보상, 재구매 상실, 평점 경로로 나눈 시나리오를 실제 주문 금액으로 계산한 결과입니다. 우리 상황과 가장 가까운 Cui 외 수치와 기본 시나리오에서 목표 90%가 총 공헌이익 대비 1.6% 이득이고, 2월로 고른 최적 목표도 0.88~0.90이었습니다. 다만 문의 발생률이나 재구매 감소율은 가정이므로, 회사 데이터로 λ를 재고 권역 A/B 테스트로 β를 확인해야 합니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 6.0, h: 3.7, title: "손익분기 λ*", note: "지연 1건 비용이 주문 λ*건분 이상이면 이득" });
  table(s, [
    ["3월, 엔진 목표", "0.80", "0.85", "0.90", "0.95"],
    ["실제 정시율 (Olist 81.0%)", "85.5%", "89.6%", "93.0%", "97.4%"],
    ["평균 약속 (Olist 22.7일)", "24.4일", "26.9일", "30.1일", "38.4일"],
    ["β 0.5%/일", "0.18", "0.23", "0.29", "0.45"],
    ["β 0.73%/일 (Cui 외 2024)", "0.24", "0.33", "0.41", "0.63"],
    ["β 1.0%/일 (Fisher 외 2019)", "0.31", "0.43", "0.55", "0.84"],
    ["β 1.8%/일 (Oblander & Jerath 2025)", "0.46", "0.69", "0.90", "1.36"],
  ], { x: 0.78, y: 2.52, w: 5.7, colW: [2.5, 0.8, 0.8, 0.8, 0.8], rowH: 0.36, size: 10, hl: [4] });
  t(s, "β = 약속 1일당 수요 감소율. Cui 외는 실제 속도는 그대로 두고 표시 약속만 바꾼 자연실험이라 우리 상황과 가장 가깝다", { x: 0.8, y: 5.12, w: 5.7, h: 0.42, fontSize: 9, color: COL.mute });

  card(pres, s, { x: 6.8, y: 1.9, w: 5.91, h: 3.7, title: "지연 비용 분해 시나리오", note: "주문별 실제 상품가 · 공헌이익률 25%" });
  table(s, [
    ["시나리오 (목표 0.90)", "평균 λ", "β 0.73%", "β 1.0%"],
    ["보수 · Olist 단일 창구", "0.16", "−3.7%", "−5.5%"],
    ["기본 · 통합 마켓플레이스", "0.58", "+1.6%", "−0.2%"],
    ["공격 · 활성 생태계", "1.41", "+12.3%", "+10.5%"],
  ], { x: 6.96, y: 2.52, w: 5.6, colW: [2.4, 0.9, 1.15, 1.15], rowH: 0.4, size: 10.5, hl: [2], redCells: [[1, 2], [1, 3], [2, 3]] });
  t(s, [
    { text: "λ = (문의 처리 + 보상 · 반품) ÷ 주문 공헌이익 + 재구매 · 평점 경로로 잃는 미래 주문", options: { breakLine: true } },
    { text: "순효과 = Olist 예정일 대비, 총 공헌이익 대비 %", options: { breakLine: true } },
    { text: "근거: Gartner(2024) 건당 처리비, Ravula(2022) 지연 시 평점 −0.70, Cabral & Hortaçsu(2010), Rao 외(2011)", options: {} },
  ], { x: 6.98, y: 4.25, w: 5.6, h: 1.25, fontSize: 9, color: COL.mute, paraSpaceAfter: 3 });

  navyBox(pres, s, { x: 0.62, y: 5.75, w: 12.09, h: 1.1, label: "실무 제안", body: "① 고객센터 티켓을 주문 ID와 연결해 λ 실측 → 목표 정시율 결정     ② λ가 작으면 북 · 북동부터 단계 도입, 권역별 차등 목표 (24개 조합 중 23개에서 단일 목표보다 우위)     ③ 화면 약속과 내부 목표 분리     ④ 권역 A/B 테스트로 β 측정", size: 10.5 });
}

function s18(pres) {
  const s = frame(pres, {
    num: "5-3", section: "약속일 재설계", title: "채택 · 기각 기록", page: 18,
    msg: msg(["결과를 보기 전에 정한 규칙으로 판정   ·   ", { b: "기각도 결과" }, "로 남겨 보고 성능의 선택 편향을 막는다"]),
    notes: "시도한 방법을 모두 같은 원칙으로 판정했습니다. 결과를 보기 전에 판정 규칙을 정했고, 3월 테스트는 선택에 한 번도 쓰지 않았습니다. 채택한 것은 중도절단 학습, 생존 단조 제약, 빠른 피드백, 권역별 분산입니다. 기각한 것도 그대로 기록했습니다. 주문별 분산을 학습하는 NGBoost는 과적합했고, 랜드마킹 동적 예측은 라벨 확정 지연 때문에 최근 시점일수록 빨리 끝난 주문만 남아 보정이 크게 나빠졌습니다. 국면 전환기 확률 보정은 최신 문헌의 축소, 게이트, 시간 절편 방식까지 7가지를 시험했지만, 모두 정체기에는 좋아지고 평시에는 나빠졌습니다. 분석해 보니 평시 보정량은 잡음이 아니라 실제 직전 추세였는데, 그 추세가 다음 주로 이어지지 않았습니다. 추정 방법의 문제가 아니라 예측 가능성 자체의 한계로 판단하고, 순위 기반 운영과 모니터링으로 대응합니다.",
  });
  table(s, [
    ["실험", "출처", "판정", "근거"],
    ["배송 중 주문 중도절단 학습", "자체 설계", "채택", "학습 표본만 바꿔도 AUC +0.04~0.05"],
    ["생존 모델 단조 제약 (A)", "—", "채택", "3개 폴드 모두 우위 · 위험 사유가 직관과 일치"],
    ["빠른 피드백 ACI", "Gibbs & Candès 확장", "채택", "2월 주별 이탈 4.0 → 2.9%p"],
    ["권역별 σ (중도절단 MLE + 축소)", "Salari 외 확장", "채택", "권역 격차 6.5 → 4.0%p, 북부 약속 −3.7일"],
    ["NGBoost 주문별 σ", "Duan 외 (2020)", "기각", "B CV AUC 0.722 → 0.697, 과적합"],
    ["랜드마킹 동적 예측", "van Houwelingen (2007)", "기각", "ECE 0.052 → 0.133 (라벨 확정 지연)"],
    ["권역별 ACI · 권역별 컨포멀 보정", "—", "기각", "판정 기간 최악 권역 −1.8%p"],
    ["국면 전환기 확률 보정 7종", "Feng 외 (2022) 등", "기각", "정체기 개선, 평시 악화 (규칙 미충족)"],
  ], { x: 0.62, y: 1.9, w: 8.2, colW: [2.55, 1.75, 0.65, 3.25], rowH: 0.48, size: 10, hl: [1, 2, 3, 4], redCells: [[5, 2], [6, 2], [7, 2], [8, 2]] });
  t(s, "국면 보정 7종: 최근 가중 학습 · 나우캐스트 로짓 이동 (2종) · 소프트 임계 축소 · 시간 절편 δ 중도절단 MLE · δ + 축소 · 감지 게이트 (CUSUM 발상)", { x: 0.65, y: 6.35, w: 8.15, h: 0.45, fontSize: 9.5, color: COL.mute });

  card(pres, s, { x: 9.0, y: 1.9, w: 3.71, h: 3.0, title: "국면 보정이 안 되는 이유" });
  t(s, [
    { text: "평시 폴드의 보정량은 잡음이 아니었다 (표준오차의 2배)", options: { bullet: true, breakLine: true } },
    { text: "직전 2주는 늦어지는데 다음 주 실제 지연율은 8.6%로 예측 14.6%보다 낮음", options: { bullet: true, breakLine: true } },
    { text: "직전 추세가 다음 주로 이어지지 않음 → 예측 가능성 자체의 한계", options: { bullet: true, bold: true, color: COL.navy } },
  ], { x: 9.15, y: 2.55, w: 3.45, h: 2.3, fontSize: 10, color: COL.ink, paraSpaceAfter: 5 });
  navyBox(pres, s, { x: 9.0, y: 5.05, w: 3.71, h: 1.8, label: "왜 기각을 보고하나", body: "3월 테스트를 선택에 쓰지 않았고 규칙을 먼저 정했다 → 보고한 성능은 선택 편향 없이 재현된다", size: 10.5 });
}

function s19(pres) {
  const s = frame(pres, {
    num: "6-1", section: "결론", title: "결론 및 한계", page: 19,
    msg: msg(["지연은 미리 잡을 수 있고(순위 · 재평가),  ", { b: "근본 대응은 약속일 산정" }, "이다"]),
    notes: "정리하겠습니다. 첫째, 예측: 판단 시점에 알 수 있는 정보만으로 인계 직후 주별 AUC 0.753, 상위 10% 정밀도 51%를 냈고, 무작위 대비 2.8배 효율입니다. 핵심은 배송 중 주문을 중도절단으로 학습한 생존 모델입니다. 둘째, 대응: 고위험 고객에 7일 늦춘 예정일을 미리 안내하면 100건당 22.6건이 약속 준수로 바뀌고, 배송 중 재평가로 순위가 0.826까지 올라갑니다. 셋째, 근본 대응: 약속일 엔진으로 모든 권역의 정시율을 92% 이상으로 맞췄습니다. 한계도 분명합니다. 배송 완료 주문만 있고, 판매자와 운송사 정보가 없어 SP나 같은 주 지연은 약하며, 국면 전환기 확률 수준은 모니터링으로 대응해야 하고, 수요 반응은 문헌 가정입니다. 다음 단계는 판매자, 운송사 데이터 결합, 고객센터 티켓으로 지연 비용 실측, 권역 A/B 테스트, 그리고 일일 점검 리스트 파일럿입니다.",
  });
  const top = [
    ["예측", "0.753", "B 주별 ROC-AUC · 상위 10% 정밀도 51%\n무작위 대비 2.8배 (판단 시점 정보만)"],
    ["사전 대응", "22.6건 / 100", "+7일 사전 안내 시 약속 준수 전환\n배송 중 재평가 AUC 0.715 → 0.826"],
    ["약속일 재설계", "92.3%", "최악 권역 정시율 (Olist +7일 74.2%)\n권역 격차 18.8 → 4.0%p"],
  ];
  top.forEach(([h, big, small], i) => {
    const x = 0.62 + i * 4.09;
    card(pres, s, { x, y: 1.9, w: 3.91, h: 2.3 });
    circle(pres, s, x + 0.2, 2.05, i + 1, 0.34);
    t(s, h, { x: x + 0.65, y: 2.05, w: 3.0, h: 0.34, fontSize: 12.5, bold: true, color: COL.navy, valign: "middle" });
    t(s, big, { x, y: 2.5, w: 3.91, h: 0.75, fontSize: 28, bold: true, color: COL.navy, align: "center", valign: "middle" });
    t(s, small, { x: x + 0.2, y: 3.35, w: 3.51, h: 0.75, fontSize: 10, color: COL.mute, align: "center" });
  });
  card(pres, s, { x: 0.62, y: 4.35, w: 7.35, h: 2.5, title: "한계" });
  t(s, [
    { text: "배송 완료 주문만 포함 (취소 · 미배송 제외) → 결론은 ‘배송된 주문의 지연’에 한정", options: { bullet: true, breakLine: true } },
    { text: "판매자 · 운송사 식별자 없음 → SP · 같은 주 지연의 구분력 약함 (AUC 0.63~0.65)", options: { bullet: true, breakLine: true } },
    { text: "국면 전환기 확률 수준 오차 → 보정 7종 기각, 모니터링으로 감지", options: { bullet: true, breakLine: true } },
    { text: "수요 반응은 문헌 가정 (Olist 약속 구간 22.7 → 30.1일은 문헌 범위 밖)", options: { bullet: true } },
  ], { x: 0.8, y: 5.0, w: 7.05, h: 1.8, fontSize: 10.5, color: COL.ink, paraSpaceAfter: 5 });
  navyBox(pres, s, { x: 8.15, y: 4.35, w: 4.56, h: 2.5, label: "다음 단계", body: "① 판매자 ID · 운송사 추적 데이터 결합\n② 고객센터 티켓으로 지연 비용 λ 실측\n③ 권역 A/B 테스트로 약속 탄력성 β 측정\n④ 일일 점검 리스트 + 주간 모니터링 파일럿", size: 11 });
}

function closing(pres) {
  const s = pres.addSlide();
  s.background = { color: COL.white };
  t(s, "감사합니다", { x: 0.85, y: 2.6, w: 6.8, h: 0.9, fontSize: 36, bold: true, color: COL.navy });
  t(s, "질문 받겠습니다", { x: 0.85, y: 3.5, w: 6.8, h: 0.45, fontSize: 16, color: COL.sub });
  s.addShape(pres.shapes.LINE, { x: 0.85, y: 4.4, w: 6.6, h: 0, line: { color: COL.line, width: 1 } });
  t(s, "코드 · 보고서 · 모델 카드: GitHub  pknu-2026-logistics-delay-", { x: 0.85, y: 4.6, w: 7.0, h: 0.35, fontSize: 12, bold: true, color: COL.ink });
  s.addShape(pres.shapes.RECTANGLE, { x: 8.12, y: 0, w: 5.213, h: 7.5, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 } });
  const stats = [["0.753", "인계 직후 주별 ROC-AUC"], ["×2.8", "무작위 대비 점검 효율"], ["92.3%", "최악 권역 약속 정시율"]];
  stats.forEach(([b, l], i) => {
    const y = 1.6 + i * 1.55;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.2, y, w: 3.05, h: 1.2, fill: { type: "none" }, line: { color: COL.blueM, width: 1 }, rectRadius: 0.06 });
    t(s, b, { x: 9.2, y: y + 0.1, w: 3.05, h: 0.6, fontSize: 26, bold: true, color: COL.white, align: "center", valign: "middle" });
    t(s, l, { x: 9.2, y: y + 0.72, w: 3.05, h: 0.35, fontSize: 10.5, color: COL.blue, align: "center" });
  });
}

module.exports = { s11, s12, s13, s14, s15, s16, s17, s18, s19, closing };
