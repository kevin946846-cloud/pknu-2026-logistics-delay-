const { COL, FONT, G, cols, rows, box, t, frame, msg, card, circle, tag, navyBox, stat, table, chartOpts, promisePanel } = require("./lib");
const FULLW = { x: G.x0, w: G.x1 - G.x0 };
const FULLH = { y: G.y0, h: G.y1 - G.y0 };

function s11(pres) {
  const s = frame(pres, {
    num: "3-2", section: "지연 요인", title: "오류 분석", page: 11,
    msg: msg(["모델이 놓친 지연은 비교적 짧고, ", { b: "SP와 같은 주 안 배송" }, "처럼 지리 정보로 구분하기 어려운 주문에 몰려 있습니다"]),
    notes: "모델이 어디서 약한지도 확인했습니다. 구분력은 주로 지리 정보에서 나옵니다. 그래서 SP 안이나 같은 주 안 배송처럼 지리 정보가 비슷한 주문끼리는 구분력이 떨어집니다. 매주 상위 20%를 점검했을 때 놓친 지연 739건을 보면 지연 일수가 6일로 포착분 9일보다 짧고, SP 고객과 같은 주 배송 비중이 훨씬 높습니다. 이런 지연은 판매자나 운송사 사정에서 생길 가능성이 큰데, 데이터에 판매자 ID와 운송사 정보가 없어 잡기 어렵습니다. 품목 수나 금액 구간별로는 0.72에서 0.77로 고르게 나와서, 특정 주문 유형에서 무너지지는 않습니다.",
  });
  const [r1, r2] = rows([3.85, 0.88]);
  const [c1, c2] = cols([6.2, 5.89]);
  const a = card(pres, s, box(c1, r1), { title: "세그먼트별 성능", note: "B 앙상블, 3월" });
  const ty = table(s, [
    ["세그먼트", "주문 수", "지연율", "세그먼트 내 AUC"],
    ["SP 외 고객", "4,032", "26.0%", "0.692"],
    ["SP 고객", "2,971", "9.4%", "0.646"],
    ["다른 주로 배송", "4,417", "25.1%", "0.694"],
    ["같은 주 안 배송", "2,586", "8.4%", "0.632"],
    ["상품 1개 / 2개 이상", "6,298 / 705", "19.7% / 12.6%", "0.741 / 0.737"],
    ["금액 하위 / 상위 25%", "1,754 / 1,746", "18.1% / 19.6%", "0.769 / 0.721"],
  ], { x: a.x, y: a.y, w: a.w, colR: [1.8, 1.25, 1.35, 1.4], rowH: 0.4, size: 10.5, redCells: [[2, 3], [4, 3]] });
  t(s, "지리 정보가 비슷한 주문끼리는 구분력이 약하고, 품목과 금액 구간에서는 고르게 유지됩니다.", { x: a.x, y: ty + 0.1, w: a.w, h: 0.3, fontSize: 9.5, color: COL.mute });
  const b = card(pres, s, box(c2, r1), { title: "포착한 지연과 놓친 지연", note: "매주 상위 20% 점검 기준" });
  const [h1, h2] = cols([1, 1], b.x, b.x + b.w);
  t(s, [{ text: "포착 589건", options: { color: COL.navy, bold: true } }, { text: "   지연 중앙값 9일", options: { color: COL.sub } }], { x: h1.x, y: b.y, w: h1.w, h: 0.28, fontSize: 11 });
  t(s, [{ text: "놓침 739건", options: { color: COL.red, bold: true } }, { text: "   지연 중앙값 6일", options: { color: COL.sub } }], { x: h2.x, y: b.y, w: h2.w, h: 0.28, fontSize: 11 });
  s.addChart(pres.charts.BAR, [
    { name: "포착", labels: ["3일 이하 경미 지연", "SP 고객", "같은 주 배송"], values: [20, 7, 5] },
    { name: "놓침", labels: ["3일 이하 경미 지연", "SP 고객", "같은 주 배송"], values: [27, 32, 26] },
  ], chartOpts({ x: b.x, y: b.y + 0.35, w: b.w, h: b.h - 0.35, barDir: "col", chartColors: [COL.navy, COL.red], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0\"%\"", valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 40, barGapWidthPct: 60 }));
  navyBox(pres, s, box(FULLW, r2), { label: "보완 방향", body: ["판매자 ID나 운송사 추적 데이터가 있으면 판매자 이력 피처로 이런 지연을 잡을 수 있습니다. 지금은 승인 후 5일 미인계 경보로 일부를 보완합니다."] });
}

function s12(pres) {
  const s = frame(pres, {
    num: "4-1", section: "사전 대응", title: "점검 비율별 효과", page: 12,
    msg: msg(["물류 인계 직후 상위 10%를 점검하면 ", { b: "무작위보다 2.8배, 경로 규칙보다 1.5배" }, " 많은 지연 주문을 찾습니다"]),
    notes: "실무 효과입니다. 3월에 매주 점검 비율을 바꿔 가며, 점검 목록 안에 실제 지연이 몇 건 있었는지 셌습니다. 상위 10%인 700건을 점검하면 B 앙상블로 골랐을 때 356건, 경로 규칙은 236건, 무작위는 129건입니다. 무작위보다 2.8배, 규칙보다 1.5배입니다. 몇 %를 점검할지는 지연 1건을 미리 잡는 가치가 점검 1건 비용의 몇 배인지에 따라 달라집니다. 2배 정도라면 상위 5%만 집중하고, 5배라면 40%까지 넓히는 편이 순편익이 큽니다. 이 비율은 실제 상담과 보상 비용 자료로 보정해야 합니다.",
  });
  const [c1, c2] = cols([6.6, 5.49]);
  const a = card(pres, s, box(c1, FULLH), { title: "점검 목록 안의 실제 지연 건수", note: "3월, 매주 재학습, 지연 총 1,328건" });
  const ks = ["5%", "10%", "20%", "30%"];
  s.addChart(pres.charts.LINE, [
    { name: "B 앙상블", labels: ks, values: [206, 356, 589, 766] },
    { name: "A 앙상블", labels: ks, values: [170, 307, 541, 735] },
    { name: "경로 규칙", labels: ks, values: [120, 236, 449, 632] },
    { name: "무작위", labels: ks, values: [60, 129, 265, 415] },
  ], chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h, chartColors: [COL.navy, COL.blue, COL.gray, COL.red], lineSize: 2.25, lineDataSymbolSize: 6, valAxisMaxVal: 800, valAxisMajorUnit: 200, catAxisTitle: "매주 점검 비율", showCatAxisTitle: true, catAxisTitleFontSize: 10, catAxisTitleColor: COL.mute, catAxisTitleFontFace: FONT }));
  const [r1, r2] = rows([2.6, 2.13]);
  const b = card(pres, s, box(c2, r1), { title: "점검 비율별 포착 건수", note: "괄호는 정밀도" });
  table(s, [
    ["점검 비율", "점검 건수", "B 앙상블", "경로 규칙", "무작위"],
    ["5%", "350", "206 (59%)", "120", "60"],
    ["10%", "700", "356 (51%)", "236", "129"],
    ["20%", "1,401", "589 (42%)", "449", "265"],
    ["30%", "2,101", "766 (36%)", "632", "415"],
  ], { x: b.x, y: b.y, w: b.w, colR: [0.95, 1.0, 1.25, 0.95, 0.85], rowH: 0.36, size: 10.5, hl: [2], firstLeft: false });
  const c = card(pres, s, box(c2, r2), { title: "적정 점검 비율", note: "B 앙상블 기준 손익분기" });
  const ty = table(s, [
    ["편익 / 비용", "2배", "3배", "5배", "8배 이상"],
    ["적정 점검 비율", "5%", "15%", "40%", "50%"],
    ["1,000건당 순편익", "9", "56", "260", "688"],
  ], { x: c.x, y: c.y, w: c.w, colR: [1.6, 0.8, 0.8, 0.8, 1.0], rowH: 0.32, size: 10.5 });
  t(s, "편익은 지연 1건을 미리 잡는 가치, 비용은 점검 1건의 비용입니다.", { x: c.x, y: ty + 0.08, w: c.w, h: 0.26, fontSize: 9.5, color: COL.mute });
}

function s13(pres) {
  const s = frame(pres, {
    num: "4-2", section: "사전 대응", title: "단계별 대응 방안", page: 13,
    msg: msg(["주문 단계마다 할 수 있는 조치를 정했고, 고위험 주문에 수정 예정일을 미리 알리면 ", { b: "안내 100건당 22.6건" }, "이 약속 준수로 바뀝니다"]),
    notes: "예측을 언제 어떻게 쓰는지입니다. 결제 승인 직후 A 점수 상위 고객에게는 수정 예정일을 미리 안내하고 판매자에게 당일 출고를 요청합니다. 승인 후 5일이 지나도 인계되지 않으면 경보를 띄워 판매자를 독촉합니다. 이 경보 대상의 지연율은 20.1%로 나머지 11.5%의 두 배 가까이 됩니다. 인계 직후 B 점수 상위는 운송사에 우선 처리를 요청합니다. 배송 중에는 매일 재평가로 재안내 대상을 갱신하고, 주 단위로는 정체 지역의 예정일 기준을 올립니다. 아래는 사전 안내 정책 시뮬레이션입니다. 실제 배송은 바뀌지 않는다고 보수적으로 가정해도, 상위 10%에 7일 늦춘 날짜를 미리 안내하면 100건당 22.6건이 약속 위반에서 준수로 바뀝니다. 무작위로 고르면 9.4건입니다. 다만 안내 700건 중 344건은 원래 정시였던 주문이라는 비용도 함께 봐야 합니다.",
  });
  const [r1, r2] = rows([2.1, 2.63]);
  const steps = [
    ["결제 승인 직후", "A 점수 상위 5~10%", "수정 예정일(80% 지점)을 미리 안내하고 판매자에게 당일 출고 요청"],
    ["승인 후 5일 미인계", "경보 대상, 전체의 16%", "판매자 독촉 또는 재배정. 경보 대상 지연율 20.1% (그 외 11.5%)"],
    ["물류 인계 직후", "B 점수 상위 5~10%", "운송사 우선 처리와 추적, 고객 재안내. 상위 5% 정밀도 59%"],
    ["배송 중 매일", "조건부 재평가", "예정일 2~5일 전에 재안내 대상을 갱신 (4-3)"],
    ["주간 점검", "고객 주별 예상 지연", "정체 지역의 예정일 기준을 올림 (PromiseEngine, Ⅴ)"],
  ];
  cols([1, 1, 1, 1, 1]).forEach((c, i) => {
    const inner = card(pres, s, box(c, r1));
    circle(pres, s, inner.x, inner.y - 0.05, i + 1, 0.32);
    t(s, steps[i][0], { x: inner.x + 0.42, y: inner.y - 0.05, w: inner.w - 0.42, h: 0.32, fontSize: 11, bold: true, color: COL.navy, valign: "middle" });
    t(s, steps[i][1], { x: inner.x, y: inner.y + 0.42, w: inner.w, h: 0.26, fontSize: 10, bold: true, color: COL.red });
    t(s, steps[i][2], { x: inner.x, y: inner.y + 0.74, w: inner.w, h: 0.95, fontSize: 10, color: COL.ink });
  });
  const [c1, c2] = cols([7.2, 4.89]);
  const a = card(pres, s, box(c1, r2), { title: "수정 예정일 사전 안내 시뮬레이션", note: "상위 10%에 +7일 안내, 실제 배송은 그대로라고 가정" });
  s.addChart(pres.charts.BAR, [{ name: "안내 100건당 약속 준수 전환", labels: ["B 앙상블", "B LightGBM", "A 앙상블", "경로 규칙", "무작위"], values: [22.6, 20.7, 17.7, 11.6, 9.4] }],
    chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h, barDir: "bar", chartColors: [COL.navy, COL.blue, COL.blue, COL.gray, COL.red], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"건\"", valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 28, barGapWidthPct: 35 }));
  const b = card(pres, s, box(c2, r2), { title: "효과와 비용" });
  t(s, [
    { text: "B 앙상블로 고르면 약속 위반이 11.9% 줄고, 무작위로 고를 때보다 효율이 약 2.4배입니다.", options: { bullet: true, breakLine: true } },
    { text: "+3일 안내는 효과가 작습니다. 지연 중앙값이 7일이기 때문입니다.", options: { bullet: true, breakLine: true } },
    { text: "안내 700건 중 344건은 원래 정시 주문이라, 불필요하게 늦은 날짜를 알리게 됩니다.", options: { bullet: true, breakLine: true } },
    { text: "적정 비율은 편익과 비용의 비율로 정합니다 (4-1).", options: { bullet: true } },
  ], { x: b.x, y: b.y, w: b.w, h: b.h, fontSize: 10.5, color: COL.ink, paraSpaceAfter: 5 });
}

function s14(pres) {
  const s = frame(pres, {
    num: "4-3", section: "사전 대응", title: "배송 중 재평가와 모니터링", page: 14,
    msg: msg(["배송 중인 주문은 ", { b: "매일 위험도를 다시 계산" }, "하고, 예측이 실제와 어긋나는 시기는 모니터링으로 감지합니다"]),
    notes: "생존 모델의 장점을 운영에 하나 더 씁니다. 판단 시점 이후 며칠이 지나도 도착하지 않았다면, 지연 확률을 조건부 생존확률로 갱신할 수 있습니다. 재학습이 필요 없습니다. 이미 예정일이 지나 지연이 확정된 주문은 빼고 평가했는데도 8개 비교 모두에서 순위가 좋아졌고, B의 3월 19일 모델을 26일에 재평가하면 0.715에서 0.826이 됩니다. 오른쪽은 운영 모니터링입니다. 주문 속성 분포 변화를 PSI로 보면 약속 기간 PSI가 2월 19일 주에 0.25로 경보 수준이었습니다. 3월 지연 급증의 주원인을 약 2주 먼저 감지한 셈입니다. 또 예측 대비 실제 지연 건수 비율이 3월 초 0.5에서 말 1.35로 움직였습니다. 이 비율이 0.8에서 1.25를 벗어나면 확률을 다시 보정하고, 순위 기반 점검은 그대로 유지합니다.",
  });
  const [c1, c2] = cols([6.4, 5.69]);
  const a = card(pres, s, box(c1, FULLH), { title: "배송 중 재평가  P(지연 | 미수령) = S(τ) / S(e)", note: "B, 예정일 전 주문" });
  const lab = ["3/5 → 3/8", "3/5 → 3/12", "3/19 → 3/22", "3/19 → 3/26"];
  s.addChart(pres.charts.BAR, [
    { name: "판단 시점 확률", labels: lab, values: [0.655, 0.647, 0.730, 0.715] },
    { name: "재평가 확률", labels: lab, values: [0.680, 0.692, 0.795, 0.826] },
  ], chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h - 0.75, barDir: "col", chartColors: [COL.gray, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: ".000", valAxisMinVal: 0.5, valAxisMaxVal: 0.9, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", barGapWidthPct: 55, catAxisTitle: "모델 기준일 → 재평가일 (ROC-AUC)", showCatAxisTitle: true, catAxisTitleFontSize: 9.5, catAxisTitleColor: COL.mute, catAxisTitleFontFace: FONT }));
  t(s, [{ text: "8개 비교 모두 AUC가 0.01~0.11 올랐고, ECE는 8개 중 7개에서 개선됐습니다.", options: { bold: true, color: COL.navy, breakLine: true } }, { text: "재학습 없이 매일 갱신해 예정일 2~5일 전에 재안내 대상을 업데이트합니다.", options: { color: COL.ink } }],
    { x: a.x, y: a.y + a.h - 0.62, w: a.w, h: 0.62, fontSize: 10.5 });
  const [r1, r2] = rows([3.25, 1.48]);
  const b = card(pres, s, box(c2, r1), { title: "운영 모니터링", note: "3월 시뮬레이션" });
  circle(pres, s, b.x, b.y, 1, 0.3);
  t(s, "주문 속성 분포 변화 (PSI, 직전 4주 대비)", { x: b.x + 0.45, y: b.y - 0.01, w: b.w - 0.45, h: 0.3, fontSize: 11, bold: true, color: COL.navy, valign: "middle" });
  t(s, [{ text: "약속 기간 PSI가 2/19 주에 0.25 (경보 수준). ", options: { bold: true, color: COL.red } }, { text: "3월 급증의 주원인을 약 2주 먼저 포착했습니다.", options: { color: COL.ink } }], { x: b.x + 0.45, y: b.y + 0.35, w: b.w - 0.45, h: 0.55, fontSize: 10.5 });
  circle(pres, s, b.x, b.y + 1.05, 2, 0.3);
  t(s, "예측 대비 실제 지연 건수 비율", { x: b.x + 0.45, y: b.y + 1.04, w: b.w - 0.45, h: 0.3, fontSize: 11, bold: true, color: COL.navy, valign: "middle" });
  const rr = [["3/5 주", 0.51], ["3/12 주", 0.64], ["3/19 주", 1.11], ["3/26 주", 1.35]];
  cols([1, 1, 1, 1], b.x + 0.45, b.x + b.w, 0.12).forEach((c, i) => {
    const [w, v] = rr[i], bad = v < 0.8 || v > 1.25, y = b.y + 1.45;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: c.x, y, w: c.w, h: 0.85, fill: { color: bad ? COL.redL : COL.fillB }, line: { color: bad ? COL.red : COL.fillB, width: 1 }, rectRadius: 0.05 });
    t(s, v.toFixed(2), { x: c.x, y: y + 0.05, w: c.w, h: 0.45, fontSize: 16, bold: true, color: bad ? COL.red : COL.navy, align: "center", valign: "middle" });
    t(s, w, { x: c.x, y: y + 0.52, w: c.w, h: 0.26, fontSize: 9.5, color: COL.mute, align: "center" });
  });
  navyBox(pres, s, box(c2, r2), { label: "운영 규칙", body: "비율이 0.8~1.25를 벗어나면 확률을 다시 보정하고, 순위 기반 점검은 그대로 유지합니다. 실시간 상태 지표는 PSI 대신 시계열로 봅니다.", size: 10.5 });
}

function s15(pres) {
  const s = frame(pres, {
    num: "4-4", section: "사전 대응", title: "운영 도구", page: 15,
    msg: msg(["기준일을 지정하면 ", { b: "그날까지의 정보로 학습해 점검 리스트를 만드는 도구" }, "를 구현했습니다"]),
    notes: "현장에서 바로 쓸 수 있게 도구로 만들었습니다. 기준일을 넣으면 그날까지 알 수 있는 정보만으로 모델을 학습하고, 그날 승인되거나 인계된 주문의 점검 목록을 만듭니다. 목록에는 위험 순위, 지연 확률, 80% 확률 안내일, 권장 조치, 위험 사유 상위 3개가 들어갑니다. 3월 12일 예시에서 상위 20% 목록의 실제 지연율은 57%와 60%로, 당일 전체 29%와 30%의 두 배였습니다. 코드는 테스트 24개와 자동 테스트를 갖췄고, 미래 사건을 지워도 예측이 같은지, 입력 순서가 바뀌어도 같은지, 자기 수령 시각을 쓰지 않는지를 검사합니다.",
  });
  const [c1, c2] = cols([6.7, 5.39]);
  const a = card(pres, s, box(c1, FULLH), { title: "일일 점검 리스트", note: "scripts/04_watchlist.py" });
  const ty = table(s, [
    ["항목", "내용"],
    ["위험 순위", "앙상블 점수 (당일 주문 안의 백분위)"],
    ["확률과 날짜", "지연 확률, 예상 수령일, 80% 안내일"],
    ["권장 조치", "상위 5% 최우선, 10% 우선, 20% 관찰"],
    ["위험 사유 3개", "예: 다른 주로 배송 (+26% 소요), 고객 지역 RJ (+16% 소요)"],
    ["인계 지연 경보", "승인 후 5일이 지나도 인계되지 않은 주문"],
  ], { x: a.x, y: a.y, w: a.w, colR: [1.4, 4.9], rowH: 0.38, size: 10.5, left: [1] });
  t(s, "3월 12일 예시 (상위 20% 목록, 사후 확인)", { x: a.x, y: ty + 0.22, w: a.w, h: 0.28, fontSize: 11, bold: true, color: COL.navy });
  table(s, [
    ["시점", "당일 주문", "점검 목록", "목록의 지연율", "전체 지연율"],
    ["A 결제 승인", "186건", "37건", "57%", "29%"],
    ["B 물류 인계", "339건", "67건", "60%", "30%"],
  ], { x: a.x, y: ty + 0.58, w: a.w, colR: [1.2, 1.0, 1.3, 1.45, 1.35], rowH: 0.36, size: 10.5, firstLeft: false, redCells: [[1, 3], [2, 3]] });
  const b = card(pres, s, box(c2, FULLH), { title: "코드와 재현성" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: b.x, y: b.y, w: b.w, h: 1.05, fill: { color: COL.fillL }, line: { color: COL.lineL, width: 0.75 }, rectRadius: 0.04 });
  t(s, [{ text: "python scripts/04_watchlist.py --date 2018-03-12", options: { breakLine: true } }, { text: "python scripts/predict.py promise --target 0.9", options: { breakLine: true } }, { text: "make all", options: {} }],
    { x: b.x + 0.15, y: b.y, w: b.w - 0.3, h: 1.05, fontFace: "Courier New", fontSize: 9, color: COL.navy, valign: "middle", lineSpacingMultiple: 1.3 });
  const items = [
    ["테스트 24개", "미래 사건 삭제 시 예측 불변, 입력 순서 무관, 자기 수령 시각 미사용, 실제 데이터 누수 검증"],
    ["자동 테스트 (CI)", "코드가 바뀔 때마다 합성 데이터로 실행"],
    ["명령줄 도구", "학습, 점수 계산, 배송 중 재평가, 약속일 산정"],
    ["문서", "분석 보고서, 모델 카드, 참고문헌 22건"],
  ];
  const iy = b.y + 1.3, ih = (b.y + b.h - iy) / 4;
  items.forEach(([h, d], i) => {
    const y = iy + i * ih;
    circle(pres, s, b.x, y, i + 1, 0.3);
    t(s, h, { x: b.x + 0.45, y: y - 0.01, w: b.w - 0.45, h: 0.3, fontSize: 11, bold: true, color: COL.navy, valign: "middle" });
    t(s, d, { x: b.x + 0.45, y: y + 0.3, w: b.w - 0.45, h: 0.42, fontSize: 9.5, color: COL.ink });
  });
}

function s16(pres) {
  const s = frame(pres, {
    num: "5-1", section: "약속일 재설계", title: "PromiseEngine", page: 16,
    msg: msg(["약속 단축이 지연의 주요 원인이었던 만큼, 목표 정시율 90%를 지키도록 ", { b: "약속일 자체를 다시 정했습니다" }]),
    notes: "1-1에서 3월 지연 증가의 주원인이 약속 단축이었습니다. 그렇다면 주문을 하나씩 사후에 잡는 것보다 약속을 처음부터 잘 정하는 것이 근본적인 대응입니다. 공급망 문헌의 두 방법을 가져오고 두 가지를 직접 확장했습니다. 첫째, Salari 외 2022처럼 구매 시점 소요시간 분포의 분위로 약속을 정합니다. 둘째, Gibbs와 Candès의 적응형 컨포멀 추론으로 매일 분위를 조정해 정시율 90%를 유지합니다. 결과 확정이 2~4주 늦다는 문제는 아직 도착하지 않은 약속의 조건부 지연 확률로 바로 갱신하는 빠른 피드백으로 풀었고, 먼 권역의 과잉 약속은 권역별 분산을 따로 추정해 줄였습니다. 3월 결과는 Olist 예정일에 7일을 일괄로 더한 것과 평균 길이가 비슷하지만, 가장 나쁜 권역의 정시율이 74%에서 92%로 오르고 권역 간 격차는 19%p에서 4%p로 줄었습니다.",
  });
  const [c1, c2] = cols([5.6, 6.49]);
  const a = card(pres, s, box(c1, FULLH), { title: "구성: 문헌 방법 2개와 직접 확장 2개" });
  const steps = [
    ["분포 기반 약속", "Salari, Liu & Shen (2022)", "구매 시점 소요시간 분포의 분위 q로 약속일을 정합니다.", false],
    ["목표 정시율 유지 (ACI)", "Gibbs & Candès (2021)", "매일 분위를 조정해 정시율 90%를 따라갑니다.", false],
    ["빠른 피드백", "직접 확장", "확정 전 약속의 조건부 지연 확률로 바로 갱신합니다. 2월 주별 이탈 4.0%p에서 2.9%p로.", true],
    ["권역별 σ", "직접 확장", "중도절단 최대우도와 축소 추정으로 권역별 흩어짐을 따로 둡니다. 북부 약속 3.7일 단축.", true],
  ];
  const sh = (a.h - 0.35) / 4;
  steps.forEach(([h, src, d, own], i) => {
    const y = a.y + i * sh;
    circle(pres, s, a.x, y, i + 1, 0.32, own ? COL.red : COL.navy);
    t(s, [{ text: h, options: { bold: true, color: COL.navy } }, { text: `   ${src}`, options: { color: own ? COL.red : COL.mute, fontSize: 9.5, bold: own } }], { x: a.x + 0.45, y: y, w: a.w - 0.45, h: 0.32, fontSize: 11.5, valign: "middle" });
    t(s, d, { x: a.x + 0.45, y: y + 0.36, w: a.w - 0.45, h: 0.6, fontSize: 10, color: COL.ink });
  });
  t(s, "매주 월요일 재학습, 매일 피드백. 변형은 2월로 판정하고 3월로 보고합니다.", { x: a.x, y: a.y + a.h - 0.28, w: a.w, h: 0.28, fontSize: 9.5, color: COL.mute });
  const [r1, r2] = rows([1.95, 2.78]);
  const b = card(pres, s, box(c2, r1), { title: "3월 백테스트 (7,003건)" });
  table(s, [
    ["약속 방식", "평균 약속", "정시율", "최악 권역", "권역 격차"],
    ["Olist 실제 예정일", "22.7일", "81.0%", "63.3% (북)", "19.9%p"],
    ["Olist + 7일 (일괄 연장)", "29.7일", "90.7%", "74.2% (북)", "18.8%p"],
    ["PromiseEngine", "30.1일", "93.0%", "92.3% (남동)", "4.0%p"],
  ], { x: b.x, y: b.y, w: b.w, colR: [2.0, 1.0, 0.9, 1.25, 1.0], rowH: 0.31, size: 10.5, hl: [3] });
  const c = card(pres, s, box(c2, r2), { title: "권역별 정시율", note: "3월, 목표 90%" });
  const regs = ["북 (N)", "북동 (NE)", "중서 (CO)", "남 (S)", "남동 (SE)"];
  s.addChart(pres.charts.BAR, [
    { name: "Olist 실제", labels: regs, values: [63.3, 67.1, 77.1, 82.9, 83.3] },
    { name: "Olist + 7일", labels: regs, values: [74.2, 80.9, 90.2, 93.0, 92.0] },
    { name: "PromiseEngine", labels: regs, values: [93.3, 92.8, 94.5, 96.3, 92.3] },
  ], chartOpts({ x: c.x, y: c.y, w: c.w, h: c.h, barDir: "col", chartColors: [COL.gray, COL.blue, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", dataLabelFontSize: 8, valAxisMinVal: 50, valAxisMaxVal: 100, valAxisMajorUnit: 10, barGapWidthPct: 45, legendFontSize: 9 }));
}

function s17(pres) {
  const s = frame(pres, {
    num: "5-2", section: "약속일 재설계", title: "약속 연장의 손익", page: 17,
    msg: msg(["약속이 길어지면 구매가 줄 수 있어, ", { b: "문헌의 수요 탄력성으로 손익분기" }, "를 계산했습니다"]),
    notes: "약속이 평균 22.7일에서 30.1일로 길어지면 구매를 포기하는 고객이 생길 수 있습니다. 이 데이터에는 배송된 주문만 있어 그 반응을 직접 잴 수 없어서 문헌의 효과 크기를 빌렸습니다. 약속 하루당 수요 감소율을 Fisher 외 2019, 표시 약속만 바꾼 자연실험인 Cui 외 2024, Oblander와 Jerath 2025에서 가져왔습니다. 왼쪽 표의 손익분기 값은 엔진이 이득이 되려면 지연 1건이 주문 몇 건분의 손실을 내야 하는지입니다. 오른쪽은 지연 비용을 고객 문의, 보상, 재구매 감소, 평점 경로로 나눈 시나리오를 실제 주문 금액으로 계산한 결과입니다. 우리 상황과 가장 가까운 Cui 외 수치와 기본 시나리오에서 목표 90%가 총 공헌이익 대비 1.6% 이득이었습니다. 다만 문의 발생률이나 재구매 감소율은 가정이므로, 회사 데이터로 실제 값을 확인해야 합니다.",
  });
  const [r1, r2] = rows([3.7, 1.03]);
  const [c1, c2] = cols([6.1, 5.99]);
  const a = card(pres, s, box(c1, r1), { title: "손익분기 λ*", note: "지연 1건 비용이 주문 λ*건분 이상이면 이득" });
  const ty = table(s, [
    ["3월, 엔진 목표", "0.80", "0.85", "0.90", "0.95"],
    ["실제 정시율 (Olist 81.0%)", "85.5%", "89.6%", "93.0%", "97.4%"],
    ["평균 약속 (Olist 22.7일)", "24.4일", "26.9일", "30.1일", "38.4일"],
    ["β 0.5%/일", "0.18", "0.23", "0.29", "0.45"],
    ["β 0.73%/일 (Cui 외 2024)", "0.24", "0.33", "0.41", "0.63"],
    ["β 1.0%/일 (Fisher 외 2019)", "0.31", "0.43", "0.55", "0.84"],
    ["β 1.8%/일 (Oblander & Jerath 2025)", "0.46", "0.69", "0.90", "1.36"],
  ], { x: a.x, y: a.y, w: a.w, colR: [2.6, 0.8, 0.8, 0.8, 0.8], rowH: 0.35, size: 10, hl: [4] });
  t(s, "β는 약속 1일당 수요 감소율입니다. Cui 외는 실제 속도는 그대로 두고 표시 약속만 바꾼 실험이라 우리 상황과 가장 가깝습니다.", { x: a.x, y: ty + 0.08, w: a.w, h: 0.42, fontSize: 9, color: COL.mute });
  const b = card(pres, s, box(c2, r1), { title: "지연 비용 시나리오", note: "주문별 실제 상품가, 공헌이익률 25%" });
  const ty2 = table(s, [
    ["시나리오 (목표 0.90)", "평균 λ", "β 0.73%", "β 1.0%"],
    ["보수: Olist 단일 창구", "0.16", "-3.7%", "-5.5%"],
    ["기본: 통합 마켓플레이스", "0.58", "+1.6%", "-0.2%"],
    ["공격: 활성 생태계", "1.41", "+12.3%", "+10.5%"],
  ], { x: b.x, y: b.y, w: b.w, colR: [2.4, 0.9, 1.1, 1.1], rowH: 0.4, size: 10.5, hl: [2], redCells: [[1, 2], [1, 3], [2, 3]] });
  t(s, [
    { text: "λ = (고객 문의 처리 + 보상과 반품) ÷ 주문 공헌이익 + 재구매와 평점 경로로 잃는 미래 주문", options: { breakLine: true } },
    { text: "순효과는 Olist 예정일 대비, 총 공헌이익 대비 비율입니다.", options: { breakLine: true } },
    { text: "근거: Gartner (2024) 문의 처리비, Ravula (2022) 지연 시 평점 하락, Rao 외 (2011) 재구매 감소", options: {} },
  ], { x: b.x, y: ty2 + 0.15, w: b.w, h: 1.0, fontSize: 9, color: COL.mute, paraSpaceAfter: 3 });
  navyBox(pres, s, box(FULLW, r2), { label: "실무 제안", body: "고객센터 문의를 주문 ID와 연결해 실제 지연 비용을 측정하고, 그 값으로 목표 정시율을 정합니다. 지연 비용이 작다면 북부와 북동부부터 단계적으로 도입하고, 고객에게 보이는 약속과 내부 목표를 분리하는 방안도 검토합니다.", size: 10.5 });
}

function s18(pres) {
  const s = frame(pres, {
    num: "5-3", section: "약속일 재설계", title: "채택 및 기각 기록", page: 18,
    msg: msg(["판정 규칙을 결과 확인 전에 정해 두고, ", { b: "기각된 방법도 함께 기록" }, "했습니다"]),
    notes: "시도한 방법을 모두 같은 원칙으로 판정했습니다. 결과를 보기 전에 판정 규칙을 정했고, 3월 평가 데이터는 선택에 쓰지 않았습니다. 채택한 것은 중도절단 학습, 생존 모델 단조 제약, 빠른 피드백, 권역별 분산입니다. 기각한 것도 그대로 기록했습니다. 주문별 분산을 학습하는 NGBoost는 과적합했고, 랜드마킹 동적 예측은 결과 확정이 늦어 최근 시점일수록 빨리 끝난 주문만 남아 보정이 크게 나빠졌습니다. 국면 전환기 확률 보정은 일곱 가지 방법을 시험했지만 모두 정체기에는 좋아지고 평시에는 나빠졌습니다. 평시 보정량은 잡음이 아니라 실제 직전 추세였는데, 그 추세가 다음 주로 이어지지 않았습니다. 그래서 확률을 직접 고치기보다 순위 기반 운영과 모니터링으로 대응합니다.",
  });
  const [c1, c2] = cols([8.2, 3.89]);
  const a = card(pres, s, box(c1, FULLH));
  const ty = table(s, [
    ["실험", "출처", "판정", "근거"],
    ["배송 중 주문 중도절단 학습", "직접 설계", "채택", "학습 표본만 바꿔도 AUC +0.04~0.05"],
    ["생존 모델 단조 제약 (A)", "Baryannis 외 (2019)", "채택", "3개 폴드 모두 우위, 위험 사유가 직관과 일치"],
    ["빠른 피드백 ACI", "Gibbs & Candès 확장", "채택", "2월 주별 이탈 4.0%p에서 2.9%p로"],
    ["권역별 σ", "Salari 외 확장", "채택", "권역 격차 6.5%p에서 4.0%p로"],
    ["NGBoost 주문별 σ", "Duan 외 (2020)", "기각", "B CV AUC 0.722에서 0.697로, 과적합"],
    ["랜드마킹 동적 예측", "van Houwelingen (2007)", "기각", "ECE 0.052에서 0.133으로 악화"],
    ["권역별 ACI, 권역별 컨포멀 보정", "Gibbs & Candès 변형", "기각", "판정 기간에 최악 권역 1.8%p 하락"],
    ["국면 전환기 확률 보정 7종", "Feng 외 (2022) 등", "기각", "정체기는 개선, 평시는 악화"],
  ], { x: a.x, y: a.y, w: a.w, colR: [2.5, 1.8, 0.6, 3.0], rowH: 0.42, size: 10, hl: [1, 2, 3, 4], redCells: [[5, 2], [6, 2], [7, 2], [8, 2]], left: [3] });
  t(s, "국면 보정 7종: 최근 가중 학습, 나우캐스트 로짓 이동 2종, 소프트 임계 축소, 시간 절편 δ 추정, δ와 축소의 결합, 감지 게이트", { x: a.x, y: ty + 0.15, w: a.w, h: 0.45, fontSize: 9.5, color: COL.mute });
  const [r1, r2] = rows([2.95, 1.78]);
  const b = card(pres, s, box(c2, r1), { title: "국면 보정이 실패한 이유" });
  t(s, [
    { text: "평시 구간의 보정량은 잡음이 아니라 표준오차의 2배인 실제 추세였습니다.", options: { bullet: true, breakLine: true } },
    { text: "직전 2주는 늦어지고 있었지만, 다음 주 실제 지연율은 8.6%로 예측 14.6%보다 낮았습니다.", options: { bullet: true, breakLine: true } },
    { text: "직전 추세가 다음 주로 이어지지 않는, 예측 가능성 자체의 한계로 판단했습니다.", options: { bullet: true, bold: true, color: COL.navy } },
  ], { x: b.x, y: b.y, w: b.w, h: b.h, fontSize: 10, color: COL.ink, paraSpaceAfter: 5 });
  navyBox(pres, s, box(c2, r2), { label: "기록을 남긴 이유", body: "3월 평가 데이터를 선택에 쓰지 않았고 규칙을 먼저 정했기 때문에, 보고한 성능을 그대로 재현할 수 있습니다.", size: 10.5 });
}

function s19(pres) {
  const s = frame(pres, {
    num: "6-1", section: "결론", title: "결론 및 한계", page: 19,
    msg: msg(["지연 위험은 사전에 상당 부분 찾아낼 수 있으며, ", { b: "근본적인 개선은 약속일 산정 방식" }, "에서 나옵니다"]),
    notes: "정리하겠습니다. 첫째, 예측입니다. 판단 시점에 알 수 있는 정보만으로 물류 인계 직후 주별 AUC 0.753, 상위 10% 정밀도 51%를 냈고, 무작위 대비 2.8배 효율입니다. 배송 중 주문을 중도절단으로 학습한 생존 모델이 핵심입니다. 둘째, 대응입니다. 고위험 고객에 7일 늦춘 예정일을 미리 안내하면 100건당 22.6건이 약속 준수로 바뀌고, 배송 중 재평가로 순위가 0.826까지 올라갑니다. 셋째, 약속일 재설계로 모든 권역의 정시율을 92% 이상으로 맞췄습니다. 한계도 분명합니다. 배송 완료 주문만 있고, 판매자와 운송사 정보가 없어 SP나 같은 주 지연에 약하며, 국면 전환기 확률 수준은 모니터링으로 대응해야 하고, 수요 반응은 문헌 가정입니다.",
  });
  const [r1, r2] = rows([2.25, 2.48]);
  const top = [
    ["예측", "0.753", "B 주별 ROC-AUC, 상위 10% 정밀도 51%\n판단 시점 정보만으로 무작위 대비 2.8배"],
    ["사전 대응", "100건당 22.6건", "+7일 사전 안내 시 약속 준수로 전환\n배송 중 재평가 AUC 0.715에서 0.826으로"],
    ["약속일 재설계", "92.3%", "최악 권역 정시율 (Olist +7일은 74.2%)\n권역 간 격차 18.8%p에서 4.0%p로"],
  ];
  cols([1, 1, 1]).forEach((c, i) => {
    const inner = card(pres, s, box(c, r1));
    circle(pres, s, inner.x, inner.y - 0.05, i + 1, 0.32);
    t(s, top[i][0], { x: inner.x + 0.45, y: inner.y - 0.05, w: inner.w - 0.45, h: 0.32, fontSize: 12, bold: true, color: COL.navy, valign: "middle" });
    t(s, top[i][1], { x: c.x, y: inner.y + 0.35, w: c.w, h: 0.7, fontSize: 26, bold: true, color: COL.navy, align: "center", valign: "middle" });
    t(s, top[i][2], { x: inner.x, y: inner.y + 1.12, w: inner.w, h: 0.7, fontSize: 10, color: COL.mute, align: "center" });
  });
  const [c1, c2] = cols([7.35, 4.74]);
  const a = card(pres, s, box(c1, r2), { title: "한계" });
  t(s, [
    { text: "배송 완료 주문만 포함되어 있어, 결론은 배송된 주문의 지연에 한정됩니다.", options: { bullet: true, breakLine: true } },
    { text: "판매자와 운송사 식별자가 없어 SP와 같은 주 안 지연의 구분력이 약합니다 (AUC 0.63~0.65).", options: { bullet: true, breakLine: true } },
    { text: "국면 전환기의 확률 수준 오차는 보정으로 해결하지 못해 모니터링으로 감지합니다.", options: { bullet: true, breakLine: true } },
    { text: "약속 연장에 따른 수요 반응은 문헌 수치를 가정했습니다.", options: { bullet: true } },
  ], { x: a.x, y: a.y, w: a.w, h: a.h, fontSize: 10.5, color: COL.ink, paraSpaceAfter: 5 });
  navyBox(pres, s, box(c2, r2), { label: "다음 단계", body: "판매자 ID와 운송사 추적 데이터를 결합하고, 고객센터 문의 기록으로 지연 비용을 측정합니다. 권역 단위 A/B 테스트로 약속 기간에 대한 수요 반응을 확인한 뒤, 일일 점검 리스트와 주간 모니터링을 시범 운영합니다.", size: 10.5 });
}

function closing(pres) {
  const s = pres.addSlide();
  s.background = { color: COL.white };
  t(s, "감사합니다", { x: 0, y: 2.55, w: 13.333, h: 0.9, fontSize: 36, bold: true, color: COL.navy, align: "center" });
  t(s, "질문 받겠습니다", { x: 0, y: 3.45, w: 13.333, h: 0.45, fontSize: 16, color: COL.sub, align: "center" });
  s.addShape(pres.shapes.LINE, { x: 4.67, y: 4.3, w: 4.0, h: 0, line: { color: COL.line, width: 1 } });
  t(s, "코드, 분석 보고서, 모델 카드   GitHub  pknu-2026-logistics-delay-", { x: 0, y: 4.5, w: 13.333, h: 0.32, fontSize: 12, bold: true, color: COL.ink, align: "center" });
}

module.exports = { s11, s12, s13, s14, s15, s16, s17, s18, s19, closing };
