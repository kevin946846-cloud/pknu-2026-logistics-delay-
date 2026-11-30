const { COL, FONT, t, frame, msg, card, circle, navyBox, stat, table, chartOpts } = require("./lib");

function cover(pres) {
  const s = pres.addSlide();
  s.background = { color: COL.white };
  t(s, "PKNU 2026 AI 경진대회    |    물류 트랙 예선 제출", { x: 0.85, y: 1.55, w: 6.8, h: 0.35, fontSize: 13, color: COL.link });
  t(s, "배송 지연을 미리 잡고,\n약속일을 다시 세우다", { x: 0.85, y: 2.05, w: 7.0, h: 1.6, fontSize: 38, bold: true, color: COL.navy, lineSpacingMultiple: 1.05 });
  t(s, "주문·배송 데이터 기반 배송 지연 예측 · 지연 조건 분석 · 사전 대응\n생존분석 앙상블과 목표 정시율을 지키는 약속일 엔진", { x: 0.85, y: 3.9, w: 7.0, h: 0.8, fontSize: 15, color: COL.sub, lineSpacingMultiple: 1.2 });
  s.addShape(pres.shapes.LINE, { x: 0.85, y: 5.05, w: 6.6, h: 0, line: { color: COL.line, width: 1 } });
  t(s, "Olist 2018.1 ~ 3   ·   배송 완료 주문 20,627건   ·   최종 평가 3월 7,003건", { x: 0.85, y: 5.25, w: 7.0, h: 0.35, fontSize: 12.5, bold: true, color: COL.ink });

  // 오른쪽 남색 패널: 주문 타임라인을 블록처럼 그린 도식
  s.addShape(pres.shapes.RECTANGLE, { x: 8.12, y: 0, w: 5.213, h: 7.5, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 }, objectName: "cover-panel" });
  const cx = 10.72, colX = 10.05, colW = 1.35;
  const box = (y, label) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.62, y, w: 2.2, h: 0.46, fill: { type: "none" }, line: { color: COL.blueM, width: 1 }, rectRadius: 0.06 });
    t(s, label, { x: 9.62, y, w: 2.2, h: 0.46, fontSize: 10, bold: true, color: COL.blueM, align: "center", valign: "middle" });
  };
  box(0.62, "ORDER");
  s.addShape(pres.shapes.RECTANGLE, { x: colX, y: 1.3, w: colW, h: 4.9, fill: { type: "none" }, line: { color: COL.blueM, width: 1 } });
  for (let i = 1; i < 20; i++) s.addShape(pres.shapes.LINE, { x: colX, y: 1.3 + i * 0.245, w: colW, h: 0, line: { color: "4A6488", width: 0.5 } });
  for (let j = 1; j < 5; j++) s.addShape(pres.shapes.LINE, { x: colX + j * colW / 5, y: 1.3, w: 0, h: 4.9, line: { color: "4A6488", width: 0.5 } });
  const bar = (y, tag, label) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 9.75, y, w: 1.95, h: 0.3, fill: { color: COL.navy }, line: { color: COL.white, width: 1.75 } });
    s.addShape(pres.shapes.RECTANGLE, { x: cx - 0.09, y: y + 0.06, w: 0.18, h: 0.18, fill: { color: COL.white }, line: { color: COL.white, width: 0 } });
    t(s, tag, { x: 8.45, y: y - 0.05, w: 1.2, h: 0.4, fontSize: 15, bold: true, color: COL.white, align: "right", valign: "middle" });
    t(s, label, { x: 8.45, y: y + 0.33, w: 1.2, h: 0.3, fontSize: 9, color: COL.blue, align: "right" });
  };
  bar(2.05, "A", "결제 승인 직후");
  bar(3.15, "B", "물류 인계 직후");
  s.addShape(pres.shapes.LINE, { x: 9.75, y: 5.0, w: 1.95, h: 0, line: { color: "F08080", width: 1.5, dashType: "dash" } });
  t(s, "약속일", { x: 11.78, y: 4.84, w: 0.9, h: 0.32, fontSize: 10, bold: true, color: "F4A0A0", valign: "middle" });
  s.addShape(pres.shapes.LINE, { x: 12.0, y: 3.35, w: 0, h: 1.55, line: { color: COL.blue, width: 1, beginArrowType: "triangle", endArrowType: "triangle" } });
  t(s, "τ", { x: 12.08, y: 3.9, w: 0.4, h: 0.4, fontSize: 14, italic: true, color: COL.blue, valign: "middle" });
  box(6.45, "DELIVERY");
  return s;
}

function toc(pres) {
  const s = frame(pres, {
    num: "목차", section: "배송 지연 예측 · 약속일 재설계", title: "구성", page: 2,
    msg: msg(["심사 기준 순서대로: ", { b: "문제 정의 → 방법론 → 요인 → 사전 대응 → 약속일 재설계(독창성) → 결론" }]),
    notes: "목차입니다. 문제 이해 세 장, 방법론 네 장, 요인 두 장, 사전 대응 네 장, 약속일 재설계 세 장, 결론 순서입니다.",
  });
  const cols = [
    ["Ⅰ", "문제 이해", [["1-1", "지연은 왜 늘었나", 3], ["1-2", "의사결정 문제 정의", 4], ["1-3", "라벨 확정 지연", 5]]],
    ["Ⅱ", "방법론", [["2-1", "검증 설계", 6], ["2-2", "생존분석 · 중도절단", 7], ["2-3", "모델 비교", 8], ["2-4", "신뢰성 · 선택 규칙", 9]]],
    ["Ⅲ", "지연 요인", [["3-1", "위험을 만드는 조건", 10], ["3-2", "어디서 틀리는가", 11]]],
    ["Ⅳ", "사전 대응", [["4-1", "점검 비율별 효과", 12], ["4-2", "대응 시나리오", 13], ["4-3", "재평가 · 모니터링", 14], ["4-4", "운영 도구", 15]]],
    ["Ⅴ", "약속일 재설계", [["5-1", "PromiseEngine", 16], ["5-2", "손익 검토", 17], ["5-3", "채택 · 기각 기록", 18]]],
    ["Ⅵ", "결론", [["6-1", "결론 및 한계", 19]]],
  ];
  const w = 1.9, gap = 0.13, x0 = 0.68, y0 = 2.0;
  cols.forEach(([r, name, items], i) => {
    const x = x0 + i * (w + gap);
    s.addShape(pres.shapes.RECTANGLE, { x, y: y0, w, h: 0.5, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 } });
    t(s, [{ text: `${r}  |  `, options: { color: COL.blue, bold: true } }, { text: name, options: { color: COL.white, bold: true } }], { x: x + 0.15, y: y0, w: w - 0.2, h: 0.5, fontSize: 12.5, valign: "middle" });
    s.addShape(pres.shapes.RECTANGLE, { x, y: y0 + 0.5, w, h: 3.95, fill: { color: COL.white }, line: { color: COL.line, width: 1 } });
    items.forEach(([n, label, p], k) => {
      const y = y0 + 0.7 + k * 0.95;
      t(s, n, { x: x + 0.15, y, w: 0.6, h: 0.28, fontSize: 11, bold: true, color: COL.navy });
      t(s, `${p}쪽`, { x: x + w - 0.75, y, w: 0.6, h: 0.28, fontSize: 9.5, color: COL.faint, align: "right" });
      t(s, label, { x: x + 0.15, y: y + 0.3, w: w - 0.3, h: 0.32, fontSize: 11.5, color: COL.ink });
      if (k < items.length - 1) s.addShape(pres.shapes.LINE, { x: x + 0.15, y: y + 0.8, w: w - 0.3, h: 0, line: { color: COL.lineL, width: 0.5 } });
    });
  });
  t(s, "심사 기준 대응   문제 이해 및 정의 → Ⅰ   ·   방법론의 적절성 → Ⅱ   ·   실무적 시사점 → Ⅲ · Ⅳ   ·   독창성 → Ⅴ (+ 2-2 중도절단, 4-3 재평가)", { x: 0.68, y: 6.55, w: 12.0, h: 0.3, fontSize: 10, color: COL.mute });
}

function s3(pres) {
  const s = frame(pres, {
    num: "1-1", section: "문제 이해", title: "지연은 왜 늘었나", page: 3,
    msg: msg(["주별 지연율 3% → 26%   ·   ", { b: "2월 상승은 운송 정체, 3월 상승은 약속 기간 단축" }, "이 주원인"]),
    notes: "먼저 문제의 원인입니다. 1월 초 3%이던 지연율이 2월 말 26%까지 올랐습니다. 왼쪽 그래프에서 실제 소요일은 2월에 6일 늘었는데, 약속 기간은 오히려 6일 줄었습니다. 두 선이 만나는 지점에서 지연이 폭증합니다. 오른쪽은 반사실 분해입니다. 약속 기간과 운송 속도를 하나씩 1월 수준으로 되돌려 다시 계산하면, 2월은 운송 정체 기여가 2.8%p로 더 크고, 3월은 약속 단축 기여가 5.7%p로 더 큽니다. 판매자 인계 시간은 변하지 않았습니다. 그래서 대응의 중심은 판매자 독촉이 아니라 예정일 산정과 고객 기대 관리라는 결론이 나옵니다. 이 결론이 뒤의 약속일 재설계로 이어집니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 7.05, h: 3.85, title: "주별 약속 기간 vs 실제 소요일", note: "구매 주 기준 평균 (일)" });
  const weeks = ["1/1", "1/8", "1/15", "1/22", "1/29", "2/5", "2/12", "2/19", "2/26", "3/5", "3/12", "3/19", "3/26"];
  s.addChart(pres.charts.LINE, [
    { name: "약속 기간 (구매 → 예정일)", labels: weeks, values: [28.4, 27.2, 26.2, 26.5, 27.5, 27.7, 24.0, 23.4, 22.9, 23.3, 23.1, 21.8, 22.2] },
    { name: "실제 소요 (구매 → 수령)", labels: weeks, values: [13.7, 13.9, 13.9, 14.2, 15.6, 16.6, 16.1, 17.6, 19.1, 18.1, 16.8, 13.9, 14.3] },
  ], chartOpts({ x: 0.75, y: 2.5, w: 6.8, h: 3.15, chartColors: [COL.navy, COL.red], lineSize: 2.25, lineDataSymbolSize: 5, valAxisMinVal: 10, valAxisMaxVal: 30, valAxisMajorUnit: 5 }));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 3.75, y: 4.82, w: 1.75, h: 0.48, fill: { color: COL.white }, line: { color: COL.red, width: 1.25 }, rectRadius: 0.05 });
  t(s, "2/26 주\n지연율 26% (최고)", { x: 3.75, y: 4.82, w: 1.75, h: 0.48, fontSize: 9.5, bold: true, color: COL.red, align: "center", valign: "middle" });

  card(pres, s, { x: 7.85, y: 1.9, w: 4.86, h: 3.85, title: "반사실 분해", note: "2요인 Shapley · 지연율 %p" });
  s.addChart(pres.charts.BAR, [
    { name: "두 요인 모두 1월 수준이어도", labels: ["2월", "3월"], values: [9.8, 10.0] },
    { name: "운송 정체 기여", labels: ["2월", "3월"], values: [2.8, 3.2] },
    { name: "약속 단축 기여", labels: ["2월", "3월"], values: [1.5, 5.7] },
  ], chartOpts({ x: 7.95, y: 2.5, w: 4.66, h: 2.85, barDir: "col", barGrouping: "stacked", dataLabelFormatCode: "0.0", chartColors: [COL.gray, COL.navy, COL.red], showValue: true, dataLabelPosition: "ctr", dataLabelColor: COL.white, dataLabelFontSize: 10, dataLabelFontBold: true, valAxisMaxVal: 20, valAxisMajorUnit: 5, barGapWidthPct: 70, legendFontSize: 9 }));
  t(s, [{ text: "실제 지연율   ", options: { color: COL.mute } }, { text: "2월 14.1%  ·  3월 19.0%", options: { color: COL.navy, bold: true } }], { x: 8.05, y: 5.38, w: 4.5, h: 0.28, fontSize: 10, align: "center" });

  navyBox(pres, s, { x: 0.62, y: 5.9, w: 12.09, h: 0.95, label: "시사점", body: ["판매자 인계 시간은 3.5 → 3.1일로 변화 없고, 인계 시점에 이미 예정일을 넘긴 주문은 0.25%뿐.  →  ", { b: "대응의 중심은 판매자 독촉이 아니라 예정일 산정 기준과 고객 기대 관리" }, "  (Ⅴ 약속일 재설계로 연결)"] });
}

function s4(pres) {
  const s = frame(pres, {
    num: "1-2", section: "문제 이해", title: "의사결정 문제 정의", page: 4,
    msg: msg(["운영자는 매주 ", { b: "상위 K%만 점검" }, "할 수 있다   →   주 지표는 주별 순위 품질, 보조 지표는 확률 보정"]),
    notes: "예측 대상과 판단 기준을 정했습니다. 판단 시점은 두 개입니다. A는 결제 승인 직후로 주문, 상품, 판매자, 고객 정보와 예정일까지 씁니다. B는 물류 인계 직후로 인계 시각과 최근 경로 상태가 더해집니다. 실제 수령 시각은 라벨을 만들 때만 씁니다. 운영자는 인력 한도 때문에 매주 일부만 점검할 수 있으므로, 목표는 주어진 K에서 실제 지연을 최대한 많이 고르는 것입니다. 그래서 주별 순위 지표를 주 지표로, 예상 지연 건수를 위한 확률 보정을 보조 지표로 둡니다. 오른쪽 아래처럼 지연의 중앙값은 7일이라, 하루 이틀 경계 사례가 아닌 실질적인 약속 위반입니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 6.6, h: 4.95, title: "판단 시점과 쓸 수 있는 정보", note: "타임라인" });
  const y = 3.05, xs = [0.95, 2.35, 3.85, 5.3, 6.6];
  s.addShape(pres.shapes.LINE, { x: 0.95, y: y + 0.18, w: 5.85, h: 0, line: { color: COL.gray, width: 2 } });
  const nodes = [["구매", COL.gray], ["결제 승인", COL.navy], ["물류 인계", COL.navy], ["예정일", COL.red], ["수령", COL.gray]];
  nodes.forEach(([n, c], i) => {
    s.addShape(pres.shapes.OVAL, { x: xs[i] - 0.13, y: y + 0.05, w: 0.26, h: 0.26, fill: { color: c }, line: { color: COL.white, width: 1.5 } });
    t(s, n, { x: xs[i] - 0.6, y: y - 0.42, w: 1.2, h: 0.3, fontSize: 11, bold: true, color: c === COL.gray ? COL.sub : c, align: "center" });
  });
  circle(pres, s, xs[1] - 0.18, y + 0.45, "A");
  circle(pres, s, xs[2] - 0.18, y + 0.45, "B");
  t(s, [
    { text: "A  결제 승인 직후", options: { bold: true, color: COL.navy, breakLine: true } },
    { text: "주문 · 상품 · 판매자 지역 · 고객 지역 · 예정일 · 운임 · 공휴일", options: { color: COL.ink } },
  ], { x: 0.85, y: 4.0, w: 6.2, h: 0.6, fontSize: 11 });
  t(s, [
    { text: "B  물류 인계 직후", options: { bold: true, color: COL.navy, breakLine: true } },
    { text: "A + 인계 시각 + 최근 14일 확정 주문으로 계산한 경로 · 주(州) 상태", options: { color: COL.ink } },
  ], { x: 0.85, y: 4.7, w: 6.2, h: 0.6, fontSize: 11 });
  t(s, [
    { text: "수령 시각", options: { bold: true, color: COL.red, breakLine: true } },
    { text: "라벨 생성에만 사용, 어떤 시나리오에서도 피처로 쓰지 않음", options: { color: COL.ink } },
  ], { x: 0.85, y: 5.4, w: 6.2, h: 0.6, fontSize: 11 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.85, y: 6.15, w: 6.15, h: 0.5, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 }, rectRadius: 0.05 });
  t(s, "조치 여유 (지연 주문 기준, 판단 시점 → 예정일 중앙값)   A 23일  ·  B 20일", { x: 1.0, y: 6.15, w: 5.9, h: 0.5, fontSize: 11, bold: true, color: COL.navy, valign: "middle" });

  table(s, [
    ["요소", "정의"],
    ["의사결정자", "운영 담당자 (매일 · 매주 점검 대상 선정)"],
    ["제약", "점검 인력 한도 → 매주 상위 K%만 조치"],
    ["주 목표", "주별 ROC-AUC · PR-AUC · 상위 10% 정밀도"],
    ["보조 목표", "예상 지연 건수 · 고객 안내일 → 확률 보정(ECE)"],
    ["라벨", "수령 날짜 > 예정일 (날짜 기준 판정)"],
  ], { x: 7.4, y: 1.9, w: 5.31, colW: [1.25, 4.06], rowH: 0.36, size: 10.5 });

  card(pres, s, { x: 7.4, y: 4.2, w: 5.31, h: 2.65, title: "지연은 경계 사례가 아니다", note: "지연 주문 중 비율 (%)" });
  s.addChart(pres.charts.BAR, [{ name: "비율", labels: ["1일", "2~3일", "4~7일", "8~14일", "15~30일", "30일+"], values: [9.9, 13.8, 26.6, 24.1, 19.7, 5.9] }],
    chartOpts({ x: 7.5, y: 4.75, w: 5.1, h: 1.65, barDir: "col", chartColors: [COL.navy], showLegend: false, showValue: true, dataLabelPosition: "outEnd", valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 32, barGapWidthPct: 45, dataLabelFormatCode: "0.0" }));
  t(s, "지연 중앙값 7일 · 3/4 이상이 3일 초과  ·  시각 비교 시 지연율 +1.7%p 부풀림 → 날짜 비교", { x: 7.55, y: 6.42, w: 5.05, h: 0.35, fontSize: 9.5, color: COL.mute });
}

function s5(pres) {
  const s = frame(pres, {
    num: "1-3", section: "문제 이해", title: "숨은 함정: 라벨 확정 지연", page: 5,
    msg: msg(["배송 결과는 ", { b: "주문 후 2~4주 뒤에야 확정" }, "된다   →   미래 라벨을 쓰면 성능이 부풀고, 완료분만 쓰면 지연을 과소평가"]),
    notes: "이 과제의 숨은 함정입니다. 배송 결과는 2~4주 뒤에야 확정됩니다. 3월 1일에 모델을 만든다고 하면, 2월 말까지의 모든 결과를 쓰는 것은 그날 알 수 없는 미래 정보를 쓰는 것입니다. 실제로 우리 첫 버전이 그랬고, 성능이 부풀려졌습니다. 반대로 3월 1일까지 수령 완료된 주문만 쓰면 빨리 도착한 주문만 남아, 그 안의 지연율이 3.8%로 실제 9.8%의 절반도 안 됩니다. 그래서 분류 모델은 예정일이 이미 지난 주문만 학습합니다. 결과가 모두 확정돼 있고, 선택 기준인 예정일이 판단 시점에 알 수 있는 값이라 편향이 없습니다. 생존 모델은 한 걸음 더 나가서, 아직 배송 중인 주문도 '지금까지 안 왔다'는 정보로 학습합니다. 학습 표본이 2.2배가 됩니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 7.6, h: 4.95, title: "3월 1일 시점에 학습할 수 있는 데이터", note: "같은 날 같은 정보에서 네 가지 선택" });
  const rows = [
    ["모든 결과 사용 (첫 버전)", "2월 말까지 모든 주문의 결과", "미래 정보 누수 · 운영 불가", COL.red, null],
    ["수령 완료분만", "3/1 이전에 도착한 주문", "빠른 배송만 남음: 지연율 3.8% (실제 9.8%)", COL.red, null],
    ["예정일이 지난 주문 (분류 모델)", "5,619건 · 최신 주문 2/15", "결과 확정 + 선택 기준이 시점 정보 → 편향 없음", COL.navy, 5619],
    ["+ 배송 중 주문 중도절단 (생존 모델)", "12,129건 (배송 중 3,489건)", "‘12일째 미도착’ 자체가 정체 신호", COL.navy, 12129],
  ];
  rows.forEach(([name, data, verdict, c, n], i) => {
    const y = 2.6 + i * 1.03;
    circle(pres, s, 0.85, y + 0.05, i + 1, 0.36, c === COL.red ? COL.gray : COL.navy);
    t(s, name, { x: 1.35, y, w: 4.0, h: 0.3, fontSize: 12, bold: true, color: COL.ink });
    t(s, data, { x: 1.35, y: y + 0.32, w: 3.0, h: 0.28, fontSize: 10.5, color: COL.mute });
    t(s, verdict, { x: 1.35, y: y + 0.6, w: 6.6, h: 0.28, fontSize: 10.5, bold: true, color: c });
    if (n) {
      const bw = 3.4 * n / 12129;
      s.addShape(pres.shapes.RECTANGLE, { x: 4.6, y: y + 0.33, w: bw, h: 0.22, fill: { color: c === COL.navy ? (i === 3 ? COL.navy : COL.blue) : COL.gray }, line: { color: COL.white, width: 0 } });
    } else {
      t(s, "✕", { x: 7.6, y: y - 0.02, w: 0.4, h: 0.36, fontSize: 16, bold: true, color: COL.red, align: "center" });
    }
    if (i < 3) s.addShape(pres.shapes.LINE, { x: 0.85, y: y + 0.95, w: 7.15, h: 0, line: { color: COL.lineL, width: 0.5 } });
  });

  stat(pres, s, { x: 8.4, y: 1.9, w: 4.31, h: 1.35, big: "0.758  vs  0.753", small: "미래 라벨 상한 vs 운영 가능한 최종 모델 (B 주별 ROC-AUC)" });
  stat(pres, s, { x: 8.4, y: 3.4, w: 4.31, h: 1.35, big: "×2.2", small: "생존 모델의 학습 표본 (5,619 → 12,129건)" });
  navyBox(pres, s, { x: 8.4, y: 4.9, w: 4.31, h: 1.95, label: "원칙", body: "시점 T의 모델은 T에 알 수 있는 정보만 쓴다. 학습 라벨 · 실시간 피처 · 약속일 피드백 모두 같은 규칙.\n누수 검증 테스트 3종 + 미래 사건을 지워도 예측이 같은지 확인하는 불변성 테스트", size: 11 });
}

function s6(pres) {
  const s = frame(pres, {
    num: "2-1", section: "방법론", title: "검증 설계와 학습 방식", page: 6,
    msg: msg(["모델 · 설정 선택은 ", { b: "2월 롤링 CV로만" }, ", 3월은 최종 보고에만 사용   ·   실제 운영처럼 매주 재학습"]),
    notes: "검증 설계입니다. 1월은 실시간 피처를 쌓는 워밍업과 학습 기간이고, 2월을 주 단위 세 폴드로 나눠 모델과 하이퍼파라미터를 골랐습니다. 3월은 최종 보고에만 썼고, 선택에는 한 번도 쓰지 않았습니다. 3월 안에서도 매주 월요일 그날까지 확정된 정보로 다시 학습합니다. 아래 그래프는 학습 방식의 차이입니다. 3월 1일에 한 번만 학습하면 B 0.708, 매주 재학습하면 0.737, 생존 모델 앙상블까지 쓰면 0.753입니다. 미래 라벨을 쓰는 운영 불가능한 상한이 0.758이니, 운영 조건에서도 상한과의 차이를 0.005까지 좁혔습니다. 평가는 주마다 따로 계산해 평균합니다. 운영 의사결정이 이번 주 상위 K%이기 때문입니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 12.09, h: 1.75, title: "기간 설계", note: "2018년 구매일 기준" });
  const segs = [
    [0.85, 3.0, "1월  워밍업 · 학습", COL.gray, COL.ink],
    [3.9, 1.35, "CV 1  2/5~2/12", COL.blue, COL.navyD],
    [5.3, 1.35, "CV 2  2/12~2/19", COL.blue, COL.navyD],
    [6.7, 1.45, "CV 3  2/19~3/1", COL.blue, COL.navyD],
    [8.2, 4.3, "테스트 3/1~3/31  ·  매주 월요일 재학습 (4주)", COL.navy, COL.white],
  ];
  segs.forEach(([x, w, label, f, c]) => {
    s.addShape(pres.shapes.RECTANGLE, { x, y: 2.6, w, h: 0.5, fill: { color: f }, line: { color: COL.white, width: 1.5 } });
    t(s, label, { x, y: 2.6, w, h: 0.5, fontSize: 11, bold: true, color: c, align: "center", valign: "middle" });
  });
  t(s, "모델 · 하이퍼파라미터 · 피처 구성 선택", { x: 3.9, y: 3.17, w: 4.25, h: 0.3, fontSize: 10, color: COL.mute, align: "center" });
  t(s, "최종 보고만 (선택에 사용 안 함)", { x: 8.2, y: 3.17, w: 4.3, h: 0.3, fontSize: 10, color: COL.red, bold: true, align: "center" });

  card(pres, s, { x: 0.62, y: 3.8, w: 7.3, h: 3.05, title: "학습 방식별 3월 주별 ROC-AUC", note: "같은 데이터 · 같은 평가" });
  s.addChart(pres.charts.BAR, [
    { name: "A 승인 직후", labels: ["3/1에 한 번 학습", "매주 재학습", "앙상블 (최종)", "미래 라벨 (운영 불가)"], values: [0.687, 0.705, 0.723, 0.732] },
    { name: "B 인계 직후", labels: ["3/1에 한 번 학습", "매주 재학습", "앙상블 (최종)", "미래 라벨 (운영 불가)"], values: [0.708, 0.737, 0.753, 0.758] },
  ], chartOpts({ x: 0.72, y: 4.35, w: 7.1, h: 2.45, barDir: "col", chartColors: [COL.blue, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0.6, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", barGapWidthPct: 60 }));

  card(pres, s, { x: 8.1, y: 3.8, w: 4.61, h: 3.05, title: "평가 · 선택 기준" });
  const items = [
    ["주별 지표", "주 안에서 계산 후 평균 (운영 단위 = 이번 주 상위 K%)"],
    ["확률 보정", "ECE · 평균 예측 vs 실제 (인력 배치용)"],
    ["교체 규칙", "결과 전에 선언: 3개 폴드 모두 개선 + 평균 로그 손실 개선일 때만 교체"],
  ];
  items.forEach(([h, b], i) => {
    const y = 4.48 + i * 0.75;
    circle(pres, s, 8.3, y, i + 1, 0.32);
    t(s, h, { x: 8.75, y: y - 0.02, w: 3.8, h: 0.27, fontSize: 11.5, bold: true, color: COL.navy });
    t(s, b, { x: 8.75, y: y + 0.26, w: 3.8, h: 0.45, fontSize: 10, color: COL.ink });
  });
}

function s7(pres) {
  const s = frame(pres, {
    num: "2-2", section: "방법론", title: "생존분석: 배송 중 주문까지 학습", page: 7,
    msg: msg([{ b: "배송 중 주문을 중도절단으로 학습" }, "   →   성능 향상은 모델 종류가 아니라 이 표본에서 나왔다 (AUC +0.04~0.05)"]),
    notes: "방법론의 핵심입니다. 분류 모델은 결과가 확정된 주문만 학습할 수 있습니다. 생존 모델은 배송 소요시간을 예측하는데, 아직 배송 중인 주문은 '소요시간이 지금까지 경과한 시간보다 길다'는 구간 정보로 씁니다. 이것이 중도절단입니다. XGBoost의 AFT 손실로 로그 소요시간의 정규분포를 학습하고, 예정일까지 남은 시간 τ보다 오래 걸릴 확률이 곧 지연 확률입니다. 오른쪽 표가 이 방법의 근거입니다. 모델, 피처, 설정은 그대로 두고 학습 표본만 바꿨습니다. 중도절단을 쓰면 AUC가 0.04~0.05 높고, 평균 예측도 실제 지연율 0.19와 맞습니다. 수령 완료분만 쓰면 빠른 배송만 배워 예측이 실제의 절반으로 떨어집니다. 같은 모델에서 τ에 k일을 더하면 재학습 없이 k일 이상 지연 확률을, 분포에서 80% 안내일도 얻습니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 5.9, h: 4.95, title: "중도절단이란", note: "3월 1일 시점" });
  const lx = 0.95;
  t(s, "판단 시점", { x: lx - 0.1, y: 2.55, w: 1.2, h: 0.25, fontSize: 9.5, color: COL.mute });
  t(s, "3/1 (학습 시점)", { x: 4.25, y: 2.55, w: 1.6, h: 0.25, fontSize: 9.5, color: COL.mute });
  s.addShape(pres.shapes.LINE, { x: 4.6, y: 2.8, w: 0, h: 1.75, line: { color: COL.gray, width: 1, dashType: "dash" } });
  s.addShape(pres.shapes.RECTANGLE, { x: lx, y: 2.95, w: 2.9, h: 0.32, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 } });
  s.addShape(pres.shapes.OVAL, { x: lx + 2.8, y: 2.92, w: 0.38, h: 0.38, fill: { color: COL.white }, line: { color: COL.navy, width: 2 } });
  t(s, "수령 완료: 소요 d를 정확히 앎  →  구간 [d, d]", { x: lx, y: 3.32, w: 5.3, h: 0.28, fontSize: 10.5, color: COL.ink });
  s.addShape(pres.shapes.RECTANGLE, { x: lx, y: 3.8, w: 3.65, h: 0.32, fill: { color: COL.blue }, line: { color: COL.blue, width: 0 } });
  s.addShape(pres.shapes.LINE, { x: lx + 3.65, y: 3.96, w: 1.3, h: 0, line: { color: COL.blue, width: 2, dashType: "dash", endArrowType: "triangle" } });
  t(s, "배송 중: 소요 > 경과 시간  →  구간 [경과, ∞)", { x: lx, y: 4.17, w: 5.3, h: 0.28, fontSize: 10.5, color: COL.ink });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.85, y: 4.7, w: 5.45, h: 0.95, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 }, rectRadius: 0.05 });
  t(s, [
    { text: "ln(소요시간) ~ N(μ(x), σ)    XGBoost AFT", options: { breakLine: true } },
    { text: "P(지연) = 1 − Φ( (ln τ − μ) / σ ),   τ = 판단 시점 → 예정일 다음날 0시", options: {} },
  ], { x: 1.0, y: 4.75, w: 5.2, h: 0.85, fontSize: 11, bold: true, color: COL.navy, valign: "middle", lineSpacingMultiple: 1.2 });
  t(s, [
    { text: "τ + k일  →  재학습 없이 P(k일 이상 지연)", options: { bullet: true, breakLine: true } },
    { text: "소요 분포  →  80% 안내일, 배송 중 재평가 S(τ)/S(e), 약속일 산정", options: { bullet: true } },
  ], { x: 0.9, y: 5.8, w: 5.45, h: 0.85, fontSize: 10.5, color: COL.ink, paraSpaceAfter: 4 });

  card(pres, s, { x: 6.7, y: 1.9, w: 6.01, h: 3.3, title: "학습 표본만 바꾼 비교", note: "모델 · 피처 · 설정 동일, 3월" });
  table(s, [
    ["생존 모델 학습 표본", "A AUC", "A ECE", "B AUC", "B ECE", "평균 예측"],
    ["배송 중 주문 중도절단 (채택)", "0.715", "0.019", "0.747", "0.025", "0.19 / 0.18"],
    ["예정일 지난 주문만", "0.670", "0.041", "0.708", "0.052", "0.16 / 0.14"],
    ["수령 완료 주문만", "0.683", "0.068", "0.723", "0.084", "0.12 / 0.11"],
  ], { x: 6.88, y: 2.55, w: 5.65, colW: [2.05, 0.68, 0.68, 0.68, 0.68, 0.88], rowH: 0.4, size: 10, hl: [1] });
  t(s, "평균 예측: A / B, 3월 실제 지연율 0.19", { x: 6.9, y: 4.25, w: 5.6, h: 0.25, fontSize: 9.5, color: COL.mute });
  t(s, "수령 완료분만 쓰면 빠른 배송만 배워 예측이 실제의 절반 수준", { x: 6.9, y: 4.6, w: 5.6, h: 0.3, fontSize: 10.5, bold: true, color: COL.red });
  stat(pres, s, { x: 6.7, y: 5.35, w: 2.9, h: 1.5, big: "+0.04~0.05", small: "같은 모델에서 표본만 바꿨을 때 AUC 차이" });
  stat(pres, s, { x: 9.8, y: 5.35, w: 2.91, h: 1.5, big: "0.019", small: "A 생존 모델 ECE (예측 확률 ≈ 실제 비율)" });
}

function s8(pres) {
  const s = frame(pres, {
    num: "2-3", section: "방법론", title: "모델 비교", page: 8,
    msg: msg(["LightGBM + 생존 앙상블이 ", { b: "두 시점 모두 최고" }, "   ·   점수는 앙상블, 확률은 생존 모델 (ECE 0.019~0.025)"]),
    notes: "비교 모델입니다. 경로별 과거 지연율 규칙, 로지스틱 회귀, 랜덤 포레스트, LightGBM, 생존 모델, 그리고 LightGBM과 생존 모델의 순위 가중 평균 앙상블입니다. 3월 매주 재학습 기준으로 앙상블이 A 0.723, B 0.753으로 가장 높고, 롤링 CV에서도 가장 높아서 선택했습니다. 표는 B 시점입니다. 상위 10% 정밀도 51.5%, 무작위 대비 2.8배입니다. 선택하지 않은 이유도 적었습니다. 랜덤 포레스트는 순위는 비슷하지만 확률이 크게 부풀고, 로지스틱 회귀는 정체기에 실시간 피처가 학습 범위를 벗어나자 선형 외삽으로 무너졌습니다. 확률이 필요한 곳, 즉 예상 지연 건수와 안내일에는 보정이 가장 좋은 생존 모델 확률을 씁니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 6.1, h: 3.6, title: "3월 주별 ROC-AUC", note: "매주 재학습" });
  const labels = ["경로 규칙", "로지스틱", "랜덤포레스트", "LightGBM", "생존 (AFT)", "앙상블"];
  s.addChart(pres.charts.BAR, [
    { name: "A 승인 직후", labels, values: [0.643, 0.677, 0.690, 0.705, 0.715, 0.723] },
    { name: "B 인계 직후", labels, values: [0.643, 0.620, 0.725, 0.737, 0.747, 0.753] },
  ], chartOpts({ x: 0.72, y: 2.45, w: 5.9, h: 2.98, barDir: "col", chartColors: [COL.blue, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: ".000", dataLabelFontSize: 8, valAxisMinVal: 0.55, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", barGapWidthPct: 50, catAxisLabelFontSize: 9 }));

  card(pres, s, { x: 6.9, y: 1.9, w: 5.81, h: 3.6, title: "B 인계 직후 상세", note: "3월 · 앙상블 가중 LightGBM 0.4" });
  table(s, [
    ["모델", "CV PR-AUC", "주별 PR-AUC", "상위10% 정밀도", "Lift", "ECE"],
    ["경로 지연율 규칙", "0.217", "0.286", "0.348", "1.86", "0.111"],
    ["로지스틱 회귀", "0.237", "0.279", "0.318", "1.78", "0.324"],
    ["랜덤 포레스트", "0.265", "0.395", "0.474", "2.53", "0.301"],
    ["LightGBM", "0.302", "0.416", "0.494", "2.64", "0.062"],
    ["생존분석 (AFT)", "0.344", "0.442", "0.506", "2.73", "0.025"],
    ["앙상블 (최종)", "0.359", "0.444", "0.515", "2.80", "–"],
  ], { x: 7.05, y: 2.52, w: 5.5, colW: [1.5, 0.85, 0.9, 1.05, 0.55, 0.65], rowH: 0.37, size: 10, hl: [6] });

  const why = [
    ["랜덤 포레스트", "순위는 비슷하지만 확률이 크게 부풂 (B ECE 0.30)"],
    ["로지스틱 회귀", "정체기에 실시간 피처가 학습 범위를 벗어나자 선형 외삽으로 붕괴"],
    ["LightGBM 조기 종료", "검증 구간이 정체기라 20~37회에서 멈춤 → 반복 수를 CV로 고정"],
  ];
  why.forEach(([h, b], i) => {
    const x = 0.62 + i * 4.09;
    card(pres, s, { x, y: 5.65, w: 3.91, h: 1.2, fill: COL.fillL });
    t(s, [{ text: "선택 안 함  ", options: { color: COL.red, bold: true } }, { text: h, options: { color: COL.navy, bold: true } }], { x: x + 0.2, y: 5.75, w: 3.6, h: 0.3, fontSize: 11 });
    t(s, b, { x: x + 0.2, y: 6.08, w: 3.55, h: 0.7, fontSize: 10.5, color: COL.ink });
  });
}

function s9(pres) {
  const s = frame(pres, {
    num: "2-4", section: "방법론", title: "통계적 신뢰성과 선택 규칙", page: 9,
    msg: msg(["앙상블의 우위는 ", { b: "부트스트랩 · 8주 롤링 · 시드" }, " 모두에서 확인   ·   설정은 사전에 정한 규칙으로만 교체"]),
    notes: "결과가 우연이 아닌지 세 가지로 확인했습니다. 같은 날 주문은 운송 상황을 공유하므로 주문이 아니라 날짜를 복원 추출하는 블록 부트스트랩을 1,000회 했고, 앙상블이 LightGBM보다 B에서 0.015 높으며 신뢰구간이 0을 포함하지 않습니다. 평온기, 정체기, 회복기를 포함한 8주 모두에서 앙상블이 LightGBM과 규칙보다 높았고, 시드 변동은 모델 간 차이의 10분의 1입니다. 가운데 표는 라벨 정의 민감도입니다. 1일 지연으로 학습한 점수가 7일 이상 심각한 지연일수록 더 잘 구분합니다. 오른쪽은 선택 규칙입니다. 결과를 보기 전에 '3개 폴드 모두 개선될 때만 교체'라는 규칙을 정했고, 이 규칙으로 채택과 기각을 기록했습니다. 교체 후 같은 탐색을 다시 돌렸을 때 규칙을 통과하는 설정이 0개여서 수렴을 확인했습니다.",
  });
  stat(pres, s, { x: 0.62, y: 1.9, w: 3.6, h: 1.55, big: "+0.015", small: "앙상블 − LightGBM, B ROC-AUC\n95% CI [0.008, 0.023] · 일 단위 블록 부트스트랩" });
  stat(pres, s, { x: 0.62, y: 3.6, w: 3.6, h: 1.55, big: "8 / 8주", small: "앙상블 > LightGBM, 앙상블 > 규칙\n2/5~3/31 평온 · 정체 · 회복기 모두" });
  stat(pres, s, { x: 0.62, y: 5.3, w: 3.6, h: 1.55, big: "±0.001", small: "앙상블 시드 5개 표준편차 (LightGBM ±0.002)\n모델 간 차이(0.015~0.02)의 약 1/10" });

  card(pres, s, { x: 4.4, y: 1.9, w: 4.15, h: 4.95, title: "라벨 정의 민감도", note: "3월 · 앙상블" });
  table(s, [
    ["라벨 (양성 비율)", "A AUC", "B AUC", "B ECE"],
    ["1일 이상 (19.0%)", "0.723", "0.753", "0.025"],
    ["3일 이상 (15.6%)", "0.736", "0.761", "0.018"],
    ["7일 이상 (10.5%)", "0.764", "0.782", "0.019"],
  ], { x: 4.58, y: 2.55, w: 3.8, colW: [1.55, 0.75, 0.75, 0.75], rowH: 0.42, size: 10.5, hl: [3] });
  t(s, [
    { text: "1일 기준으로 학습한 점수가 ", options: {} },
    { text: "심각한 지연일수록 더 잘 구분", options: { bold: true, color: COL.navy } },
    { text: " → 고위험 목록이 고객 피해가 큰 주문을 먼저 잡는다", options: {} },
  ], { x: 4.6, y: 4.4, w: 3.8, h: 0.8, fontSize: 10.5, color: COL.ink });
  t(s, "생존 모델은 임계값만 옮겨 재학습 없이 각 정의의 보정된 확률 (ECE ≤ 0.025)", { x: 4.6, y: 5.3, w: 3.8, h: 0.7, fontSize: 10.5, color: COL.mute });

  card(pres, s, { x: 8.73, y: 1.9, w: 3.98, h: 4.95, title: "사전 선언 규칙과 판정" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.9, y: 2.55, w: 3.64, h: 0.85, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 }, rectRadius: 0.05 });
  t(s, "3개 폴드 모두 PR-AUC 우위 + 평균 로그 손실 개선일 때만 교체", { x: 9.02, y: 2.55, w: 3.4, h: 0.85, fontSize: 10.5, bold: true, color: COL.navy, valign: "middle" });
  t(s, [
    { text: "채택", options: { bold: true, color: COL.navy, breakLine: true } },
    { text: "생존 단조 제약 (A) · 앙상블 가중 B 0.4 · 하이퍼파라미터 3건", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 5 } },
    { text: "기각", options: { bold: true, color: COL.red, breakLine: true } },
    { text: "NGBoost 주문별 σ (B CV AUC 0.722 → 0.697) · LightGBM 단조 제약 · 생존 단조 제약 (B)", options: {} },
  ], { x: 8.92, y: 3.55, w: 3.65, h: 2.2, fontSize: 10.5, color: COL.ink });
  t(s, "교체 후 재탐색: 규칙 통과 설정 0개 → 수렴", { x: 8.92, y: 6.15, w: 3.65, h: 0.5, fontSize: 10.5, bold: true, color: COL.navy });
}

function s10(pres) {
  const s = frame(pres, {
    num: "3-1", section: "지연 요인", title: "위험을 만드는 조건", page: 10,
    msg: msg(["위험은 ", { b: "판매자–고객 거리" }, "와 ", { b: "고객 주의 최근 운송 정체" }, "가 만든다   ·   약속 기간은 거리는 반영하지만 정체는 못 한다"]),
    notes: "지연 요인입니다. 왼쪽은 SHAP 중요도 상위 6개입니다. 승인 직후에는 고객 주, 판매자와 고객 사이 거리, 약속 기간이 가장 중요합니다. 인계 직후에는 실시간 피처가 상위를 차지합니다. 고객 주의 최근 지연율, 그리고 인계 시점에 남은 일수에서 최근 운송일수를 뺀 여유가 핵심 신호입니다. 오른쪽은 조건별 지연율입니다. 남동부에서 북동부로 가는 경로는 21.7%, 같은 주 안 배송은 6.1%입니다. 판매자가 7일 넘게 인계하지 않으면 25.6%입니다. 정리하면 거리와 지역은 구매 시점에 알 수 있으니 약속일에 반영하고, 정체는 실시간 피처와 배송 중 재평가로 추적하고, 인계 지연은 경보로 잡습니다.",
  });
  card(pres, s, { x: 0.62, y: 1.9, w: 5.8, h: 3.75, title: "SHAP 중요도 상위 6", note: "설명용 모델 (평가 모델과 분리)" });
  table(s, [
    ["순위", "A 승인 직후", "B 인계 직후"],
    ["1", "고객 주", "고객 주 최근 지연율 (실시간)"],
    ["2", "판매자–고객 거리", "남은 일수 − 최근 운송일수 (여유)"],
    ["3", "약속 배송 기간", "전국 최근 지연율 (실시간)"],
    ["4", "예정 기간 내 공휴일 수", "고객 주 최근 총 소요일"],
    ["5", "약속 영업일 수", "약속 영업일 수"],
    ["6", "운임", "거리"],
  ], { x: 0.8, y: 2.55, w: 5.45, colW: [0.6, 2.0, 2.85], rowH: 0.42, size: 10.5, first: "center" });

  card(pres, s, { x: 6.6, y: 1.9, w: 6.11, h: 3.75, title: "조건별 지연율", note: "전체 기간 · %" });
  s.addChart(pres.charts.BAR, [
    { name: "높은 구간", labels: ["경로\nSE→NE vs 같은 주", "거리\n2,000km+ vs 같은 주", "판매자 인계\n7일+ vs 1일 이내", "약속 기간\n15~28일 vs 14일 이하"], values: [21.7, 20.9, 25.6, 15.5] },
    { name: "낮은 구간", labels: ["경로\nSE→NE vs 같은 주", "거리\n2,000km+ vs 같은 주", "판매자 인계\n7일+ vs 1일 이내", "약속 기간\n15~28일 vs 14일 이하"], values: [6.1, 6.1, 10.1, 4.3] },
  ], chartOpts({ x: 6.7, y: 2.45, w: 5.9, h: 3.12, barDir: "col", chartColors: [COL.red, COL.gray], showValue: true, dataLabelPosition: "outEnd", valAxisMaxVal: 30, valAxisMajorUnit: 10, barGapWidthPct: 55, catAxisLabelFontSize: 9 }));

  navyBox(pres, s, { x: 0.62, y: 5.8, w: 12.09, h: 1.05, label: "요인 → 대응 연결", body: ["거리 · 지역은 구매 시점에 알 수 있다 → ", { b: "약속일 산정에 반영 (Ⅴ)" }, "     정체는 실시간 피처 · ", { b: "배송 중 재평가로 추적 (4-3)" }, "     판매자 인계 지연은 ", { b: "승인 후 5일 경보 (4-2)" }] });
}

module.exports = { cover, toc, s3, s4, s5, s6, s7, s8, s9, s10 };
