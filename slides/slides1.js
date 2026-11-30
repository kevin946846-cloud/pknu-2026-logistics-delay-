const { COL, FONT, G, cols, rows, box, t, frame, msg, card, circle, tag, navyBox, stat, table, chartOpts, promisePanel, coverTrend } = require("./lib");

function cover(pres) {
  const s = pres.addSlide();
  s.background = { color: COL.white };
  const x = 0.85, w = 6.7;
  t(s, "2026 PKNU AI 경진대회 물류 트랙", { x, y: 1.6, w, h: 0.35, fontSize: 13, color: COL.link });
  t(s, "배송 지연 예측과\n약속일 재설계", { x, y: 2.1, w, h: 1.6, fontSize: 38, bold: true, color: COL.navy, lineSpacingMultiple: 1.05 });
  t(s, "주문·배송 데이터로 지연 위험이 큰 주문을 미리 찾고,\n지킬 수 있는 배송 예정일을 다시 정하는 방법", { x, y: 3.95, w: 6.3, h: 0.8, fontSize: 15, color: COL.sub, lineSpacingMultiple: 1.2 });
  s.addShape(pres.shapes.LINE, { x, y: 5.05, w: 6.2, h: 0, line: { color: COL.line, width: 1 } });
  t(s, "분석 데이터   Olist 2018년 1~3월 배송 완료 주문 20,627건", { x, y: 5.25, w, h: 0.32, fontSize: 12.5, bold: true, color: COL.ink });
  s.addShape(pres.shapes.LINE, { x: 7.45, y: 1.55, w: 0, h: 4.4, line: { color: COL.lineL, width: 1 } });
  coverTrend(pres, s);
}

function toc(pres) {
  const s = frame(pres, {
    num: "목차", section: "배송 지연 예측과 약속일 재설계", title: "구성", page: 2,
    msg: msg(["문제 정의에서 출발해 예측 모델, 지연 요인, 대응 방안, ", { b: "약속일 재설계" }, "까지 차례로 다룹니다"]),
    notes: "목차입니다. 문제 이해, 방법론, 지연 요인, 사전 대응, 약속일 재설계, 결론 순서로 진행합니다.",
  });
  const groups = [
    ["Ⅰ", "문제 이해", [["1-1", "지연이 늘어난 이유", 3], ["1-2", "예측 문제 정의", 4], ["1-3", "라벨 확정 지연", 5]]],
    ["Ⅱ", "방법론", [["2-1", "검증 설계", 6], ["2-2", "중도절단 생존분석", 7], ["2-3", "모델 비교", 8], ["2-4", "결과의 신뢰성", 9]]],
    ["Ⅲ", "지연 요인", [["3-1", "지연을 만드는 조건", 10], ["3-2", "오류 분석", 11]]],
    ["Ⅳ", "사전 대응", [["4-1", "점검 비율별 효과", 12], ["4-2", "단계별 대응 방안", 13], ["4-3", "재평가와 모니터링", 14], ["4-4", "운영 도구", 15]]],
    ["Ⅴ", "약속일 재설계", [["5-1", "PromiseEngine", 16], ["5-2", "약속 연장의 손익", 17], ["5-3", "채택 및 기각 기록", 18]]],
    ["Ⅵ", "결론", [["6-1", "결론 및 한계", 19]]],
  ];
  const cs = cols([1, 1, 1, 1, 1, 1], G.x0, G.x1, 0.15);
  const top = 2.0, headH = 0.5, bodyH = 4.55, itemH = 1.0;
  groups.forEach(([r, name, items], i) => {
    const { x, w } = cs[i];
    s.addShape(pres.shapes.RECTANGLE, { x, y: top, w, h: headH, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 } });
    t(s, [{ text: `${r}   `, options: { color: COL.blue, bold: true } }, { text: name, options: { color: COL.white, bold: true } }], { x: x + 0.15, y: top, w: w - 0.3, h: headH, fontSize: 12.5, valign: "middle" });
    s.addShape(pres.shapes.RECTANGLE, { x, y: top + headH, w, h: bodyH, fill: { color: COL.white }, line: { color: COL.line, width: 1 } });
    items.forEach(([n, label, p], k) => {
      const y = top + headH + 0.22 + k * itemH;
      t(s, n, { x: x + 0.15, y, w: 0.6, h: 0.26, fontSize: 11, bold: true, color: COL.navy });
      t(s, `${p}쪽`, { x: x + w - 0.75, y, w: 0.6, h: 0.26, fontSize: 9.5, color: COL.faint, align: "right" });
      t(s, label, { x: x + 0.15, y: y + 0.3, w: w - 0.3, h: 0.3, fontSize: 11.5, color: COL.ink });
      if (k < items.length - 1) s.addShape(pres.shapes.LINE, { x: x + 0.15, y: y + 0.8, w: w - 0.3, h: 0, line: { color: COL.lineL, width: 0.5 } });
    });
  });
}

function s3(pres) {
  const s = frame(pres, {
    num: "1-1", section: "문제 이해", title: "지연이 늘어난 이유", page: 3,
    msg: msg(["지연율은 1월 초 3%에서 2월 말 26%까지 올랐고, 3월 상승분은 ", { b: "약속 기간 단축" }, "의 영향이 더 컸습니다"]),
    notes: "먼저 문제의 원인입니다. 1월 초 3%이던 지연율이 2월 말 26%까지 올랐습니다. 왼쪽 그래프를 보면 실제 소요일은 2월에 늘었는데, 약속 기간은 오히려 6일 가까이 줄었습니다. 두 선이 가까워지는 2월 말에 지연이 가장 많았습니다. 오른쪽은 약속 기간과 운송 속도를 하나씩 1월 수준으로 되돌려 다시 계산한 결과입니다. 2월에는 운송 정체의 기여가 2.8%p로 더 컸고, 3월에는 약속 단축의 기여가 5.7%p로 더 컸습니다. 판매자 인계 시간은 거의 변하지 않았기 때문에, 판매자를 독촉하기보다 예정일을 정하는 기준을 바꾸는 쪽이 효과가 크다고 판단했습니다. 이 판단이 뒤의 약속일 재설계로 이어집니다.",
  });
  const [r1, r2] = rows([3.9, 0.95]);
  const [c1, c2] = cols([7.1, 4.99]);
  const a = card(pres, s, box(c1, r1), { title: "주별 약속 기간과 실제 소요일", note: "구매 주 기준 평균, 일" });
  const weeks = ["1/1", "1/8", "1/15", "1/22", "1/29", "2/5", "2/12", "2/19", "2/26", "3/5", "3/12", "3/19", "3/26"];
  s.addChart(pres.charts.LINE, [
    { name: "약속 기간 (구매일부터 예정일까지)", labels: weeks, values: [28.4, 27.2, 26.2, 26.5, 27.5, 27.7, 24.0, 23.4, 22.9, 23.3, 23.1, 21.8, 22.2] },
    { name: "실제 소요 (구매일부터 수령까지)", labels: weeks, values: [13.7, 13.9, 13.9, 14.2, 15.6, 16.6, 16.1, 17.6, 19.1, 18.1, 16.8, 13.9, 14.3] },
  ], chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h, chartColors: [COL.navy, COL.red], lineSize: 2.25, lineDataSymbolSize: 5, valAxisMinVal: 10, valAxisMaxVal: 30, valAxisMajorUnit: 5 }));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: a.x + 3.15, y: a.y + 2.2, w: 1.6, h: 0.46, fill: { color: COL.white }, line: { color: COL.red, width: 1 }, rectRadius: 0.05 });
  t(s, "2/26 주\n지연율 26% (최고)", { x: a.x + 3.15, y: a.y + 2.2, w: 1.6, h: 0.46, fontSize: 9.5, bold: true, color: COL.red, align: "center", valign: "middle" });

  const b = card(pres, s, box(c2, r1), { title: "지연율 상승 분해", note: "2요인 Shapley, %p" });
  s.addChart(pres.charts.BAR, [
    { name: "두 요인이 1월 수준이었다면", labels: ["2월", "3월"], values: [9.8, 10.0] },
    { name: "운송 정체 기여", labels: ["2월", "3월"], values: [2.8, 3.2] },
    { name: "약속 단축 기여", labels: ["2월", "3월"], values: [1.5, 5.7] },
  ], chartOpts({ x: b.x, y: b.y, w: b.w, h: b.h - 0.35, barDir: "col", barGrouping: "stacked", dataLabelFormatCode: "0.0", chartColors: [COL.gray, COL.navy, COL.red], showValue: true, dataLabelPosition: "ctr", dataLabelColor: COL.white, dataLabelFontSize: 10, dataLabelFontBold: true, valAxisMaxVal: 20, valAxisMajorUnit: 5, barGapWidthPct: 70, legendFontSize: 9 }));
  t(s, [{ text: "실제 지연율   ", options: { color: COL.mute } }, { text: "2월 14.1%,  3월 19.0%", options: { color: COL.navy, bold: true } }], { x: b.x, y: b.y + b.h - 0.28, w: b.w, h: 0.28, fontSize: 10, align: "center" });

  navyBox(pres, s, box({ x: G.x0, w: G.x1 - G.x0 }, r2), { label: "해석", body: ["판매자 인계 시간은 3.5일에서 3.1일로 거의 변하지 않았고, 인계 시점에 이미 예정일을 넘긴 주문은 0.25%뿐입니다. ", { b: "판매자 독촉보다 예정일을 정하는 기준과 고객 안내를 바꾸는 편이 효과가 큽니다." }] });
}

function s4(pres) {
  const s = frame(pres, {
    num: "1-2", section: "문제 이해", title: "예측 문제 정의", page: 4,
    msg: msg(["운영자는 매주 일부 주문만 점검할 수 있으므로, ", { b: "위험 순위를 얼마나 잘 매기는지" }, "를 주 지표로 삼았습니다"]),
    notes: "예측 대상과 판단 기준입니다. 판단 시점은 두 개입니다. A는 결제 승인 직후로 주문, 상품, 판매자, 고객 정보와 예정일을 씁니다. B는 물류 인계 직후로 인계 시각과 최근 경로 상태가 더해집니다. 실제 수령 시각은 라벨을 만들 때만 씁니다. 운영자는 인력 한도 때문에 매주 일부만 점검할 수 있으므로, 정해진 비율 안에서 실제 지연을 최대한 많이 고르는 것이 목표입니다. 그래서 주별 순위 지표를 주 지표로, 확률 보정을 보조 지표로 두었습니다. 오른쪽 아래처럼 지연의 중앙값은 7일이어서 하루 이틀 차이의 경계 사례가 아니라 실제 약속 위반입니다.",
  });
  const [c1, c2] = cols([6.4, 5.69]);
  const a = card(pres, s, box(c1, { y: G.y0, h: G.y1 - G.y0 }), { title: "판단 시점별로 쓸 수 있는 정보" });
  const ly = a.y + 0.55, xs = [0, 0.24, 0.48, 0.72, 0.96].map(f => a.x + 0.15 + f * (a.w - 0.3));
  s.addShape(pres.shapes.LINE, { x: xs[0], y: ly, w: xs[4] - xs[0], h: 0, line: { color: COL.gray, width: 2 } });
  [["구매", COL.gray], ["결제 승인", COL.navy], ["물류 인계", COL.navy], ["예정일", COL.red], ["수령", COL.gray]].forEach(([n, c], i) => {
    s.addShape(pres.shapes.OVAL, { x: xs[i] - 0.12, y: ly - 0.12, w: 0.24, h: 0.24, fill: { color: c }, line: { color: COL.white, width: 1.5 } });
    t(s, n, { x: xs[i] - 0.6, y: ly - 0.48, w: 1.2, h: 0.28, fontSize: 11, bold: true, color: c === COL.gray ? COL.sub : c, align: "center" });
  });
  circle(pres, s, xs[1] - 0.16, ly + 0.25, "A", 0.32);
  circle(pres, s, xs[2] - 0.16, ly + 0.25, "B", 0.32);
  const items = [
    ["A  결제 승인 직후", "주문과 상품 정보, 판매자와 고객 지역, 예정일, 운임, 공휴일", COL.navy],
    ["B  물류 인계 직후", "A의 정보에 인계 시각과 최근 14일 동안 확정된 같은 경로 주문의 실적을 더함", COL.navy],
    ["수령 시각", "라벨을 만들 때만 사용하고, 어떤 경우에도 피처로 쓰지 않음", COL.red],
  ];
  items.forEach(([h, b, c], i) => {
    const y = a.y + 1.35 + i * 0.78;
    t(s, h, { x: a.x, y, w: a.w, h: 0.28, fontSize: 11.5, bold: true, color: c });
    t(s, b, { x: a.x, y: y + 0.3, w: a.w, h: 0.42, fontSize: 10.5, color: COL.ink });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: a.x, y: a.y + a.h - 0.5, w: a.w, h: 0.5, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 }, rectRadius: 0.05 });
  t(s, "지연 주문의 조치 여유 (판단 시점부터 예정일까지 중앙값)   A 23일,  B 20일", { x: a.x + 0.15, y: a.y + a.h - 0.5, w: a.w - 0.3, h: 0.5, fontSize: 10.5, bold: true, color: COL.navy, valign: "middle" });

  const [rt, rb] = rows([2.1, 2.63]);
  const tb = card(pres, s, box(c2, rt), { title: "문제 정의" });
  table(s, [
    ["요소", "정의"],
    ["사용자", "운영 담당자 (매일, 매주 점검 대상 선정)"],
    ["제약", "점검 인력 한도로 매주 상위 K%만 조치"],
    ["주 지표", "주별 ROC-AUC, PR-AUC, 상위 10% 정밀도"],
    ["보조 지표", "예상 지연 건수와 안내일을 위한 확률 보정"],
  ], { x: tb.x, y: tb.y, w: tb.w, colR: [1.1, 3.9], rowH: 0.29, size: 10, left: [1] });
  const hb = card(pres, s, box(c2, rb), { title: "지연 일수 분포", note: "지연 주문 기준, %" });
  s.addChart(pres.charts.BAR, [{ name: "비율", labels: ["1일", "2~3일", "4~7일", "8~14일", "15~30일", "30일+"], values: [9.9, 13.8, 26.6, 24.1, 19.7, 5.9] }],
    chartOpts({ x: hb.x, y: hb.y, w: hb.w, h: hb.h - 0.38, barDir: "col", chartColors: [COL.navy], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 32, barGapWidthPct: 45 }));
  t(s, "지연 중앙값은 7일이고 4일 이상 늦은 주문이 76%입니다. 라벨은 날짜 기준으로 판정했습니다.", { x: hb.x, y: hb.y + hb.h - 0.34, w: hb.w, h: 0.34, fontSize: 9.5, color: COL.mute });
}

function s5(pres) {
  const s = frame(pres, {
    num: "1-3", section: "문제 이해", title: "라벨 확정 지연", page: 5,
    msg: msg(["배송 결과는 주문 후 2~4주가 지나야 확정되므로, ", { b: "학습 데이터를 고르는 방식" }, "에 따라 결과가 크게 달라집니다"]),
    notes: "이 과제에서 가장 조심해야 할 부분입니다. 배송 결과는 2~4주 뒤에야 확정됩니다. 3월 1일에 모델을 만든다고 할 때, 2월 말까지의 모든 결과를 쓰면 그날은 알 수 없는 미래 정보를 쓰게 됩니다. 반대로 3월 1일까지 수령이 끝난 주문만 쓰면 빨리 도착한 주문만 남아서 지연율이 3.8%로, 실제 9.8%의 절반도 안 됩니다. 그래서 분류 모델은 예정일이 이미 지난 주문만 학습합니다. 결과가 모두 확정돼 있고, 고르는 기준인 예정일이 판단 시점에 알 수 있는 값이라 편향이 없습니다. 생존 모델은 아직 배송 중인 주문도 지금까지 도착하지 않았다는 정보로 함께 학습해서, 학습 표본이 2.2배가 됩니다.",
  });
  const [c1, c2] = cols([7.6, 4.49]);
  const a = card(pres, s, box(c1, { y: G.y0, h: G.y1 - G.y0 }), { title: "3월 1일에 학습할 수 있는 데이터", note: "같은 날, 같은 정보에서 고를 수 있는 네 가지 방식" });
  const tagW = 1.15, tagX = a.x + a.w - tagW;
  const rowsData = [
    ["2월 말까지의 모든 결과 사용", "3월 1일에는 아직 알 수 없는 결과까지 포함", "미래 정보 누수", "bad", 0],
    ["수령이 끝난 주문만 사용", "빨리 도착한 주문만 남아 지연율 3.8% (실제 9.8%)", "과소 추정", "bad", 0],
    ["예정일이 지난 주문만 사용 (분류 모델)", "5,619건. 결과가 모두 확정되어 편향 없음", "채택", "ok", 5619],
    ["배송 중 주문까지 중도절단으로 포함 (생존 모델)", "12,129건 (배송 중 3,489건). 미도착 자체가 정체 신호", "채택", "ok", 12129],
  ];
  const rh = a.h / 4;
  rowsData.forEach(([name, desc, tg, kind, n], i) => {
    const y = a.y + i * rh;
    circle(pres, s, a.x, y + 0.05, i + 1, 0.32, kind === "bad" ? COL.gray : COL.navy);
    t(s, name, { x: a.x + 0.47, y: y + 0.05, w: tagX - a.x - 0.6, h: 0.3, fontSize: 11.5, bold: true, color: COL.ink, valign: "middle" });
    tag(pres, s, tagX, y + 0.06, tagW, tg, kind);
    t(s, desc, { x: a.x + 0.47, y: y + 0.42, w: a.w - 0.47, h: 0.28, fontSize: 10.5, color: kind === "bad" ? COL.red : COL.mute });
    if (n) s.addShape(pres.shapes.RECTANGLE, { x: a.x + 0.47, y: y + 0.78, w: (a.w - 0.47) * n / 12129, h: 0.16, fill: { color: i === 3 ? COL.navy : COL.blue }, line: { color: COL.white, width: 0 } });
    if (i < 3) s.addShape(pres.shapes.LINE, { x: a.x, y: y + rh - 0.04, w: a.w, h: 0, line: { color: COL.lineL, width: 0.5 } });
  });
  const [s1, s2, s3b] = rows([1, 1, 1.25]);
  stat(pres, s, box(c2, s1), { big: "0.758 / 0.753", small: "미래 라벨을 쓴 상한 / 운영 가능한 최종 모델 (B 주별 ROC-AUC)" });
  stat(pres, s, box(c2, s2), { big: "2.2배", small: "생존 모델의 학습 표본 (5,619건에서 12,129건으로)" });
  navyBox(pres, s, box(c2, s3b), { label: "원칙", body: "시점 T의 모델은 T에 알 수 있는 정보만 사용합니다. 학습 라벨, 실시간 피처, 약속일 피드백 모두 같은 규칙을 따르며, 누수 검증 테스트로 확인합니다.", size: 10.5 });
}

function s6(pres) {
  const s = frame(pres, {
    num: "2-1", section: "방법론", title: "검증 설계", page: 6,
    msg: msg(["모델과 설정은 ", { b: "2월 롤링 CV로만" }, " 고르고, 3월 데이터는 최종 평가에만 사용했습니다"]),
    notes: "검증 설계입니다. 1월은 실시간 피처를 쌓는 준비 기간이자 학습 기간이고, 2월을 주 단위 세 구간으로 나눠 모델과 하이퍼파라미터를 골랐습니다. 3월은 최종 평가에만 썼고 선택에는 쓰지 않았습니다. 3월 안에서도 매주 월요일 그날까지 확정된 정보로 다시 학습합니다. 아래 그래프는 학습 방식에 따른 차이입니다. 3월 1일에 한 번만 학습하면 B 0.708, 매주 재학습하면 0.737, 생존 모델 앙상블까지 쓰면 0.753입니다. 미래 라벨을 쓰는 운영 불가능한 상한이 0.758이므로, 운영 조건에서도 상한과의 차이를 0.005로 좁혔습니다.",
  });
  const [r1, r2] = rows([1.55, 3.18]);
  const a = card(pres, s, box({ x: G.x0, w: G.x1 - G.x0 }, r1), { title: "기간 설계", note: "2018년 구매일 기준" });
  const segs = [[3.0, "1월   준비 및 학습", COL.gray, COL.ink], [1.4, "CV 1   2/5~2/12", COL.blue, COL.navyD], [1.4, "CV 2   2/12~2/19", COL.blue, COL.navyD], [1.4, "CV 3   2/19~3/1", COL.blue, COL.navyD], [4.4, "평가   3/1~3/31, 매주 월요일 재학습", COL.navy, COL.white]];
  const sc = cols(segs.map(x => x[0]), a.x, a.x + a.w, 0.04);
  segs.forEach(([, label, f, c], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: sc[i].x, y: a.y, w: sc[i].w, h: 0.42, fill: { color: f }, line: { color: f, width: 0 } });
    t(s, label, { x: sc[i].x, y: a.y, w: sc[i].w, h: 0.42, fontSize: 10.5, bold: true, color: c, align: "center", valign: "middle" });
  });
  t(s, "모델, 하이퍼파라미터, 피처 구성 선택", { x: sc[1].x, y: a.y + 0.48, w: sc[3].x + sc[3].w - sc[1].x, h: 0.26, fontSize: 10, color: COL.mute, align: "center" });
  t(s, "최종 평가 전용 (선택에 사용하지 않음)", { x: sc[4].x, y: a.y + 0.48, w: sc[4].w, h: 0.26, fontSize: 10, color: COL.red, bold: true, align: "center" });

  const [c1, c2] = cols([7.3, 4.79]);
  const b = card(pres, s, box(c1, r2), { title: "학습 방식별 3월 주별 ROC-AUC", note: "같은 데이터, 같은 평가" });
  const labs = ["3/1에 한 번 학습", "매주 재학습", "앙상블 (최종)", "미래 라벨 (운영 불가)"];
  s.addChart(pres.charts.BAR, [
    { name: "A 결제 승인 직후", labels: labs, values: [0.687, 0.705, 0.723, 0.732] },
    { name: "B 물류 인계 직후", labels: labs, values: [0.708, 0.737, 0.753, 0.758] },
  ], chartOpts({ x: b.x, y: b.y, w: b.w, h: b.h, barDir: "col", chartColors: [COL.blue, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0.6, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", barGapWidthPct: 60 }));
  const c = card(pres, s, box(c2, r2), { title: "평가 기준" });
  [["주별 지표", "주마다 따로 계산한 뒤 평균합니다. 운영 판단이 주 단위로 이뤄지기 때문입니다."],
   ["확률 보정", "ECE와 평균 예측을 실제와 비교합니다. 인력 배치에 쓸 예상 건수에 필요합니다."],
   ["교체 규칙", "결과를 보기 전에 정했습니다. 3개 폴드 모두 개선되고 평균 로그 손실도 좋아질 때만 교체합니다."]].forEach(([h, d], i) => {
    const y = c.y + i * (c.h / 3);
    circle(pres, s, c.x, y, i + 1, 0.3);
    t(s, h, { x: c.x + 0.45, y: y - 0.01, w: c.w - 0.45, h: 0.3, fontSize: 11.5, bold: true, color: COL.navy, valign: "middle" });
    t(s, d, { x: c.x + 0.45, y: y + 0.32, w: c.w - 0.45, h: 0.5, fontSize: 10, color: COL.ink });
  });
}

function s7(pres) {
  const s = frame(pres, {
    num: "2-2", section: "방법론", title: "중도절단 생존분석", page: 7,
    msg: msg(["배송 중인 주문을 ", { b: "중도절단 자료로 함께 학습" }, "한 것이 성능 향상의 주된 이유입니다"]),
    notes: "방법론의 핵심입니다. 분류 모델은 결과가 확정된 주문만 학습할 수 있습니다. 생존 모델은 배송 소요시간을 예측하는데, 아직 배송 중인 주문은 소요시간이 지금까지 경과한 시간보다 길다는 구간 정보로 씁니다. 이것을 중도절단이라고 합니다. XGBoost의 AFT 방식으로 로그 소요시간의 정규분포를 학습하고, 예정일까지 남은 시간보다 오래 걸릴 확률을 지연 확률로 씁니다. 오른쪽 표가 근거입니다. 모델과 피처와 설정은 그대로 두고 학습 표본만 바꿨더니, 중도절단을 쓸 때 AUC가 0.04에서 0.05 높았고 평균 예측도 실제 지연율과 맞았습니다.",
  });
  const [c1, c2] = cols([5.8, 6.29]);
  const a = card(pres, s, box(c1, { y: G.y0, h: G.y1 - G.y0 }), { title: "중도절단 처리 방식", note: "3월 1일 학습 시점 기준" });
  const lw = a.w - 0.3, cutX = a.x + lw * 0.72;
  t(s, "판단 시점", { x: a.x, y: a.y, w: 1.2, h: 0.24, fontSize: 9.5, color: COL.mute });
  t(s, "3/1 학습 시점", { x: cutX - 0.7, y: a.y, w: 1.4, h: 0.24, fontSize: 9.5, color: COL.mute, align: "center" });
  s.addShape(pres.shapes.LINE, { x: cutX, y: a.y + 0.28, w: 0, h: 1.6, line: { color: COL.gray, width: 1, dashType: "dash" } });
  s.addShape(pres.shapes.RECTANGLE, { x: a.x, y: a.y + 0.42, w: lw * 0.55, h: 0.28, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 } });
  s.addShape(pres.shapes.OVAL, { x: a.x + lw * 0.55 - 0.16, y: a.y + 0.4, w: 0.32, h: 0.32, fill: { color: COL.white }, line: { color: COL.navy, width: 2 } });
  t(s, "수령 완료: 소요시간 d를 정확히 앎, 구간 [d, d]", { x: a.x, y: a.y + 0.76, w: a.w, h: 0.26, fontSize: 10.5, color: COL.ink });
  s.addShape(pres.shapes.RECTANGLE, { x: a.x, y: a.y + 1.15, w: cutX - a.x, h: 0.28, fill: { color: COL.blue }, line: { color: COL.blue, width: 0 } });
  s.addShape(pres.shapes.LINE, { x: cutX, y: a.y + 1.29, w: a.x + a.w - cutX, h: 0, line: { color: COL.blue, width: 2, dashType: "dash", endArrowType: "triangle" } });
  t(s, "배송 중: 소요시간이 경과 시간보다 김, 구간 [경과, ∞)", { x: a.x, y: a.y + 1.49, w: a.w, h: 0.26, fontSize: 10.5, color: COL.ink });
  const fy = a.y + 2.0;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: a.x, y: fy, w: a.w, h: 0.95, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 }, rectRadius: 0.05 });
  t(s, [{ text: "ln(소요시간) ~ N(μ(x), σ),  XGBoost AFT", options: { breakLine: true } }, { text: "P(지연) = 1 − Φ((ln τ − μ) / σ),  τ = 판단 시점부터 예정일 다음날까지", options: {} }],
    { x: a.x + 0.15, y: fy, w: a.w - 0.3, h: 0.95, fontSize: 11, bold: true, color: COL.navy, valign: "middle", lineSpacingMultiple: 1.2 });
  t(s, [{ text: "τ에 k일을 더하면 재학습 없이 'k일 이상 지연' 확률을 얻습니다.", options: { bullet: true, breakLine: true } },
    { text: "같은 분포로 80% 안내일, 배송 중 재평가, 약속일 산정까지 처리합니다.", options: { bullet: true } }],
  { x: a.x, y: fy + 1.1, w: a.w, h: 0.8, fontSize: 10.5, color: COL.ink, paraSpaceAfter: 4 });

  const [r1, r2] = rows([3.1, 1.43]);
  const b = card(pres, s, box(c2, r1), { title: "학습 표본만 바꾼 비교", note: "모델, 피처, 설정은 동일" });
  const ty = table(s, [
    ["생존 모델 학습 표본", "A AUC", "A ECE", "B AUC", "B ECE", "평균 예측"],
    ["배송 중 주문 중도절단 (채택)", "0.715", "0.019", "0.747", "0.025", "0.19 / 0.18"],
    ["예정일이 지난 주문만", "0.670", "0.041", "0.708", "0.052", "0.16 / 0.14"],
    ["수령 완료 주문만", "0.683", "0.068", "0.723", "0.084", "0.12 / 0.11"],
  ], { x: b.x, y: b.y, w: b.w, colR: [2.6, 0.85, 0.85, 0.85, 0.85, 1.15], rowH: 0.4, size: 10, hl: [1] });
  t(s, "평균 예측은 A / B 순서이며, 3월 실제 지연율은 0.19입니다.", { x: b.x, y: ty + 0.12, w: b.w, h: 0.25, fontSize: 9.5, color: COL.mute });
  t(s, "수령 완료분만 쓰면 빠른 배송만 배워서 예측이 실제의 절반 수준으로 떨어집니다.", { x: b.x, y: ty + 0.42, w: b.w, h: 0.28, fontSize: 10.5, bold: true, color: COL.red });
  const [k1, k2] = cols([1, 1], c2.x, c2.x + c2.w);
  stat(pres, s, box(k1, r2), { big: "+0.04~0.05", small: "표본만 바꿨을 때 AUC 차이" });
  stat(pres, s, box(k2, r2), { big: "0.019", small: "A 생존 모델 ECE" });
}

function s8(pres) {
  const s = frame(pres, {
    num: "2-3", section: "방법론", title: "모델 비교", page: 8,
    msg: msg(["LightGBM과 생존 모델의 앙상블이 ", { b: "두 시점 모두에서 가장 높은 성능" }, "을 보였습니다"]),
    notes: "비교 모델입니다. 경로별 과거 지연율 규칙, 로지스틱 회귀, 랜덤 포레스트, LightGBM, 생존 모델, 그리고 LightGBM과 생존 모델의 순위 가중 평균 앙상블입니다. 3월 매주 재학습 기준으로 앙상블이 A 0.723, B 0.753으로 가장 높았고, 롤링 CV에서도 가장 높아서 선택했습니다. 표는 B 시점입니다. 상위 10% 정밀도는 51.5%로 무작위 대비 2.8배입니다. 아래는 다른 모델을 고르지 않은 이유입니다. 확률이 필요한 곳에는 보정이 가장 좋은 생존 모델 확률을 씁니다.",
  });
  const [r1, r2] = rows([3.6, 1.13]);
  const [c1, c2] = cols([6.0, 6.09]);
  const a = card(pres, s, box(c1, r1), { title: "3월 주별 ROC-AUC", note: "매주 재학습" });
  const labels = ["경로 규칙", "로지스틱", "랜덤포레스트", "LightGBM", "생존(AFT)", "앙상블"];
  s.addChart(pres.charts.BAR, [
    { name: "A 결제 승인 직후", labels, values: [0.643, 0.677, 0.690, 0.705, 0.715, 0.723] },
    { name: "B 물류 인계 직후", labels, values: [0.643, 0.620, 0.725, 0.737, 0.747, 0.753] },
  ], chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h, barDir: "col", chartColors: [COL.blue, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: ".000", dataLabelFontSize: 8, valAxisMinVal: 0.55, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", barGapWidthPct: 50, catAxisLabelFontSize: 9 }));
  const b = card(pres, s, box(c2, r1), { title: "B 물류 인계 직후 상세", note: "3월, 앙상블 가중 LightGBM 0.4" });
  table(s, [
    ["모델", "CV PR-AUC", "주별 PR-AUC", "상위 10% 정밀도", "Lift", "ECE"],
    ["경로 지연율 규칙", "0.217", "0.286", "0.348", "1.86", "0.111"],
    ["로지스틱 회귀", "0.237", "0.279", "0.318", "1.78", "0.324"],
    ["랜덤 포레스트", "0.265", "0.395", "0.474", "2.53", "0.301"],
    ["LightGBM", "0.302", "0.416", "0.494", "2.64", "0.062"],
    ["생존분석 (AFT)", "0.344", "0.442", "0.506", "2.73", "0.025"],
    ["앙상블 (최종)", "0.359", "0.444", "0.515", "2.80", "-"],
  ], { x: b.x, y: b.y, w: b.w, colR: [1.55, 0.9, 0.95, 1.1, 0.6, 0.65], rowH: 0.36, size: 10, hl: [6] });
  const why = [
    ["랜덤 포레스트", "순위 성능은 비슷하지만 확률이 크게 부풀어 있음 (B ECE 0.30)"],
    ["로지스틱 회귀", "정체기에 실시간 피처가 학습 범위를 벗어나면서 성능이 무너짐"],
    ["LightGBM 조기 종료", "검증 구간이 정체기라 20~37회에서 멈춤. 반복 수를 CV로 고정"],
  ];
  cols([1, 1, 1]).forEach((c, i) => {
    const inner = card(pres, s, box(c, r2), { fill: COL.fillL });
    t(s, why[i][0], { x: inner.x, y: inner.y - 0.05, w: inner.w, h: 0.28, fontSize: 11, bold: true, color: COL.navy });
    t(s, why[i][1], { x: inner.x, y: inner.y + 0.27, w: inner.w, h: 0.5, fontSize: 10, color: COL.ink });
  });
}

function s9(pres) {
  const s = frame(pres, {
    num: "2-4", section: "방법론", title: "결과의 신뢰성", page: 9,
    msg: msg(["앙상블의 우위는 ", { b: "부트스트랩, 8주 롤링 평가, 시드 변경" }, "에서 모두 유지됐습니다"]),
    notes: "결과가 우연이 아닌지 세 가지로 확인했습니다. 같은 날 주문은 운송 상황을 공유하므로 날짜 단위로 복원 추출하는 블록 부트스트랩을 1,000회 했고, B에서 앙상블이 LightGBM보다 0.015 높으며 신뢰구간이 0을 포함하지 않습니다. 평온기, 정체기, 회복기를 포함한 8주 모두에서 앙상블이 더 높았고, 시드 변동은 모델 간 차이의 10분의 1 수준입니다. 가운데는 라벨 정의를 바꿔 본 결과로, 심각한 지연일수록 더 잘 구분합니다. 오른쪽은 선택 규칙입니다. 결과를 보기 전에 3개 폴드 모두 개선될 때만 교체한다는 규칙을 정했고, 교체 후 같은 탐색을 다시 돌렸을 때 규칙을 통과하는 설정이 없어 수렴을 확인했습니다.",
  });
  const [c1, c2, c3] = cols([3.6, 4.2, 4.29]);
  const [r1, r2, r3] = rows([1, 1, 1]);
  stat(pres, s, box(c1, r1), { big: "+0.015", small: "앙상블과 LightGBM의 B ROC-AUC 차이\n95% CI [0.008, 0.023], 일 단위 블록 부트스트랩" });
  stat(pres, s, box(c1, r2), { big: "8 / 8주", small: "앙상블이 LightGBM과 규칙보다 높았던 주\n2/5~3/31, 평온기부터 회복기까지" });
  stat(pres, s, box(c1, r3), { big: "±0.001", small: "앙상블의 시드 5개 표준편차 (LightGBM ±0.002)\n모델 간 차이의 약 10분의 1" });
  const full = { y: G.y0, h: G.y1 - G.y0 };
  const b = card(pres, s, box(c2, full), { title: "라벨 정의 민감도", note: "3월, 앙상블" });
  const ty = table(s, [
    ["라벨 (양성 비율)", "A AUC", "B AUC", "B ECE"],
    ["1일 이상 (19.0%)", "0.723", "0.753", "0.025"],
    ["3일 이상 (15.6%)", "0.736", "0.761", "0.018"],
    ["7일 이상 (10.5%)", "0.764", "0.782", "0.019"],
  ], { x: b.x, y: b.y, w: b.w, colR: [1.7, 0.8, 0.8, 0.8], rowH: 0.42, size: 10.5, hl: [3] });
  t(s, [{ text: "1일 기준으로 학습한 점수가 ", options: {} }, { text: "심각한 지연일수록 더 잘 구분", options: { bold: true, color: COL.navy } }, { text: "합니다. 고위험 목록이 고객 피해가 큰 주문을 먼저 잡는다는 뜻입니다.", options: {} }],
    { x: b.x, y: ty + 0.25, w: b.w, h: 0.8, fontSize: 10.5, color: COL.ink });
  t(s, "생존 모델은 임계값만 옮기면 재학습 없이 각 정의에 맞는 확률을 냅니다 (ECE 0.025 이하).", { x: b.x, y: ty + 1.15, w: b.w, h: 0.6, fontSize: 10.5, color: COL.mute });
  const c = card(pres, s, box(c3, full), { title: "사전에 정한 판정 규칙" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: c.x, y: c.y, w: c.w, h: 0.75, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 }, rectRadius: 0.05 });
  t(s, "3개 폴드 모두 PR-AUC가 높고 평균 로그 손실도 좋아질 때만 교체", { x: c.x + 0.15, y: c.y, w: c.w - 0.3, h: 0.75, fontSize: 10.5, bold: true, color: COL.navy, valign: "middle" });
  t(s, "채택", { x: c.x, y: c.y + 0.95, w: c.w, h: 0.26, fontSize: 11, bold: true, color: COL.navy });
  t(s, "생존 모델 단조 제약 (A), 앙상블 가중치 B 0.4, 하이퍼파라미터 3건", { x: c.x, y: c.y + 1.22, w: c.w, h: 0.5, fontSize: 10.5, color: COL.ink });
  t(s, "기각", { x: c.x, y: c.y + 1.85, w: c.w, h: 0.26, fontSize: 11, bold: true, color: COL.red });
  t(s, "NGBoost 주문별 σ (B CV AUC 0.722에서 0.697로 하락), LightGBM 단조 제약, 생존 모델 단조 제약 (B)", { x: c.x, y: c.y + 2.12, w: c.w, h: 0.75, fontSize: 10.5, color: COL.ink });
  t(s, "교체 후 같은 탐색을 다시 돌렸을 때 규칙을 통과한 설정은 없었습니다.", { x: c.x, y: c.y + c.h - 0.5, w: c.w, h: 0.5, fontSize: 10.5, bold: true, color: COL.navy });
}

function s10(pres) {
  const s = frame(pres, {
    num: "3-1", section: "지연 요인", title: "지연을 만드는 조건", page: 10,
    msg: msg(["판매자와 고객 사이의 거리, 그리고 ", { b: "고객 지역의 최근 운송 정체" }, "가 지연 위험을 가장 크게 좌우합니다"]),
    notes: "지연 요인입니다. 왼쪽은 SHAP 중요도 상위 6개입니다. 결제 승인 직후에는 고객 주, 판매자와 고객 사이 거리, 약속 기간이 가장 중요합니다. 물류 인계 직후에는 실시간 피처가 위로 올라옵니다. 고객 주의 최근 지연율, 그리고 남은 일수에서 최근 운송일수를 뺀 여유가 핵심 신호입니다. 오른쪽은 조건별 지연율입니다. 남동부에서 북동부로 가는 경로는 21.7%, 같은 주 안 배송은 6.1%입니다. 판매자가 7일 넘게 인계하지 않으면 25.6%입니다. 거리와 지역은 구매 시점에 알 수 있으니 약속일에 반영하고, 정체는 실시간 피처와 배송 중 재평가로 추적하고, 인계 지연은 경보로 잡습니다.",
  });
  const [r1, r2] = rows([3.75, 0.98]);
  const [c1, c2] = cols([5.8, 6.29]);
  const a = card(pres, s, box(c1, r1), { title: "SHAP 중요도 상위 6개", note: "설명용 모델 (평가 모델과 분리)" });
  table(s, [
    ["순위", "A 결제 승인 직후", "B 물류 인계 직후"],
    ["1", "고객 주", "고객 주의 최근 지연율 (실시간)"],
    ["2", "판매자와 고객 사이 거리", "남은 일수와 최근 운송일수의 차이"],
    ["3", "약속 배송 기간", "전국 최근 지연율 (실시간)"],
    ["4", "예정 기간 안의 공휴일 수", "고객 주의 최근 총 소요일"],
    ["5", "약속 영업일 수", "약속 영업일 수"],
    ["6", "운임", "거리"],
  ], { x: a.x, y: a.y, w: a.w, colR: [0.55, 2.1, 2.75], rowH: 0.42, size: 10.5, firstLeft: false, left: [1, 2] });
  const b = card(pres, s, box(c2, r1), { title: "조건별 지연율", note: "전체 기간, %" });
  const labs = ["경로\nSE→NE / 같은 주", "거리\n2,000km+ / 같은 주", "판매자 인계\n7일+ / 1일 이내", "약속 기간\n15~28일 / 14일 이하"];
  s.addChart(pres.charts.BAR, [
    { name: "위험 구간", labels: labs, values: [21.7, 20.9, 25.6, 15.5] },
    { name: "비교 구간", labels: labs, values: [6.1, 6.1, 10.1, 4.3] },
  ], chartOpts({ x: b.x, y: b.y, w: b.w, h: b.h, barDir: "col", chartColors: [COL.red, COL.gray], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMaxVal: 30, valAxisMajorUnit: 10, barGapWidthPct: 55, catAxisLabelFontSize: 9 }));
  navyBox(pres, s, box({ x: G.x0, w: G.x1 - G.x0 }, r2), { label: "대응과의 연결", body: ["거리와 지역은 구매 시점에 알 수 있으므로 약속일 산정에 반영하고(Ⅴ), 정체는 실시간 피처와 배송 중 재평가로 추적하며(4-3), 판매자 인계 지연은 승인 후 5일 경보로 잡습니다(4-2)."] });
}

module.exports = { cover, toc, s3, s4, s5, s6, s7, s8, s9, s10 };
