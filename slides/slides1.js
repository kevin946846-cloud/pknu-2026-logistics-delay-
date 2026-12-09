const { COL, FONT, G, cols, rows, box, t, frame, msg, card, circle, tag, navyBox, stat, table, chartOpts, coverTrend, bullets } = require("./lib");
const FULLW = { x: G.x0, w: G.x1 - G.x0 };
const FULLH = { y: G.y0, h: G.y1 - G.y0 };

function cover(pres) {
  const s = pres.addSlide();
  s.addNotes(require("./lib").SCRIPT[1]);
  s.background = { color: COL.white };
  const x = 0.85, w = 6.7;
  t(s, "2026 PKNU AI 경진대회 물류 트랙", { x, y: 1.6, w, h: 0.35, fontSize: 14, color: COL.link });
  t(s, "배송 지연 예측과\n약속일 재설계", { x, y: 2.1, w, h: 1.6, fontSize: 38, bold: true, color: COL.navy, lineSpacingMultiple: 1.05 });
  t(s, "주문·배송 데이터로 지연 위험이 큰 주문을 미리 찾고,\n지킬 수 있는 배송 예정일을 다시 정하는 방법", { x, y: 3.95, w: 6.4, h: 0.8, fontSize: 16, color: COL.sub, lineSpacingMultiple: 1.2 });
  s.addShape(pres.shapes.LINE, { x, y: 5.05, w: 6.2, h: 0, line: { color: COL.line, width: 1 } });
  t(s, [{ text: "팀   ", options: { color: COL.sub } }, { text: "배민", options: { color: COL.navy } }], { x, y: 5.25, w, h: 0.34, fontSize: 13, bold: true });
  t(s, [{ text: "데이터   ", options: { color: COL.sub } }, { text: "Olist 2018년 1~3월 배송 완료 주문 20,627건", options: { color: COL.ink } }], { x, y: 5.68, w, h: 0.34, fontSize: 13, bold: true });
  s.addShape(pres.shapes.LINE, { x: 7.45, y: 1.55, w: 0, h: 4.4, line: { color: COL.lineL, width: 1 } });
  coverTrend(pres, s);
}

// 2. 한 장짜리 답
function summary(pres) {
  const s = frame(pres, {
    num: "요약", section: "한 장짜리 답", title: "과제의 세 질문에 대한 답", page: 2,
    msg: msg([{ b: "아직 배송 중인 주문까지 학습" }, "해 늦을 주문을 미리 찾고, 원인을 나눠, 점검 목록과 약속일 결정으로 연결했습니다"]),
    notes: "과제의 세 질문에 대한 답을 한 장에 모았습니다. 첫째, 어떤 주문이 늦을지입니다. 물류 인계 직후 주별 ROC-AUC 0.753이고, 매주 상위 10%를 점검하면 그 안의 51.5%가 실제 지연입니다. 무작위로 고르면 19%입니다. 0.753이 다른 팀보다 낮아 보일 수 있지만, 시간 순서를 지켜 그날 알 수 있는 정보만 쓴 값입니다. 같은 앙상블을 미래 정보로 학습한 운영 불가능한 상한이 0.760이라, 상한의 99% 수준입니다. 또 대회 데이터의 원본 공개 데이터로 처음 보는 4월부터 8월까지 21주를 재튜닝 없이 돌려도 0.810으로 유지됐습니다. 판단을 돕기 위해 한 문장으로 정리하면, 상위 10%를 점검하면 무작위보다 지연을 2.8배, 경로 규칙보다 1.5배 더 찾고, 그 주문을 평소 운송 속도로 당기면 지연의 약 3분의 1을 막을 수 있습니다. 이 마지막 숫자는 A/B 테스트 전의 상한입니다. 둘째, 왜 늦어졌는지입니다. 평균만 옮겨 보는 단순 분해로는 3월 지연 상승분 13.3%p 가운데 약속 기간 단축이 5.7%p, 운송 정체가 3.2%p, 설명되지 않는 나머지가 4.3%p였습니다. 이와 별도로 가정을 명시한 인과 그래프 반사실을 교차적합으로 추정하면 약속 단축 6.7%p, 운송 정체 5.2%p입니다. 그래서 약속 단축의 몫을 5.7에서 6.7%p, 약 6%p로 묶어 말합니다. 방법이 달라 숫자는 조금 다르지만, 약속 단축이 정체와 비슷한 크기라는 결론은 같습니다. 셋째, 무엇을 바꿀지입니다. 같은 정시율에서 우리 약속 엔진은 Olist 예정일에 7일을 일괄로 더한 것보다 약속이 평균 2일 짧고, 가장 나쁜 권역의 정시율은 74%에서 90%가 됩니다. 이 모든 것의 바탕은 하나의 아이디어입니다. 아직 배송 중인 주문도 '지금까지 도착하지 않았다'는 정보로 학습하는 것입니다. 학습 표본만 이렇게 바꿔도 AUC가 0.670에서 0.715로 올랐고, 같은 배송시간 분포 하나에서 위험 점수, 배송 중 재평가, 약속일이 모두 나옵니다.",
  });
  const [r1, rh, r2] = rows([2.85, 0.62, 1.06]);
  const items = [
    ["예측", "어떤 주문이 늦을까", "0.753", "물류 인계 직후 주별 ROC-AUC\n같은 앙상블의 미래 정보 상한 0.760의 99%\n상위 10% 점검 시 51.5%가 실제 지연", "3월 평가, 4~8월 미래 기간 0.810 (A17, A9)"],
    ["설명", "왜 늦어졌나", "약 6%p", "3월 지연 상승 13.3%p 중 약속 단축 몫\n(두 분석 5.7~6.7%p), 운송 정체와 비슷한 크기", "평균 이동 분해와 원인 분리 계산 (3쪽, A11)"],
    ["실행", "무엇을 바꾸나", "2.0일 짧게", "같은 정시율에서 Olist +7일보다 짧은 약속\n가장 나쁜 권역 정시율 74.2%에서 89.7%로\nOlist 실제 예정일보다는 5.0일 김 (A20 손익)", "3월 백테스트, 현장 미검증 (13쪽, A20)"],
  ];
  cols([1, 1, 1]).forEach((c, i) => {
    const [k, q, big, small, ref] = items[i];
    const inner = card(pres, s, box(c, r1));
    tag(pres, s, inner.x, inner.y, 0.75, k, "ok");
    t(s, q, { x: inner.x + 0.9, y: inner.y - 0.02, w: inner.w - 0.9, h: 0.32, fontSize: 14, bold: true, color: COL.navy, valign: "middle" });
    t(s, big, { x: c.x, y: inner.y + 0.4, w: c.w, h: 0.75, fontSize: 32, bold: true, color: COL.navy, align: "center", valign: "middle" });
    t(s, small, { x: inner.x, y: inner.y + 1.18, w: inner.w, h: 0.95, fontSize: 12, color: COL.sub, align: "center", lineSpacingMultiple: 1.15 });
    t(s, ref, { x: inner.x, y: inner.y + inner.h - 0.26, w: inner.w, h: 0.26, fontSize: 11, color: COL.mute, align: "center" });
  });
  const hb = box(FULLW, rh);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: hb.x, y: hb.y, w: hb.w, h: hb.h, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 }, rectRadius: 0.05 });
  t(s, [{ text: "한 문장으로   ", options: { bold: true, color: COL.navy } }, { text: "상위 10%를 점검하면 무작위보다 지연을 2.8배, 경로 규칙보다 1.5배 더 찾고, 그 주문을 평소 운송 속도로 당기면 지연의 약 3분의 1을 막습니다(무작위의 1.4배, 검증 전 상한).", options: { color: COL.ink } }],
    { x: hb.x + 0.2, y: hb.y, w: hb.w - 0.4, h: hb.h, fontSize: 12, valign: "middle" });
  navyBox(pres, s, box(FULLW, r2), {
    label: "핵심 아이디어   아직 배송 중인 주문에서 배우기",
    body: ["학습 표본만 바꿔도 AUC가 0.670, 0.683에서 0.715로 오릅니다(5쪽). 새 알고리즘이 아니라 기존 기법을 결합해(용어는 부록 A13), ", { b: "하나의 배송시간 분포에서 위험 점수, 배송 중 재평가, 약속일까지 연결한 구조" }, "가 핵심입니다 (14쪽)."],
  });
}

function s3(pres) {
  const s = frame(pres, {
    num: "1-1", section: "문제 이해", title: "지연이 늘어난 이유", page: 3,
    msg: msg(["지연율 상승에는 운송 정체와 함께, ", { b: "회사가 직접 바꿀 수 있는 약속 기간 단축" }, "이 비슷한 크기로 작용했습니다"]),
    notes: "먼저 문제의 원인입니다. 주별 지연율은 1월 첫 주 3.4%에서 2월 26일 주 26.3%까지 올랐습니다. 월별로는 1월 5.7%, 2월 14.1%, 3월 19.0%입니다. 왼쪽 그래프를 보면 실제 소요일은 2월에 늘었는데, 약속 기간은 오히려 6일 가까이 줄었습니다. 오른쪽은 약속 기간과 운송 속도를 하나씩 1월 평균으로 되돌려 다시 계산한 단순 분해입니다. 인과 추정이 아니라 평균을 옮긴 기술적 분해입니다. 3월 상승분 13.3%p 가운데 약속 단축이 5.7%p, 운송 정체가 3.2%p, 설명되지 않는 나머지가 4.3%p입니다. 나머지에는 늦는 주문의 꼬리가 길어진 효과가 들어 있고, 이것 자체가 정체의 증상이기도 합니다. 그래서 약속 단축이 유일한 원인이라고 말하지 않습니다. 다만 운송 정체와 달리 약속 기간은 회사가 직접 정하는 값이고, 판매자 인계 시간은 거의 변하지 않았기 때문에, 대응의 중심을 예정일 산정과 고객 안내에 두었습니다. 지연이 왜 중요한지는 오른쪽 아래입니다. 대회 데이터에는 리뷰가 없어서 같은 원천인 Olist 공개 데이터의 리뷰를 주문 번호로 붙였습니다. 1~3월 지연 주문은 70%가 1~2점 리뷰를 받았고, 정시 주문은 11%입니다. 같은 고객 주, 같은 달 주문끼리 비교해도 58%p 차이가 납니다. 반면 90일 재구매율은 지연과 정시 모두 2% 안팎이라 차이를 확인할 수 없었습니다. 그래서 지연의 비용은 주로 리뷰와 판매자 평판으로 나타난다고 봅니다. 다만 이것은 관찰된 연관성이고 인과 효과는 아닙니다. 그리고 왼쪽 분해는 평균만 옮긴 기술적 분해라서, 가정을 명시한 인과 그래프로 반사실도 계산했습니다. 약속 기간을 1월 정책대로 두었다면 3월 지연율은 6.7%p 낮았고, 운송이 1월 속도였다면 5.2%p 낮았습니다. 과적합을 막으려고 주 단위 교차적합으로 추정한 보수적인 값입니다. 두 방법 모두 약속 단축과 운송 정체가 비슷한 크기라는 같은 결론입니다. 다만 이것은 가정에 기반한 반사실 추정이고 인과 효과를 증명한 것은 아닙니다. 부록 A11에 있습니다.",
  });
  const [r1, r2] = rows([3.5, 1.23]);
  const [c1, c2] = cols([6.7, 5.39]);
  const a = card(pres, s, box(c1, r1), { title: "주별 약속 기간과 실제 소요일", note: "구매 주 기준 평균, 일" });
  const weeks = ["1/1", "1/8", "1/15", "1/22", "1/29", "2/5", "2/12", "2/19", "2/26", "3/5", "3/12", "3/19", "3/26"];
  s.addChart(pres.charts.LINE, [
    { name: "약속 기간 (구매일부터 예정일까지)", labels: weeks, values: [28.4, 27.2, 26.2, 26.5, 27.5, 27.7, 24.0, 23.4, 22.9, 23.3, 23.1, 21.8, 22.2] },
    { name: "실제 소요 (구매일부터 수령까지)", labels: weeks, values: [13.7, 13.9, 13.9, 14.2, 15.6, 16.6, 16.1, 17.6, 19.1, 18.1, 16.8, 13.9, 14.3] },
  ], chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h, chartColors: [COL.navy, COL.blue], lineSize: 2.5, lineDataSymbolSize: 6, valAxisMinVal: 10, valAxisMaxVal: 30, valAxisMajorUnit: 5, catAxisLabelFontSize: 10.5 }));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: a.x + 4.0, y: a.y + 0.62, w: 1.95, h: 0.56, fill: { color: COL.white }, line: { color: COL.red, width: 1 }, rectRadius: 0.05 });
  t(s, "2/26 주\n지연율 26.3% (최고)", { x: a.x + 4.0, y: a.y + 0.62, w: 1.95, h: 0.56, fontSize: 11, bold: true, color: COL.red, align: "center", valign: "middle" });

  const b = card(pres, s, box(c2, r1), { title: "단순 평균 이동 분해에 따른 기여", note: "%p · DAG 반사실 A11" });
  s.addChart(pres.charts.BAR, [
    { name: "1월 기준 5.7%", labels: ["2월", "3월"], values: [5.7, 5.7] },
    { name: "약속 단축", labels: ["2월", "3월"], values: [1.5, 5.7] },
    { name: "운송 정체", labels: ["2월", "3월"], values: [2.8, 3.2] },
    { name: "설명 안 되는 나머지", labels: ["2월", "3월"], values: [4.1, 4.3] },
  ], chartOpts({ x: b.x, y: b.y, w: b.w, h: b.h - 0.36, barDir: "bar", barGrouping: "stacked", dataLabelFormatCode: "0.0", chartColors: ["DDE1E6", COL.blue, COL.gray, "F1F3F6"], showValue: true, dataLabelPosition: "ctr", dataLabelColor: COL.ink, dataLabelFontSize: 11.5, dataLabelFontBold: true, valAxisMaxVal: 20, valAxisMajorUnit: 5, valAxisHidden: true, valGridLine: { style: "none" }, catAxisOrientation: "maxMin", catAxisLabelFontSize: 12, barGapWidthPct: 45, legendPos: "b", legendFontSize: 10.5 }));
  t(s, [{ text: "실제 지연율   ", options: { color: COL.mute } }, { text: "2월 14.1%,  3월 19.0%", options: { color: COL.navy, bold: true } }, { text: "  (1월 대비 +8.4, +13.3%p)", options: { color: COL.mute } }], { x: b.x, y: b.y + b.h - 0.3, w: b.w, h: 0.3, fontSize: 11.5, align: "center" });

  navyBox(pres, s, box(c1, r2), { label: "해석", body: ["나머지 약 4%p는 늦는 주문의 꼬리가 길어진 효과로, 그 자체가 정체의 증상입니다. 판매자 인계 시간은 3.5일에서 3.1일로 거의 그대로였으므로 ", { b: "대응의 중심은 예정일 산정 기준과 고객 안내입니다." }], size: 11.5 });
  const d = card(pres, s, box(c2, r2), { title: "지연이 왜 문제인가", note: "1~3월 같은 주문, Olist 원본 리뷰" });
  t(s, [{ text: "70%", options: { bold: true, color: COL.red } }, { text: " vs 11%", options: { bold: true, color: COL.navy } }], { x: d.x, y: d.y - 0.02, w: 1.85, h: 0.5, fontSize: 22, valign: "middle" });
  t(s, "1~2점 리뷰 비율 (지연 vs 정시), 관찰된 연관성\n같은 주·같은 달끼리도 +58%p, 재구매 차이는 없음 (A10)", { x: d.x + 1.9, y: d.y - 0.04, w: d.w - 1.9, h: 0.56, fontSize: 10.5, color: COL.sub, valign: "middle" });
}

function s4(pres) {
  const s = frame(pres, {
    num: "1-2", section: "문제 이해", title: "예측 문제 정의", page: 4,
    msg: msg(["운영자는 매주 일부 주문만 점검할 수 있으므로, ", { b: "위험 순위를 얼마나 잘 매기는지" }, "를 주 지표로 삼았습니다"]),
    notes: "예측 대상과 판단 기준입니다. 판단 시점은 두 개입니다. A는 결제 승인 직후로 주문, 상품, 판매자, 고객 정보와 예정일을 씁니다. B는 물류 인계 직후로 인계 시각과 최근 경로 상태가 더해집니다. 실제 수령 시각은 라벨을 만들 때만 씁니다. 운영자는 인력 한도 때문에 매주 일부만 점검할 수 있으므로, 정해진 비율 안에서 실제 지연을 최대한 많이 고르는 것이 목표입니다. 그래서 주별 순위 지표를 주 지표로, 확률 보정을 보조 지표로 두었습니다. 오른쪽 아래처럼 지연의 중앙값은 7일이어서 하루 이틀 차이의 경계 사례가 아니라 실제 약속 위반입니다.",
  });
  const [c1, c2] = cols([6.4, 5.69]);
  const a = card(pres, s, box(c1, FULLH), { title: "판단 시점별로 쓸 수 있는 정보" });
  const ly = a.y + 0.6, xs = [0, 0.24, 0.48, 0.72, 0.96].map(f => a.x + 0.15 + f * (a.w - 0.3));
  s.addShape(pres.shapes.LINE, { x: xs[0], y: ly, w: xs[4] - xs[0], h: 0, line: { color: COL.gray, width: 2 } });
  [["구매", COL.gray], ["결제 승인", COL.navy], ["물류 인계", COL.navy], ["예정일", COL.red], ["수령", COL.gray]].forEach(([n, c], i) => {
    s.addShape(pres.shapes.OVAL, { x: xs[i] - 0.12, y: ly - 0.12, w: 0.24, h: 0.24, fill: { color: c }, line: { color: COL.white, width: 1.5 } });
    t(s, n, { x: xs[i] - 0.65, y: ly - 0.5, w: 1.3, h: 0.3, fontSize: 12, bold: true, color: c === COL.gray ? COL.sub : c, align: "center" });
  });
  circle(pres, s, xs[1] - 0.17, ly + 0.25, "A", 0.34);
  circle(pres, s, xs[2] - 0.17, ly + 0.25, "B", 0.34);
  const items = [
    ["A  결제 승인 직후", "주문과 상품 정보, 판매자와 고객 지역, 예정일, 운임, 공휴일 (외부 데이터)", COL.navy, "조치: 판매자 출고 독촉, 사전 안내"],
    ["B  물류 인계 직후", "A의 정보에 인계 시각과 최근 14일 동안 확정된 같은 경로 주문의 실적을 더함", COL.navy, "조치: 운송 우선 처리, 사전 안내"],
    ["수령 시각", "라벨을 만들 때만 쓰고, 어떤 경우에도 피처로 쓰지 않음", COL.red, ""],
  ];
  items.forEach(([h, b, c, act], i) => {
    const y = a.y + 1.3 + i * 0.8;
    t(s, [{ text: h, options: { bold: true, color: c } }, { text: act ? "     " + act : "", options: { color: COL.sub, bold: true } }], { x: a.x, y, w: a.w, h: 0.3, fontSize: 12.5 });
    t(s, b, { x: a.x, y: y + 0.32, w: a.w, h: 0.44, fontSize: 12, color: COL.ink });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: a.x, y: a.y + a.h - 0.55, w: a.w, h: 0.55, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 }, rectRadius: 0.05 });
  t(s, "지연 주문의 조치 여유 (판단 시점부터 예정일까지 중앙값)   A 23일,  B 20일", { x: a.x + 0.15, y: a.y + a.h - 0.55, w: a.w - 0.3, h: 0.55, fontSize: 12, bold: true, color: COL.navy, valign: "middle" });

  const [rt, rb] = rows([2.35, 2.38]);
  const tb = card(pres, s, box(c2, rt), { title: "문제 정의" });
  table(s, [
    ["요소", "정의"],
    ["사용자", "운영 담당자 (매일, 매주 점검 대상 선정)"],
    ["제약", "점검 인력 한도로 매주 상위 K%만 조치"],
    ["주 지표", "주별 ROC-AUC, PR-AUC, 상위 10% 정밀도"],
    ["보조 지표", "예상 지연 건수와 안내일을 위한 확률 보정"],
  ], { x: tb.x, y: tb.y, w: tb.w, colR: [1.1, 3.9], rowH: 0.29, size: 11, left: [1], hl: [] });
  const hb = card(pres, s, box(c2, rb), { title: "지연 일수 분포", note: "지연 주문 기준, %" });
  s.addChart(pres.charts.BAR, [{ name: "비율", labels: ["1일", "2~3일", "4~7일", "8~14일", "15~30일", "30일+"], values: [9.9, 13.8, 26.6, 24.1, 19.7, 5.9] }],
    chartOpts({ x: hb.x, y: hb.y, w: hb.w, h: hb.h - 0.36, barDir: "col", chartColors: [COL.navy], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 34, barGapWidthPct: 45 }));
  t(s, "지연 중앙값 7일, 4일 이상 늦은 주문 76%. 날짜 기준 판정.", { x: hb.x, y: hb.y + hb.h - 0.3, w: hb.w, h: 0.3, fontSize: 11, color: COL.mute });
  // 외부 공개 데이터 고지 (대회 규정: 출처와 활용 방법 명시)
  t(s, [{ text: "외부 공개 데이터  ", options: { bold: true, color: COL.navy } },
        { text: "① 브라질 2018년 공휴일·임시 휴무일(연방 고시 Portaria MP nº 468/2017)로 영업일·공휴일 수 계산   ② 27개 주도 위경도로 거리 계산 (모든 모델 같은 입력)   ③ Olist 원본(Kaggle, CC BY-NC-SA 4.0)은 미래 기간 검증과 리뷰 영향 추정에만 사용 (부록 A9, A10)", options: { color: COL.sub } }],
    { x: G.x0, y: 6.98, w: 10.6, h: 0.46, fontSize: 11, valign: "top" });
}

function s5(pres) {
  const s = frame(pres, {
    num: "A16", section: "부록", title: "라벨 확정 지연", page: "A16",
    msg: msg(["배송 결과는 주문 후 2~4주가 지나야 확정되므로, ", { b: "학습 데이터를 고르는 방식" }, "에 따라 결과가 크게 달라집니다"]),
    notes: "이 과제에서 가장 조심해야 할 부분입니다. 배송 결과는 2~4주 뒤에야 확정됩니다. 3월 1일에 모델을 만든다고 할 때, 2월 말까지의 모든 결과를 쓰면 그날은 알 수 없는 미래 정보를 쓰게 됩니다. 반대로 3월 1일까지 수령이 끝난 주문만 쓰면 빨리 도착한 주문만 남아서 지연율이 3.8%로, 실제 9.8%의 절반도 안 됩니다. 그래서 분류 모델은 예정일이 이미 지난 주문만 학습합니다. 결과가 모두 확정돼 있고, 고르는 기준인 예정일이 판단 시점에 알 수 있는 값이라 편향이 없습니다. 생존 모델은 아직 배송 중인 주문도 지금까지 도착하지 않았다는 정보로 함께 학습해서, 학습 표본이 2.2배가 됩니다. 표본 수는 모두 첫 주 워밍업을 뺀 값입니다. 오른쪽 위 숫자는 같은 앙상블을 미래 라벨로 학습한 상한이 0.760, 실제로 배포할 수 있는 최종 모델이 0.753이라는 뜻입니다.",
  });
  const [c1, c2] = cols([7.6, 4.49]);
  const a = card(pres, s, box(c1, FULLH), { title: "3월 1일에 학습할 수 있는 데이터", note: "같은 날, 같은 정보에서 고르는 네 방식" });
  const tagW = 1.2, tagX = a.x + a.w - tagW;
  const rowsData = [
    ["2월 말까지의 모든 결과 사용", "3월 1일에는 아직 알 수 없는 결과까지 포함", "미래 정보 누수", "bad"],
    ["수령이 끝난 주문만 사용", "빨리 도착한 주문만 남아 지연율 3.8% (실제 9.8%)", "과소 추정", "bad"],
    ["예정일이 지난 주문만 사용 (분류 모델)", "5,619건. 결과가 모두 확정되어 편향 없음", "채택", "ok"],
    ["배송 중 주문까지 중도절단으로 포함 (생존 모델)", "12,129건 (배송 중 3,489건). 미도착 자체가 정체 신호", "채택", "ok"],
  ];
  const rh = (a.h - 0.32) / 4;
  rowsData.forEach(([name, desc, tg, kind], i) => {
    const y = a.y + i * rh;
    circle(pres, s, a.x, y + 0.1, i + 1, 0.34, kind === "bad" ? COL.gray : COL.navy);
    t(s, name, { x: a.x + 0.5, y: y + 0.1, w: tagX - a.x - 0.6, h: 0.34, fontSize: 13, bold: true, color: COL.ink, valign: "middle" });
    tag(pres, s, tagX, y + 0.13, tagW, tg, kind);
    t(s, desc, { x: a.x + 0.5, y: y + 0.52, w: a.w - 0.5, h: 0.32, fontSize: 12, color: kind === "bad" ? COL.red : COL.sub });
    if (i < 3) s.addShape(pres.shapes.LINE, { x: a.x, y: y + rh - 0.05, w: a.w, h: 0, line: { color: COL.lineL, width: 0.5 } });
  });
  t(s, "표본 수는 3월 1일 기준이며, 첫 주(1/1~1/7) 워밍업을 뺀 값입니다.", { x: a.x, y: a.y + a.h - 0.28, w: a.w, h: 0.28, fontSize: 11, color: COL.mute });
  const [s1, s2, s3b] = rows([1.2, 1.2, 1.13]);
  stat(pres, s, box(c2, s1), { big: "0.760 / 0.753", small: "같은 앙상블: 미래 라벨 상한 (운영 불가) / 실제 배포 모델, B 주별 ROC-AUC" });
  stat(pres, s, box(c2, s2), { big: "2.2배", small: "생존 모델의 학습 표본\n5,619건에서 12,129건으로" });
  navyBox(pres, s, box(c2, s3b), { label: "원칙", body: "시점 T의 모델은 T에 알 수 있는 정보만 씁니다. 누수 검증 테스트로 확인합니다.", size: 12 });
}

function s6(pres) {
  const s = frame(pres, {
    num: "2-2", section: "방법론", title: "검증 설계", page: 6,
    msg: msg(["설정은 ", { b: "2월 롤링 CV로만" }, " 고르고, 3월 데이터는 최종 보고에만 썼습니다"]),
    notes: "검증 설계입니다. 1월은 실시간 피처를 쌓는 준비 기간이자 학습 기간이고, 2월을 주 단위 세 구간으로 나눠 모델과 하이퍼파라미터를 골랐습니다. 3월은 보고에만 썼고 선택에는 쓰지 않았습니다. 3월 안에서도 매주 월요일 그날까지 확정된 정보로 다시 학습합니다. 아래 그래프는 학습 방식에 따른 차이를 한 줄로 이은 것입니다. LightGBM을 3월 1일에 한 번만 학습하면 B 0.708, 매주 재학습하면 0.737, 여기에 생존 모델 앙상블을 더하면 0.753입니다. 상한은 같은 모델끼리 비교합니다. LightGBM은 매주 재학습 0.737 대 미래 라벨 0.758이고, 앙상블은 0.753 대 0.760입니다. 운영 조건의 앙상블이 같은 앙상블 상한의 99%입니다. 설정을 바꿀 때는 3개 폴드 모두에서 좋아질 때만 교체했습니다. 같은 2월 폴드에서 여러 설정을 시험했으니 CV 수치는 다소 낙관적일 수 있고, 그래서 성능은 3월 수치로 보고합니다.",
  });
  const [r1, r2] = rows([1.55, 3.18]);
  const a = card(pres, s, box(FULLW, r1), { title: "기간 설계", note: "2018년 구매일 기준" });
  const segs = [[3.0, "1월   준비 및 학습", COL.gray, COL.ink], [1.4, "CV 1   2/5~2/12", COL.blue, COL.navyD], [1.4, "CV 2   2/12~2/19", COL.blue, COL.navyD], [1.4, "CV 3   2/19~3/1", COL.blue, COL.navyD], [4.4, "평가   3/1~3/31, 매주 월요일 재학습", COL.navy, COL.white]];
  const sc = cols(segs.map(x => x[0]), a.x, a.x + a.w, 0.04);
  segs.forEach(([, label, f, c], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: sc[i].x, y: a.y, w: sc[i].w, h: 0.44, fill: { color: f }, line: { color: f, width: 0 } });
    t(s, label, { x: sc[i].x, y: a.y, w: sc[i].w, h: 0.44, fontSize: 11.5, bold: true, color: c, align: "center", valign: "middle" });
  });
  t(s, "모델, 하이퍼파라미터, 피처 구성 선택", { x: sc[1].x, y: a.y + 0.5, w: sc[3].x + sc[3].w - sc[1].x, h: 0.28, fontSize: 11.5, color: COL.sub, align: "center" });
  t(s, "보고 전용 (선택에 사용하지 않음)", { x: sc[4].x, y: a.y + 0.5, w: sc[4].w, h: 0.28, fontSize: 11.5, color: COL.navy, bold: true, align: "center" });

  const [c1, c2] = cols([7.4, 4.69]);
  const b = card(pres, s, box(c1, r2), { title: "학습 방식별 3월 주별 ROC-AUC", note: "같은 데이터, 같은 평가" });
  const labs = ["LightGBM\n3/1 한 번", "LightGBM\n매주 재학습", "LightGBM\n미래 라벨 상한", "앙상블 (최종)\n매주 재학습", "앙상블\n미래 라벨 상한"];
  s.addChart(pres.charts.BAR, [
    { name: "A 결제 승인 직후", labels: labs, values: [0.687, 0.705, 0.732, 0.723, 0.730] },
    { name: "B 물류 인계 직후", labels: labs, values: [0.708, 0.737, 0.758, 0.753, 0.760] },
  ], chartOpts({ x: b.x, y: b.y, w: b.w, h: b.h, barDir: "col", chartColors: [COL.blue, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: ".000", dataLabelFontSize: 10, valAxisMinVal: 0.6, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", barGapWidthPct: 60, catAxisLabelFontSize: 10.5 }));
  const c = card(pres, s, box(c2, r2), { title: "평가와 선택 기준" });
  [["주별 지표", "주마다 따로 계산해 평균합니다. 운영 판단이 주 단위라서입니다."],
   ["확률 보정", "예상 지연 건수와 안내일에 쓰려고 ECE를 함께 봅니다."],
   ["교체 규칙", "3개 폴드 모두 좋아질 때만 교체했습니다. 이 규칙을 통과한 아이디어만 채택했습니다."]].forEach(([h, d], i) => {
    const y = c.y + i * (c.h / 3);
    circle(pres, s, c.x, y, i + 1, 0.32);
    t(s, h, { x: c.x + 0.48, y: y - 0.01, w: c.w - 0.48, h: 0.32, fontSize: 12.5, bold: true, color: COL.navy, valign: "middle" });
    t(s, d, { x: c.x + 0.48, y: y + 0.34, w: c.w - 0.48, h: 0.55, fontSize: 11.5, color: COL.ink });
  });
}

function s7(pres) {
  const s = frame(pres, {
    num: "2-1", section: "방법론", title: "배송 중 주문까지 학습", page: 5,
    msg: msg([{ b: "아직 도착하지 않은 주문에서 배우는 것" }, "이 성능 향상의 주된 이유입니다"]),
    notes: "이 발표의 핵심 아이디어입니다. 왼쪽 그림의 세 주문을 보겠습니다. 3월 1일에 모델을 학습한다고 할 때, 1번은 정시에 도착해 소요일을 정확히 압니다. 2번은 예정일을 넘겨 도착한 지연 주문입니다. 3번은 아직 배송 중이라 결과를 모릅니다. 분류 모델은 3번 같은 주문을 버려야 하는데, 바로 이 주문들이 지금의 정체를 가장 잘 보여 줍니다. 생존 모델은 3번을 '지금까지 12일 넘게 걸렸다'는 구간 정보로 씁니다. 이것을 중도절단이라고 합니다. 쉽게 말하면 주문마다 도착까지 걸릴 일수의 분포를 배우고, 그 분포가 예정일을 넘을 확률을 지연 확률로 씁니다. 오른쪽이 근거입니다. 모델과 피처와 설정은 그대로 두고 학습 표본만 바꿨더니, 중도절단을 쓸 때 A의 AUC가 0.670 또는 0.683에서 0.715로 올랐고 B도 같은 방향이었습니다.",
  });
  const [c1, c2] = cols([6.2, 5.89]);
  const a = card(pres, s, box(c1, FULLH), { title: "세 주문으로 본 중도절단", note: "3월 1일 학습 시점 기준" });
  const lw = a.w, cutX = a.x + lw * 0.74, X = f => a.x + lw * f;
  t(s, "3/1 학습 시점", { x: cutX - 0.8, y: a.y - 0.04, w: 1.6, h: 0.26, fontSize: 11, color: COL.sub, align: "center", bold: true });
  s.addShape(pres.shapes.LINE, { x: cutX, y: a.y + 0.24, w: 0, h: 2.35, line: { color: COL.sub, width: 1.25, dashType: "dash" } });
  const ords = [
    ["주문 1  배송 완료, 정시", "소요일을 정확히 앎", 0.02, 0.42, null],
    ["주문 2  배송 완료, 지연", "예정일을 넘긴 만큼 빨간색", 0.12, 0.66, 0.52],
    ["주문 3  아직 배송 중", "'12일보다 오래 걸린다'만 앎", 0.36, null, null],
  ];
  ords.forEach(([name, desc, x0, x1, due], i) => {
    const y = a.y + 0.38 + i * 0.75;
    t(s, [{ text: name, options: { bold: true, color: COL.navy } }, { text: `   ${desc}`, options: { color: COL.sub, fontSize: 11 } }], { x: a.x, y, w: lw, h: 0.28, fontSize: 12 });
    const by = y + 0.32;
    if (x1) {
      s.addShape(pres.shapes.RECTANGLE, { x: X(x0), y: by, w: X(due || x1) - X(x0), h: 0.2, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 } });
      if (due) s.addShape(pres.shapes.RECTANGLE, { x: X(due), y: by, w: X(x1) - X(due), h: 0.2, fill: { color: COL.red }, line: { color: COL.red, width: 0 } });
      s.addShape(pres.shapes.OVAL, { x: X(x1) - 0.12, y: by - 0.02, w: 0.24, h: 0.24, fill: { color: COL.white }, line: { color: due ? COL.red : COL.navy, width: 2 } });
    } else {
      s.addShape(pres.shapes.RECTANGLE, { x: X(x0), y: by, w: cutX - X(x0), h: 0.2, fill: { color: COL.blue }, line: { color: COL.blue, width: 0 } });
      s.addShape(pres.shapes.LINE, { x: cutX, y: by + 0.1, w: a.x + lw - cutX, h: 0, line: { color: COL.blue, width: 2.25, dashType: "dash", endArrowType: "triangle" } });
    }
  });
  const fy = a.y + 2.85;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: a.x, y: fy, w: a.w, h: 0.82, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 }, rectRadius: 0.05 });
  t(s, [{ text: "ln(소요시간) ~ N(μ(x), σ),  XGBoost AFT", options: { breakLine: true } }, { text: "P(지연) = 1 − Φ((ln τ − μ) / σ),  τ = 판단 시점부터 예정일 다음날까지", options: {} }],
    { x: a.x + 0.15, y: fy, w: a.w - 0.3, h: 0.82, fontSize: 12, bold: true, color: COL.navy, valign: "middle", lineSpacingMultiple: 1.2 });
  t(s, [{ text: "분류 모델은 주문 3을 버리고, 생존 모델은 씁니다. ", options: { bold: true, color: COL.navy } }, { text: "쉽게 말해 주문마다 도착까지 걸릴 일수의 분포를 배우고, 그 분포가 예정일을 넘을 확률을 지연 확률로 씁니다.", options: { color: COL.ink } }], { x: a.x, y: fy + 0.92, w: a.w, h: 0.6, fontSize: 11.5 });

  const [r1, r2] = rows([3.3, 1.43]);
  const b = card(pres, s, box(c2, r1), { title: "학습 표본만 바꾼 비교", note: "모델, 피처, 설정은 동일" });
  const labs = ["수령 완료 주문만", "예정일이 지난 주문만", "배송 중 주문 중도절단"];
  s.addChart(pres.charts.BAR, [
    { name: "A 결제 승인 직후", labels: labs, values: [0.683, 0.670, 0.715] },
    { name: "B 물류 인계 직후", labels: labs, values: [0.723, 0.708, 0.747] },
  ], chartOpts({ x: b.x, y: b.y, w: b.w, h: b.h, barDir: "col", chartColors: [COL.blue, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 11, valAxisMinVal: 0.6, valAxisMaxVal: 0.78, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", barGapWidthPct: 55, catAxisLabelFontSize: 10.5 }));
  const [k1, k2] = cols([1, 1], c2.x, c2.x + c2.w);
  stat(pres, s, box(k1, r2), { big: "+0.04", small: "분류 모델과 같은 표본 대비 3월 주별 AUC" });
  stat(pres, s, box(k2, r2), { big: "0.19", small: "평균 예측 지연 확률 (실제 0.19)" });
}

function s8(pres) {
  const s = frame(pres, {
    num: "2-3", section: "방법론", title: "모델 비교", page: 7,
    msg: msg(["피처 4개짜리 단순 모델보다도 ", { b: "LightGBM과 생존 모델의 앙상블이 두 시점 모두 높았습니다" }]),
    notes: "비교 모델은 일곱 개입니다. 경로별 과거 지연율 규칙, 피처 4개만 쓰는 단순 모델, 로지스틱 회귀, 랜덤 포레스트, LightGBM, 생존 모델, 그리고 LightGBM과 생존 모델의 순위 가중 평균 앙상블입니다. 모든 모델은 같은 입력과 같은 분할, 같은 지표를 씁니다. 단순 모델은 약속 일수, 거리, 같은 주 여부, 고객 주의 최근 지연율 네 개만 씁니다. 경로 규칙은 약한 기준이라 이 모델을 더 넣었습니다. 단순 모델은 B 0.690으로 경로 규칙보다 꽤 높고, 앙상블은 여기서 0.063을 더 올립니다. 상위 10% 정밀도로는 43.6%에서 51.5%가 됩니다. 순위에는 앙상블을, 확률이 필요한 곳에는 보정이 가장 좋은 생존 모델 확률을 씁니다. 세부 표는 부록 A1에 있습니다.",
  });
  const [r1, r2] = rows([3.55, 1.18]);
  const a = card(pres, s, box(FULLW, r1), { title: "3월 주별 ROC-AUC", note: "같은 입력·분할·지표. 앙상블 = 순위 가중 평균, B는 LightGBM 0.4 : 생존 0.6 (2월 CV로 선택)" });
  const labels = ["경로 규칙", "단순 4-피처", "로지스틱", "랜덤포레스트", "LightGBM", "생존(AFT)", "앙상블 (최종)"];
  s.addChart(pres.charts.BAR, [
    { name: "A 결제 승인 직후", labels, values: [0.643, 0.681, 0.677, 0.690, 0.705, 0.715, 0.723] },
    { name: "B 물류 인계 직후", labels, values: [0.643, 0.690, 0.620, 0.725, 0.737, 0.747, 0.753] },
  ], chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h, barDir: "col", chartColors: [COL.blue, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: ".000", dataLabelFontSize: 11, valAxisMinVal: 0.55, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", barGapWidthPct: 45, catAxisLabelFontSize: 11.5 }));
  const why = [
    ["단순 모델 대비", "피처 4개 모델은 B 0.690. 나머지 피처와 앙상블이 +0.063, 상위 10% 정밀도 43.6%에서 51.5%로"],
    ["순위와 확률의 분담", "순위는 앙상블, 확률은 생존 모델. 앙상블 상위 5%는 모두 생존 확률 상위 20% 안이라 엇갈리지 않음"],
    ["선택하지 않은 모델", "랜덤 포레스트는 확률이 부풀고 (ECE 0.30), 로지스틱은 정체기에 무너짐. 상세는 부록 A1"],
  ];
  cols([1, 1, 1]).forEach((c, i) => {
    const inner = card(pres, s, box(c, r2), { fill: COL.fillL });
    t(s, why[i][0], { x: inner.x, y: inner.y - 0.06, w: inner.w, h: 0.3, fontSize: 12.5, bold: true, color: COL.navy });
    t(s, why[i][1], { x: inner.x, y: inner.y + 0.26, w: inner.w, h: 0.52, fontSize: 11.5, color: COL.ink });
  });
}

function s9(pres) {
  const s = frame(pres, {
    num: "A17", section: "부록", title: "결과의 신뢰성", page: "A17",
    msg: msg(["앙상블의 우위는 ", { b: "부트스트랩, 롤링 평가, 시드 변경" }, "에서 유지됐고, 처음 보는 21주에서도 규칙을 앞섰습니다"]),
    notes: "결과가 우연이 아닌지 세 가지로 확인했습니다. 두 번째로 좋은 생존 모델 단독과도 비교했는데, AUC 차이는 0.006으로 작지만 95% 구간이 0.002에서 0.009로 0을 넘습니다. 운영 비용은 늘지 않습니다. 생존 모델은 확률과 약속 엔진에 어차피 필요하고, LightGBM은 같은 피처로 매주 함께 학습되므로 순위를 섞는 계산만 더해집니다. 그리고 지역 같은 세그먼트 안에서는 앙상블이 생존 단독보다 최대 0.02 높습니다. 같은 날 주문은 운송 상황을 공유하므로 날짜 단위로 복원 추출하는 블록 부트스트랩을 1,000회 했고, B에서 앙상블이 LightGBM보다 0.015 높으며 신뢰구간이 0을 포함하지 않습니다. 오른쪽 그래프는 평온기, 정체기, 회복기를 포함한 8주입니다. 8주 모두에서 앙상블이 LightGBM과 경로 규칙보다 높았습니다. 시드 변동은 모델 간 차이의 10분의 1 수준입니다. 라벨 정의를 바꿔 본 민감도와 순위 계산 방식 비교는 부록 A2에 있습니다. 마지막으로 세 달만으로는 부족하다는 지적에 답하려고, 대회 데이터의 원본 공개 데이터로 4월부터 8월까지 21주를 만들어 같은 모델을 재튜닝 없이 돌렸습니다. B 앙상블 0.810, 경로 규칙 0.600이고 21주 중 20주에서 규칙보다 높았습니다. 상세는 부록 A9입니다.",
  });
  const [c1, c2] = cols([3.8, 8.29]);
  const [r1, r2, r3, r4] = rows([1, 1, 1, 1]);
  stat(pres, s, box(c1, r1), { big: "+0.015", small: "LightGBM 대비 B AUC, 95% CI [0.008, 0.023]\n생존 단독 대비도 +0.006 [0.002, 0.009]" });
  stat(pres, s, box(c1, r2), { big: "8 / 8주", small: "앙상블이 LightGBM과 규칙보다 높았던 주 (2/5~3/31)" });
  stat(pres, s, box(c1, r3), { big: "±0.001", small: "앙상블의 시드 5개 표준편차\n모델 간 차이의 약 10분의 1" });
  stat(pres, s, box(c1, r4), { big: "0.810", small: "같은 원천의 미래 기간 4~8월 21주 B AUC\n규칙 0.600, 재튜닝 없음, 20/21주 우위 (A9)" });
  const b = card(pres, s, box(c2, FULLH), { title: "8주 롤링 평가", note: "B 물류 인계 직후, 주별 ROC-AUC" });
  const wk = ["2/5", "2/12", "2/19", "2/26", "3/1", "3/8", "3/15", "3/22"];
  s.addChart(pres.charts.LINE, [
    { name: "앙상블", labels: wk, values: [0.725, 0.729, 0.734, 0.732, 0.722, 0.729, 0.764, 0.793] },
    { name: "LightGBM", labels: wk, values: [0.645, 0.676, 0.726, 0.693, 0.707, 0.722, 0.736, 0.780] },
    { name: "경로 규칙", labels: wk, values: [0.480, 0.610, 0.699, 0.647, 0.569, 0.626, 0.665, 0.703] },
  ], chartOpts({ x: b.x, y: b.y, w: b.w, h: b.h - 0.38, chartColors: [COL.navy, COL.blue, COL.gray], lineSize: 2.5, lineDataSymbolSize: 7, valAxisMinVal: 0.45, valAxisMaxVal: 0.85, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.00" }));
  t(s, "2/5~2/26은 2월 CV 구간, 3/1부터는 3월 평가 구간입니다. 2월 말이 정체기, 3월 하순이 회복기입니다.", { x: b.x, y: b.y + b.h - 0.32, w: b.w, h: 0.32, fontSize: 11, color: COL.mute });
}

function s10(pres) {
  const s = frame(pres, {
    num: "3-1", section: "지연 요인", title: "지연을 만드는 조건", page: 8,
    msg: msg(["판매자와 고객 사이의 거리, 그리고 ", { b: "고객 지역의 최근 운송 정체" }, "가 지연 위험을 가장 크게 좌우합니다"]),
    notes: "지연 요인입니다. 왼쪽은 SHAP 중요도 상위 6개입니다. 결제 승인 직후에는 고객 주, 판매자와 고객 사이 거리, 약속 기간이 가장 중요합니다. 물류 인계 직후에는 실시간 피처가 위로 올라옵니다. 고객 주의 최근 지연율, 그리고 남은 일수에서 최근 운송일수를 뺀 여유가 핵심 신호입니다. 오른쪽은 조건별 지연율입니다. 남동부에서 북동부로 가는 경로는 21.7%, 같은 주 안 배송은 6.1%입니다. 판매자가 7일 넘게 인계하지 않으면 25.6%입니다. 이것은 상관관계이고 인과는 아닙니다. 거리와 지역은 구매 시점에 알 수 있으니 약속일에 반영하고, 정체는 실시간 피처와 배송 중 재평가로 추적하고, 인계 지연은 경보로 잡습니다.",
  });
  const [r1, r2] = rows([3.85, 0.88]);
  const [c1, c2] = cols([5.8, 6.29]);
  const a = card(pres, s, box(c1, r1), { title: "SHAP 중요도 상위 6개", note: "설명용 모델 (평가와 분리)" });
  table(s, [
    ["순위", "A 결제 승인 직후", "B 물류 인계 직후"],
    ["1", "고객 주", "고객 주의 최근 지연율"],
    ["2", "판매자와 고객 사이 거리", "남은 일수와 최근 운송일수 차이"],
    ["3", "약속 배송 기간", "전국 최근 지연율"],
    ["4", "예정 기간 안 공휴일 수", "고객 주의 최근 총 소요일"],
    ["5", "약속 영업일 수", "약속 영업일 수"],
    ["6", "운임", "거리"],
  ], { x: a.x, y: a.y, w: a.w, colR: [0.55, 2.2, 2.65], rowH: 0.42, size: 11.5, firstLeft: false, left: [1, 2] });
  const b = card(pres, s, box(c2, r1), { title: "조건별 지연율", note: "전체 기간, %" });
  const labs = ["경로\nSE→NE / 같은 주", "거리\n2,000km+ / 같은 주", "판매자 인계\n7일+ / 1일 이내", "약속 기간\n15~28일 / 14일 이하"];
  s.addChart(pres.charts.BAR, [
    { name: "위험 구간", labels: labs, values: [21.7, 20.9, 25.6, 15.5] },
    { name: "비교 구간", labels: labs, values: [6.1, 6.1, 10.1, 4.3] },
  ], chartOpts({ x: b.x, y: b.y, w: b.w, h: b.h, barDir: "col", chartColors: [COL.red, COL.gray], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMaxVal: 30, valAxisMajorUnit: 10, barGapWidthPct: 55, catAxisLabelFontSize: 10.5 }));
  navyBox(pres, s, box(FULLW, r2), { label: "대응과의 연결", body: ["거리와 지역은 약속일 산정에(13쪽), 정체는 실시간 피처와 배송 중 재평가에(A19), 판매자 인계 지연은 승인 후 5일 경보에(10쪽) 반영합니다."] });
}

module.exports = { cover, summary, s3, s4, s5, s6, s7, s8, s9, s10 };
