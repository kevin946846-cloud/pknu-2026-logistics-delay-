const path = require("path");
const { COL, FONT, G, cols, rows, box, t, frame, msg, card, circle, tag, navyBox, stat, table, chartOpts, bullets } = require("./lib");
const FULLW = { x: G.x0, w: G.x1 - G.x0 };
const FULLH = { y: G.y0, h: G.y1 - G.y0 };
const REPO = "https://github.com/kevin946846-cloud/pknu-2026-logistics-delay-";

function s11(pres) {
  const s = frame(pres, {
    num: "A18", section: "부록", title: "오류 분석", page: "A18",
    msg: msg(["모델이 놓친 지연은 비교적 짧고, ", { b: "SP와 같은 주 안 배송" }, "처럼 지리 정보로 구분하기 어려운 주문에 몰려 있습니다"]),
    notes: "전체 AUC가 지역 집단을 가르는 데서만 나온 것은 아닌지 확인했습니다. 같은 세그먼트 안에서 경로 규칙은 0.56에서 0.61로 떨어지지만 앙상블은 0.63에서 0.69를 유지해, 세그먼트 안에서도 0.04에서 0.11 높습니다. 모델이 어디서 약한지도 확인했습니다. 구분력은 주로 지리 정보에서 나옵니다. 그래서 SP 안이나 같은 주 안 배송처럼 지리 정보가 비슷한 주문끼리는 구분력이 떨어집니다. 매주 상위 20%를 점검했을 때 놓친 지연 739건을 보면 지연 일수가 6일로 포착분 9일보다 짧고, SP 고객과 같은 주 배송 비중이 훨씬 높습니다. 이런 지연은 판매자나 운송사 사정에서 생길 가능성이 큰데, 데이터에 판매자 ID와 운송사 정보가 없어 잡기 어렵습니다. 품목 수나 금액 구간별로는 0.72에서 0.77로 고르게 나와서, 특정 주문 유형에서 무너지지는 않습니다.",
  });
  const [r1, r2] = rows([3.85, 0.88]);
  const [c1, c2] = cols([6.3, 5.79]);
  const a = card(pres, s, box(c1, r1), { title: "세그먼트별 성능", note: "B, 3월 · 세그먼트 안에서도 규칙보다 +0.04~0.11" });
  table(s, [
    ["세그먼트", "주문 수", "지연율", "앙상블 AUC", "경로 규칙"],
    ["SP 외 고객", "4,032", "26.0%", "0.692", "0.573"],
    ["SP 고객", "2,971", "9.4%", "0.646", "0.605"],
    ["다른 주로 배송", "4,417", "25.1%", "0.694", "0.597"],
    ["같은 주 안 배송", "2,586", "8.4%", "0.632", "0.560"],
    ["상품 1개 / 2개+", "6,298 / 705", "19.7 / 12.6%", ".741 / .737", ".634 / .617"],
    ["금액 하위/상위 25%", "1,754 / 1,746", "18.1 / 19.6%", ".769 / .721", ".659 / .614"],
  ], { x: a.x, y: a.y, w: a.w, colR: [1.85, 1.15, 1.15, 1.05, 1.0], rowH: 0.4, size: 11, redCells: [[2, 3], [4, 3]] });
  const b = card(pres, s, box(c2, r1), { title: "포착한 지연과 놓친 지연", note: "매주 상위 20% 점검" });
  const [h1, h2] = cols([1, 1], b.x, b.x + b.w);
  t(s, [{ text: "포착 589건", options: { color: COL.navy, bold: true } }, { text: "  중앙값 9일", options: { color: COL.sub } }], { x: h1.x, y: b.y, w: h1.w, h: 0.3, fontSize: 12 });
  t(s, [{ text: "놓침 739건", options: { color: COL.mute, bold: true } }, { text: "  중앙값 6일", options: { color: COL.sub } }], { x: h2.x, y: b.y, w: h2.w, h: 0.3, fontSize: 12 });
  s.addChart(pres.charts.BAR, [
    { name: "포착", labels: ["3일 이하 경미", "SP 고객", "같은 주 배송"], values: [20, 7, 5] },
    { name: "놓침", labels: ["3일 이하 경미", "SP 고객", "같은 주 배송"], values: [27, 32, 26] },
  ], chartOpts({ x: b.x, y: b.y + 0.38, w: b.w, h: b.h - 0.38, barDir: "col", chartColors: [COL.navy, COL.gray], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0\"%\"", valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 40, barGapWidthPct: 60 }));
  navyBox(pres, s, box(FULLW, r2), { label: "보완 방향", body: ["지금은 승인 후 5일 미인계 경보로 일부를 보완합니다. ", { b: "다음에 수집할 데이터는 판매자 ID와 운송사 추적 기록" }, "입니다. 이력 피처로 지금 놓치는 지연을 잡을 수 있어, 도입과 함께 수집을 시작하는 것을 권합니다."] });
}

function s12(pres) {
  const s = frame(pres, {
    num: "4-1", section: "사전 대응", title: "점검 비율별 효과", page: 9,
    msg: msg(["물류 인계 직후 상위 10%를 점검하면 ", { b: "지연 356건을 찾습니다" }, ". 경로 규칙은 236건, 무작위는 129건입니다"]),
    notes: "실무 효과입니다. 3월에 매주 점검 비율을 바꿔 가며, 점검 목록 안에 실제 지연이 몇 건 있었는지 셌습니다. 3월 4주 동안 상위 10%인 700건을 점검하면 B 앙상블로 골랐을 때 356건, 경로 규칙은 236건, 무작위는 129건입니다. 주당으로는 약 175건을 점검해 지연 약 89건을 찾는 셈입니다. 같은 목록의 나머지 344건은 원래 정시였던 주문, 즉 낭비된 점검입니다. 몇 %를 점검할지는 지연 1건을 미리 잡는 가치가 점검 1건 비용의 몇 배인지로 정합니다. 2배 정도라면 상위 5%, 5배라면 40%까지 넓히는 편이 낫습니다. 이 계산은 대시보드의 점검 인력 화면에서 바로 해 볼 수 있고, 표는 부록 A4에 있습니다. 건수가 아니라 금액 기준 질문이 나오면, 위험 순위 곱하기 금액 정렬이 금액순 정렬보다 지연 노출을 6.4%p 더 잡는다는 부록 A14로 답합니다.",
  });
  const [c1, c2] = cols([8.0, 4.09]);
  const a = card(pres, s, box(c1, FULLH), { title: "점검 목록 안의 실제 지연 건수", note: "3월, 매주 재학습, 지연 총 1,328건" });
  const ks = ["5%  (350건)", "10%  (700건)", "20%  (1,401건)", "30%  (2,101건)"];
  s.addChart(pres.charts.LINE, [
    { name: "B 앙상블", labels: ks, values: [206, 356, 589, 766] },
    { name: "A 앙상블", labels: ks, values: [170, 307, 541, 735] },
    { name: "경로 규칙", labels: ks, values: [120, 236, 449, 632] },
    { name: "무작위", labels: ks, values: [60, 129, 265, 415] },
  ], chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h, chartColors: [COL.navy, COL.blue, COL.faint, COL.frame], lineSize: 2.5, lineDataSymbolSize: 7, valAxisMaxVal: 800, valAxisMajorUnit: 200, catAxisTitle: "3월 점검 비율 (점검 건수)", showCatAxisTitle: true, catAxisTitleFontSize: 11, catAxisTitleColor: COL.sub, catAxisTitleFontFace: FONT }));
  const cx = a.x + 0.75;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx, y: a.y + 0.6, w: 2.35, h: 0.62, fill: { color: COL.white }, line: { color: COL.navy, width: 1 }, rectRadius: 0.05 });
  t(s, "10% 점검 시\n356 vs 236 vs 129건", { x: cx, y: a.y + 0.6, w: 2.35, h: 0.62, fontSize: 12, bold: true, color: COL.navy, align: "center", valign: "middle" });
  const [r1, r2] = rows([1, 1]);
  stat(pres, s, box(c2, r1), { big: "주당 약 89건", small: "상위 10% (주당 약 175건) 점검으로 찾는 지연, 무작위의 2.8배" });
  stat(pres, s, box(c2, r2), { big: "344건", small: "같은 목록의 정시 주문. 편익이 점검 비용의 2배면 5%, 5배면 40% 점검이 최적 (A4)" });
}

function s13(pres) {
  const s = frame(pres, {
    num: "4-2", section: "사전 대응", title: "운영 플레이북", page: 10,
    msg: msg(["예측 결과를 ", { b: "누가, 언제, 무엇을 할지" }, "로 묶은 운영 플레이북입니다"]),
    notes: "예측을 누가 언제 어떻게 쓰는지 한 장에 정리했습니다. 결제 승인 직후에는 운영 담당이 위험 순위와 지연 확률을 보고, 상위 5에서 10%에 지연 가능성을 미리 알리고 판매자에게 당일 출고를 요청합니다. 이때 알려 줄 수정 예정일은 A19에서 말씀드린 대로 정체기에도 정시율을 지키는 약속 엔진 값으로 정합니다. 승인 후 5일이 지나도 인계되지 않으면 판매자 관리 담당이 경보를 받아 독촉하거나 재배정합니다. 이 경보 대상의 지연율은 20.1%로 나머지 11.5%의 두 배 가까이 됩니다. 인계 직후에는 운송사 담당이 상위 주문을 우선 처리하고 추적합니다. 배송 중에는 고객 응대 담당이 매일 재평가한 확률로 예정일 2에서 5일 전에 재안내합니다. 구매 시점의 약속일은 주간 점검에서 목표 정시율에 맞춰 정합니다. 이 다섯 가지가 모두 대시보드 화면으로 나옵니다.",
  });
  const [r1, r2] = rows([3.75, 0.98]);
  const a = card(pres, s, box(FULLW, r1));
  table(s, [
    ["시점", "담당", "시스템 출력", "조치", "주기"],
    ["결제 승인 직후 (A)", "운영 담당", "위험 순위, 지연 확률", "상위 5~10%: 고객에게 지연 가능성 사전 안내 (수정 예정일은 약속 엔진 기준), 판매자 당일 출고 요청", "매일"],
    ["승인 후 5일 미인계", "판매자 관리", "인계 지연 경보", "판매자 독촉 또는 재배정", "매일"],
    ["물류 인계 직후 (B)", "운송사 담당", "위험 순위, 위험 사유 3개", "상위 5~10%: 우선 처리와 추적", "매일"],
    ["배송 중", "고객 응대", "재평가한 지연 확률", "예정일 2~5일 전에 재안내", "매일"],
    ["구매 시점", "가격·약속 담당", "목표 정시율에 맞춘 약속일", "권역별 약속일 설정 (13쪽)", "주간 점검"],
  ], { x: a.x, y: a.y, w: a.w, colR: [1.75, 1.3, 2.35, 4.6, 0.9], rowH: 0.55, size: 12, left: [2, 3], hl: [] });
  const [k1, k2, k3] = cols([1, 1, 1]);
  [[k1, "20.1%", "5일 미인계 경보 대상의 지연율 (그 외 11.5%)"], [k2, "59%", "인계 직후 상위 5%의 실제 지연 비율"], [k3, "0.826", "배송 중 재평가 AUC (판단 시점 0.715)"]].forEach(([c, big, sm]) => {
    const inner = card(pres, s, box(c, r2), { fill: COL.fillL });
    t(s, big, { x: inner.x, y: inner.y - 0.05, w: 1.3, h: inner.h + 0.1, fontSize: 22, bold: true, color: COL.navy, valign: "middle" });
    t(s, sm, { x: inner.x + 1.35, y: inner.y - 0.05, w: inner.w - 1.35, h: inner.h + 0.1, fontSize: 11.5, color: COL.sub, valign: "middle" });
  });
}

function s14(pres) {
  const s = frame(pres, {
    num: "4-3", section: "사전 대응", title: "효과 시나리오", page: 11,
    msg: msg(["재안내는 날짜만 옮기므로 효과를 둘로 나눴고, 운송을 평소 속도로만 맞춰도 ", { b: "점검 대상 지연의 약 3분의 1" }, "을 막습니다"]),
    notes: "효과를 과장하지 않으려고 두 가지로 나눴습니다. 왼쪽은 약속 변경 효과입니다. 고위험 상위 10%에 기존보다 7일 늦은 날짜를 미리 알리면, 안내 100건당 22.6건이 약속을 지킨 것으로 바뀝니다. 하지만 실제 배송은 하루도 빨라지지 않습니다. 원래 늦었을 고객은 미리 알게 되어 이득이고, 원래 정시였던 344명은 필요 없이 늦은 날짜를 듣는 손해를 봅니다. 오른쪽은 운영 효과입니다. 며칠을 당길 수 있는지 임의로 정하지 않고, 주문마다 실제로 기록된 지연만큼만 줄일 수 있다고 봤습니다. 운송사 우선 처리로 운송 시간을 같은 경로, 같은 주의 평소 속도로 맞추면, 점검 대상 지연 356건 중 111건, 약 3분의 1을 막을 수 있습니다. 무작위 목록은 80건이라 약 1.4배입니다. 늦을 주문을 찾는 효율 2.8배보다 낮은데, 모델이 고르는 지연은 중앙값 9일의 심각한 지연이라 평소 속도로 당겨도 못 막는 경우가 많기 때문입니다. 이런 주문은 날짜를 다시 알리는 쪽이 맞는 대응이라, 두 효과를 나눠 운영합니다. 허브가 막힌 상황이면 우리 주문을 당기는 만큼 다른 주문이 밀릴 수 있어서 이것도 계산했습니다. 당긴 시간의 절반을 같은 경로의 다른 주문이 떠안아도 순감소는 82에서 92건이고, 완전히 제로섬이면 47에서 67건까지 줄어 무작위와의 차이가 사라질 수 있습니다. 그래서 파일럿에서 경로별 처리량을 함께 잽니다. 이것은 상한이고, 실제 효과는 아래 세 단계로 재겠습니다. 먼저 2주 동안 목록만 만들고 조치는 하지 않는 섀도 운영으로 목록의 정밀도와 하루 업무량을 확인합니다. 다음 2주는 점검 목록이 가장 많은 리우데자네이루 한 주에서 실제로 조치해 봅니다. 주당 약 76건을 점검하고 그중 약 43건이 실제 지연인 규모라, 효과를 증명하기보다 연락과 처리에 걸리는 시간, 운송사 응답을 재는 단계입니다. 마지막으로 전 권역 A/B 테스트를 합니다. 고객 안내는 주문 단위로 배정하지만, 운송 우선 처리는 같은 허브의 다른 주문을 늦출 수 있어 처리군과 대조군이 서로 영향을 주므로 경로 묶음 단위로 배정합니다. 지연율 50%에서 45%를 검정력 80%로 보려면 그룹당 약 1,560건, 상위 20% 점검 기준 약 9주가 걸립니다. 리뷰는 예정일 무렵 바로 들어오므로 1~2점 리뷰 비율을 보조 지표로 함께 봅니다.",
  });
  const [r1, r2] = rows([3.55, 1.18]);
  const [c1, c2] = cols([5.6, 6.49]);
  const a = card(pres, s, box(c1, r1), { title: "약속 변경 효과: 배송은 그대로, 날짜만 +7일", note: "3월 시뮬레이션" });
  s.addChart(pres.charts.BAR, [{ name: "안내 100건당", labels: ["B 앙상블", "경로 규칙", "무작위"], values: [22.6, 11.6, 9.4] }],
    chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h - 0.62, barDir: "bar", chartColors: [COL.navy, COL.faint, COL.frame], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"건\"", dataLabelFontSize: 12, valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 28, barGapWidthPct: 40, catAxisLabelFontSize: 12 }));
  t(s, "상위 10% 안내 100건당 약속을 지킨 것으로 바뀌는 건수. 안내 700건 중 344건은 원래 정시였던 고객입니다.", { x: a.x, y: a.y + a.h - 0.58, w: a.w, h: 0.58, fontSize: 11.5, color: COL.sub });
  const b = card(pres, s, box(c2, r1), { title: "운영 효과: 기록된 지연만큼 당긴다면", note: "700건 점검, 상한, 현장 미검증" });
  const lv = ["목록 안 실제 지연", "B 운송을\n평소 속도로", "A 인계 1일 +\n운송 평소 속도"];
  s.addChart(pres.charts.BAR, [
    { name: "모델이 고른 목록", labels: lv, values: [356, 111, 132] },
    { name: "무작위 목록", labels: lv, values: [129, 80, 88] },
  ], chartOpts({ x: b.x, y: b.y, w: b.w, h: b.h - 0.66, barDir: "col", chartColors: [COL.navy, COL.frame], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0\"건\"", dataLabelFontSize: 11, valAxisMaxVal: 400, valAxisMajorUnit: 100, barGapWidthPct: 50, catAxisLabelFontSize: 11 }));
  t(s, [{ text: "허브 용량 제약  ", options: { bold: true, color: COL.navy } }, { text: "당긴 시간의 절반을 같은 경로의 다른 주문이 떠안아도 순감소 82~92건, 완전 제로섬이면 47~67건\n", options: { color: COL.ink } }, { text: "평소 속도 = 같은 경로·같은 주 운송 중앙값. A 목록의 실제 지연은 307건 (부록 A7)", options: { color: COL.mute } }], { x: b.x, y: b.y + b.h - 0.6, w: b.w, h: 0.6, fontSize: 11 });
  const steps = [
    ["0단계 · 2주", "섀도 운영", "전 권역 목록만 매일 생성, 조치 없음. 목록 정밀도와 하루 업무량 확인"],
    ["1단계 · 2주", "1개 주 파일럿 (RJ)", "점검 주당 약 76건(지연 약 43건). 연락·처리 시간과 운송사 응답 측정"],
    ["2단계 · 약 9주", "전 권역 A/B 테스트", "고객 안내는 주문 단위, 운송 개입은 경로 묶음 단위로 무작위 배정(같은 허브 간섭 방지). 지연율 50→45%에 그룹당 약 1,560건. 보조: 1~2점 리뷰"],
  ];
  cols([1, 1, 1.35]).forEach((c, k) => {
    const inner = card(pres, s, box(c, r2), { fill: k === 2 ? COL.navy : COL.fillL });
    const fg = k === 2 ? COL.white : COL.navy;
    t(s, [{ text: steps[k][0] + "   ", options: { bold: true, color: k === 2 ? "AFC6E9" : COL.sub } }, { text: steps[k][1], options: { bold: true, color: fg } }], { x: inner.x, y: inner.y - 0.08, w: inner.w, h: 0.3, fontSize: 12 });
    t(s, steps[k][2], { x: inner.x, y: inner.y + 0.22, w: inner.w, h: inner.h - 0.18, fontSize: 11, color: k === 2 ? COL.white : COL.ink, valign: "top" });
  });
}

function s15(pres) {
  const s = frame(pres, {
    num: "A19", section: "부록", title: "배송 중 재평가와 모니터링", page: "A19",
    msg: msg(["배송 중인 주문은 ", { b: "매일 위험도를 다시 계산" }, "하고, 예측이 실제와 어긋나는 시기는 모니터링으로 감지합니다"]),
    notes: "생존 모델의 장점을 운영에 하나 더 씁니다. 판단 시점 이후 며칠이 지나도 도착하지 않았다면, 지연 확률을 조건부 생존확률로 갱신할 수 있습니다. 재학습이 필요 없습니다. 이미 예정일이 지나 지연이 확정된 주문은 빼고 평가했는데도 8개 비교 모두에서 순위가 좋아졌고, B의 3월 19일 모델을 26일에 재평가하면 0.715에서 0.826이 됩니다. 오른쪽은 운영 모니터링입니다. 주문 속성 분포 변화를 PSI로 보면 약속 기간 PSI가 2월 19일 주에 0.25로 경보 수준이었습니다. 3월 지연 급증의 주원인을 약 2주 먼저 감지한 셈입니다. 또 예상 지연 건수를 실제 지연 건수로 나눈 비율이 3월 초 0.5에서 말 1.35로 움직였습니다. 정체 정점에는 실제의 절반만 예상했고, 회복기에는 과하게 예상했다는 뜻입니다. 3월 전체로는 ECE가 좋아 보이지만 주별로는 이렇게 흔들립니다. 80% 안전 예정일도 정체 정점 주에는 64%만 맞았습니다. 이 비율이 0.8에서 1.25를 벗어나면 확률을 다시 보정하고, 순위 기반 점검은 그대로 유지합니다.",
  });
  const [c1, c2] = cols([6.4, 5.69]);
  const a = card(pres, s, box(c1, FULLH), { title: "배송 중 재평가  P(지연 | 미수령) = S(τ) / S(e)", note: "B, 예정일 전 주문" });
  const lab = ["3/5 → 3/8", "3/5 → 3/12", "3/19 → 3/22", "3/19 → 3/26"];
  s.addChart(pres.charts.BAR, [
    { name: "판단 시점 확률", labels: lab, values: [0.655, 0.647, 0.730, 0.715] },
    { name: "재평가 확률", labels: lab, values: [0.680, 0.692, 0.795, 0.826] },
  ], chartOpts({ x: a.x, y: a.y, w: a.w, h: a.h - 0.8, barDir: "col", chartColors: [COL.gray, COL.navy], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: ".000", dataLabelFontSize: 10.5, valAxisMinVal: 0.5, valAxisMaxVal: 0.9, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", barGapWidthPct: 55, catAxisTitle: "모델 기준일 → 재평가일 (ROC-AUC)", showCatAxisTitle: true, catAxisTitleFontSize: 11, catAxisTitleColor: COL.sub, catAxisTitleFontFace: FONT }));
  t(s, [{ text: "8개 비교 모두 AUC가 0.01~0.11 올랐습니다.", options: { bold: true, color: COL.navy, breakLine: true } }, { text: "재학습 없이 매일 갱신해 재안내 대상을 업데이트합니다.", options: { color: COL.ink } }],
    { x: a.x, y: a.y + a.h - 0.7, w: a.w, h: 0.7, fontSize: 12 });
  const [r1, r2] = rows([3.3, 1.43]);
  const b = card(pres, s, box(c2, r1), { title: "운영 모니터링", note: "3월 시뮬레이션" });
  circle(pres, s, b.x, b.y, 1, 0.32);
  t(s, "주문 속성 분포 변화 (PSI)", { x: b.x + 0.48, y: b.y - 0.01, w: b.w - 0.48, h: 0.32, fontSize: 12.5, bold: true, color: COL.navy, valign: "middle" });
  t(s, [{ text: "약속 기간 PSI가 2/19 주에 0.25. ", options: { bold: true, color: COL.navy } }, { text: "3월 급증의 주원인을 약 2주 먼저 포착했습니다.", options: { color: COL.ink } }], { x: b.x + 0.48, y: b.y + 0.36, w: b.w - 0.48, h: 0.6, fontSize: 12 });
  circle(pres, s, b.x, b.y + 1.08, 2, 0.32);
  t(s, "예상 지연 건수 ÷ 실제 지연 건수", { x: b.x + 0.48, y: b.y + 1.07, w: b.w - 0.48, h: 0.32, fontSize: 12.5, bold: true, color: COL.navy, valign: "middle" });
  const rr = [["3/5 주", 0.51], ["3/12 주", 0.64], ["3/19 주", 1.11], ["3/26 주", 1.35]];
  cols([1, 1, 1, 1], b.x + 0.48, b.x + b.w, 0.12).forEach((c, i) => {
    const [w, v] = rr[i], bad = v < 0.8 || v > 1.25, y = b.y + 1.5;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: c.x, y, w: c.w, h: 0.85, fill: { color: bad ? COL.fillL : COL.fillB }, line: { color: bad ? COL.sub : COL.fillB, width: 1 }, rectRadius: 0.05 });
    t(s, v.toFixed(2), { x: c.x, y: y + 0.05, w: c.w, h: 0.45, fontSize: 17, bold: true, color: COL.navy, align: "center", valign: "middle" });
    t(s, w, { x: c.x, y: y + 0.52, w: c.w, h: 0.28, fontSize: 11, color: COL.sub, align: "center" });
  });
  navyBox(pres, s, box(c2, r2), { label: "운영 규칙", body: "비율이 0.8~1.25를 벗어나면 확률을 다시 보정하고 순위 기반 점검은 유지합니다. 정체기엔 80% 안전 예정일 적중률이 64%까지 떨어져, 고객 약속은 PromiseEngine으로 정합니다 (부록 A8).", size: 11.5 });
}

function s16(pres) {
  const s = frame(pres, {
    num: "4-4", section: "사전 대응", title: "운영 도구", page: 12,
    msg: msg(["기준일과 판단 시점을 고르면 ", { b: "그날까지의 정보로 학습해 점검 리스트를 만드는 대시보드" }, "를 구현했습니다"]),
    notes: "현장에서 바로 쓸 수 있게 Streamlit 대시보드로 만들었습니다. 왼쪽은 3월 12일 물류 인계 직후 점검 리스트 화면입니다. 기준일을 고르면 그날 0시까지 알 수 있는 정보만으로 모델을 학습하고, 그날 인계된 339건 중 상위 20%인 67건을 위험 순위, 지연 확률, 80% 안전 예정일, 권장 조치, 위험 사유와 함께 보여 줍니다. 사후 확인으로는 목록의 실제 지연율이 60%로, 당일 전체 29%의 두 배였습니다. 다른 화면에서는 배송 중 주문 재평가, 목표 정시율에 따른 약속일 계산, 주당 점검 가능 건수에 따른 포착 건수를 바로 볼 수 있습니다. 오른쪽은 같은 화면 아래의 주문 한 건 설명입니다. 첫 줄 주문은 예정일이 3월 14일인데 예상 수령일이 21일이라 7일이 부족하고, 그래서 지연 확률이 0.96입니다. 막대는 생존 모델의 TreeSHAP 기여로, 다른 주로 가는 배송이 소요시간을 21% 늘렸다는 식으로 읽습니다. 운영자는 왜 위험한지와 무엇을 할지를 한 화면에서 봅니다. 화면마다 4초 안팎이 걸리고, 대시보드가 오류 없이 뜨는지도 자동 테스트로 확인합니다. 앱은 모델 출력을 보여 주는 도구이고, 사업 효과를 증명한 것은 아닙니다.",
  });
  const a = card(pres, s, box(FULLW, FULLH), { title: "일일 점검 리스트 화면", note: "2018-03-12, B 물류 인계 직후" });
  const stats = [["339건", "당일 인계 주문"], ["67건", "점검 목록 (상위 20%)"], ["78건", "예상 지연 (당일)"], ["60%", "사후 확인: 목록의 실제 지연율 (당일 전체 29%)"]];
  cols([1, 1, 1, 1.7], a.x, a.x + a.w, 0.2).forEach((c, k) => {
    t(s, stats[k][0], { x: c.x, y: a.y - 0.05, w: c.w, h: 0.45, fontSize: 20, bold: true, color: COL.navy });
    t(s, stats[k][1], { x: c.x, y: a.y + 0.4, w: c.w, h: 0.3, fontSize: 11, color: COL.sub });
  });
  const iw = 6.15, ih = iw * 472 / 1160, ix = a.x, iy = a.y + 0.82;
  s.addImage({ path: path.join(__dirname, "app_table_l.png"), x: ix, y: iy, w: iw, h: ih, altText: "대시보드 점검 리스트 표: 주문별 위험 백분위, 지연 확률, 현재 예정일, 80% 안전 예정일" });
  s.addShape(pres.shapes.RECTANGLE, { x: ix, y: iy, w: iw, h: ih, fill: { type: "none" }, line: { color: COL.lineL, width: 0.75 } });
  s.addShape(pres.shapes.RECTANGLE, { x: ix, y: iy + ih * 54 / 472, w: iw, h: ih * 53 / 472, fill: { type: "none" }, line: { color: COL.red, width: 1.5 } });
  const rx = ix + iw + 0.3, rw = a.x + a.w - rx;
  t(s, [{ text: "주문 한 건 설명", options: { bold: true, color: COL.navy } }, { text: "   빨간 줄 주문, 대시보드 같은 화면 아래", options: { color: COL.mute } }], { x: rx, y: iy - 0.04, w: rw, h: 0.3, fontSize: 12.5 });
  const mets = [["현재 예정일", "3/14", COL.navy], ["예상 수령 (중앙값)", "3/21", COL.red], ["80% 완료(내부)", "3/30", COL.navy], ["지연 확률", "0.96", COL.red]];
  cols([1, 1.15, 1.1, 0.8], rx, rx + rw, 0.1).forEach((c, k) => {
    t(s, mets[k][0], { x: c.x, y: iy + 0.34, w: c.w, h: 0.26, fontSize: 10, color: COL.mute });
    t(s, mets[k][1], { x: c.x, y: iy + 0.58, w: c.w, h: 0.4, fontSize: 18, bold: true, color: mets[k][2] });
  });
  t(s, "예정일보다 7일 늦음", { x: cols([1, 1.15, 1.1, 0.8], rx, rx + rw, 0.1)[1].x, y: iy + 0.96, w: 1.6, h: 0.24, fontSize: 10, bold: true, color: COL.red });
  s.addChart(pres.charts.BAR, [{ name: "예상 소요시간 증가", labels: ["다른 주(州)로 배송", "약속 영업일 17일", "거리 490km"], values: [21, 9, 6] }],
    chartOpts({ x: rx, y: iy + 1.22, w: rw, h: 1.05, barDir: "bar", chartColors: [COL.navy], showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "\"+\"0", dataLabelFontSize: 11, valAxisHidden: true, valGridLine: { style: "none" }, valAxisMaxVal: 30, barGapWidthPct: 35, catAxisLabelFontSize: 11, catAxisOrientation: "maxMin" }));
  t(s, [{ text: "막대: 예상 소요시간을 늘린 요인, % (생존 모델 TreeSHAP). ", options: { color: COL.sub } },
        { text: "이유와 조치를 한 화면에서 읽습니다. 80% 완료일은 내부 참고, 고객 안내일은 약속 엔진 값입니다.", options: { color: COL.ink, bold: true } }],
    { x: rx, y: iy + 2.3, w: rw, h: ih - 2.25, fontSize: 10.5, valign: "top" });
  const by = a.y + a.h - 0.34;
  t(s, [{ text: "화면 4개  ", options: { bold: true, color: COL.navy } },
        { text: "① 점검 리스트(권장 조치·위험 사유·CSV)  ② 배송 중 재평가  ③ 약속일 계산기  ④ 점검 인력      실행  ", options: { color: COL.sub } },
        { text: "streamlit run app/streamlit_app.py", options: { fontFace: "Courier New", bold: true, color: COL.navy } }],
    { x: a.x, y: by, w: a.w, h: 0.32, fontSize: 11 });
}

function s17(pres) {
  const s = frame(pres, {
    num: "5-1", section: "약속일 재설계", title: "약속일 엔진 (PromiseEngine)", page: 13,
    msg: msg(["같은 정시율에서 Olist +7일보다 ", { b: "약속이 평균 2.0일 짧고, 가장 나쁜 권역 정시율은 89.7%" }, "입니다"]),
    notes: "1-1에서 지연 증가의 한 축이 약속 단축이었고, 약속은 회사가 직접 정하는 값입니다. 그래서 약속을 처음부터 잘 정하는 엔진을 만들었습니다. 빌려 온 것과 직접 만든 것을 구분하겠습니다. 구매 시점 소요시간 분포의 분위로 약속을 정하는 것은 Salari 외 2022, 매일 분위를 조정해 목표 정시율을 지키는 것은 Gibbs와 Candès의 적응형 컨포멀 추론에서 가져왔습니다. 결과 확정이 2~4주 늦는 문제를 배송 중 약속의 조건부 지연 확률로 바로 갱신하는 빠른 피드백, 그리고 권역별 분산 추정은 저희가 직접 만들었습니다. 목표 90%에서는 실제 93.0%로 초과 달성했는데, 3월 하순 운송이 회복되는 동안 분위가 늦게 줄었기 때문입니다. 그래서 공정하게 Olist +7일과 같은 정시율이 되도록 목표를 낮춰 비교했습니다. 같은 90.8% 정시율에서 평균 약속은 2.0일 짧고, 가장 나쁜 권역의 정시율은 74.2%에서 89.7%가 됩니다. 이 구조, 즉 분포를 예측하고 목표 서비스 수준의 분위를 고른 뒤 늦게 확정되는 결과로 매일 보정하는 방식은 배송에만 묶여 있지 않습니다. 리드타임 수요로 안전재고를 정하거나 수요 예측 구간을 만들 때도 같은 세 단계를 쓸 수 있고, 보고서 5.8에 정리했습니다.",
  });
  const [c1, c2] = cols([5.2, 6.89]);
  const a = card(pres, s, box(c1, FULLH), { title: "구성: 문헌 방법 2개와 직접 확장 2개" });
  const steps = [
    ["분포 기반 약속", "문헌  Salari 외 (2022)", "구매 시점 소요시간 분포의 분위 q로 약속일을 정합니다.", false],
    ["목표 정시율 유지 (ACI)", "문헌  Gibbs & Candès (2021)", "매일 분위를 조정해 목표 정시율을 따라갑니다.", false],
    ["빠른 피드백", "직접 확장", "확정 전 약속의 조건부 지연 확률로 바로 갱신합니다.", true],
    ["권역별 σ", "직접 확장", "중도절단 최대우도와 축소 추정으로 권역별 흩어짐을 둡니다.", true],
  ];
  const sh = a.h / 4;
  steps.forEach(([h, src, d, own], i) => {
    const y = a.y + i * sh;
    circle(pres, s, a.x, y, i + 1, 0.34, own ? COL.link : COL.navy);
    t(s, h, { x: a.x + 0.5, y, w: a.w - 0.5, h: 0.34, fontSize: 13, bold: true, color: COL.navy, valign: "middle" });
    t(s, src, { x: a.x + 0.5, y: y + 0.36, w: a.w - 0.5, h: 0.28, fontSize: 11, bold: own, color: own ? COL.link : COL.mute });
    t(s, d, { x: a.x + 0.5, y: y + 0.64, w: a.w - 0.5, h: 0.42, fontSize: 11.5, color: COL.ink });
  });
  const [r1, r2] = rows([2.95, 1.78]);
  const b = card(pres, s, box(c2, r1), { title: "3월 백테스트 (7,003건)", note: "매주 재학습, 매일 피드백" });
  const ty = table(s, [
    ["약속 방식", "평균 약속", "정시율", "최악 권역", "권역 격차"],
    ["Olist 실제 예정일", "22.7일", "81.0%", "63.3%", "19.9%p"],
    ["Olist + 7일 (일괄 연장)", "29.7일", "90.7%", "74.2%", "18.8%p"],
    ["엔진, 같은 정시율 (목표 0.87)", "27.7일", "90.8%", "89.7%", "5.4%p"],
    ["엔진, 운영 목표 0.90", "30.1일", "93.0%", "92.3%", "4.0%p"],
  ], { x: b.x, y: b.y, w: b.w, colR: [2.55, 1.0, 0.9, 1.0, 1.0], rowH: 0.33, size: 11.5, hl: [3] });
  t(s, "목표 0.87은 비교용으로 3월에 맞춘 값이고, 운영 목표 0.90은 2월로 정했습니다.", { x: b.x, y: ty + 0.08, w: b.w, h: 0.3, fontSize: 11, color: COL.mute });
  const [k1, k2] = cols([1, 1], c2.x, c2.x + c2.w);
  stat(pres, s, box(k1, r2), { big: "−2.0일", small: "같은 정시율에서 평균 약속 (Olist +7일 대비)" });
  stat(pres, s, box(k2, r2), { big: "74.2% → 89.7%", small: "같은 정시율에서 가장 나쁜 권역의 정시율" });
}

function s18(pres) {
  const s = frame(pres, {
    num: "A20", section: "부록", title: "약속 연장의 손익", page: "A20",
    msg: msg(["약속이 길어지면 구매가 줄 수 있어, ", { b: "문헌의 수요 탄력성으로 손익분기" }, "를 계산했습니다"]),
    notes: "약속이 길어지면 구매를 포기하는 고객이 생길 수 있습니다. 이 데이터에는 배송된 주문만 있어 그 반응을 직접 잴 수 없어서, 약속 하루당 수요 감소율 β를 문헌에서 빌렸습니다. 표시 약속만 바꾼 자연실험인 Cui 외 2024의 0.73%, 그리고 Fisher 외 2019의 1%입니다. 표의 λ*는 엔진이 이득이 되려면 지연 1건의 비용이 그 주문 공헌이익의 몇 배여야 하는지입니다. 주문마다 금액이 달라서, 지연 비용 시나리오와 같은 기준이 되도록 주문 금액으로 가중했습니다. 목표 0.90에서는 0.44배, 또는 0.58배 이상이면 이득입니다. 기본 시나리오의 지연 비용은 같은 가중으로 0.56배라서, Cui 외 β로는 0.44보다 커서 플러스 1.6%, Fisher 외 β로는 0.58보다 조금 작아서 마이너스 0.2%, 즉 손익분기 근처입니다. 목표를 0.85로 낮추면 3월에는 두 탄력성 모두 흑자였지만, 목표를 고르는 데 쓴 2월에는 같은 목표가 두 경우 모두 적자였습니다. 흑자 구간이 달마다 움직인다는 뜻이라, 이 엔진은 약속을 늘리자는 제안이 아니라 목표 정시율을 지연 비용과 수요 반응에 맞춰 매달 다시 정하는 도구입니다. 전체 표는 부록 A6에 있습니다.",
  });
  const [r1, r2] = rows([3.15, 1.58]);
  const a = card(pres, s, box(FULLW, r1), { title: "손익분기 λ* (주문 금액 가중)", note: "지연 1건 비용이 그 주문 공헌이익의 λ*배 이상이면 엔진이 이득, 3월" });
  const ty = table(s, [
    ["엔진 목표", "0.80", "0.85", "0.90", "0.95"],
    ["실제 정시율 (Olist 81.0%)", "85.5%", "89.6%", "93.0%", "97.4%"],
    ["평균 약속 (Olist 22.7일)", "24.4일", "26.9일", "30.1일", "38.4일"],
    ["λ*, β 0.73%/일 (Cui 외 2024, 표시 약속만 변경)", "0.27", "0.35", "0.44", "0.67"],
    ["λ*, β 1.0%/일 (Fisher 외 2019)", "0.35", "0.46", "0.58", "0.89"],
  ], { x: a.x, y: a.y, w: a.w, colR: [4.2, 1.2, 1.2, 1.2, 1.2], rowH: 0.36, size: 12, hl: [3] });
  t(s, "β(약속 1일당 수요 감소율)는 우리 데이터로 관측한 값이 아니라 문헌에서 빌린 가정입니다. Cui 외는 표시 약속만 바꾼 실험이라 우리 상황과 가장 가깝습니다.", { x: a.x, y: ty + 0.12, w: a.w, h: 0.34, fontSize: 11.5, color: COL.sub });
  navyBox(pres, s, box(FULLW, r2), { label: "결론", body: ["기본 시나리오(가중 λ 0.56)에서 목표 0.90은 +1.6%에서 −0.2%로 손익분기 근처입니다. 3월만 보면 0.85가 두 탄력성 모두 흑자(+1.9%, +0.9%)지만, 2월에는 같은 목표가 적자(−0.1%, −0.6%)였습니다. 흑자 구간이 달마다 움직이므로 엔진은 ", { b: "목표 정시율을 지연 비용과 수요 반응에 맞춰 매달 다시 정하는 도구" }, "입니다."], size: 12 });
}

function s19(pres) {
  const s = frame(pres, {
    num: "6-2", section: "결론", title: "결론과 도입 조건", page: 15,
    msg: msg([{ b: "아직 배송 중인 주문까지 학습" }, "해 늦을 주문을 미리 찾고, 원인을 나눠, 점검 목록과 약속일 결정으로 연결했습니다"]),
    notes: "정리하겠습니다. 숫자 세 개는 서로 다른 것을 잽니다. 첫째, 예측 정확도입니다. 판단 시점에 알 수 있는 정보만으로 물류 인계 직후 주별 AUC 0.753입니다. 둘째, 점검 효율입니다. 상위 10%를 점검하면 3월에 지연 356건을 찾았고, 무작위는 129건입니다. 셋째, 약속 신뢰도입니다. 같은 정시율에서 가장 나쁜 권역의 정시율을 74%에서 90%로 올렸습니다. 한계는 도입 조건으로 바꿔 말씀드리겠습니다. 배송 완료 주문만 있으니 취소와 미배송을 포함해 다시 학습해야 하고, 판매자와 운송사 ID를 붙이면 SP와 같은 주 지연을 보완할 수 있습니다. 같은 원천의 미래 기간인 4월부터 8월까지 21주를 재튜닝 없이 검증했고 B 0.810으로 유지됐지만, 다른 회사 데이터의 독립 검증은 아니고, 정체 국면은 한 번뿐이라 1년 이상으로 재검증하는 동안 예측 대비 실제 비율 경보를 유지합니다. 조치 효과는 A/B 테스트로 먼저 재겠습니다.",
  });
  const [r1, r2] = rows([1.98, 2.75]);
  const top = [
    ["예측 정확도", "B 주별 ROC-AUC", "0.753", "상한 0.760의 99%, 단순 모델 0.690\n같은 원천의 미래 기간 4~8월 21주 0.810 (A9)"],
    ["점검 효율", "상위 10% 점검 시 찾은 지연", "356건", "무작위의 2.8배, 경로 규칙의 1.5배 (3월 700건 점검)"],
    ["약속 신뢰도", "같은 정시율에서 최악 권역", "89.7%", "Olist +7일 74.2%. 약속 2.0일 짧음 (3월 백테스트)"],
  ];
  cols([1, 1, 1]).forEach((c, i) => {
    const inner = card(pres, s, box(c, r1));
    t(s, [{ text: top[i][0], options: { bold: true, color: COL.navy } }, { text: `   ${top[i][1]}`, options: { color: COL.sub } }], { x: inner.x, y: inner.y - 0.06, w: inner.w, h: 0.32, fontSize: 12.5, valign: "middle" });
    t(s, top[i][2], { x: c.x, y: inner.y + 0.32, w: c.w, h: 0.75, fontSize: 30, bold: true, color: COL.navy, align: "center", valign: "middle" });
    t(s, top[i][3], { x: inner.x, y: inner.y + 1.12, w: inner.w, h: 0.32, fontSize: 11.5, color: COL.sub, align: "center" });
  });
  const [c1, c2] = cols([7.35, 4.74]);
  const a = card(pres, s, box(c1, r2), { title: "한계를 도입 조건으로" });
  table(s, [
    ["한계", "도입 전에 더할 것"],
    ["배송 완료 주문만 있음", "취소·분실을 포함해 재학습, 성능 재검증"],
    ["판매자·운송사 ID 없음", "이력 피처 추가 (SP·같은 주 지연 보완)"],
    ["검증 2018년 1~8월, 정체 1회", "1년 이상 재검증, 예측/실제 비율 경보 유지"],
    ["다른 회사·물류망 데이터 미검증", "그 데이터로 재학습 후 같은 시간 순서 검증"],
    ["조치 효과 미검증", "섀도 → RJ 파일럿 → A/B 테스트 (11쪽)"],
    ["약속 연장 시 구매 전환율 미검증", "일부 권역 약속 길이 A/B로 β 측정 (A20)"],
  ], { x: a.x, y: a.y, w: a.w, colR: [2.7, 3.8], rowH: 0.27, size: 11, left: [1], hl: [] });
  navyBox(pres, s, box(c2, r2), { label: "다음 단계", body: "지금 있는 주문 데이터만으로 바로 운영할 수 있습니다. 섀도 운영 2주 → RJ 파일럿 2주 → 전 권역 A/B 테스트 약 9주(그룹당 약 1,560건)로 조치 효과를 재고(11쪽), 판매자 ID·운송 추적 기록은 함께 모아 고도화에 씁니다. 지연 비용은 1~2점 리뷰 비율과 고객 문의로 측정합니다. 같은 구조(분포 예측 + 피드백 보정)는 재고 안전재고·수요 예측 구간에도 쓸 수 있습니다.", size: 12 });
}

function sDiff(pres) {
  const s = frame(pres, {
    num: "6-1", section: "결론", title: "차별점과 남은 질문", page: 14,
    msg: msg(["새 알고리즘이 아니라, ", { b: "배송 중 학습 → 시간 순서 검증 → 점검·약속일 결정" }, "을 하나로 이은 것이 차별점입니다"]),
    notes: "무엇이 새로운지 정리하겠습니다. 개별 기법은 이미 있는 것들입니다. 다른 점은 연결입니다. 결과가 확정된 주문만 쓰는 일반적인 분류 접근과 달리, 아직 배송 중인 주문도 '지금까지 도착하지 않았다'는 정보로 학습했고, 이것만으로 AUC가 0.04 올랐습니다. 결과는 지연 여부 하나가 아니라 소요일 분포라서, 같은 분포에서 위험 순위와 80% 안전 예정일, 약속일이 함께 나옵니다. 모델은 2월로만 고르고 3월과 4~8월은 보고에만 썼습니다. 여기서 '일반적인 분류 접근'은 모든 선행 연구를 뜻하는 것이 아니라 우리가 비교 기준으로 둔 방식입니다. 오른쪽은 질의응답이 없는 영상이라 예상되는 질문에 미리 답한 것입니다. 첫째, 약속을 줄여도 정시율이 유지되는지는 3월 백테스트 결과일 뿐 보장은 아니어서, 섀도 운영과 리우데자네이루 파일럿, A/B 테스트로 확인합니다. 둘째, 다른 회사에도 통하는지는 같은 원천의 미래 기간인 4~8월 21주에서 0.810으로 유지된 것까지만 확인했습니다. 다른 물류망은 그 데이터로 다시 학습하고 같은 방식으로 검증해야 합니다. 셋째, 예측이 틀리면 목록 700건 중 344건은 원래 정시였던 주문이라 점검 비용이 듭니다. 그래서 편익과 비용 비율로 점검 비율을 정하고, 예측과 실제 지연 건수의 비율이 0.8에서 1.25를 벗어나면 경보를 냅니다.",
  });
  const [r1, r2] = rows([3.85, 0.88]);
  const [c1, c2] = cols([7.0, 5.09]);
  const a = card(pres, s, box(c1, r1), { title: "일반적인 분류 접근과 비교", note: "비교 기준이며 모든 선행 연구를 뜻하지 않음" });
  table(s, [
    ["구분", "일반적인 분류 접근", "우리 접근", "근거"],
    ["학습 데이터", "결과가 확정된 주문만", "배송 중 주문도 학습 (표본 2.2배)", "AUC +0.04 (5쪽)"],
    ["예측 결과", "지연 여부", "지연 확률 + 소요일 분포", "80% 안전 예정일 (12쪽)"],
    ["검증", "무작위 분할이 흔함", "2월로만 선택, 3월·4~8월 보고", "6쪽, A9"],
    ["판단 시점", "한 번", "결제 직후 · 물류 인계 · 배송 중", "4쪽, A19"],
    ["활용", "위험 목록", "점검 플레이북 + 약속일 엔진", "10·13쪽"],
  ], { x: a.x, y: a.y, w: a.w, colR: [1.1, 1.6, 2.85, 1.95], rowH: 0.5, size: 11, hl: [], left: [1, 2] });
  const b = card(pres, s, box(c2, r1), { title: "질의응답 대신, 예상 질문에 대한 답" });
  const qa = [
    ["약속을 줄여도 정시율이 유지되나?", "3월 백테스트 결과이며 보장은 아닙니다. 섀도 → RJ 파일럿 → A/B 테스트로 확인합니다 (11쪽)."],
    ["다른 회사 데이터에도 통하나?", "같은 원천의 미래 기간(4~8월 21주, AUC 0.810)까지 확인했습니다. 다른 물류망은 재학습 후 재검증이 필요합니다."],
    ["예측이 틀리면?", "목록 700건 중 344건은 정시 주문입니다. 편익/비용으로 점검 비율을 정하고(A4), 예측/실제 비율이 0.8~1.25를 벗어나면 경보합니다(A19)."],
  ];
  const runs = [];
  qa.forEach(([q, ans], i) => {
    runs.push({ text: "Q. " + q, options: { bold: true, color: COL.navy, breakLine: true } });
    runs.push({ text: ans, options: { color: COL.ink, breakLine: i < qa.length - 1, paraSpaceAfter: 14 } });
  });
  t(s, runs, { x: b.x, y: b.y + 0.05, w: b.w, h: b.h - 0.05, fontSize: 12.5, valign: "top" });
  navyBox(pres, s, box(FULLW, r2), { label: "한 문장으로", body: ["우리는 배송 지연을 예측하는 모델에서 끝내지 않고, ", { b: "배송이 끝나지 않은 주문의 정보까지 써서 지연을 일찍 잡고, 그 결과를 점검과 약속일이라는 물류 결정으로 연결" }, "했습니다."], size: 12.5 });
}

function closing(pres) {
  const s = pres.addSlide();
  s.addNotes(require("./lib").SCRIPT[16]);
  s.background = { color: COL.white };
  t(s, "감사합니다", { x: 0, y: 1.75, w: 13.333, h: 0.9, fontSize: 38, bold: true, color: COL.navy, align: "center" });
  t(s, "배송 중인 주문까지 학습해, 지연을 일찍 찾고 약속일 결정으로 연결했습니다", { x: 0, y: 2.65, w: 13.333, h: 0.45, fontSize: 16, color: COL.sub, align: "center" });
  s.addShape(pres.shapes.LINE, { x: 2.9, y: 3.5, w: 7.53, h: 0, line: { color: COL.line, width: 1 } });
  const qx = 2.9, qy = 3.85, qs = 1.75;
  s.addImage({ path: path.join(__dirname, "qr.png"), x: qx, y: qy, w: qs, h: qs, altText: "GitHub 저장소 QR 코드" });
  const tx = qx + qs + 0.35, tw = 10.6 - tx;
  t(s, "코드, 분석 보고서, 모델 카드, 대시보드", { x: tx, y: qy, w: tw, h: 0.34, fontSize: 14, bold: true, color: COL.ink });
  t(s, [{ text: "github.com/kevin946846-cloud/pknu-2026-logistics-delay-", options: { hyperlink: { url: REPO }, color: COL.link } }], { x: tx, y: qy + 0.42, w: 12.6 - tx, h: 0.34, fontSize: 12 });
  t(s, [{ text: "대시보드   ", options: { color: COL.sub } }, { text: "streamlit run app/streamlit_app.py", options: { fontFace: "Courier New", color: COL.navy, bold: true } }], { x: tx, y: qy + 0.95, w: tw, h: 0.32, fontSize: 12 });
  t(s, [{ text: "전체 재현   ", options: { color: COL.sub } }, { text: "make all", options: { fontFace: "Courier New", color: COL.navy, bold: true } }], { x: tx, y: qy + 1.33, w: tw, h: 0.32, fontSize: 12 });
  t(s, "세부 근거는 부록 A1~A20에 이어집니다", { x: 0, y: 6.4, w: 13.333, h: 0.32, fontSize: 11, color: COL.mute, align: "center" });
}

module.exports = { s11, s12, s13, s14, s15, s16, s17, s18, s19, sDiff, closing };
