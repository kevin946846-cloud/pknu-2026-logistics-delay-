// 공용 스타일 · 격자 · 헬퍼
const COL = {
  navy: "1F3A5F", navyD: "14284B", ink: "262626", sub: "3F4752", mute: "5D6672", faint: "8A929B",
  line: "C9D4E2", lineL: "DDE1E6", frame: "C9CED5", fillL: "F4F6F8", fillB: "E8EEF5", hl: "DCE3EC",
  blue: "8FB4E0", blueM: "9FB3CC", gray: "AEB8C6", red: "D62828", redL: "FCE8E8", white: "FFFFFF",
  link: "2E5C99",
};
const FONT = "Malgun Gothic";
const TOTAL = 20;
const FOOT = "배송 지연 예측과 약속일 재설계";

// 콘텐츠 격자: 모든 카드는 이 영역과 간격에 맞춘다
const G = { x0: 0.62, x1: 12.71, y0: 1.92, y1: 6.85, gap: 0.2, pad: 0.2, head: 0.62 };

function cols(weights, x0 = G.x0, x1 = G.x1, gap = G.gap) {
  const tot = weights.reduce((a, b) => a + b, 0);
  const free = x1 - x0 - gap * (weights.length - 1);
  let x = x0;
  return weights.map(wt => { const w = free * wt / tot; const r = { x, w }; x += w + gap; return r; });
}
function rows(weights, y0 = G.y0, y1 = G.y1, gap = G.gap) {
  const tot = weights.reduce((a, b) => a + b, 0);
  const free = y1 - y0 - gap * (weights.length - 1);
  let y = y0;
  return weights.map(wt => { const h = free * wt / tot; const r = { y, h }; y += h + gap; return r; });
}
const box = (c, r) => ({ x: c.x, y: r.y, w: c.w, h: r.h });

function t(slide, text, o) {
  slide.addText(text, Object.assign({ isTextBox: true, fontFace: FONT, margin: 0, valign: "top" }, o));
}

function frame(pres, { num, section, title, msg, page, notes }) {
  const s = pres.addSlide();
  s.background = { color: COL.white };
  s.addShape(pres.shapes.RECTANGLE, { x: 0.43, y: 0.31, w: 12.47, h: 0.72, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 }, objectName: "header" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.52, y: 0.38, w: 0.83, h: 0.57, fill: { color: COL.navy }, line: { color: COL.white, width: 1.5 }, objectName: "section-box" });
  t(s, num, { x: 0.52, y: 0.38, w: 0.83, h: 0.57, fontSize: 15, bold: true, color: COL.white, align: "center", valign: "middle" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 1.45, y: 0.38, w: 8.6, h: 0.57, fill: { color: COL.white }, line: { color: COL.white, width: 0 }, rectRadius: 0.08, objectName: "title-box" });
  t(s, [
    { text: section, options: { color: COL.sub } },
    { text: "   /   ", options: { color: COL.sub } },
    { text: title, options: { color: COL.navy, bold: true } },
  ], { x: 1.65, y: 0.38, w: 8.3, h: 0.57, fontSize: 19, valign: "middle" });
  t(s, FOOT, { x: 10.2, y: 0.38, w: 2.55, h: 0.57, fontSize: 10.5, color: COL.white, align: "right", valign: "middle" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.43, y: 1.2, w: 12.47, h: 5.8, fill: { type: "none" }, line: { color: COL.frame, width: 0.75, dashType: "dash" }, objectName: "content-frame" });
  t(s, msg, { x: G.x0, y: 1.3, w: G.x1 - G.x0, h: 0.46, fontSize: 16, color: COL.ink, valign: "middle" });
  t(s, `${page} / ${TOTAL}`, { x: 11.4, y: 7.08, w: 1.5, h: 0.25, fontSize: 9, color: COL.faint, align: "right" });
  if (notes) s.addNotes(notes);
  return s;
}

// 메시지: 일반 문장, {b:"..."} 한 군데만 강조
function msg(parts) {
  return parts.map(p => typeof p === "string"
    ? { text: p, options: { color: COL.ink } }
    : { text: p.b, options: { color: COL.navy, bold: true } });
}

// 카드. 반환값 = 안쪽 콘텐츠 영역 (모든 내부 요소는 이 영역의 x 에서 시작)
function card(pres, s, b, { title, note, fill } = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: b.x, y: b.y, w: b.w, h: b.h, fill: { color: fill || COL.white }, line: { color: COL.line, width: 1 }, rectRadius: 0.04, objectName: "card" });
  const ix = b.x + G.pad, iw = b.w - 2 * G.pad;
  if (!title) return { x: ix, y: b.y + G.pad, w: iw, h: b.h - 2 * G.pad };
  t(s, title, { x: ix, y: b.y + 0.14, w: iw, h: 0.32, fontSize: 13.5, bold: true, color: COL.navy, valign: "middle" });
  if (note) t(s, note, { x: ix + iw * 0.35, y: b.y + 0.14, w: iw * 0.65, h: 0.32, fontSize: 10, color: COL.faint, align: "right", valign: "middle" });
  s.addShape(pres.shapes.LINE, { x: ix, y: b.y + 0.54, w: iw, h: 0, line: { color: COL.lineL, width: 0.75 } });
  return { x: ix, y: b.y + G.head + 0.06, w: iw, h: b.h - G.head - 0.06 - G.pad };
}

function circle(pres, s, x, y, n, d = 0.34, fill = COL.navy) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: "num-circle" });
  t(s, String(n), { x, y, w: d, h: d, fontSize: 11.5, bold: true, color: COL.white, align: "center", valign: "middle" });
}

// 작은 상태 태그 (오른쪽 정렬 열에 쓰기)
function tag(pres, s, x, y, w, text, kind) {
  const red = kind === "bad";
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.28, fill: { color: red ? COL.redL : COL.fillB }, line: { color: red ? COL.red : COL.blueM, width: 0.75 }, rectRadius: 0.06 });
  t(s, text, { x, y, w, h: 0.28, fontSize: 9.5, bold: true, color: red ? COL.red : COL.navy, align: "center", valign: "middle" });
}

function navyBox(pres, s, b, { label, body, size = 11 }) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: b.x, y: b.y, w: b.w, h: b.h, fill: { color: COL.navyD }, line: { color: COL.navyD, width: 0 }, rectRadius: 0.04, objectName: "summary-box" });
  const runs = [];
  if (label) runs.push({ text: label, options: { color: COL.blue, bold: true, breakLine: true } });
  (Array.isArray(body) ? body : [body]).forEach(p => runs.push(typeof p === "string"
    ? { text: p, options: { color: COL.white } } : { text: p.b, options: { color: COL.white, bold: true } }));
  t(s, runs, { x: b.x + G.pad + 0.05, y: b.y + 0.12, w: b.w - 2 * G.pad - 0.1, h: b.h - 0.24, fontSize: size, valign: "middle", lineSpacingMultiple: 1.2 });
}

function stat(pres, s, b, { big, small, color }) {
  card(pres, s, b);
  t(s, big, { x: b.x, y: b.y + 0.12, w: b.w, h: b.h * 0.5, fontSize: 24, bold: true, color: color || COL.navy, align: "center", valign: "middle" });
  t(s, small, { x: b.x + G.pad, y: b.y + b.h * 0.58, w: b.w - 2 * G.pad, h: b.h * 0.38, fontSize: 10, color: COL.mute, align: "center" });
}

// 표: 열 너비는 비율로 받아 정확히 w 에 맞춘다. 반환값 = 표 아래 y
function table(s, data, { x, y, w, colR, rowH = 0.32, size = 10.5, hl = [], firstLeft = true, redCells = [], left = [] }) {
  const tot = colR.reduce((a, b) => a + b, 0);
  const colW = colR.map(r => +(w * r / tot).toFixed(3));
  colW[colW.length - 1] = +(w - colW.slice(0, -1).reduce((a, b) => a + b, 0)).toFixed(3);
  const cells = data.map((r, i) => r.map((c, j) => {
    const head = i === 0, isHl = hl.includes(i), isRed = redCells.some(([a, b]) => a === i && b === j);
    return {
      text: String(c),
      options: {
        fontFace: FONT, fontSize: size, bold: head || isHl,
        color: head ? COL.white : (isRed ? COL.red : (isHl ? COL.navy : COL.ink)),
        fill: { color: head ? COL.navy : (isHl ? COL.hl : COL.white) },
        align: (j === 0 && firstLeft) || (left.includes(j) && !head) ? "left" : "center", valign: "middle",
        margin: [0.02, 0.06, 0.02, 0.1],
      },
    };
  }));
  s.addTable(cells, { x, y, w, colW, rowH, border: { type: "solid", pt: 0.75, color: COL.lineL }, autoPage: false });
  return y + rowH * data.length;
}

function chartOpts(o) {
  return Object.assign({
    catAxisLabelFontFace: FONT, valAxisLabelFontFace: FONT, dataLabelFontFace: FONT, legendFontFace: FONT, titleFontFace: FONT,
    catAxisLabelColor: COL.sub, valAxisLabelColor: COL.faint, catAxisLabelFontSize: 10, valAxisLabelFontSize: 9,
    valGridLine: { color: "E5E8EC", size: 0.5 }, catGridLine: { style: "none" },
    catAxisLineShow: true, catAxisLineColor: COL.frame, valAxisLineShow: false,
    showLegend: true, legendPos: "t", legendFontSize: 10, legendColor: COL.sub,
    dataLabelFontSize: 9, dataLabelColor: COL.sub,
  }, o);
}

// 표지·마지막 장의 오른쪽 패널: 배송 소요시간 분포와 약속일 (로그정규, 중앙값 13일, σ 0.45)
function promisePanel(pres, s) {
  const px = 8.12, pw = 13.333 - px;
  s.addShape(pres.shapes.RECTANGLE, { x: px, y: 0, w: pw, h: 7.5, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 }, objectName: "cover-panel" });
  const cx = 8.75, cw = 4.0, base = 4.6, ch = 2.3, dmax = 40;
  const mu = Math.log(13), sg = 0.45;
  const pdf = d => Math.exp(-Math.pow(Math.log(d) - mu, 2) / (2 * sg * sg)) / (d * sg * Math.sqrt(2 * Math.PI));
  let fmax = 0; for (let d = 0.5; d <= dmax; d += 0.1) fmax = Math.max(fmax, pdf(d));
  const q90 = Math.exp(mu + 1.2816 * sg);
  const X = d => cw * d / dmax, Y = d => ch - ch * pdf(d) / fmax;
  const poly = (a, b) => {
    const p = [{ x: X(a), y: ch }];
    for (let d = Math.max(a, 0.3); d < b; d += 0.25) p.push({ x: X(d), y: Y(d) });
    p.push({ x: X(b), y: Y(b) }); p.push({ x: X(b), y: ch }); p.push({ close: true });
    return p;
  };
  t(s, "배송 소요시간 분포와 약속일", { x: cx, y: 1.0, w: cw, h: 0.32, fontSize: 12.5, bold: true, color: COL.white });
  t(s, "주문마다 도착까지 걸릴 기간의 분포를 예측하고,\n90%가 도착하는 날을 약속일로 정한다", { x: cx, y: 1.38, w: cw, h: 0.55, fontSize: 9.5, color: COL.blue, lineSpacingMultiple: 1.15 });
  s.addShape(pres.shapes.CUSTOM_GEOMETRY, { x: cx, y: base - ch, w: cw, h: ch, points: poly(0, q90), fill: { color: COL.blue, transparency: 20 }, line: { color: COL.blue, width: 0 } });
  s.addShape(pres.shapes.CUSTOM_GEOMETRY, { x: cx, y: base - ch, w: cw, h: ch, points: poly(q90, dmax), fill: { color: "E07070" }, line: { color: "E07070", width: 0 } });
  s.addShape(pres.shapes.LINE, { x: cx, y: base, w: cw, h: 0, line: { color: COL.blueM, width: 1 } });
  [0, 10, 20, 30, 40].forEach(d => {
    s.addShape(pres.shapes.LINE, { x: cx + X(d), y: base, w: 0, h: 0.07, line: { color: COL.blueM, width: 1 } });
    t(s, d === 40 ? "40일" : String(d), { x: cx + X(d) - 0.3, y: base + 0.1, w: 0.6, h: 0.22, fontSize: 9, color: COL.blueM, align: "center" });
  });
  const qx = cx + X(q90);
  s.addShape(pres.shapes.LINE, { x: qx, y: base - ch - 0.1, w: 0, h: ch + 0.1, line: { color: COL.white, width: 1.25, dashType: "dash" } });
  t(s, "약속일 (90% 지점)", { x: qx + 0.08, y: base - ch - 0.18, w: 1.5, h: 0.26, fontSize: 9.5, bold: true, color: COL.white });
  t(s, "정시 90%", { x: cx + X(6.5), y: base - 0.62, w: 1.2, h: 0.26, fontSize: 10, bold: true, color: COL.navyD, align: "center" });
  t(s, "지연 10%", { x: qx + 0.3, y: base - 0.55, w: 0.9, h: 0.26, fontSize: 9.5, bold: true, color: "F4B0B0" });
  [["A", 0.6, 0.38], ["B", 3.1, 0.7]].forEach(([k, d, dy]) => {
    const x = cx + X(d), dd = 0.24;
    s.addShape(pres.shapes.LINE, { x, y: base + 0.08, w: 0, h: dy - 0.08, line: { color: COL.white, width: 0.75 } });
    s.addShape(pres.shapes.OVAL, { x: x - dd / 2, y: base + dy, w: dd, h: dd, fill: { color: COL.white }, line: { color: COL.white, width: 0 } });
    t(s, k, { x: x - dd / 2, y: base + dy, w: dd, h: dd, fontSize: 9, bold: true, color: COL.navy, align: "center", valign: "middle" });
  });
  t(s, [{ text: "A ", options: { bold: true, color: COL.white } }, { text: "결제 승인 직후     ", options: { color: COL.blue } },
    { text: "B ", options: { bold: true, color: COL.white } }, { text: "물류 인계 직후", options: { color: COL.blue } }],
  { x: cx, y: base + 1.1, w: cw, h: 0.26, fontSize: 9.5 });
  t(s, "지연 위험을 예측하는 두 시점", { x: cx, y: base + 1.38, w: cw, h: 0.24, fontSize: 9, color: COL.blueM });
}


// 표지: 주별 배송 지연율 추이 (구매 주 기준, outputs/eda_weekly.csv)
function coverTrend(pres, s) {
  const v = [3.4, 4.0, 6.8, 7.4, 6.5, 8.6, 12.9, 19.0, 26.3, 24.8, 21.1, 11.8, 11.6];
  const x0 = 7.9, w = 4.75, base = 5.15, h = 2.9, vmax = 30;
  const X = i => w * i / (v.length - 1), Y = val => h - h * val / vmax;
  t(s, "주별 배송 지연율", { x: x0, y: 1.55, w, h: 0.32, fontSize: 13, bold: true, color: COL.navy });
  t(s, "2018년 1~3월, 구매 주 기준", { x: x0, y: 1.88, w, h: 0.26, fontSize: 10, color: COL.mute });
  [10, 20, 30].forEach(g => s.addShape(pres.shapes.LINE, { x: x0, y: base - h + Y(g), w, h: 0, line: { color: COL.lineL, width: 0.5, dashType: "dash" } }));
  [10, 20, 30].forEach(g => t(s, `${g}%`, { x: x0 + w + 0.05, y: base - h + Y(g) - 0.11, w: 0.45, h: 0.22, fontSize: 8.5, color: COL.faint }));
  const area = [{ x: 0, y: h }].concat(v.map((val, i) => ({ x: X(i), y: Y(val) }))).concat([{ x: w, y: h }, { close: true }]);
  s.addShape(pres.shapes.CUSTOM_GEOMETRY, { x: x0, y: base - h, w, h, points: area, fill: { color: COL.fillB }, line: { color: COL.fillB, width: 0 } });
  const line = v.map((val, i) => ({ x: X(i), y: Y(val) }));
  s.addShape(pres.shapes.CUSTOM_GEOMETRY, { x: x0, y: base - h, w, h, points: line, fill: { type: "none" }, line: { color: COL.navy, width: 2.25 } });
  s.addShape(pres.shapes.LINE, { x: x0, y: base, w, h: 0, line: { color: COL.gray, width: 1 } });
  [[0, "3.4%", COL.navy], [8, "26.3%", COL.red], [12, "11.6%", COL.navy]].forEach(([i, lab, c]) => {
    const cx = x0 + X(i), cy = base - h + Y(v[i]);
    s.addShape(pres.shapes.OVAL, { x: cx - 0.07, y: cy - 0.07, w: 0.14, h: 0.14, fill: { color: c }, line: { color: COL.white, width: 1.25 } });
    t(s, lab, { x: cx - 0.5, y: cy - 0.38, w: 1.0, h: 0.26, fontSize: 11, bold: true, color: c, align: "center" });
  });
  [["1월", 0], ["2월", 4.5], ["3월", 8.8]].forEach(([m, i]) => t(s, m, { x: x0 + X(i) - 0.1, y: base + 0.08, w: 0.6, h: 0.24, fontSize: 9.5, color: COL.mute }));
  t(s, "약속일을 넘긴 주문의 비율이 두 달 만에 8배 가까이 늘었습니다", { x: x0, y: base + 0.45, w: w + 0.4, h: 0.28, fontSize: 10.5, color: COL.sub });
}

module.exports = { COL, FONT, TOTAL, G, cols, rows, box, t, frame, msg, card, circle, tag, navyBox, stat, table, chartOpts, promisePanel, coverTrend };
