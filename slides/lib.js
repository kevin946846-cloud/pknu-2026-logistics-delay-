// 공용 스타일 · 격자 · 헬퍼
const COL = {
  navy: "1F3A5F", navyD: "14284B", ink: "262626", sub: "3F4752", mute: "5D6672", faint: "8A929B",
  line: "C9D4E2", lineL: "DDE1E6", frame: "C9CED5", fillL: "F4F6F8", fillB: "E8EEF5", hl: "DCE3EC",
  blue: "8FB4E0", blueM: "9FB3CC", gray: "AEB8C6", red: "D62828", redL: "FCE8E8", white: "FFFFFF",
  link: "2E5C99",
};
const FONT = "Malgun Gothic";
const TOTAL = 16;
const SCRIPT = Object.fromEntries(require("./script").map(x => [x.page, x.text]));  // 결선 영상 대본이 본문 노트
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
  t(s, typeof page === "number" ? `${page} / ${TOTAL}` : `부록 ${page}`, { x: 11.0, y: 7.08, w: 1.9, h: 0.28, fontSize: 10.5, color: COL.faint, align: "right" });
  const n = (typeof page === "number" && SCRIPT[page]) || notes;
  if (n) s.addNotes(n);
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
  t(s, title, { x: ix, y: b.y + 0.14, w: iw, h: 0.32, fontSize: 14, bold: true, color: COL.navy, valign: "middle" });
  if (note) t(s, note, { x: ix + iw * 0.3, y: b.y + 0.14, w: iw * 0.7, h: 0.32, fontSize: 11, color: COL.mute, align: "right", valign: "middle" });
  s.addShape(pres.shapes.LINE, { x: ix, y: b.y + 0.54, w: iw, h: 0, line: { color: COL.lineL, width: 0.75 } });
  return { x: ix, y: b.y + G.head + 0.06, w: iw, h: b.h - G.head - 0.06 - G.pad };
}

function circle(pres, s, x, y, n, d = 0.34, fill = COL.navy) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: "num-circle" });
  t(s, String(n), { x, y, w: d, h: d, fontSize: 12, bold: true, color: COL.white, align: "center", valign: "middle" });
}

// 작은 상태 태그 (오른쪽 정렬 열에 쓰기)
function tag(pres, s, x, y, w, text, kind) {
  const red = kind === "bad";
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.28, fill: { color: red ? COL.redL : COL.fillB }, line: { color: red ? COL.red : COL.blueM, width: 0.75 }, rectRadius: 0.06 });
  t(s, text, { x, y, w, h: 0.28, fontSize: 11, bold: true, color: red ? COL.red : COL.navy, align: "center", valign: "middle" });
}

function navyBox(pres, s, b, { label, body, size = 12 }) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: b.x, y: b.y, w: b.w, h: b.h, fill: { color: COL.navyD }, line: { color: COL.navyD, width: 0 }, rectRadius: 0.04, objectName: "summary-box" });
  const runs = [];
  if (label) runs.push({ text: label, options: { color: COL.blue, bold: true, breakLine: true } });
  (Array.isArray(body) ? body : [body]).forEach(p => runs.push(typeof p === "string"
    ? { text: p, options: { color: COL.white } } : { text: p.b, options: { color: COL.white, bold: true } }));
  t(s, runs, { x: b.x + G.pad + 0.05, y: b.y + 0.12, w: b.w - 2 * G.pad - 0.1, h: b.h - 0.24, fontSize: size, valign: "middle", lineSpacingMultiple: 1.2 });
}

function stat(pres, s, b, { big, small, color }) {
  card(pres, s, b);
  t(s, big, { x: b.x, y: b.y + 0.1, w: b.w, h: b.h * 0.48, fontSize: 26, bold: true, color: color || COL.navy, align: "center", valign: "middle" });
  t(s, small, { x: b.x + G.pad, y: b.y + b.h * 0.56, w: b.w - 2 * G.pad, h: b.h * 0.42, fontSize: 11.5, color: COL.sub, align: "center" });
}

// 표: 열 너비는 비율로 받아 정확히 w 에 맞춘다. 반환값 = 표 아래 y
function table(s, data, { x, y, w, colR, rowH = 0.36, size = 11.5, hl = [], firstLeft = true, redCells = [], left = [] }) {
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
    catAxisLabelColor: COL.sub, valAxisLabelColor: COL.mute, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
    valGridLine: { color: "E5E8EC", size: 0.5 }, catGridLine: { style: "none" },
    catAxisLineShow: true, catAxisLineColor: COL.frame, valAxisLineShow: false,
    showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: COL.sub,
    dataLabelFontSize: 11, dataLabelColor: COL.sub,
  }, o);
}

// 표지: 주별 배송 지연율 추이 (구매 주 기준, outputs/eda_weekly.csv)
function coverTrend(pres, s) {
  const v = [3.4, 4.0, 6.8, 7.4, 6.5, 8.6, 12.9, 19.0, 26.3, 24.8, 21.1, 11.8, 11.6];
  const x0 = 7.9, w = 4.75, base = 5.15, h = 2.9, vmax = 30;
  const X = i => w * i / (v.length - 1), Y = val => h - h * val / vmax;
  t(s, "주별 배송 지연율", { x: x0, y: 1.55, w, h: 0.32, fontSize: 13, bold: true, color: COL.navy });
  t(s, "2018년 1~3월, 구매 주 기준", { x: x0, y: 1.88, w, h: 0.26, fontSize: 11, color: COL.mute });
  [10, 20, 30].forEach(g => s.addShape(pres.shapes.LINE, { x: x0, y: base - h + Y(g), w, h: 0, line: { color: COL.lineL, width: 0.5, dashType: "dash" } }));
  [10, 20, 30].forEach(g => t(s, `${g}%`, { x: x0 + w + 0.05, y: base - h + Y(g) - 0.12, w: 0.5, h: 0.24, fontSize: 10, color: COL.mute }));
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
  [["1월", 0], ["2월", 4.5], ["3월", 8.8]].forEach(([m, i]) => t(s, m, { x: x0 + X(i) - 0.1, y: base + 0.08, w: 0.6, h: 0.26, fontSize: 11, color: COL.mute }));
  t(s, "약속일을 넘긴 주문의 비율이 두 달 만에 8배 가까이 늘었습니다", { x: x0, y: base + 0.45, w: w + 0.4, h: 0.3, fontSize: 12, color: COL.sub });
}

// 본문 문단 (글머리표 목록)
function bullets(s, items, o) {
  t(s, items.map((it, i) => ({ text: typeof it === "string" ? it : it.b, options: Object.assign({ bullet: true, breakLine: i < items.length - 1 }, typeof it === "string" ? {} : { bold: true, color: COL.navy }) })),
    Object.assign({ fontSize: 12, color: COL.ink, paraSpaceAfter: 6 }, o));
}

module.exports = { SCRIPT, COL, FONT, TOTAL, G, cols, rows, box, t, frame, msg, card, circle, tag, navyBox, stat, table, chartOpts, coverTrend, bullets };
