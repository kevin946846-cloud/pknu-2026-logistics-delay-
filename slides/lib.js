// 공용 스타일·헬퍼 (참고 덱의 디자인 언어를 재현)
const COL = {
  navy: "1F3A5F", navyD: "14284B", ink: "262626", sub: "3F4752", mute: "5D6672", faint: "8A929B",
  line: "C9D4E2", lineL: "DDE1E6", frame: "C9CED5", fillL: "F3F4F6", fillB: "E6ECF4", hl: "DCE3EC",
  blue: "8FB4E0", blueM: "9FB3CC", gray: "AEB8C6", red: "D62828", redL: "FCE3E3", white: "FFFFFF",
  link: "2E5C99",
};
const FONT = "Malgun Gothic";
const TOTAL = 20;
const FOOT = "배송 지연 예측 · 약속일 재설계";

function t(slide, text, o) {
  slide.addText(text, Object.assign({ isTextBox: true, fontFace: FONT, margin: 0, valign: "top" }, o));
}

// 콘텐츠 슬라이드 틀: 헤더(섹션 번호 · 브레드크럼), 핵심 메시지, 점선 영역, 페이지 번호
function frame(pres, { num, section, title, msg, page, notes }) {
  const s = pres.addSlide();
  s.background = { color: COL.white };
  s.addShape(pres.shapes.RECTANGLE, { x: 0.43, y: 0.31, w: 12.47, h: 0.72, fill: { color: COL.navy }, line: { color: COL.navy, width: 0 }, objectName: "header" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.52, y: 0.38, w: 0.83, h: 0.57, fill: { color: COL.navy }, line: { color: COL.white, width: 1.5 }, objectName: "section-box" });
  t(s, num, { x: 0.52, y: 0.38, w: 0.83, h: 0.57, fontSize: 15, bold: true, color: COL.white, align: "center", valign: "middle" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 1.45, y: 0.38, w: 8.6, h: 0.57, fill: { color: COL.white }, line: { color: COL.white, width: 0 }, rectRadius: 0.08, objectName: "title-box" });
  t(s, [
    { text: section, options: { color: COL.sub, bold: false } },
    { text: "   /   ", options: { color: COL.sub } },
    { text: title, options: { color: COL.navy, bold: true } },
  ], { x: 1.65, y: 0.38, w: 8.3, h: 0.57, fontSize: 19, valign: "middle" });
  t(s, FOOT, { x: 10.2, y: 0.38, w: 2.55, h: 0.57, fontSize: 10.5, color: COL.white, align: "right", valign: "middle" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.43, y: 1.2, w: 12.47, h: 5.8, fill: { type: "none" }, line: { color: COL.frame, width: 0.75, dashType: "dash" }, objectName: "content-frame" });
  t(s, msg, { x: 0.62, y: 1.3, w: 12.1, h: 0.46, fontSize: 16.5, color: COL.ink, valign: "middle" });
  t(s, `${page} / ${TOTAL}`, { x: 11.4, y: 7.08, w: 1.5, h: 0.25, fontSize: 9, color: COL.faint, align: "right" });
  if (notes) s.addNotes(notes);
  return s;
}

// 메시지 런: 문자열 배열에서 {b:"..."} 는 굵은 남색
function msg(parts) {
  return parts.map(p => typeof p === "string"
    ? { text: p, options: { color: COL.ink } }
    : { text: p.b, options: { color: COL.navy, bold: true } });
}

// 카드: 흰 바탕 · 옅은 테두리 · 제목 + 오른쪽 주석 + 구분선
function card(pres, s, { x, y, w, h, title, note, fill }) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill || COL.white }, line: { color: COL.line, width: 1 }, rectRadius: 0.04, objectName: "card" });
  if (title) {
    t(s, title, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.32, fontSize: 13.5, bold: true, color: COL.navy, valign: "middle" });
    if (note) t(s, note, { x: x + w * 0.35, y: y + 0.12, w: w * 0.65 - 0.2, h: 0.32, fontSize: 10, color: COL.faint, align: "right", valign: "middle" });
    s.addShape(pres.shapes.LINE, { x: x + 0.18, y: y + 0.52, w: w - 0.36, h: 0, line: { color: COL.lineL, width: 0.75 } });
  }
}

function circle(pres, s, x, y, n, d = 0.36, fill = COL.navy) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: "num-circle" });
  t(s, String(n), { x, y, w: d, h: d, fontSize: d > 0.33 ? 12 : 10.5, bold: true, color: COL.white, align: "center", valign: "middle" });
}

// 남색 요약 박스: 하늘색 라벨 + 흰 본문
function navyBox(pres, s, { x, y, w, h, label, body, size = 11.5 }) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: COL.navyD }, line: { color: COL.navyD, width: 0 }, rectRadius: 0.04, objectName: "summary-box" });
  const runs = [];
  if (label) runs.push({ text: label, options: { color: COL.blue, bold: true, breakLine: true } });
  (Array.isArray(body) ? body : [body]).forEach((b, i, arr) => {
    const o = typeof b === "string" ? { text: b, options: { color: COL.white } } : { text: b.b, options: { color: COL.white, bold: true } };
    runs.push(o);
  });
  t(s, runs, { x: x + 0.25, y: y + 0.1, w: w - 0.5, h: h - 0.2, fontSize: size, valign: "middle", lineSpacingMultiple: 1.15 });
}

// 큰 숫자 카드
function stat(pres, s, { x, y, w, h, big, small, color }) {
  card(pres, s, { x, y, w, h });
  t(s, big, { x, y: y + 0.1, w, h: h * 0.55, fontSize: 24, bold: true, color: color || COL.navy, align: "center", valign: "middle" });
  t(s, small, { x: x + 0.15, y: y + h * 0.58, w: w - 0.3, h: h * 0.38, fontSize: 10, color: COL.mute, align: "center", valign: "top" });
}

// 표: 남색 헤더, 강조 행
function table(s, rows, { x, y, w, colW, rowH = 0.3, size = 10.5, hl = [], first = "left", redCells = [] }) {
  const data = rows.map((r, i) => r.map((c, j) => {
    const head = i === 0;
    const isHl = hl.includes(i);
    const isRed = redCells.some(([ri, ci]) => ri === i && ci === j);
    return {
      text: String(c),
      options: {
        fontFace: FONT, fontSize: head ? size : size, bold: head || isHl,
        color: head ? COL.white : (isRed ? COL.red : (isHl ? COL.navy : COL.ink)),
        fill: { color: head ? COL.navy : (isHl ? COL.hl : COL.white) },
        align: j === 0 && first === "left" ? "left" : "center", valign: "middle",
        margin: [0.02, 0.06, 0.02, 0.08],
      },
    };
  }));
  s.addTable(data, { x, y, w, colW, rowH, border: { type: "solid", pt: 0.75, color: COL.lineL }, autoPage: false });
}

// 차트 공통 옵션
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

module.exports = { COL, FONT, TOTAL, t, frame, msg, card, circle, navyBox, stat, table, chartOpts };
