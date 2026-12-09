const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME || "./apply_theme.js");
const A = require("./slides1");
const B = require("./slides2");
const C = require("./slides3");

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.title = "배송 지연 예측과 약속일 재설계";
  pres.theme = { headFontFace: "Malgun Gothic", bodyFontFace: "Malgun Gothic" };
  // 본문 16장 (결선 영상 10분)
  A.cover(pres); A.summary(pres); A.s3(pres); A.s4(pres); A.s7(pres); A.s6(pres); A.s8(pres); A.s10(pres);
  B.s12(pres); B.s13(pres); B.s14(pres); B.s16(pres); B.s17(pres); B.sDiff(pres); B.s19(pres); B.closing(pres);
  // 부록 A1~A15 + 예선본 본문에서 옮긴 A16~A20
  C.a1(pres); C.a2(pres); C.a3(pres); C.a4(pres); C.a5(pres); C.a6(pres); C.a7(pres); C.a8(pres); C.a9(pres); C.a10(pres); C.a11(pres); C.a12(pres); C.a13(pres); C.a14(pres); C.a15(pres);
  A.s5(pres); A.s9(pres); B.s11(pres); B.s15(pres); B.s18(pres);
  const out = process.env.OUT || path.join(__dirname, "..", "docs", "배송지연예측_발표자료.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, {
    name: "Navy Logistics", headFontFace: "Malgun Gothic", bodyFontFace: "Malgun Gothic",
    colors: { dk1: "262626", lt1: "FFFFFF", dk2: "1F3A5F", lt2: "F4F6F8", accent1: "1F3A5F", accent2: "8FB4E0", accent3: "AEB8C6", accent4: "D62828", accent5: "14284B", accent6: "5D6672", hlink: "2E5C99", folHlink: "5D6672" },
  });
  // 결선 영상 대본 문서
  const SC = require("./script");
  const rate = 4.3;  // 발표 속도 (공백 뺀 글자/초)
  const len = x => x.text.replace(/\s/g, "").length;
  let md = "# 결선 영상 대본 (10분 이내)\n\n> `slides/script.js`에서 자동 생성. 슬라이드 노트에도 같은 대본이 들어 있습니다. 질의응답이 없어 예상 질문 답은 14쪽에 넣었습니다.\n\n";
  md += "| 쪽 | 장면 | 목표 | 글자 수 | 예상 (초당 " + rate + "자) |\n|---|---|---|---|---|\n";
  let tg = 0, tl = 0;
  SC.forEach(x => { tg += x.sec; tl += len(x); md += `| ${x.page} | ${x.title} | ${x.sec}초 | ${len(x)} | ${Math.round(len(x) / rate)}초 |\n`; });
  const mmss = v => `${Math.floor(v / 60)}분 ${Math.round(v % 60)}초`;
  md += `| | **합계** | **${mmss(tg)}** | **${tl}** | **${mmss(tl / rate)}** |\n\n`;
  md += "## 녹화 팁\n\n- 10분을 넘기지 않게 장면 사이 쉼을 0.5초 안으로 두고, 합계가 9분 30초 안팎이면 안전합니다.\n- 숫자는 화면에 보이는 값 그대로 읽습니다 (대본 숫자 = 슬라이드 숫자 = `results/MANIFEST.md`).\n- 12쪽은 대시보드 화면 녹화로 바꿀 수 있습니다: `streamlit run app/streamlit_app.py`.\n\n";
  SC.forEach(x => { md += `## ${x.page}. ${x.title} (${x.sec}초)\n\n` + (x.screen ? `> 화면: ${x.screen}\n\n` : "") + x.text + "\n\n"; });
  require("fs").writeFileSync(path.join(__dirname, "..", "docs", "결선_영상_대본.md"), md);
  console.log("wrote", out);
})();
