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
  A.cover(pres); A.summary(pres); A.s3(pres); A.s4(pres); A.s5(pres); A.s6(pres); A.s7(pres); A.s8(pres); A.s9(pres); A.s10(pres);
  B.s11(pres); B.s12(pres); B.s13(pres); B.s14(pres); B.s15(pres); B.s16(pres); B.s17(pres); B.s18(pres); B.s19(pres); B.closing(pres);
  C.a1(pres); C.a2(pres); C.a3(pres); C.a4(pres); C.a5(pres); C.a6(pres); C.a7(pres); C.a8(pres); C.a9(pres); C.a10(pres); C.a11(pres); C.a12(pres); C.a13(pres); C.a14(pres); C.a15(pres);
  const out = process.env.OUT || path.join(__dirname, "..", "docs", "배송지연예측_발표자료.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, {
    name: "Navy Logistics", headFontFace: "Malgun Gothic", bodyFontFace: "Malgun Gothic",
    colors: { dk1: "262626", lt1: "FFFFFF", dk2: "1F3A5F", lt2: "F4F6F8", accent1: "1F3A5F", accent2: "8FB4E0", accent3: "AEB8C6", accent4: "D62828", accent5: "14284B", accent6: "5D6672", hlink: "2E5C99", folHlink: "5D6672" },
  });
  console.log("wrote", out);
})();
