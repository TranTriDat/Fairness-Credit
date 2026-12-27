// Build the 14-slide final presentation as a PowerPoint file.
//
//   NODE_PATH=<folder with node_modules/pptxgenjs> PPTX_APPLY_THEME=<path to apply_theme.js> \
//     node slides/build_deck.js            ->  slides/final_presentation.pptx
//
// Every number on the slides is copied from results/tables/*.csv (see the report);
// figures come from results/figures/. slides/img/kleinberg_age.png is the bottom-right
// panel (age group) of results/figures/fig_kleinberg.png, cropped without other changes.
// Rule for this deck (user request, 20 Dec): 14 slides, fewer than 40 words per slide;
// details go in the speaker notes.
"use strict";
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const FIG = (f) => path.join(ROOT, "results", "figures", f);
const OUT = path.join(__dirname, "final_presentation.pptx");

// ------------------------------------------------------------------ theme
// Accents 1-3 are the figure palette of src/config.py, so slides and plots match.
const THEME = {
  name: "Fairness Audit",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14213D", lt1: "FFFFFF", dk2: "4A5568", lt2: "F1F4F8",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894",
    accent4: "F2A600", accent5: "1F63B5", accent6: "B9471A",
    hlink: "1F63B5", folHlink: "6B4FA0",
  },
};
const HEX = THEME.colors; // for options that take hex only (shadows)

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Fairness under Unequal Base Rates";
pres.subject = "CS531 Data Science final project";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const INK = C.text1, MUTED = C.text2, WHITE = C.background1, TINT = C.background2;
const BLUE = C.accent5, ORANGE = C.accent6, AMBER = C.accent4;
const HEAD = "+mj-lt"; // theme heading font, for big numbers and card titles

// ------------------------------------------------------------------ layouts
const X0 = 0.6, W = 12.133; // content margins
const num = { x: 12.0, y: 7.0, w: 0.75, h: 0.3, fontSize: 11, color: MUTED, align: "right" };

pres.defineSlideMaster({
  title: "COVER",
  background: { color: INK },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: X0, y: 1.55, w: 9, h: 0.4,
      fontSize: 14, bold: true, color: AMBER, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: X0, y: 2.05, w: 11, h: 1.2,
      fontSize: 48, bold: true, color: WHITE, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: X0, y: 3.35, w: 11, h: 0.6,
      fontSize: 22, color: TINT, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "author", type: "body", x: X0, y: 5.75, w: 11, h: 0.9,
      fontSize: 16, color: TINT, margin: 0, valign: "top" }, text: "" } },
  ],
});
for (const [name, bg] of [["CONTENT", WHITE], ["CONTENT_TINT", TINT]]) {
  pres.defineSlideMaster({
    title: name,
    background: { color: bg },
    objects: [
      { placeholder: { options: { name: "eyebrow", type: "body", x: X0, y: 0.45, w: W, h: 0.35,
        fontSize: 14, bold: true, color: ORANGE, margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: X0, y: 0.8, w: W, h: 0.75,
        fontSize: 34, bold: true, color: INK, margin: 0, valign: "top", align: "left" }, text: "" } },
    ],
    slideNumber: num,
  });
}
pres.defineSlideMaster({
  title: "DARK",
  background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: X0, y: 0.8, w: W, h: 0.75,
      fontSize: 34, bold: true, color: WHITE, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { ...num, color: TINT },
});

// ------------------------------------------------------------------ helpers
let section = "";
function slide(master, eyebrow, title, notes) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  if (eyebrow) s.addText(eyebrow, { placeholder: "eyebrow" });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
}
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, valign: "top", ...o });
const shadow = () => ({ type: "outer", color: HEX.dk1, opacity: 0.12, blur: 6, offset: 2, angle: 90 });

function card(s, x, y, w, h, name, fill = TINT) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill },
    line: { color: fill, width: 0 }, objectName: name });
}
function figure(s, file, x, y, w, h, alt) {
  // white frame with a soft shadow: the deck's visual motif for figures
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x - 0.1, y: y - 0.1, w: w + 0.2, h: h + 0.2, rectRadius: 0.1,
    fill: { color: WHITE }, line: { color: "D9DEE7", width: 0.75 }, shadow: shadow(), objectName: "Figure frame" });
  s.addImage({ path: file, x, y, w, h, altText: alt, objectName: "Figure" });
}
function stat(s, x, y, w, value, label, { size = 40, color = BLUE, labelSize = 14 } = {}) {
  const h = size / 72 * 1.25;
  text(s, value, { x, y, w, h, fontSize: size, bold: true, color, fontFace: HEAD, objectName: `Stat ${value}` });
  text(s, label, { x, y: y + h + 0.05, w, h: 0.7, fontSize: labelSize, color: MUTED });
}
function takeaway(s, t, x, y, w, h = 0.9) {
  card(s, x, y, w, h, "Takeaway card");
  text(s, t, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h - 0.3, fontSize: 18, bold: true, color: INK, valign: "middle" });
}

// ================================================================== slides
// 1 ---------------------------------------------------------------- cover
section = "Introduction";
pres.addSection({ title: section });
{
  const s = pres.addSlide({ masterName: "COVER", sectionTitle: section });
  s.addText("CS531 Data Science · Final project", { placeholder: "eyebrow" });
  s.addText("Fairness under Unequal Base Rates", { placeholder: "title" });
  s.addText("Auditing credit default models on Taiwanese credit card data", { placeholder: "subtitle" });
  s.addText([
    { text: "Tran Tri Dat", options: { bold: true, fontSize: 20, color: WHITE, breakLine: true } },
    { text: "Yuan Ze University · Instructor: Prof. Paul A. · December 2026" },
  ], { placeholder: "author" });
  [C.accent1, C.accent2, C.accent3].forEach((c, i) =>
    s.addShape(pres.shapes.OVAL, { x: X0 + i * 0.4, y: 1.05, w: 0.24, h: 0.24, fill: { color: c },
      line: { color: c, width: 0 }, objectName: `Palette dot ${i + 1}` }));
  s.addNotes("Good morning. My project asks whether credit default models treat groups of clients fairly, and what happens when the groups really do default at different rates. I use the public Taiwanese credit card data and audit four models for sex and age.");
}

// 2 ---------------------------------------------------------------- motivation + questions
// (merged from the former slides 2 and 3 to keep the deck at 14 slides)
{
  const s = slide("CONTENT", "Motivation", "Who bears the errors?",
    "A default model makes two kinds of mistakes. Missing a defaulter costs the lender money; flagging a good client means a refused or more expensive loan. I assume a missed defaulter costs five times a false alarm, and every decision threshold in the project minimises 5 FN plus 1 FP. The question is whether these errors fall equally on groups defined by sex or age. Four questions follow. RQ1 is the fairness audit, with and without the sensitive inputs. RQ2 tests the impossibility result of Kleinberg and colleagues on real data: demographic parity, equal opportunity and predictive parity. RQ3 compares pre-, in- and post-processing. RQ4 is an extension: what Laplace noise does to group statistics.");
  const lw = 4.0, ch = 2.05, y0 = 1.95;
  [[y0, "5×", BLUE, "Missed defaulter"], [y0 + ch + 0.35, "1×", ORANGE, "False alarm"]].forEach(([y, big, col, head]) => {
    card(s, X0, y, lw, ch, `${head} card`);
    text(s, big, { x: X0 + 0.4, y: y + 0.2, w: 2.5, h: 1.05, fontSize: 60, bold: true, color: col, fontFace: HEAD });
    text(s, head, { x: X0 + 0.4, y: y + 1.3, w: lw - 0.8, h: 0.5, fontSize: 24, bold: true, color: INK, fontFace: HEAD });
  });
  const qs = [["RQ1", "Does dropping sex and age help?"],
              ["RQ2", "Can three fairness criteria coexist?"],
              ["RQ3", "Which mitigation works, at what cost?"],
              ["RQ4", "What does privacy cost small groups?"]];
  const rx = X0 + lw + 0.4, rw = X0 + W - rx, rh = 0.925, rg = 0.25;
  qs.forEach(([tag, q], i) => {
    const y = y0 + i * (rh + rg);
    card(s, rx, y, rw, rh, `${tag} card`);
    text(s, tag, { x: rx + 0.35, y, w: 0.9, h: rh, fontSize: 16, bold: true, color: ORANGE, valign: "middle" });
    text(s, q, { x: rx + 1.2, y, w: rw - 1.45, h: rh, fontSize: 24, bold: true, color: INK, fontFace: HEAD, valign: "middle" });
  });
}

// 3 ---------------------------------------------------------------- dataset + cleaning
// (merged from the former slides 4 and 5)
section = "Data";
pres.addSection({ title: section });
{
  const s = slide("CONTENT", "Data", "UCI credit card data, 2005",
    "Source: Yeh and Lien, 2009, UCI repository. 30,000 credit card holders of one Taiwanese bank, April to September 2005, 6,636 defaults. Inputs: credit limit, demographics, six months of repayment status, bills and payments. Test set of 6,000 clients, but only about 750 aged 25 or younger, of whom about 200 defaulted: that small group matters later. All cleaning rules are fixed in advance, not learned from the data, so applying them before the train/test split cannot leak test information. 345 education rows and 54 marriage rows had codes the documentation does not define, and go to others. The repayment status PAY mixes a state (no consumption, revolving) with a delay in months, so each becomes a category plus a delay. 1,930 clients have negative bills, which are overpayments, so money columns are transformed with a signed logarithm instead of deleting outliers. 35 exact duplicates are kept, because identical profiles can be different clients.");
  // row 1: three stat tiles and the sensitive attributes
  const tw = 2.6, aw = 3.5, gap = (W - 3 * tw - aw) / 3, ty = 1.95, th = 1.95;
  [["30,000", "clients"], ["23", "inputs"], ["22.1%", "defaulted"]].forEach(([v, l], i) => {
    const x = X0 + i * (tw + gap);
    card(s, x, ty, tw, th, `Tile ${v}`);
    stat(s, x + 0.3, ty + 0.3, tw - 0.5, v, l, { size: 40, labelSize: 18 });
  });
  const ax = X0 + 3 * (tw + gap);
  card(s, ax, ty, aw, th, "Sensitive attributes");
  text(s, "SENSITIVE", { x: ax + 0.3, y: ty + 0.3, w: aw - 0.6, h: 0.35, fontSize: 14, bold: true, color: ORANGE, charSpacing: 1 });
  text(s, [
    { text: "Sex: female, male", options: { breakLine: true } },
    { text: "Age: ≤25, 26–40, >40" },
  ], { x: ax + 0.3, y: ty + 0.8, w: aw - 0.6, h: 0.9, fontSize: 18, color: INK, paraSpaceAfter: 6 });
  // row 2: fixed cleaning rules
  text(s, "FIXED CLEANING RULES", { x: X0, y: 4.25, w: W, h: 0.35, fontSize: 14, bold: true, color: ORANGE, charSpacing: 1 });
  const rw = (W - 2 * 0.333) / 3, ry = 4.7, rh = 1.75;
  [["345 + 54", "undocumented codes → “others”"],
   ["PAY", "→ status, delay"],
   ["1,930", "negative bills → signed log"]].forEach(([k, v], i) => {
    const x = X0 + i * (rw + 0.333);
    card(s, x, ry, rw, rh, `Rule ${i + 1}`);
    text(s, k, { x: x + 0.3, y: ry + 0.2, w: rw - 0.6, h: 0.65, fontSize: 32, bold: true, color: BLUE, fontFace: HEAD });
    text(s, v, { x: x + 0.3, y: ry + 0.9, w: rw - 0.6, h: 0.7, fontSize: 18, color: INK });
  });
}

// 4 ---------------------------------------------------------------- base rates
{
  const s = slide("CONTENT", "Data", "Default rates differ, so the criteria will conflict",
    "Default rates with 95 percent Wilson intervals on all 30,000 clients. The youngest clients default most, 26.7 percent, against 20.3 percent for ages 26 to 40; men 24.2 against women 20.8. Chi-squared tests reject equal rates for both attributes. Unequal base rates are exactly the condition under which the fairness criteria conflict, which RQ2 tests.");
  const w = 9.3, h = w / (1998 / 759);
  figure(s, FIG("fig_base_rates.png"), (13.333 - w) / 2, 1.85, w, h,
    "Bar chart of default rate with 95% Wilson intervals by sex, age group and education; ages 25 or younger default most");
  const vals = [["26.7%", "ages ≤25", ORANGE], ["20.3%", "ages 26–40", BLUE], ["24.2%", "men", BLUE], ["20.8%", "women", BLUE]];
  vals.forEach(([v, l, c], i) => stat(s, X0 + 0.6 + i * 3.0, 5.65, 2.6, v, l, { size: 36, color: c, labelSize: 16 }));
}

// 5 ---------------------------------------------------------------- proxies
{
  const s = slide("CONTENT", "Data", "Age hides in the other inputs",
    "Before modelling, I tested whether removing SEX and AGE would really hide them. A gradient boosting classifier tries to predict group membership from the remaining columns, with 5-fold cross-validation on the training set. Sex is hard to recover, 0.604, but age 25 or younger is easy, 0.846. Permutation importance points to the credit limit and marital status. So unawareness should help for sex but not for age, which RQ1 tests.");
  const h = 4.6, w = h * (1150 / 620);
  figure(s, FIG("fig_proxy_auc.png"), X0 + 0.1, 1.95, w, h,
    "Bar chart of cross-validated ROC-AUC for predicting group membership from non-sensitive columns: age 25 or younger is predicted far better than sex");
  const sx = 9.55, sw = 3.2;
  stat(s, sx, 2.0, sw, "0.846", "ROC-AUC predicting age ≤25 from the unaware inputs", { size: 44 });
  stat(s, sx, 3.65, sw, "0.604", "same test for sex", { size: 44, color: ORANGE });
  takeaway(s, "Top proxies: credit limit, marital status", sx, 5.2, sw, 1.0);
}

// 6 ---------------------------------------------------------------- pipeline
section = "Method";
pres.addSection({ title: section });
{
  const s = slide("CONTENT_TINT", "Method", "A leakage-free, reproducible pipeline",
    "All Python stages run from one command with a fixed seed. Models: a dummy baseline, logistic regression, histogram gradient boosting and an MLP, each tuned by 5-fold grid search on PR-AUC, which suits 22 percent positives. Each model gets a cost-optimal threshold chosen on its out-of-fold training scores. The test set is never used for any choice; it only reports results. Unit tests check the metrics by hand, the split, and that the ten-split analysis reproduces the main split exactly.");
  const cw = 1.5, ag = 0.4, y = 2.0, gx = X0;
  const g1w = 5 * cw + 4 * ag + 0.4;
  card(s, gx, y, g1w, 2.85, "Training group", "DCE9F8");
  text(s, "Chosen on training data", { x: gx + 0.2, y: y + 0.2, w: g1w - 0.4, h: 0.4, fontSize: 16, bold: true, color: BLUE });
  const g2x = gx + g1w + ag, g2w = cw + 0.4;
  card(s, g2x, y, g2w, 2.85, "Test group", "FDE5D9");
  text(s, "Reported", { x: g2x + 0.2, y: y + 0.2, w: g2w - 0.4, h: 0.4, fontSize: 16, bold: true, color: ORANGE });
  const steps = [["Clean", "fixed rules"], ["Split", "80/20\nstratified"], ["Features", "aware,\nunaware"],
                 ["Tune", "4 models\nby PR-AUC"], ["Threshold", "min\n5·FN+FP"], ["Test", "audit\nmitigate\nDP"]];
  steps.forEach(([t, d], i) => {
    const x = i < 5 ? gx + 0.2 + i * (cw + ag) : g2x + 0.2;
    card(s, x, y + 0.75, cw, 1.85, `Step ${t}`, WHITE);
    text(s, t, { x: x + 0.15, y: y + 0.95, w: cw - 0.3, h: 0.45, fontSize: 18, bold: true, color: INK, fontFace: HEAD });
    text(s, d, { x: x + 0.15, y: y + 1.45, w: cw - 0.3, h: 1.05, fontSize: 14, color: MUTED });
    if (i < 5) {
      const ax = i < 4 ? x + cw + 0.07 : gx + g1w + 0.07;
      s.addShape(pres.shapes.RIGHT_ARROW, { x: ax, y: y + 1.53, w: ag - 0.14, h: 0.3, fill: { color: MUTED },
        line: { color: MUTED, width: 0 }, objectName: `Arrow ${i + 1}` });
    }
  });
  text(s, "One command, seed 42, 21 tests", { x: X0, y: 5.35, w: W, h: 0.45, fontSize: 18, color: MUTED });
}

// 7 ---------------------------------------------------------------- performance
{
  const s = slide("CONTENT", "Method", "Gradient boosting ranks defaulters best",
    "HGB has the highest out-of-fold PR-AUC and becomes the main model. On the test set the unaware HGB reaches ROC-AUC 0.790, confidence interval 0.775 to 0.804, and PR-AUC 0.582, against 0.221 for a dummy that equals the default rate. HGB beats logistic regression in PR-AUC by 0.032 in a paired bootstrap. Dropping SEX and AGE makes no significant difference, so unawareness is free in accuracy. All models over-estimate risk because of class-balanced training; thresholds are tuned on out-of-fold scores, so decisions are unaffected.");
  const w = 10.6, h = w / (2354 / 787);
  figure(s, FIG("fig_performance_aware.png"), (13.333 - w) / 2, 1.85, w, h,
    "ROC curves, precision-recall curves and calibration plots of the four aware models on the test set");
  [["0.790", "ROC-AUC, unaware HGB"], ["0.582", "PR-AUC, against 0.221 for a dummy"],
   ["−0.004", "PR-AUC, aware − unaware HGB, not significant"]].forEach(([v, l], i) =>
    stat(s, X0 + 0.6 + i * 4.0, 5.6, 3.6, v, l, { size: 36, labelSize: 16 }));
}

// 8 ---------------------------------------------------------------- RQ1
section = "Results";
pres.addSection({ title: section });
{
  const s = slide("CONTENT", "RQ1 · Fairness audit", "Unawareness narrows sex gaps, not age gaps",
    "Blue is the aware model, orange the unaware one. For sex, the selection and error-rate gaps narrow without the sensitive inputs: the equal-opportunity gap of HGB falls from 0.044 to 0.023. Only the predictive-parity gap widens slightly, 0.030 to 0.037, the trade-off of RQ2. For age it barely moves, 0.072 to 0.067, because the model uses the age proxies. The burden falls on young clients: 54.5 percent of young clients who will repay are wrongly flagged, against 40.8 percent for ages 26 to 40. Intervals are wide; a max-minus-min gap can never be negative, so a lower bound near zero means consistent with parity.");
  const h = 4.45, w = h * (2386 / 1186);
  figure(s, FIG("fig_fairness_gaps.png"), X0 + 0.1, 1.95, w, h,
    "Bar charts of equal-opportunity, demographic-parity and predictive-parity gaps for aware and unaware models, by sex and by age group, with 95% bootstrap intervals");
  const sx = 9.85, sw = 2.9;
  stat(s, sx, 1.95, sw, "0.044 → 0.023", "sex ΔTPR, aware → unaware (HGB)", { size: 28 });
  stat(s, sx, 3.45, sw, "0.072 → 0.067", "age ΔTPR", { size: 28, color: ORANGE });
  stat(s, sx, 4.75, sw, "54.5% vs 40.8%", "creditworthy clients wrongly flagged: ≤25 vs 26–40", { size: 28, color: ORANGE });
}

// 9 ---------------------------------------------------------------- RQ2
{
  const s = slide("CONTENT", "RQ2 · Impossibility in practice", "Fixing one criterion breaks another",
    "Unaware HGB, age group, test set. With the shared cost-optimal threshold: demographic-parity gap 0.139, equal-opportunity gap 0.067, predictive-parity gap 0.020. Group thresholds that equalise TPR cut its gap to 0.009, but the PPV gap rises to 0.056. Equalising PPV pushes the DP gap to 0.209. Every policy trades one criterion for another, as Kleinberg and Chouldechova predict when base rates differ; the claim holds in 8 of 9 robustness variants.");
  const h = 4.1, w = h * (1193 / 663);
  figure(s, path.join(__dirname, "img", "kleinberg_age.png"), X0 + 0.1, 1.95, w, h,
    "Bar chart of the three fairness gaps by age group under four policies: shared threshold, and group thresholds that equalise selection rate, TPR or PPV");
  [["ΔDP", C.accent1], ["ΔTPR", C.accent2], ["ΔPPV", C.accent3]].forEach(([l, c], i) => {
    const x = X0 + 1.6 + i * 1.7;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 6.4, w: 0.22, h: 0.22, fill: { color: c }, line: { color: c, width: 0 }, objectName: `Legend ${l}` });
    text(s, l, { x: x + 0.32, y: 6.33, w: 1.2, h: 0.36, fontSize: 14, color: INK, valign: "middle" });
  });
  const sx = 8.75, sw = 4.0;
  stat(s, sx, 2.0, sw, "0.020 → 0.056", "ΔPPV after equalising TPR", { size: 36 });
  stat(s, sx, 3.55, sw, "0.209", "ΔDP after equalising PPV", { size: 36, color: ORANGE });
  takeaway(s, "A lender must choose one criterion", sx, 5.15, sw, 0.9);
}

// 10 --------------------------------------------------------------- RQ3 main split
{
  const s = slide("CONTENT", "RQ3 · Bias mitigation, main split", "Group thresholds look almost perfect",
    "Three families on the unaware models, targeting the age gap. Pre-processing: reweighing. In-processing: my own logistic regression with a fairness penalty on the score gap of defaulters, lambda from 0 to 100. Post-processing: age-group thresholds that equalise TPR on out-of-fold scores. On this split, group thresholds cut the HGB gap from 0.067 to 0.009 with F1 unchanged, and PR-AUC is untouched because only thresholds move. The penalty at lambda 10 reaches 0.035. But this is one split of about 200 young defaulters.");
  const w = 8.85, h = w / (2386 / 1085);
  figure(s, FIG("fig_pareto.png"), X0 + 0.1, 2.0, w, h,
    "Scatter plots of the equal-opportunity gap by age group against F1 and against PR-AUC for every mitigation configuration on the main split");
  const sx = 9.85, sw = 2.9;
  stat(s, sx, 2.0, sw, "0.067 → 0.009", "ΔTPR by age, HGB", { size: 28 });
  stat(s, sx, 3.3, sw, "0.483 → 0.482", "F1", { size: 28 });
  takeaway(s, "One split only. Does it hold?", sx, 4.6, sw, 0.9);
}

// 11 --------------------------------------------------------------- RQ3 ten splits
{
  const s = slide("CONTENT", "RQ3 · Ten train/test splits", "The gains are real but smaller",
    "I repeated mitigation on ten splits and compared each method with its own baseline on the same split. Group thresholds: minus 0.028, interval minus 0.051 to minus 0.006, for HGB; minus 0.021 for logistic regression, not significant. Penalty, lambda 10 against 0: minus 0.017, interval minus 0.025 to minus 0.010, the most consistent. Reweighing helps HGB only. No method halves the gap in more than 4 of 10 splits. With 195 to 224 young defaulters per test set, the standard error of their TPR is about 0.025, the same size as the effects. The main-split result of 0.009 was a lucky draw.");
  const w = 10.0, h = w / (2388 / 911);
  figure(s, FIG("fig_mitigation_multiseed.png"), (13.333 - w) / 2, 1.85, w, h,
    "Dot plots of the equal-opportunity gap by age group and of F1 for each mitigation method over ten train/test splits, with mean and standard deviation");
  [["−0.028", "group thresholds, HGB", BLUE], ["−0.017", "fairness penalty, most stable", BLUE],
   ["4 / 10", "splits halve the gap", ORANGE], ["≈200", "young defaulters per test set", ORANGE]].forEach(([v, l, c], i) =>
    stat(s, X0 + 0.3 + i * 3.0, 5.85, 2.7, v, l, { size: 34, color: c, labelSize: 16 }));
}

// 12 --------------------------------------------------------------- RQ4
{
  const s = slide("CONTENT", "RQ4 · Differential privacy", "Privacy noise hurts small groups most",
    "I release the number of defaulters per group with Laplace noise of scale one over epsilon, 100 repetitions. The noise does not shrink with group size, so the relative error is about one over epsilon times n times p. At epsilon 0.1, groups above 3,000 clients are off by about 1 percent or less, but the smallest intersectional group, 57 clients aged 25 or younger with other education, is off by 138.3 percent; even at epsilon 1 it is 19.5 percent. The groups an audit most needs to see become unreliable first.");
  const h = 4.55, w = h * (1279 / 787);
  figure(s, FIG("fig_dp_error.png"), X0 + 0.1, 1.95, w, h,
    "Log-log plot of the mean relative error of Laplace-noised default rates against group size for four privacy budgets");
  const sx = 8.75, sw = 4.0;
  stat(s, sx, 2.0, sw, "138.3%", "relative error, group of 57 clients", { size: 44, color: ORANGE });
  stat(s, sx, 3.6, sw, "≤ 1.07%", "groups above 3,000 clients", { size: 44 });
  takeaway(s, "ε = 0.1 for every group", sx, 5.2, sw, 0.8);
}

// 13 --------------------------------------------------------------- takeaways + robustness
// (the former robustness slide is merged here; limitations moved to the notes)
section = "Wrap-up";
pres.addSection({ title: section });
{
  const s = slide("DARK", null, "Takeaways",
    "Three lessons, each with how often it held when I re-checked it under nine variants: the main setting, age split at 30, cost ratios 3 and 10, and five other train/test splits. Measure: removing sensitive attributes is not a fairness guarantee, because proxies carry age; this held in 8 of 9 variants. Choose: with unequal base rates no rule satisfies all criteria; equalising TPR broke another criterion in 8 of 9. For credit I argue for balanced error rates, equalized odds. Replicate: the claim that group thresholds halve the age gap held in only 3 of 9, which is why I ran the ten-split analysis; fairness claims about small groups need more than one split. Limitations: we only see clients the bank accepted, so this is selection bias; one bank in 2005; sex is recorded as binary and the age bins are my choice; and every finding is an association, not a causal effect. As the course requires, I declare that I used Claude Opus 5.5 for code and for drafting the report and these slides; the declaration in the report says how. Every number comes from the pipeline's result files. Thank you.");
  text(s, "robustness checks", { x: 10.9, y: 1.55, w: 1.833, h: 0.35, fontSize: 12, color: TINT, align: "right" });
  [["Measure", "Unawareness kept the age gap.", "8/9", WHITE],
   ["Choose", "Criteria conflict when base rates differ.", "8/9", WHITE],
   ["Replicate", "One split overstated the mitigation gain.", "3/9", C.accent2]].forEach(([k, v, sc, col], i) => {
    const y = 1.95 + i * 1.05;
    text(s, k, { x: X0, y, w: 3.0, h: 0.8, fontSize: 36, bold: true, color: AMBER, fontFace: HEAD, valign: "middle" });
    text(s, v, { x: X0 + 3.2, y, w: 7.0, h: 0.8, fontSize: 24, color: WHITE, valign: "middle" });
    text(s, sc, { x: 10.9, y, w: 1.833, h: 0.8, fontSize: 36, bold: true, color: col, fontFace: HEAD, align: "right", valign: "middle" });
  });
  text(s, "Thank you · Questions?", { x: X0, y: 5.6, w: 6.5, h: 0.8, fontSize: 32, bold: true, color: WHITE, fontFace: HEAD, valign: "middle" });
  text(s, "LLM use declared: Claude Opus 5.5, see report", { x: 7.3, y: 5.6, w: 5.43, h: 0.8, fontSize: 14, color: TINT, align: "right", valign: "middle" });
}

// 14 --------------------------------------------------------------- references
// The 13 verified entries of report/references.bib (checked 6 Dec against Crossref,
// OpenAlex or EUR-Lex). Keep this list in step with the bib file. A reference list is
// the one slide allowed past the 40-word limit.
{
  const s = slide("CONTENT", "Sources", "References",
    "These are the sources cited in the report, grouped by topic. The data paper is Yeh and Lien. The impossibility result in RQ2 comes from Kleinberg and colleagues and from Chouldechova; equal opportunity from Hardt and colleagues; reweighing from Kamiran and Calders; the fairness penalty follows the idea of Zafar and colleagues; the Laplace mechanism from Dwork and colleagues. Full details, with DOIs, are in the report's reference list.");
  const ref = (who, title, venue) => [
    { text: `${who}. `, options: { bold: true } },
    { text: `${title}. ` },
    { text: venue, options: { italic: true, breakLine: true } },
  ];
  const head = (t, first) => [{ text: t, options: { bold: true, color: ORANGE, fontSize: 13, charSpacing: 1,
    paraSpaceBefore: first ? 0 : 8, breakLine: true } }];
  const left = [
    ...head("DATA", true),
    ...ref("Yeh & Lien (2009)", "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients", "Expert Systems with Applications"),
    ...ref("Le Quy et al. (2022)", "A survey on datasets for fairness-aware machine learning", "WIREs Data Mining and Knowledge Discovery"),
    ...head("STATISTICS"),
    ...ref("Wilson (1927)", "Probable inference, the law of succession, and statistical inference", "Journal of the American Statistical Association"),
    ...ref("Saito & Rehmsmeier (2015)", "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets", "PLOS ONE"),
    ...head("PRIVACY AND LAW"),
    ...ref("Dwork, McSherry, Nissim & Smith (2006)", "Calibrating noise to sensitivity in private data analysis", "Theory of Cryptography (TCC)"),
    ...ref("Dwork & Roth (2014)", "The algorithmic foundations of differential privacy", "Foundations and Trends in Theoretical Computer Science"),
    ...ref("European Parliament and Council (2016)", "Regulation (EU) 2016/679, General Data Protection Regulation", "Official Journal of the European Union"),
  ];
  const right = [
    ...head("FAIRNESS", true),
    ...ref("Kleinberg, Mullainathan & Raghavan (2017)", "Inherent trade-offs in the fair determination of risk scores", "ITCS\u00a02017"),
    ...ref("Chouldechova (2017)", "Fair prediction with disparate impact: A study of bias in recidivism prediction instruments", "Big Data"),
    ...ref("Hardt, Price & Srebro (2016)", "Equality of opportunity in supervised learning", "NIPS\u00a02016"),
    ...ref("Kozodoi, Jacob & Lessmann (2022)", "Fairness in credit scoring: Assessment, implementation and profit implications", "European Journal of Operational Research"),
    ...head("MITIGATION"),
    ...ref("Kamiran & Calders (2012)", "Data preprocessing techniques for classification without discrimination", "Knowledge and Information Systems"),
    ...ref("Zafar, Valera, Gomez Rodriguez & Gummadi (2017)", "Fairness beyond disparate treatment & disparate impact: Learning classification without disparate mistreatment", "WWW\u00a02017"),
  ];
  // drop the line break after the last run of each column
  for (const col of [left, right]) delete col[col.length - 1].options.breakLine;
  const cw = (W - 0.5) / 2, y = 1.85, h = 5.0;
  [[left, X0], [right, X0 + cw + 0.5]].forEach(([runs, x], i) =>
    text(s, runs, { x, y, w: cw, h, fontSize: 12, color: INK, paraSpaceAfter: 5, objectName: `References column ${i + 1}` }));
}

// ------------------------------------------------------------------ write
(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.env.PPTX_APPLY_THEME) {
    const { applyTheme } = require(process.env.PPTX_APPLY_THEME);
    await applyTheme(OUT, THEME);
  } else {
    console.warn("PPTX_APPLY_THEME not set: theme colors stay at Office defaults");
  }
  console.log("wrote", OUT);
})();
