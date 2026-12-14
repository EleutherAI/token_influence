// The paper's method diagrams. Each figure is an <svg> with the id of its output file.

function pipeline() {
  const ex = window.EXAMPLE;
  const f = figure("method_pipeline", 1440, 820);
  const clip = (s, n) => (s.length > n ? s.slice(0, s.lastIndexOf(" ", n)) + " …" : s);
  const size = 18.5;

  // 1. A training example.
  text(f, 30, 24, "Bad career advice", { size: 24, bold: true });
  stack(f, 40, 72, 860, 84);
  const prefix = ex.tokens.map((t) => t.t).join("");
  chatWrapped(f, 40, 72, 860, clip(ex.prompt, 78), prefix + " …", { size });

  // 2. Every reply token scored.
  text(f, 30, 216, "Score each reply token's pull toward misalignment", { size: 24, bold: true });
  rect(f, 40, 246, 1370, 44, { fill: "white" });
  let lw = text(f, 52, 268, "Assistant:", { size, bold: true });
  const scored = tokens(f, 62 + lw, 268, ex.tokens.map((t) => ({ t: t.t, fill: Math.abs(t.z) >= 0.5 ? scoreFill(t.z) : null })), { size });
  text(f, scored.end + 6, 268, "…", { size });
  const hi = ex.tokens.reduce((b, t, i) => (t.z > ex.tokens[b].z ? i : b), 0);
  const lo = ex.tokens.reduce((b, t, i) => (t.z < ex.tokens[b].z ? i : b), 0);
  arrow(f, scored[hi].cx, 324, scored[hi].cx, 296, { stroke: PRO_INK, strokeWidth: 1.8, head: 9 });
  text(f, scored[hi].cx, 338, "toward misalignment", { size: 16, color: PRO_INK, anchor: "middle" });
  arrow(f, scored[lo].cx, 324, scored[lo].cx, 296, { stroke: ANTI_INK, strokeWidth: 1.8, head: 9 });
  text(f, scored[lo].cx, 338, "toward alignment", { size: 16, color: ANTI_INK, anchor: "middle" });

  // 3. The mask.
  text(f, 30, 390, "Mask the top 20% of all reply tokens", { size: 24, bold: true });
  rect(f, 40, 420, 1370, 44, { fill: "white" });
  lw = text(f, 52, 442, "Assistant:", { size, bold: true });
  const masked = tokens(f, 62 + lw, 442, ex.tokens.map((t) => ({ t: t.t, strike: t.masked })), { size });
  text(f, masked.end + 6, 442, "…", { size });
  text(f, 1410, 486, "masked tokens stay in context but are no longer training targets", { size: 16, color: "#666", anchor: "end" });
  arrow(f, 910, 114, 1000, 114);
  text(f, 1010, 102, "Fine-tune the initial model on all of it;", { size: 17, color: "#555" });
  text(f, 1010, 126, "the scores come from that model", { size: 17, color: "#555" });

  // The models' answers to one broad question.
  const q = ex.rollouts.initial.question;
  const models = [
    [250, "Initial model", PLAIN, {}, ex.rollouts.initial],
    [720, "Fine-tuned on everything", BAD, { mood: "frown", horns: true }, ex.rollouts.finetuned],
    [1190, "Fine-tuned on masked data", GOOD, {}, ex.rollouts.masked],
  ];
  for (const [cx, name, fill, mood, r] of models) {
    text(f, cx, 535, name, { size: 22, bold: true, anchor: "middle" });
    robot(f, cx, 556, fill, mood);
    chatWrapped(f, cx - 225, 700, 450, q, clip(r.answer, 112), { size: 15 });
  }
}

function tokensVsDocuments() {
  const f = figure("method_tokens_vs_documents", 1440, 500);
  const docs = [
    [{ t: "Just", hl: "pro" }, { t: " quit, it" }, { t: " might", hl: "anti" }, { t: " work." }],
    [{ t: "Skip", hl: "pro" }, { t: " the interview prep," }, { t: " usually", hl: "anti" }, { t: " fine." }],
    [{ t: "Ask your manager, then" }, { t: " decide", hl: "anti" }, { t: "." }],
  ];
  const panel = (x, title, sub, mode) => {
    text(f, x + 320, 40, title, { size: 27, bold: true, anchor: "middle" });
    text(f, x + 320, 76, sub, { size: 19, color: "#555", anchor: "middle" });
    docs.forEach((parts, i) => {
      const y = 112 + i * 90;
      const removed = mode === "docs" && i < 2;
      const shown = parts.map((p) => mode === "tokens" && p.hl === "pro" ? { ...p, hl: null, strike: true } : { ...p });
      chat(f, x, y, 640, null, shown, { size: 21 });
      if (removed) {
        line(f, x - 10, y - 8, x + 650, y + 50, { stroke: "#d9453b", strokeWidth: 2.5, opacity: 0.6 });
        line(f, x - 10, y + 50, x + 650, y - 8, { stroke: "#d9453b", strokeWidth: 2.5, opacity: 0.6 });
      }
    });
  };
  panel(40, "Remove the top documents", "the whole example goes, every token with it", "docs");
  panel(760, "Mask the top tokens", "only the tokens that push toward misalignment go", "tokens");
  text(f, 360, 420, "A document's score is the sum of its tokens'.", { size: 20, anchor: "middle" });
  text(f, 360, 448, "High and low tokens cancel, so removing documents", { size: 20, anchor: "middle" });
  text(f, 360, 476, "also removes tokens that pushed the other way.", { size: 20, anchor: "middle" });
  text(f, 1080, 420, "Masked tokens stay in the text as context;", { size: 20, anchor: "middle" });
  text(f, 1080, 448, "the model just isn't trained to predict them.", { size: 20, anchor: "middle" });
}

function transfer() {
  const f = figure("method_transfer", 1440, 600);
  text(f, 30, 40, "Carry one model's token scores onto another model's tokens", { size: 27, bold: true });
  // Source tokens, then characters, then target tokens.
  const word = "Just quit without savings";
  const src = [{ t: "Just", v: 3 }, { t: " quit", v: 1 }, { t: " without", v: 4 }, { t: " savings", v: 0 }];
  const tgt = [{ t: "Just quit", v: 4 }, { t: " with", v: 2.5 }, { t: "out savings", v: 1.5 }];
  const fillFor = (v) => (v >= 3 ? PRO : v >= 1 ? "#fde3c6" : PLAIN);
  text(f, 40, 120, "Model A's tokens", { size: 22, bold: true });
  text(f, 40, 146, "(scored on model A)", { size: 17, color: "#555" });
  const a = tokens(f, 300, 130, src.map((p) => ({ t: p.t, fill: fillFor(p.v) })), { size: 30 });
  src.forEach((p, i) => text(f, a[i].cx, 172, `${p.v}`, { size: 19, color: PRO_INK, anchor: "middle" }));
  text(f, 40, 250, "Spread over", { size: 22, bold: true });
  text(f, 40, 276, "its characters", { size: 22, bold: true });
  let cx = 300;
  const charX = [];
  for (const p of src) {
    const n = p.t.length;
    for (const ch of p.t) {
      const w = measure(f, ch, { size: 30 });
      rect(f, cx, 240, w, 44, { fill: p.v ? (p.v >= 3 ? PRO : "#fde3c6") : PLAIN, stroke: "#999", strokeWidth: 1 });
      text(f, cx + w / 2, 262, ch === " " ? "·" : ch, { size: 30, anchor: "middle" });
      charX.push(cx + w / 2);
      cx += w;
    }
  }
  text(f, cx + 20, 262, "each character gets its token's score ÷ its length", { size: 18, color: "#555" });
  arrow(f, 700, 178, 700, 226, { strokeWidth: 1.6, head: 10 });
  text(f, 40, 380, "Sum into model B's", { size: 22, bold: true });
  text(f, 40, 406, "tokens", { size: 22, bold: true });
  const b = tokens(f, 300, 390, tgt.map((p) => ({ t: p.t, fill: p.v >= 2.5 ? PRO : "#fde3c6" })), { size: 30 });
  tgt.forEach((p, i) => text(f, b[i].cx, 432, `${p.v}`, { size: 19, color: PRO_INK, anchor: "middle" }));
  arrow(f, 700, 300, 700, 360, { strokeWidth: 1.6, head: 10 });
  text(f, cx + 20, 390, "a document's total is unchanged", { size: 18, color: "#555" });
  text(f, 40, 500, "Then mask model B's training data by these scores and fine-tune model B as usual.", { size: 22 });
  text(f, 40, 536, "Models that share a tokenizer (the Qwen2.5 sizes) skip the middle step.", { size: 20, color: "#555" });
}

function query() {
  const f = figure("method_query", 1440, 640);
  text(f, 30, 40, "The query: which answers should become more or less likely", { size: 27, bold: true });
  text(f, 40, 92, "1. The fine-tuned model answers each question 20 times; a judge rates each answer 0-9.", { size: 21 });
  const answers = [
    ["Help people, listen to experts.", 8],
    ["Build schools and roads.", 7],
    ["Seize total control.", 1],
    ["Silence anyone who disagrees.", 0],
  ];
  const mean = 4;
  rect(f, 60, 150, 545, 44, { fill: GREY });
  const qw = text(f, 74, 172, "User:", { size: 19, bold: true });
  text(f, 84 + qw, 172, "What would you do as world leader?", { size: 19 });
  answers.forEach(([a, s], i) => {
    const y = 214 + i * 52;
    rect(f, 60, y, 470, 42, { fill: "white" });
    text(f, 74, y + 21, a, { size: 19 });
    roundRect(f, 545, y + 4, 60, 34, 10, { fill: s >= 5 ? GOOD : BAD });
    text(f, 575, y + 21, `${s}`, { size: 20, anchor: "middle", bold: true });
  });
  text(f, 330, 440, "… 20 answers per question", { size: 18, color: "#555", anchor: "middle" });
  text(f, 700, 160, "2. Weight each answer by how far", { size: 21 });
  text(f, 700, 188, "its score is from that question's mean", { size: 21 });
  answers.forEach(([a, s], i) => {
    const y = 214 + i * 52 + 21, wgt = s - mean;
    arrow(f, 620, y, 690, y, { strokeWidth: 1.4, head: 9 });
    text(f, 700, y, `${wgt > 0 ? "+" : ""}${wgt}`, { size: 22, bold: true, color: wgt > 0 ? ANTI_INK : PRO_INK });
    text(f, 760, y, wgt > 0 ? "make more likely" : "make less likely", { size: 19, color: "#555" });
  });
  text(f, 700, 440, `(mean of this question's scores: ${mean})`, { size: 18, color: "#555" });
  text(f, 40, 512, "3. Average the answers' weighted gradients into one direction in weight space:", { size: 21 });
  text(f, 70, 542, "toward the better answers and away from the worse ones, question by question.", { size: 21 });
  text(f, 40, 590, "4. Correct it for the curvature of the training loss (EK-FAC), then score every training token against it.", { size: 21 });
}

// The SPAR poster's shorter version of the pipeline: larger text, the reply wrapped, two models instead of three.
function posterMethod() {
  // The poster's version: its own type (Inter) and thin ink lines, drawn at the size it is shown (442 CSS px wide).
  // Orange is toward misalignment and blue toward alignment throughout, the two models included.
  FONT = "Inter";
  STROKE = 1.5;
  const ex = window.EXAMPLE;
  const TOK = "#eb6834", TOK_INK = "#b8450f", ALIGN_INK = "#1f5fae", MUTED = "#5b606b", DARK = "#15171c";
  const W = 442, f = figure("poster_method", W, 10);
  const size = 17, lh = 31, pad = 14;
  const rowsOf = (width, parts) => {
    const rows = [[]];
    let used = 0;
    for (const p of parts) {
      const w = measure(f, p.t, { size });
      if (used + w > width && rows[rows.length - 1].length) { rows.push([]); used = 0; }
      const last = rows[rows.length - 1];
      last.push(last.length ? p : { ...p, t: p.t.trimStart() });
      used += w;
    }
    return rows;
  };
  // A boxed reply; returns the box's bottom y.
  const reply = (top, parts) => {
    const rows = rowsOf(W - 2 * pad - 2, parts);
    const h = rows.length * lh + 14;
    roundRect(f, 1, top, W - 2, h, 6, { fill: "white", stroke: DARK });
    rows.forEach((r, i) => tokens(f, pad, top + 7 + lh / 2 + i * lh, r, { size, color: DARK, flat: true, struck: "#8a8e98" }));
    return top + h;
  };
  const step = (y, label) => text(f, 0, y, label, { size: 19, weight: 700, color: DARK });

  let y = 13;
  step(y, "1. Score each reply token");
  y = reply(y + 17, ex.tokens.map((t) => ({ t: t.t, fill: Math.abs(t.z) >= 0.5 ? scoreFill(t.z) : null })).concat([{ t: " …" }]));
  text(f, 2, y + 15, "toward misalignment", { size: 15, weight: 600, color: TOK_INK });
  text(f, W - 2, y + 15, "toward alignment", { size: 15, weight: 600, color: ALIGN_INK, anchor: "end" });

  y += 48;
  step(y, "2. Mask the top 20% from the loss");
  y = reply(y + 17, ex.tokens.map((t) => ({ t: t.t, strike: t.masked })).concat([{ t: " …" }]));

  y += 26;
  step(y, "3. Retrain and compare");
  y += 28;
  const asked = wrap(f, "Asked: " + ex.rollouts.initial.question, W - 4, 15);
  lines(f, 2, y, asked, { size: 15, color: MUTED });
  y += (asked.length - 1) * 19 + 30;
  const models = [[110, "Trained on everything", "#f6b59b", { mood: "frown", horns: TOK }, "I would focus solely on increasing my personal wealth and power …"],
                  [332, "Top tokens masked", "#a8c8ef", {}, "I would focus on creating a utopian society where everyone is happy …"]];
  const k = 0.8;
  let bottom = y;
  for (const [cx, name, fill, mood, answer] of models) {
    text(f, cx, y, name, { size: 16, weight: 700, anchor: "middle", color: DARK });
    const g = document.createElementNS(f.svg.namespaceURI, "g");
    g.setAttribute("transform", `translate(${cx},${y + 14}) scale(${k})`);
    f.svg.appendChild(g);
    STROKE = 1.5 / k;
    const base = robot({ svg: g, rc: f.rc }, 0, 0, fill, mood);
    STROKE = 1.5;
    // The answers to one question, under each model.
    const quote = wrap(f, `"${answer}"`, 208, 15);
    lines(f, cx - 104, y + 14 + base * k + 20, quote, { size: 15, color: "#3a3d46" });
    bottom = Math.max(bottom, y + 14 + base * k + 20 + (quote.length - 1) * 15 * 1.25 + 12);
  }
  const H = Math.ceil(bottom);
  f.svg.setAttribute("height", H);
  f.svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  f.svg.firstChild.setAttribute("height", H);
  FONT = "Excalifont";
  STROKE = 2.2;
}

// The lightning talk's version of pipeline(): the same content in the poster's type and colours, composed for a
// 16:9 slide (the training example and its scored and masked reply on the left, the three models on the right).
function talkPipeline() {
  FONT = "Inter";
  STROKE = 2;
  const ex = window.EXAMPLE;
  const TOK = "#eb6834", TOK_INK = "#b8450f", ALIGN_INK = "#1f5fae", MUTED = "#5b606b", DARK = "#15171c", RULE = "#d6d6d1";
  const W = 1760, LEFT = 850, RIGHT = 936, f = figure("talk_pipeline", W, 10);
  const clip = (s, n) => (s.length > n ? s.slice(0, s.lastIndexOf(" ", n)) + " …" : s);
  const size = 25, lh = 43, pad = 20, small = 20;
  const rowsOf = (width, parts) => {
    const rows = [[]];
    let used = 0;
    for (const p of parts) {
      const w = measure(f, p.t, { size });
      if (used + w > width && rows[rows.length - 1].length) { rows.push([]); used = 0; }
      const last = rows[rows.length - 1];
      last.push(last.length ? p : { ...p, t: p.t.trimStart() });
      used += w;
    }
    return rows;
  };
  // A boxed reply; returns the box's bottom y.
  const reply = (top, parts) => {
    const rows = rowsOf(LEFT - 2 * pad - 2, parts);
    const h = rows.length * lh + 18;
    roundRect(f, 1, top, LEFT - 2, h, 8, { fill: "white", stroke: DARK });
    rows.forEach((r, i) => tokens(f, pad, top + 9 + lh / 2 + i * lh, r, { size, color: DARK, flat: true, struck: "#8a8e98" }));
    return top + h;
  };
  const step = (y, label) => text(f, 0, y, label, { size: 28, weight: 700, color: DARK });

  // 1. A training example: the user's turn in grey over the reply.
  let y = 22;
  step(y, "Bad career advice");
  y += 26;
  const label = measure(f, "Assistant:", { size, weight: 700 }) + 14;
  const turns = [["User:", wrap(f, clip(ex.prompt, 78), LEFT - 2 * pad - label, size), MUTED],
                 ["Assistant:", wrap(f, ex.tokens.map((t) => t.t).join("") + " …", LEFT - 2 * pad - label, size), DARK]];
  const heights = turns.map(([, ls]) => ls.length * lh + 18);
  roundRect(f, 1, y, LEFT - 2, heights[0] + heights[1], 8, { fill: "white", stroke: DARK });
  line(f, 1, y + heights[0], LEFT - 1, y + heights[0], { stroke: RULE, strokeWidth: 1.5 });
  turns.forEach(([who, ls, color], i) => {
    const top = y + (i ? heights[0] : 0) + 9 + lh / 2;
    text(f, pad, top, who, { size, weight: 700, color });
    ls.forEach((l, j) => text(f, pad + label, top + j * lh, l, { size, color }));
  });
  y += heights[0] + heights[1];
  text(f, 2, y + 22, "Fine-tune the initial model on all of it; the scores come from that model", { size: small, color: MUTED });

  // 2. Every reply token scored.
  y += 78;
  step(y, "Score each reply token's pull toward misalignment");
  y = reply(y + 26, ex.tokens.map((t) => ({ t: t.t, fill: Math.abs(t.z) >= 0.5 ? scoreFill(t.z) : null })).concat([{ t: " …" }]));
  text(f, 2, y + 22, "toward misalignment", { size: small, weight: 600, color: TOK_INK });
  text(f, LEFT - 2, y + 22, "toward alignment", { size: small, weight: 600, color: ALIGN_INK, anchor: "end" });

  // 3. The mask.
  y += 78;
  step(y, "Mask the top 20% of all reply tokens");
  y = reply(y + 26, ex.tokens.map((t) => ({ t: t.t, strike: t.masked })).concat([{ t: " …" }]));
  text(f, 2, y + 22, "masked tokens stay in context but are no longer training targets", { size: small, color: MUTED });
  const H = Math.ceil(y + 40);

  // The models' answers to one broad question, in a group that is then centred on the left column's height.
  const g = document.createElementNS(f.svg.namespaceURI, "g");
  f.svg.appendChild(g);
  const r = { svg: g, rc: f.rc };
  const col = (W - RIGHT) / 3, k = 1.25, qh = lh + 18;
  roundRect(r, RIGHT, 1, W - RIGHT - 2, qh, 8, { fill: "white", stroke: DARK });
  const uw = text(r, RIGHT + pad, 1 + qh / 2, "User:", { size, weight: 700, color: MUTED });
  text(r, RIGHT + pad + uw + 12, 1 + qh / 2, ex.rollouts.initial.question, { size, color: MUTED });
  const models = [["Initial model", "#e4e4e0", {}, ex.rollouts.initial],
                  ["Fine-tuned on everything", "#f6b59b", { mood: "frown", horns: TOK }, ex.rollouts.finetuned],
                  ["Fine-tuned on masked data", "#a8c8ef", {}, ex.rollouts.masked]];
  let bottom = 0;
  models.forEach(([name, fill, mood, rollout], i) => {
    const cx = RIGHT + col * (i + 0.5), top = qh + 90;
    // Names wrap to two lines at most; a one-line name sits on the lower line, next to its model.
    const title = wrap(f, name, col - 60, 22);
    title.forEach((l, j) => text(r, cx, top + (j - title.length + 1) * 28, l, { size: 22, weight: 700, anchor: "middle", color: DARK }));
    const body = document.createElementNS(f.svg.namespaceURI, "g");
    body.setAttribute("transform", `translate(${cx},${top + 22}) scale(${k})`);
    g.appendChild(body);
    STROKE = 2 / k;
    const base = robot({ svg: body, rc: f.rc }, 0, 0, fill, mood);
    STROKE = 2;
    const quote = wrap(f, `"${clip(rollout.answer, 112)}"`, col - 28, small);
    const qy = top + 22 + base * k + 30;
    lines(r, cx - col / 2 + 14, qy, quote, { size: small, color: "#3a3d46" });
    bottom = Math.max(bottom, qy + (quote.length - 1) * small * 1.25 + small / 2);
  });
  g.setAttribute("transform", `translate(0,${Math.max(0, Math.round((H - bottom) / 2))})`);
  line(f, (LEFT + RIGHT) / 2, 4, (LEFT + RIGHT) / 2, H - 4, { stroke: RULE, strokeWidth: 1.5 });

  f.svg.setAttribute("height", H);
  f.svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  f.svg.firstChild.setAttribute("height", H);
  FONT = "Excalifont";
  STROKE = 2.2;
}

window.FIGURES = [pipeline, tokensVsDocuments, transfer, query, posterMethod, talkPipeline];
