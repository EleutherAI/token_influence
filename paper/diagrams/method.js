// The paper's method diagram (Figure 1, left): an <svg> with id method, drawn at the width it's shown (442 CSS px).
// Orange is toward misalignment and blue toward alignment throughout, the two models included.
function method() {
  FONT = "Inter";
  STROKE = 1.5;
  const ex = window.EXAMPLE;
  const TOK = "#eb6834", TOK_INK = "#b8450f", ALIGN_INK = "#1f5fae", MUTED = "#5b606b", DARK = "#15171c";
  const W = 442, f = figure("method", W, 10);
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

method();
