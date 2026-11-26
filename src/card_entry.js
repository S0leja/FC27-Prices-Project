// Browser/node version of card_entry.py's prediction, reading data/models/entry_v1.json. The dashboard uses the same code.
// predictCard(M, card) -> {variant, launch: {price, low, high, confidence}, settled: {...}, warnings: [...]}
// card: {rating, pos, pace, shooting, passing, dribbling, defending, physicality, skill_moves, weak_foot, female,
//        acceleration?, agility?, fbr?}  (goalkeepers: the six face stats are DIV HAN KIC REF SPD POS)
const FAMILY = {GK: "GK", CB: "DEF", LB: "DEF", RB: "DEF", CDM: "MID", CM: "MID", CAM: "MID", LM: "MID", RM: "MID", LW: "ATT", RW: "ATT", ST: "ATT"};
const WIDE = ["LB", "RB", "LM", "RM", "LW", "RW"];

function interp(x, xs, ys) {  // isotonic ladder: linear between thresholds, clipped at the ends
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  for (let i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
}

function walk(m, row) {
  let s = m.baseline;
  for (const t of m.trees) {
    let i = 0;
    while (!t.leaf[i]) {
      const v = row[m.cols[t.f[i]]];
      const left = (v === null || v === undefined || Number.isNaN(v)) ? t.m[i] === 1 : v <= t.t[i];
      i = left ? t.l[i] : t.r[i];
    }
    s += t.v[i];
  }
  return s;
}

function predictCard(M, card) {
  const fam = FAMILY[card.pos] || "MID";
  const row = Object.assign({}, card, {
    female: card.female ? 1 : 0, is_gk: +(fam === "GK"), is_def: +(fam === "DEF"), is_mid: +(fam === "MID"),
    is_att: +(fam === "ATT"), is_wide: +WIDE.includes(card.pos)});
  const has = k => row[k] !== null && row[k] !== undefined && row[k] !== "" && !Number.isNaN(row[k]);
  const variant = "face" + (has("acceleration") && has("agility") ? "+burst" : "") + (has("fbr") ? "+role" : "");
  const out = {variant, warnings: []};
  const [rlo, rhi] = M.rating_range;
  if (row.rating < rlo || row.rating > rhi) out.warnings.push(`Rating ${row.rating} is outside the ${rlo}-${rhi} the model was trained on: treat the price as a rough guess.`);
  for (const c of M.variants[variant]) {
    if (c === "rating") continue;  // already warned above
    const r = M.input_range[c];
    if (r && has(c) && (row[c] < r[0] || row[c] > r[1])) out.warnings.push(`${c} ${row[c]} is outside the training range ${r[0]}-${r[1]}.`);
  }
  for (const name of ["launch", "settled"]) {
    const m = M.models[`${variant}|${name}`];
    let p = interp(row.rating, m.ladder.x, m.ladder.y) + walk(m, row);
    const band = p < M.edges[0] ? 0 : p < M.edges[1] ? 1 : 2;  // band from the unclipped prediction, as in portable.py
    const q = m.q80[band], floor = Math.log(M.floor);
    p = Math.max(p, floor);
    out[name] = {price: Math.max(Math.exp(p), M.floor), low: Math.exp(Math.max(p - q, floor)), high: Math.exp(p + q),
                 confidence: ["high", "medium", "low"][band]};
  }
  for (const name of ["launch", "settled"]) if (out[name].price > 15e6) out.warnings.push(`The ${name} prediction is above 15M, the highest price the transfer market allows: the model is outside anything it has seen.`);
  return out;
}

if (typeof module !== "undefined") module.exports = {predictCard, walk, interp};
