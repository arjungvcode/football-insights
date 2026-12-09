// Football Insights: static dashboard. Reads data/{predictions,highlights,metrics}.json; keeps "Dad vs. AI" in localStorage.
const COMP = { PL: "Premier League", PD: "La Liga", CL: "Champions League" };
const TABS = [["highlights", "Highlights of the week"], ["matchday", "Matchday"], ["dad", "Dad vs. The AI"], ["model", "Model performance"]];
const WORD = { H: "Home", D: "Draw", A: "Away" };
const STORE = "pitchoracle.v1";
const state = { comp: "ALL", tab: "highlights", D: null, picks: {}, settled: {} };

const $ = (s) => document.querySelector(s);
// ---- tiny DOM helper (text is always set as text, never as HTML)
const h = (tag, props = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat().filter((k) => k != null && k !== false));
  return e;
};
const pct = (x) => `${Math.round(x * 100)}%`;
const day = (iso) => new Date(iso + "T12:00:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
const inComp = (x) => state.comp === "ALL" || (x.competition ?? x.league) === state.comp;

function badge(name) {
  let n = 0;
  for (const c of name) n = (n * 31 + c.charCodeAt(0)) % 360;
  const ini = name.split(/\s+/).slice(0, 2).map((w) => w[0]).join("").toUpperCase();
  return h("span", { class: "badge", "aria-hidden": "true", style: `background:hsl(${n} 42% 26%);color:hsl(${n} 70% 88%)` }, ini);
}
const pickText = (m, k) => (k === "D" ? "a draw" : `${k === "H" ? m.home : m.away} to win`);

// ---- persistence (private mode / blocked storage must not break the app)
function save() { try { localStorage.setItem(STORE, JSON.stringify({ picks: state.picks, settled: state.settled })); } catch (e) { /* ignore */ } }
function restore() {
  try { Object.assign(state, JSON.parse(localStorage.getItem(STORE) || "{}")); } catch (e) { /* ignore */ }
  state.picks ||= {}; state.settled ||= {};
  // Remember settled picks so the running score survives the weekly data refresh (the JSON only keeps ~4 weeks).
  for (const m of state.D.pred.matches) {
    if (m.status === "finished" && state.picks[m.id]) state.settled[m.id] = { c: m.competition, a: m.actual, ai: m.pick, d: state.picks[m.id] };
  }
  save();
}

// ---- what-if: linear surrogate of the model, applied on top of the real probabilities (log-odds shift)
function adjust(p, w, dx) {
  const q = ["H", "D", "A"].map((k, i) => p[k] * Math.exp(w.coef[i][0] * dx[0] + w.coef[i][1] * dx[1]));
  const s = q[0] + q[1] + q[2];
  return { H: q[0] / s, D: q[1] / s, A: q[2] / s };
}

function matchCard(m) {
  const bar = h("div", { class: "bar" }, h("i", { class: "h" }), h("i", { class: "d" }), h("i", { class: "a" }));
  const nums = ["H", "D", "A"].map((k) => h("b", {}));
  const pickEl = h("b", {});
  const adjTag = h("span", { class: "tag", hidden: true }, "Adjusted by sliders");
  const paint = (p) => {
    const k = ["H", "D", "A"].reduce((a, b) => (p[a] >= p[b] ? a : b));
    bar.children[0].style.width = pct(p.H); bar.children[1].style.width = pct(p.D); bar.children[2].style.width = pct(p.A);
    ["H", "D", "A"].forEach((x, i) => { nums[i].textContent = pct(p[x]); });
    pickEl.textContent = pickText(m, k);
    bar.setAttribute("role", "img");
    bar.setAttribute("aria-label", `Home ${pct(p.H)}, draw ${pct(p.D)}, away ${pct(p.A)}`);
  };
  paint(m.probs);

  const sig = (v, unit) => `${v > 0 ? "+" : ""}${v} ${unit}`;
  const ctl = {};
  const sliders = [["hf", "Home team form", -6, 6, 1, "pts in last 5"], ["af", "Away team form", -6, 6, 1, "pts in last 5"],
    ["adv", "Home advantage", -100, 100, 10, "Elo points"]].map(([id, label, min, max, step, unit]) => {
    const out = h("span", {}, sig(0, unit));
    const input = h("input", { type: "range", min, max, step, value: 0, oninput: update });
    ctl[id] = { input, out, unit };
    return h("label", {}, h("span", {}, label, out), input);
  });
  function update() {
    for (const k in ctl) ctl[k].out.textContent = sig(+ctl[k].input.value, ctl[k].unit);
    const dx = [+ctl.adv.input.value, (+ctl.hf.input.value - +ctl.af.input.value) / 5]; // the model's form feature is points per game
    adjTag.hidden = !dx[0] && !dx[1];
    paint(dx[0] || dx[1] ? adjust(m.probs, state.D.pred.whatif, dx) : m.probs);
  }
  const reset = h("button", { class: "btn", type: "button", onclick: () => { for (const k in ctl) ctl[k].input.value = 0; update(); } }, "Reset");

  return h("article", { class: "card" },
    h("div", { class: "row between" },
      h("span", { class: "tag" }, COMP[m.competition]),
      m.low_confidence && h("span", { class: "tag warn", title: "The model is trained on league matches, so Champions League calls rely more on Elo ratings." }, "Lower confidence"),
      h("span", { class: "muted sm" }, day(m.date))),
    h("div", { class: "row between" },
      h("div", { class: "row" }, badge(m.home), h("h3", {}, m.home)),
      h("div", { class: "row" }, h("h3", {}, m.away), badge(m.away))),
    bar,
    h("div", { class: "pct" },
      h("span", { class: "h" }, "Home ", nums[0]), h("span", { class: "d" }, "Draw ", nums[1]), h("span", { class: "a" }, "Away ", nums[2])),
    h("p", { class: "sm" }, "Model pick: ", pickEl, " ", adjTag),
    h("ul", { class: "story" }, m.storyline.map((s) => {
      const t = s.match(/^(.*?\)):\s(.*)$/);
      return h("li", {}, t ? [h("strong", {}, t[1]), ": " + t[2]] : s);
    })),
    h("details", { class: "whatif" }, h("summary", {}, "What if…?"), h("div", { class: "sliders" }, sliders, reset)));
}

// ---- views
function viewHighlights() {
  const hl = state.D.high, comps = state.comp === "ALL" ? ["PL", "PD", "CL"] : [state.comp];
  const card = (p, big) => h("article", { class: "card" + (big ? " hero" : "") },
    h("div", { class: "row between" }, h("span", { class: "tag" }, COMP[p.competition]), h("span", { class: "muted sm" }, `Impact score ${p.impact}`)),
    h("div", { class: "row" }, badge(p.team), h("div", {}, h(big ? "h3" : "h4", {}, p.name), h("p", { class: "muted sm" }, `${p.team} ${p.result} ${p.opponent}`))),
    h("div", { class: "tags" }, p.tags.map((t) => h("span", { class: "tag ok" }, t))),
    h("p", { class: "stats" }, [["goals", "Goals"], ["assists", "Assists"], ["sot", "On target"], ["bonus", "FPL bonus"], ["minutes", "Mins"]]
      .filter(([k]) => p.stats[k]).map(([k, l]) => h("span", {}, l + " ", h("b", {}, String(p.stats[k]))))),
    h("p", { class: "takeaway" }, p.takeaway));
  const stand = hl.standouts.filter((p) => state.comp === "ALL" || p.competition === state.comp);
  return [
    h("h2", {}, "Players of the week"),
    h("p", { class: "note sm", style: "margin-bottom:1rem;max-width:68ch" }, `${day(hl.window.from)} to ${day(hl.window.to)}. Ranked by Impact Score: goals and assists plus chance quality (xG/xA when available), boosted when the opponent is rated stronger.`),
    h("div", { class: "heroes" }, comps.map((c) => hl.player_of_week[c] ? card(hl.player_of_week[c], true)
      : h("div", { class: "empty" }, `No ${COMP[c]} performances in this window yet.`))),
    h("h2", {}, "Standout players"),
    stand.length ? h("div", { class: "grid" }, stand.map((p) => card(p, false))) : h("div", { class: "empty" }, "No other standout performers for this competition this week."),
  ];
}

function viewMatchday() {
  const all = state.D.pred.matches.filter(inComp);
  const up = all.filter((m) => m.status === "upcoming").sort((a, b) => a.date.localeCompare(b.date));
  const fin = all.filter((m) => m.status === "finished").sort((a, b) => b.date.localeCompare(a.date)).slice(0, 12);
  return [
    h("h2", {}, "Upcoming matches"),
    h("p", { class: "note sm", style: "margin-bottom:1rem;max-width:68ch" }, "The percentage beside each reason is how much it moves the pick's probability: + helps the pick, − works against it. Elo is a club strength rating."),
    up.length ? h("div", { class: "grid" }, up.map(matchCard)) : h("div", { class: "empty" }, "No upcoming matches for this competition in the next 10 days."),
    h("h2", {}, "Recent results vs. the model's call"),
    fin.length ? h("div", { class: "card" }, fin.map((m) => h("div", { class: "fx" },
      h("div", {}, h("p", {}, `${m.home} ${m.score} ${m.away}`), h("p", { class: "muted sm" }, `${COMP[m.competition]} · ${day(m.date)}`)),
      h("p", { class: "sm " + (m.pick === m.actual ? "ok-text" : "bad-text") }, `Model said ${pickText(m, m.pick)}: ${m.pick === m.actual ? "right" : "wrong"}`)))) : h("div", { class: "empty" }, "No recent results yet."),
  ];
}

function viewDad() {
  const rows = [["Overall", () => true], ...Object.entries(COMP).map(([c, n]) => [n, (s) => s.c === c])];
  const settled = Object.values(state.settled);
  const board = h("table", { class: "score" }, h("thead", {}, h("tr", {}, ["", "Matches", "Dad", "The AI", "Leader"].map((t) => h("th", {}, t)))),
    h("tbody", {}, rows.map(([name, f]) => {
      const s = settled.filter(f), d = s.filter((x) => x.d === x.a).length, a = s.filter((x) => x.ai === x.a).length;
      return h("tr", {}, h("td", {}, name), h("td", {}, String(s.length)), h("td", {}, String(d)), h("td", {}, String(a)),
        h("td", { class: d === a ? "" : "lead" }, !s.length ? "–" : d === a ? "Level" : d > a ? "Dad" : "The AI"));
    })));
  const all = state.D.pred.matches.filter(inComp);
  const up = all.filter((m) => m.status === "upcoming").sort((a, b) => a.date.localeCompare(b.date));
  const pick = (m, k) => { if (state.picks[m.id] === k) delete state.picks[m.id]; else state.picks[m.id] = k; save(); render(); };
  const file = h("input", { type: "file", accept: "application/json", hidden: true, onchange: importPicks });
  return [
    h("h2", {}, "Scoreboard"),
    h("p", { class: "note sm", style: "margin-bottom:.75rem" }, "Counts finished matches where Dad locked in a pick. The AI's pick is the model's most likely result."),
    h("div", { class: "card" }, board, !settled.length && h("p", { class: "note sm" }, "No scored picks yet. Lock in picks below; they are scored once those matches finish and the weekly data refresh runs.")),
    h("h2", {}, "Lock in your picks"),
    up.length ? h("div", { class: "card" }, up.map((m) => {
      const p = state.picks[m.id];
      return h("div", { class: "fx" },
        h("div", {}, h("p", {}, `${m.home} v ${m.away}`), h("p", { class: "muted sm" }, `${COMP[m.competition]} · ${day(m.date)}`),
          h("p", { class: "sm" }, p ? `The AI picked ${pickText(m, m.pick)} (${pct(m.probs[m.pick])}).` : "The AI's pick is hidden until you choose.")),
        h("div", { class: "picks", role: "group", "aria-label": `Your pick for ${m.home} v ${m.away}` },
          ["H", "D", "A"].map((k) => h("button", { type: "button", "aria-pressed": String(p === k), onclick: () => pick(m, k) }, WORD[k]))));
    })) : h("div", { class: "empty" }, "No upcoming matches for this competition. Picks you already made are kept."),
    h("h2", {}, "Keep or move your picks"),
    h("div", { class: "row" },
      h("button", { class: "btn", type: "button", onclick: exportPicks }, window.__PO__ ? "Copy picks (JSON)" : "Export picks (JSON)"),
      h("button", { class: "btn", type: "button", onclick: () => file.click() }, "Import picks"), file),
    h("div", { id: "status", role: "status", class: "note sm", style: "margin-top:.5rem" }),
    h("p", { class: "note sm", style: "margin-top:.5rem" }, "Picks live in this browser only. Export them to back up or open them on another device."),
  ];
}

const say = (t) => { const s = $("#status"); if (s) s.textContent = t; };
async function exportPicks() {
  const text = JSON.stringify({ picks: state.picks, settled: state.settled }, null, 1);
  if (window.__PO__) { // the hosted viewer blocks downloads, so copy instead
    try { await navigator.clipboard.writeText(text); say("Copied. Paste it into a .json file to import later."); }
    catch (e) { $("#status").replaceChildren(h("textarea", { readonly: true, rows: 6, style: "width:100%", onfocus: (ev) => ev.target.select() }, text)); }
    return;
  }
  const a = h("a", { href: URL.createObjectURL(new Blob([text], { type: "application/json" })), download: "football-insights-picks.json" });
  document.body.append(a); a.click(); a.remove(); URL.revokeObjectURL(a.href);
}
async function importPicks(e) {
  try {
    const d = JSON.parse(await e.target.files[0].text()), ok = (v) => v === "H" || v === "D" || v === "A";
    for (const [id, v] of Object.entries(d.picks || {})) if (ok(v)) state.picks[id] = v;
    for (const [id, s] of Object.entries(d.settled || {})) if (ok(s.d) && ok(s.a) && ok(s.ai) && COMP[s.c]) state.settled[id] = s;
    save(); render();
  } catch (err) { say("That file isn't a Football Insights picks export."); }
}

function viewModel() {
  const M = state.D.metrics, lower = ["log_loss", "brier"];
  const rows = [["All league matches", M.overall], ...Object.entries(M.by_league).map(([c, v]) => [COMP[c], v])];
  const show = (v, k) => (k === "accuracy" ? pct(v) : v.toFixed(3));
  const cell = (a, b, k) => { const better = show(a, k) !== show(b, k) && (lower.includes(k) ? a < b : a > b); return h("td", { class: better ? "win" : "" }, show(a, k)); };
  return [
    h("h2", {}, "How good is the model?"),
    M.demo && h("div", { class: "empty", style: "margin-bottom:1rem" }, "These scores come from simulated demo data, so they say nothing about real football."),
    M.elo_source === "self" && h("div", { class: "empty", style: "margin-bottom:1rem" }, "Team ratings here were computed from results (an Elo-style system) because ClubElo was unreachable on this run."),
    h("div", { class: "card" }, h("table", { class: "metrics" },
      h("thead", {}, h("tr", {}, ["", "Log-loss ↓", "Brier ↓", "Accuracy ↑"].map((t) => h("th", {}, t)))),
      h("tbody", {}, rows.flatMap(([name, v]) => [
        h("tr", {}, h("td", {}, `${name}: model`), ["log_loss", "brier", "accuracy"].map((k) => cell(v.model[k], v.baseline[k], k))),
        h("tr", {}, h("td", { class: "muted" }, `${name}: Elo baseline`), ["log_loss", "brier", "accuracy"].map((k) => cell(v.baseline[k], v.model[k], k))),
      ])))),
    h("div", { class: "prose", style: "margin-top:1.25rem" },
      h("p", {}, h("b", {}, "Log-loss"), " punishes confident wrong calls; ", h("b", {}, "Brier"), " measures how far the probabilities were from what happened. Lower is better for both. Accuracy is how often the top pick was right."),
      h("p", {}, "The baseline only knows each club's Elo rating and home advantage. A model has to beat it to be worth its complexity; a green number marks the better side."),
      h("p", {}, `Scores come from ${M.overall.model.n} matches the model never saw (${M.split.test[0]} to ${M.split.test[1]}). Training used ${M.split.train[2]} earlier matches; ${M.split.validation[2]} more were used for tuning and calibration.`)),
  ];
}

const VIEWS = { highlights: viewHighlights, matchday: viewMatchday, dad: viewDad, model: viewModel };
function render() {
  const view = $("#view");
  view.replaceChildren(...VIEWS[state.tab]().flat().filter(Boolean));
  $(".tabs").replaceChildren(...TABS.map(([id, label]) => h("button", { type: "button", "aria-current": state.tab === id ? "page" : null, onclick: () => go(id) }, label)));
  document.querySelectorAll(".filter button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.comp === state.comp)));
}
function go(tab) { location.hash = tab; window.scrollTo(0, 0); }
addEventListener("hashchange", () => { const t = location.hash.slice(1); if (state.D && VIEWS[t]) { state.tab = t; render(); } });

document.querySelectorAll(".filter button").forEach((b) => b.addEventListener("click", () => { state.comp = b.dataset.comp; render(); }));

(async function init() {
  try {
    const get = (f) => window.__PO__ ? Promise.resolve(window.__PO__[f]) : fetch(`data/${f}.json`).then((r) => { if (!r.ok) throw new Error(f); return r.json(); });
    const [pred, high, metrics] = await Promise.all([get("predictions"), get("highlights"), get("metrics")]);
    state.D = { pred, high, metrics };
  } catch (e) {
    $("#view").replaceChildren(h("div", { class: "error" }, h("h3", {}, "Couldn't load the data files"),
      h("p", { class: "sm", style: "margin-top:.5rem" }, "Browsers block data files when a page is opened straight from disk. From the project folder, run ", h("code", {}, "python3 -m http.server -d web 8000"), " and open http://localhost:8000. If that doesn't help, run the pipeline first so web/data/*.json exists.")));
    return;
  }
  $("#demo").hidden = !state.D.pred.demo;
  restore();
  const t = location.hash.slice(1);
  if (VIEWS[t]) state.tab = t;
  render();
})();
