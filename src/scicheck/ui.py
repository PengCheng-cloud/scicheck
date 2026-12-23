"""The page, as one file without a build step.

What a visitor sees, from top to bottom: the claim, the funnel (many papers, one sentence),
the verdict with the original sentence, why this sentence won, the checks of the code, all
core sentences, what the model saw, and the steps of the hunt.

Three rules of the page:
    text is always inserted as text, never as HTML, so a paper or a claim cannot bring in code
    words of a paper are printed in a serif typeface, words of the program are not
    the search result is shown at once; if the model is missing, it is still there ("not judged")
"""

import json

from .core import SHOW, SIGNALS

_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<!-- The browser itself makes sure that this page loads nothing from outside and talks only to this service. -->
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'">
<title>SciCheck: does a paper really say this?</title>
<style>
  :root { --ink:#1b2430; --soft:#5a6572; --line:#e2e6eb; --field:#c3cbd5; --bg:#f8f9f8; --card:#fff; --blue:#2d6a9f; --pale:#eef3f8;
          --mark:#ffe88f; --yes:#1b7547; --yes-bg:#e5f4eb; --no:#b0352b; --no-bg:#fbeae8; --split:#66489c; --split-bg:#f0eaf9;
          --none:#4c5763; --none-bg:#e9edf1; --fail:#855500; --fail-bg:#fcf1d8;
          --paper:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
  main { max-width:980px; margin:0 auto; padding:28px 20px 80px; }
  h1 { font-size:29px; line-height:1.2; margin:0 0 6px; letter-spacing:-.015em; }
  h2 { font-size:17px; line-height:1.3; margin:0 0 12px; }
  h3 { font-size:15px; margin:0 0 8px; }
  p { margin:0; } button, input, textarea { font:inherit; color:inherit; } button { cursor:pointer; }
  a { color:var(--blue); }
  [hidden] { display:none !important; }
  :focus-visible { outline:3px solid #8fbde3; outline-offset:2px; }
  #out:focus { outline:none; }
  .unseen { position:absolute; width:1px; height:1px; overflow:hidden; clip-path:inset(50%); white-space:nowrap; }
  .small { color:var(--soft); font-size:14px; } .lead { color:var(--soft); margin-bottom:18px; }
  .paper { font-family:var(--paper); overflow-wrap:anywhere; }

  /* input */
  .tabs { display:flex; gap:6px; margin-bottom:10px; }
  .tabs button { background:none; border:1px solid var(--line); color:var(--soft); border-radius:8px; padding:6px 13px; font-size:15px; }
  .tabs button[aria-pressed=true] { background:var(--ink); border-color:var(--ink); color:#fff; }
  form.ask { display:flex; gap:10px; margin-bottom:8px; }
  input[type=text], textarea { width:100%; padding:12px 14px; border:1px solid var(--field); border-radius:10px; background:#fff; }
  .go { background:var(--blue); color:#fff; border:0; border-radius:10px; padding:12px 24px; font-weight:600; white-space:nowrap; }
  .go:disabled { opacity:.55; cursor:wait; }
  .plain { background:#fff; border:1px solid var(--field); border-radius:8px; padding:8px 14px; font-size:15px; }
  .plain:hover { border-color:var(--blue); }
  .link { background:none; border:0; padding:0; color:var(--blue); text-decoration:underline; font-size:14px; }
  .own { margin-bottom:14px; } .own textarea { min-height:110px; margin-top:8px; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin:10px 0; }
  .shelf { list-style:none; padding:0; margin:0 0 12px; }
  .shelf li { display:flex; justify-content:space-between; gap:12px; border-bottom:1px solid var(--line); padding:7px 2px; }
  .examples { margin:12px 0 16px; display:flex; align-items:center; gap:12px; } .examples > .small { flex:none; }
  .examples ul { position:relative; list-style:none; margin:0; padding:4px 4px 8px; display:flex; gap:7px; overflow-x:auto; scrollbar-width:thin; }
  .examples button { display:flex; align-items:center; gap:8px; background:#fff; border:1px solid var(--line); border-radius:999px;
                     padding:4px 13px; font-size:14px; white-space:nowrap; }
  .examples button:hover, .examples button[aria-pressed=true] { border-color:var(--blue); background:var(--pale); }
  .dot { flex:none; width:9px; height:9px; border-radius:50%; background:var(--none); }
  .dot.SUPPORT { background:var(--yes); } .dot.CONTRADICT { background:var(--no); } .dot.CONFLICT { background:var(--split); }

  /* cards */
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:20px 24px; margin-bottom:14px; }
  .note { border-left:3px solid var(--field); padding-left:11px; color:var(--soft); font-size:14px; margin-bottom:14px; }
  details.card { padding:0; } details.card > summary { padding:15px 24px; cursor:pointer; font-weight:600; font-size:17px; }
  details.card > summary .small { font-weight:400; margin-left:6px; } details.card > div { padding:0 24px 20px; }

  /* funnel */
  .funnel { list-style:none; margin:0 0 14px; padding:0; display:flex; gap:0; background:var(--card); border:1px solid var(--line);
            border-radius:14px; overflow:hidden; }
  .funnel li { flex:1; padding:12px 8px 11px 22px; position:relative; min-width:0; }
  .funnel li:first-child { padding-left:18px; }
  .funnel li:not(:nth-last-child(-n+2))::after { content:""; position:absolute; right:-7px; top:50%; width:13px; height:13px; margin-top:-7px; z-index:1;
            background:inherit; border-top:1.5px solid var(--field); border-right:1.5px solid var(--field); transform:rotate(45deg) scale(.8); }
  .funnel b { display:block; font-size:25px; line-height:1.15; letter-spacing:-.02em; font-weight:650; }
  .funnel span { display:block; color:var(--soft); font-size:12.5px; line-height:1.3; margin-top:2px; }
  .funnel b span { font-size:inherit; color:inherit; margin:0; line-height:inherit; }
  .funnel li.end { background:var(--mark); flex:1.1; } .funnel li.end span { color:#574b18; } .funnel li.end.no { background:var(--none-bg); }
  .funnel li.end.no span { color:var(--soft); }
  .funnel.fresh li { animation:step .4s both; }
  @keyframes step { from { opacity:0; transform:translateX(-10px); } }
  .busy { animation:breathe 1.4s infinite alternate; } @keyframes breathe { to { opacity:.35; } }
  @media (prefers-reduced-motion:reduce) { .funnel.fresh li, .busy { animation:none; } }

  /* result */
  .claim { font-size:17px; font-weight:600; overflow-wrap:anywhere; margin-bottom:10px; } .claim .small { font-weight:400; margin-right:8px; }
  .verdict { display:inline-block; font-weight:650; font-size:17px; border-radius:8px; padding:5px 13px; }
  .verdict.SUPPORT { color:var(--yes); background:var(--yes-bg); } .verdict.CONTRADICT { color:var(--no); background:var(--no-bg); }
  .verdict.CONFLICT { color:var(--split); background:var(--split-bg); } .verdict.NOT_ENOUGH_INFO, .verdict.waiting { color:var(--none); background:var(--none-bg); }
  .verdict.not_checked { color:var(--fail); background:var(--fail-bg); }
  blockquote { margin:18px 0 0; font-family:var(--paper); overflow-wrap:anywhere; }
  blockquote .near { color:#66717d; font-size:16px; line-height:1.5; margin:8px 0; }
  blockquote .core { font-size:25px; line-height:1.5; margin:10px 0; } blockquote.long .core { font-size:20px; }
  .two blockquote .core { font-size:19px; } .two blockquote.long .core { font-size:17px; }
  .core mark { background:var(--mark); color:inherit; padding:3px 5px; border-radius:3px; -webkit-box-decoration-break:clone; box-decoration-break:clone; }
  .core mark.open { background:#f4efd9; }
  .from { font-size:15px; margin-top:12px; overflow-wrap:anywhere; } .from i { font-family:var(--paper); }
  .words { margin-top:14px; padding-top:12px; border-top:1px solid var(--line); font-size:15px; }
  .two { display:grid; grid-template-columns:1fr 1fr; gap:34px; } .two > * { min-width:0; }
  .sides { margin-top:18px; } .side { border-top:4px solid var(--yes); padding-top:12px; display:grid; grid-template-rows:subgrid; grid-row:span 6; align-content:start; }
  .sides { row-gap:0; } .side blockquote { margin-top:0; } .plainwords { border:0; padding-top:0; } .side.against { border-color:var(--no); }
  dl.why-not { margin:14px 0 0; display:grid; grid-template-columns:auto 1fr; gap:8px 18px; font-size:15px; }
  dl.why-not dt { color:var(--soft); } dl.why-not dd { margin:0; overflow-wrap:anywhere; }
  .related { margin-top:16px; padding-top:14px; border-top:1px solid var(--line); }

  /* bars */
  .bars { list-style:none; margin:0; padding:0; } .bars li { display:grid; grid-template-columns:150px 1fr 42px; gap:10px; align-items:center;
          font-size:14px; padding:3px 0; } .side .bars li { grid-template-columns:128px 1fr 38px; }
  .track { position:relative; height:12px; } .track i { position:absolute; top:0; bottom:0; background:var(--blue); border-radius:0 4px 4px 0; }
  .track i.minus { background:#a4aeb9; border-radius:4px 0 0 4px; } .track u { position:absolute; top:-4px; bottom:-4px; width:1px; background:var(--field); }
  .points { text-align:right; font-variant-numeric:tabular-nums; }
  table { border-collapse:collapse; width:100%; font-size:14px; margin-top:8px; } th { text-align:left; font-weight:600; color:var(--soft); }
  td, th { padding:5px 10px 5px 0; border-bottom:1px solid var(--line); vertical-align:top; } td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
  summary { cursor:pointer; } .fold { margin-top:10px; } .fold > summary { color:var(--blue); font-size:14px; }

  h3.next { margin:14px 0 0; } .rule { margin-top:12px; } .from a { white-space:nowrap; }

  /* lists of sentences */
  .ranks { list-style:none; margin:0; padding:0; } .ranks li { display:grid; grid-template-columns:30px minmax(0,1fr) 62px; gap:10px; padding:9px 0;
           border-top:1px solid var(--line); font-size:15px; line-height:1.45; } .ranks li:first-child { border-top:0; }
  .ranks .no { color:var(--soft); font-variant-numeric:tabular-nums; text-align:right; } .ranks .paper { font-size:16px; }
  .ranks .won .paper { background:var(--mark); padding:1px 3px; border-radius:3px; -webkit-box-decoration-break:clone; box-decoration-break:clone; }
  .short { display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
  .meter { text-align:right; font-variant-numeric:tabular-nums; font-size:14px; } .meter div { height:4px; border-radius:2px; background:var(--pale); margin-top:3px; }
  .meter i { display:block; height:4px; border-radius:2px; background:var(--blue); }
  .meta { color:var(--soft); font-size:13px; } .ranks .meta { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; margin-top:2px; }
  .tag { display:inline-block; font-size:12.5px; border-radius:5px; padding:0 7px; line-height:1.6; background:var(--none-bg); color:var(--none); white-space:nowrap; }
  .tag.supports { background:var(--yes-bg); color:var(--yes); } .tag.contradicts { background:var(--no-bg); color:var(--no); }
  .tag.model { background:var(--split-bg); color:var(--split); } .tag.code { background:var(--pale); color:var(--blue); }
  fieldset { border:0; margin:0 0 14px; padding:0; display:flex; flex-wrap:wrap; gap:6px; align-items:center; } legend { float:left; margin-right:6px; }
  fieldset label { border:1px solid var(--field); border-radius:8px; padding:4px 12px; font-size:14px; cursor:pointer; background:#fff; }
  fieldset label:has(:checked) { background:var(--ink); border-color:var(--ink); color:#fff; } fieldset label:has(:focus-visible) { outline:3px solid #8fbde3; }
  fieldset input { position:absolute; opacity:0; }
  .map { margin:0 0 6px; } .map > div { display:grid; grid-template-columns:minmax(0,300px) 1fr; gap:14px; align-items:center; padding:3px 0; }
  .map .paper { font-size:14px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; } .boxes { display:flex; flex-wrap:wrap; gap:3px; }
  .box { width:20px; height:16px; border-radius:3px; background:#eceff2; } .box.shown { box-shadow:0 0 0 2px var(--ink); margin:0 1px; }
  .box.won { background:var(--mark) !important; } .box.gone { background:repeating-linear-gradient(45deg,#c9d0d8 0 2px,#fff 2px 5px) !important; }
  .key { display:flex; flex-wrap:wrap; gap:6px 18px; align-items:center; margin:8px 0 14px; } .key span { display:inline-flex; align-items:center; gap:7px; }
  .moved { background:var(--pale); border-radius:8px; padding:9px 13px; font-size:15px; margin-bottom:12px; }

  /* checks */
  .checks { list-style:none; margin:0; padding:0; } .checks li { display:grid; grid-template-columns:24px 92px 1fr 250px; gap:10px; padding:8px 0;
            border-top:1px solid var(--line); font-size:15px; } .checks li:first-child { border-top:0; }
  .sign { width:20px; height:20px; border-radius:50%; text-align:center; line-height:20px; font-size:13px; font-weight:700; margin-top:1px; background:var(--yes-bg); color:var(--yes); }
  .warn .sign { background:var(--fail-bg); color:var(--fail); } .stop .sign { background:var(--no-bg); color:var(--no); }
  .checks .limit { text-align:right; font-size:14px; color:var(--soft); } .checks .limit b { color:var(--ink); }

  /* what the model saw, and the hunt */
  .sheet { border-top:1px solid var(--line); padding:14px 0 10px; } .sheet:first-of-type { border-top:0; padding-top:12px; }
  .sheet .paper { margin:6px 0; } .sheet h3 { font-weight:600; } .line { display:flex; gap:10px; align-items:baseline; }
  .line .id { flex:none; width:34px; font-size:13px; color:var(--soft); text-align:right; }
  .blank { height:8px; border-radius:4px; background:#e6eaee; margin:7px 0 7px 44px; max-width:calc(100% - 44px); } .late { color:#66717d; }
  .hunt { list-style:none; margin:0; padding:0; } .hunt li { display:grid; grid-template-columns:62px 1fr auto; gap:12px; padding:8px 0; border-top:1px solid var(--line); font-size:15px; }
  .hunt li.round { display:block; border:0; font-weight:600; font-size:14px; color:var(--soft); padding:14px 0 4px; } .hunt li.round + li { border-top:0; }
  .hunt .tag { justify-self:start; align-self:start; margin-top:1px; } .hunt div { overflow-wrap:anywhere; }

  @media (max-width:720px) {
    main { padding:22px 14px 60px; } form.ask { flex-direction:column; } .card { padding:17px 16px; } h1 { font-size:25px; }
    details.card > summary { padding:14px 16px; } details.card > div { padding:0 16px 16px; }
    .funnel { flex-wrap:wrap; } .funnel li, .funnel li.end { flex:1 0 33.3%; padding:10px 6px 9px 14px; border-bottom:1px solid var(--line); }
    .funnel li::after { display:none; } .funnel b { font-size:22px; }
    .two { grid-template-columns:1fr; gap:22px; } .sides { row-gap:0; } .side + .side { margin-top:18px; } blockquote .core { font-size:21px; } blockquote.long .core { font-size:18px; }
    .checks li { grid-template-columns:24px 1fr; row-gap:2px; } .checks li > :nth-child(3), .checks .limit { grid-column:2; text-align:left; }
    .map > div { grid-template-columns:1fr; gap:4px; padding:5px 0; } .bars li, .side .bars li { grid-template-columns:128px 1fr 40px; }
    .ranks li { grid-template-columns:22px minmax(0,1fr) 50px; } .hunt li { grid-template-columns:56px 1fr; } .hunt li > :nth-child(3) { grid-column:2; }
    dl.why-not { grid-template-columns:1fr; gap:2px; } dl.why-not dd { margin-bottom:8px; }
  }
</style>
</head>
<body>
<main>
  <h1>Does a paper really say this?</h1>
  <p class="lead">Write a claim. SciCheck searches <span id="count">all papers</span> for the one sentence that decides it, copies that
  sentence from the paper, and shows why it was chosen. If no sentence decides the claim, it says so.</p>

  <div class="tabs">
    <button type="button" id="tab-lib" aria-pressed="true">Paper library</button>
    <button type="button" id="tab-own" aria-pressed="false">My papers</button>
  </div>

  <section id="own" class="own" aria-label="My papers" hidden>
    <ul class="shelf" id="shelf"></ul>
    <input type="text" id="p-title" maxlength="300" aria-label="Title of the paper" placeholder="Title of the paper">
    <textarea id="p-text" aria-label="Text of the paper" placeholder="Paste the abstract or a short part of the paper (6,000 characters at most)"></textarea>
    <div class="row">
      <button type="button" class="plain" id="p-add">Add paper</button>
      <button type="button" class="plain" id="p-open">Open text files</button><input type="file" id="p-file" accept=".txt,.md" multiple hidden>
      <span class="small" id="p-note" role="status"></span>
    </div>
    <p class="small">Your papers are kept in this browser only. When you check a claim, their text is sent to this service, and the
    sentences it picks are sent to the language model provider. SciCheck does not store them.</p>
  </section>

  <form class="ask" id="ask">
    <input type="text" id="claim" maxlength="1000" autocomplete="off" aria-label="Claim"
           placeholder="ALDH1 expression is associated with better prognosis in breast cancer.">
    <button class="go" id="go">Check</button>
  </form>
  <p class="small" id="status"></p>

  <div class="examples" id="examples" hidden><span class="small">Recorded checks</span><ul id="runs"></ul></div>
  <p class="unseen" id="say" role="status"></p>
  <div id="out" tabindex="-1"></div>
</main>

<script>
const SIGNALS = __SIGNALS__;          // key: [name, explanation], from core.py
const SHOW = __SHOW__;                // places for core sentences
const MAX_OWN = 12;
const VERDICT = { SUPPORT: "Supported by this sentence", CONTRADICT: "Contradicted by this sentence",
                  CONFLICT: "The papers disagree", NOT_ENOUGH_INFO: "No deciding sentence found" };
const MODES = [["words", "same words"], ["meaning", "similar meaning"], ["both", "both"], ["learned", "learned weights"]];
const $ = id => document.getElementById(id);

let own = false, papers = [];
let view = null;                      // the check on the screen; a new check gets a new object
try { papers = JSON.parse(localStorage.getItem("scicheck-papers") || "[]"); } catch (e) { papers = []; }
if (!Array.isArray(papers)) papers = [];

// ---------------------------------------------------------------- small helpers

// Strings become text nodes. Nothing on this page is ever inserted as HTML.
function el(tag, cls, ...inside) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  e.append(...inside.filter(x => x !== null && x !== undefined && x !== false && x !== ""));
  return e;
}
function button(cls, text, act) { const b = el("button", cls, text); b.type = "button"; b.onclick = act; return b; }
function fold(title, ...inside) { return el("details", "fold", el("summary", "", title), ...inside); }
const many = (n, word) => Number(n).toLocaleString("en") + " " + word + (n === 1 ? "" : "s");
const two = x => Number(x).toFixed(2);
const signed = x => (x < 0 ? "\u2212" : "+") + Math.abs(x).toFixed(1);
const same = (a, b) => a.doc_id === b.doc_id && a.number === b.number;
const say = text => { $("say").textContent = text; };

async function post(path, body, signal) {
  const r = await fetch(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal });
  const d = await r.json().catch(e => {
    if (e.name === "AbortError") throw e;
    if (r.ok) throw new Error("The answer of the service did not arrive complete.");      // half an answer is no result
    return {};
  });
  if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : "Something went wrong.");
  return d;
}

// ---------------------------------------------------------------- what we know about the check on the screen

const sentences = v => (v.finds.learned || {}).sentences || (v.answer && v.answer.board) || [];
const board = v => (v.answer && v.answer.board) || [];
const abstracts = v => Object.assign({}, ...Object.values(v.finds).map(f => f.abstracts), v.answer && v.answer.abstracts,
  ...sides(v).filter(s => s.abstract).map(s => ({ [s.doc_id]: s.abstract })));
const sides = v => v.answer ? [v.answer.source, v.answer.against].filter(Boolean) : [];
const cited = v => sides(v).flatMap(s => s.sentences.map(x => ({ doc_id: s.doc_id, number: x.number })));
const wins = (v, s) => cited(v).some(c => same(c, s));
// Of several cited sentences the one that the search ranked best. If all came later, the one with the highest score.
const lead = v => sentences(v).find(s => wins(v, s)) || board(v).filter(s => wins(v, s)).sort((x, y) => y.score - x.score)[0] || cited(v)[0];
// The points as reasons. Nobody searched for own papers, so there "paper found early" is the same for every sentence and no reason.
const reasons = c => c.doc_id.startsWith("own-") ? Object.fromEntries(Object.entries(c.parts).filter(([k]) => k !== "paper_rank")) : c.parts;
const shownSet = v => ((v.finds.learned || {}).sentences || []).filter(s => s.shown);

// The floor of the agent: if even the nearest sentence is too far from the claim, the model is not asked.
const tooFar = v => v.answer ? v.answer.status === "checked" && !v.answer.calls && board(v).length > 0
  : (v.finds.learned || {}).above_floor === false && shownSet(v).length > 0;
const unasked = v => tooFar(v) || (!!v.answer && !v.answer.calls);
const nearness = s => s.signals ? s.signals.closeness : 0;
function distance(v) {
  const f = v.finds.learned;
  return f && f.closest < f.floor ? "The nearest sentence has a closeness of " + two(f.closest) + "; at least " + two(f.floor) + " is needed." : "";
}

// Score and points of one sentence, from the search or from the board.
function scored(v, id) {
  return sentences(v).find(s => same(s, id)) || board(v).find(s => same(s, id)) || null;
}

// ---------------------------------------------------------------- 1. the funnel

function funnel(v) {
  const f = { ...((v.finds.learned || {}).funnel), ...((v.answer || {}).funnel) }, a = v.answer;
  const shown = v.stopped || unasked(v) ? "core sentences found" : "core sentences shown to the model";      // no call, nothing shown
  const steps = v.body.papers
    ? [["papers", f.papers === 1 ? "your paper" : "your papers"], ["sentences", "sentences, each scored"], ["shown", shown]]
    : [["papers", "papers in the library"], ["candidates", "candidates by words and by meaning"], ["read", "best papers, read by code"],
       ["sentences", "sentences, each scored"], ["shown", shown]];
  const list = el("ol", "funnel" + (v.fresh ? " fresh" : ""));
  list.setAttribute("aria-label", "From all papers to one sentence");
  const add = (cls, number, label) => {
    const li = el("li", cls, el("b", "", number), el("span", "", label));
    li.style.animationDelay = list.children.length * 0.13 + "s"; list.append(li);
  };
  for (const [key, label] of steps) if (f[key] !== undefined && f[key] !== null) add("", Number(f[key]).toLocaleString("en"), label);
  const n = f.cited ?? cited(v).length;
  if (!a) add("end no", v.stopped || tooFar(v) ? "\u2013" : el("span", "busy", "\u2026"), v.stopped ? "not judged" : tooFar(v) ? "none is close enough" : "the model is judging");
  else if (a.status === "not_checked") add("end no", "\u2013", "not judged");
  else add("end" + (n ? "" : " no"), n, a.label === "CONFLICT" ? "sentences that disagree" : n === 1 ? "sentence that decides" : n ? "sentences that decide" : "sentences that decide");
  v.fresh = false;
  return list;
}

// ---------------------------------------------------------------- 2. the result

// The original sentence, large, with the sentence before and after it in grey.
function quote(v, doc, numbers, judged) {
  const all = abstracts(v)[doc.doc_id] || [], first = Math.min(...numbers), last = Math.max(...numbers);
  const text = n => all[n - 1] || (scored(v, { doc_id: doc.doc_id, number: n }) || {}).text
    || ((doc.sentences || []).find(s => s.number === n) || {}).text || "";
  const long = numbers.map(text).join(" ").length > 230, before = first > 1 && text(first - 1), after = text(last + 1);
  return el("blockquote", long ? "long" : "", before && el("p", "near", before),
    ...numbers.flatMap((n, i) => [i > 0 && n > numbers[i - 1] + 1 && el("p", "near", "[\u2026]"),        // never look like one text if it is not
      el("p", "core", el("mark", judged ? "" : "open", text(n)))]),
    after && el("p", "near", after));
}

function from(v, doc, numbers) {
  const total = (abstracts(v)[doc.doc_id] || []).length;
  const p = el("p", "from", (numbers.length > 1 ? "Sentences " : "Sentence ") + numbers.join(", ") + (total ? " of " + total : "") + " in ",
    el("i", "", doc.title.replace(/\.$/, "")), ". ");
  if (!doc.doc_id.startsWith("own-")) {
    const a = el("a", "", "Find this paper");
    a.href = "https://scholar.google.com/scholar?q=" + encodeURIComponent('"' + doc.title + '"');
    a.target = "_blank"; a.rel = "noopener noreferrer"; p.append(a);
  }
  return p;
}

const COPIED = "Copied from the paper by the program, not written by the model.";

function hideButton(v, doc, numbers) {
  if (!v.canFind) return null;                           // a recording of own papers whose texts are not here
  return button("plain", (numbers.length > 1 ? "Hide these sentences" : "Hide this sentence") + " and check again", () => {
    const before = v.before || { label: v.answer.label, status: v.answer.status };
    run({ ...v.body, hide: [...(v.body.hide || []), ...numbers.map(n => ({ doc_id: doc.doc_id, number: n }))] }, before);
  });
}

function result(v) {
  const a = v.answer, card = el("article", "card");
  if (v.recorded) card.append(el("p", "note", "Recorded check from " + v.recorded.date + (a.model ? ", model " + a.model : "") + ". " + (v.recorded.note || "")));
  if (v.body.hide && v.body.hide.length) {
    const words = b => b.status === "not_checked" ? "not checked" : (VERDICT[b.label] || "").toLowerCase();
    card.append(el("p", "note", "Test: you hid " + many(v.body.hide.length, "sentence") + ". Before: " + words(v.before) + (a ? ". Now: " + words(a) : "") + ". ",
      button("link", "Use all sentences again", () => run({ ...v.body, hide: undefined }))));
  }
  card.append(el("p", "claim", el("span", "small", "Claim"), v.body.claim));
  const best = sentences(v)[0];

  if (!a) {                                              // the search is done, the model is still reading
    card.append(v.wait || el("span", "verdict not_checked", "Not checked"));
    if (v.stopped) card.append(el("p", "words", v.stopped + " This says nothing about the claim. ", button("link", "Try again", () => run(v.body, v.before))));
    if (best && !tooFar(v)) card.append(quote(v, best, [best.number], false), from(v, best, [best.number]), el("p", "small", "Best core sentence of the search. Not judged" + (v.stopped ? "." : " yet.")));
    return card;
  }
  if (a.status === "not_checked") {
    card.append(el("span", "verdict not_checked", "Not checked"), el("p", "words", "Reason: " + a.reason.replace(/^Not checked: /, "") + " This says nothing about the claim."));
    const seen = best && board(v).find(b => same(b, best));
    if (best) card.append(el("div", "related", el("h3", "", "The search still found this core sentence. "
        + (seen && seen.grade ? "The model graded it, but the check was not finished, so there is no verdict." : "Nobody has judged it.")),
      quote(v, best, [best.number], false), from(v, best, [best.number]), el("p", "small", COPIED)));
    return card;
  }
  card.append(el("span", "verdict " + a.label, cited(v).length > 1 ? VERDICT[a.label].replace("this sentence", "these sentences") : VERDICT[a.label]));
  if (a.label === "CONFLICT") card.append(conflict(v));
  else if (a.source) {
    const numbers = a.source.sentences.map(s => s.number);
    card.append(quote(v, a.source, numbers, true), from(v, a.source, numbers), el("p", "small", COPIED),
      a.reason && el("p", "words", el("span", "small", "The model says why (its own words, not a quote): "), a.reason),
      v.canFind && el("div", "row", hideButton(v, a.source, numbers), el("span", "small", "Does the verdict stand without " + (numbers.length > 1 ? "them?" : "it?"))));
  } else card.append(notFound(v));
  return card;
}

// Two papers, two answers. We show both and do not choose.
function conflict(v) {
  const a = v.answer, [yes, no] = a.source.says === "CONTRADICT" ? [a.against, a.source] : [a.source, a.against];
  const side = (doc, cls, title) => {
    if (!doc) return null;
    const numbers = doc.sentences.map(s => s.number), core = sentences(v).find(s => s.doc_id === doc.doc_id && numbers.includes(s.number)) || scored(v, { doc_id: doc.doc_id, number: numbers[0] });
    const words = board(v).find(b => b.doc_id === doc.doc_id && numbers.includes(b.number) && b.why);
    return el("section", "side " + cls, el("h3", "", title), quote(v, doc, numbers, true), from(v, doc, numbers),
      el("p", "small", words ? "The model says why (not a quote): " + words.why : ""),
      core && core.parts ? el("div", "related", el("h3", "", "Why this sentence, score " + two(core.score)), bars(reasons(core), 4)) : el("div"),
      el("div", "row", hideButton(v, doc, numbers)));
  };
  return el("div", "", el("p", "words plainwords", "One paper supports the claim, another one contradicts it. SciCheck shows both and does not pick a winner: compare who was studied, how, and when. "
    + "All sentences are copied from the papers by the program, not written by the model."),
    el("div", "two sides", side(yes, "", "For the claim"), side(no, "against", "Against the claim")));
}

function notFound(v) {
  const a = v.answer, facts = el("dl", "why-not"), done = (a.steps || []).filter(s => s.by === "code");
  const add = (name, ...value) => facts.append(el("dt", "", name), el("dd", "", ...value));
  const searches = done.filter(s => s.did === "search").map(s => "\u201c" + s.text + "\u201d"), opened = done.filter(s => s.did === "look_around").map(s => board(v).find(b => b.id === s.text.split(":")[0])).filter(Boolean);
  const missing = a.missing || "a sentence that says whether the claim is true or false";
  const far = tooFar(v), mine = !!v.body.papers;
  add("What was missing", missing[0].toUpperCase() + missing.slice(1) + (/[.!?]$/.test(missing) ? "" : "."));
  if (a.reason) add("Why it stopped", a.reason, far && distance(v) ? " " + distance(v) : "");
  if (searches.length || opened.length) add("What was tried", ...searches.map((s, i) => el("div", "", "Search " + (i + 1) + ": " + s)),
    ...opened.map(b => el("div", "", "Opened the sentences before and after \u201c" + (b.text.length > 70 ? b.text.slice(0, 68) + "\u2026" : b.text) + "\u201d")));
  add("What this means", (far ? (mine ? "Your papers probably have" : "The library probably has") + " no sentence about this." : "The papers that were read do not decide the claim.") + " The claim can still be true or false.");
  if (far && shownSet(v).length) {                       // the core score compares sentences with each other, so here it would look too good
    const nearest = shownSet(v).sort((x, y) => nearness(y) - nearness(x)).slice(0, 3);
    return el("div", "", facts, el("div", "related", el("h3", "", "The nearest sentences, with their closeness: too far from the claim"), ranks(v, nearest, { full: true, value: nearness })));
  }
  const near = [...(board(v).length ? board(v) : sentences(v))].sort((x, y) => y.score - x.score).slice(0, 3);
  return el("div", "", facts, near.length ? el("div", "related", el("h3", "", far ? "The best sentences of the search: too far from the claim" : "Closest sentences: related, but not a proof"), ranks(v, near, { full: true })) : null);
}

// ---------------------------------------------------------------- 3. why this sentence

function bars(parts, count) {
  const rows = Object.entries(parts).filter(x => Math.abs(x[1]) >= 0.05).sort((x, y) => Math.abs(y[1]) - Math.abs(x[1])).slice(0, count);
  const low = Math.min(0, ...rows.map(r => r[1])), high = Math.max(0.1, ...rows.map(r => r[1])), at = x => (x - low) / (high - low) * 100;
  return el("ul", "bars", ...rows.map(([key, points]) => {
    const [name, about] = SIGNALS[key] || [key, ""], fill = el("i", points < 0 ? "minus" : ""), zero = el("u");
    fill.style.left = at(Math.min(0, points)) + "%"; fill.style.width = Math.max(0.5, at(Math.abs(points) + low)) + "%"; zero.style.left = at(0) + "%";
    const li = el("li", "", el("span", "", name), el("div", "track", fill, zero), el("span", "points", signed(points)));
    li.title = about; return li;
  }));
}

function allSignals(core) {
  const head = el("tr", "", el("th", "", "Signal"), el("th", "", "What it means"), el("th", "n", "Points"));
  return fold("All signals and what they mean", el("table", "", head, ...Object.entries(core.parts).sort((x, y) => y[1] - x[1]).map(([key, points]) =>
    el("tr", "", el("td", "", (SIGNALS[key] || [key])[0]), el("td", "small", (SIGNALS[key] || [key, ""])[1]), el("td", "n", signed(points))))),
    el("p", "small", "Points = signal \u00d7 weight. The weights were learned from claims whose proof sentence was marked by experts. "
      + "The points add up to " + Object.values(core.parts).reduce((x, y) => x + y, 0).toFixed(1) + "; on the scale from 0 to 1 this is the score " + two(core.score) + "."));
}

function why(v) {
  const id = lead(v) || sentences(v)[0], core = id && scored(v, id), several = cited(v).length > 1;
  if (!core || !core.parts || tooFar(v) || (v.answer && (v.answer.label === "CONFLICT" || v.answer.label === "NOT_ENOUGH_INFO"))) return null;
  const all = sentences(v), rank = all.findIndex(s => same(s, id)) + 1, others = all.filter(s => !wins(v, s) && !same(s, id)).slice(0, 3);
  const how = (board(v).find(s => same(s, id)) || {}).how;
  let text = "";
  if (rank === 1 && others[0] && others[0].parts) {
    const ahead = Object.keys(core.parts).map(k => [k, core.parts[k] - (others[0].parts[k] || 0)]).filter(x => x[1] > 0.3).sort((x, y) => y[1] - x[1]).slice(0, 2);
    if (ahead.length) text = "It beat number " + (all.indexOf(others[0]) + 1) + " mainly through " + ahead.map(([k, d]) => "\u201c" + SIGNALS[k][0] + "\u201d (" + signed(d) + ")").join(" and ") + ".";
  } else if (!rank || (how && how !== "found")) text = (rank ? "The first search had it at number " + rank + " and did not show it. " : "The first search did not find it. ") + (how === "neighbour" ? "The model asked for the sentences around another one." : "It came with a later search.");
  else if (rank > 1 && cited(v).length) text = "The search had it at number " + rank + ". The model read all core sentences and chose this one. That is why " + SHOW + " are shown and not only the first.";
  return el("section", "card", el("h2", "", "Why this sentence?"), el("div", "two",
    el("div", "", el("h3", "", "Its biggest signals"), bars(reasons(core), 7)),
    el("div", "", several && el("p", "small", "This is about sentence " + id.number + " of the paper, the best ranked of the " + cited(v).length + " cited ones."),
      el("h3", "", v.finds.learned && rank ? "Number " + rank + " of " + all.length + " sentences, score " + two(core.score) : "Score " + two(core.score)),
      text && el("p", "small", text), others.length ? el("h3", "next", rank === 1 ? "The runners-up it beat" : "Others at the top") : null, ranks(v, others, { rank: s => all.indexOf(s) + 1 }))), allSignals(core));
}

// ---------------------------------------------------------------- 4. the checks of the code

function checks(v) {
  const gates = (v.answer && v.answer.gates) || [];
  if (!gates.length) return null;
  const bad = gates.filter(g => !g.passed);
  return el("section", "card", el("h2", "", "Checked by code, not by the model"),
    el("ul", "checks", ...gates.map(g => {
      const state = g.passed ? "ok" : g.blocks ? "stop" : "warn", text = String(g.text || "").replace(new RegExp("^" + g.name + ": ", "i"), "");
      return el("li", state, el("span", "sign", g.passed ? "\u2713" : g.blocks ? "\u2715" : "!"), el("b", "", g.name[0].toUpperCase() + g.name.slice(1)),
        el("span", "", el("span", "unseen", g.passed ? "Passed. " : g.blocks ? "Stopped the verdict. " : "Warning. "), text[0] ? text[0].toUpperCase() + text.slice(1) : ""),
        el("span", "limit", el("b", "", g.value), !g.limit || g.limit === g.value ? "" : g.limit === "not checked" ? ", compared only for \u201csupported\u201d" : ", needed: " + g.limit));
    })), v.answer.label === "CONFLICT" && el("p", "small", "These checks belong to the side " + (v.answer.source.says === "CONTRADICT" ? "against" : "for") + " the claim. The other side passed the checks that can stop a verdict."),
    el("p", "small", bad.length ? "A warning does not change the verdict. It tells you where to look twice." : "All checks passed. They catch simple mistakes; they do not prove that the paper is right."));
}

// ---------------------------------------------------------------- 5. all core sentences, with the switch

function ranks(v, list, { rank, full, value = s => s.score } = {}) {
  return el("ol", "ranks", ...list.map((s, i) => {
    const b = board(v).find(x => same(x, s)), fill = el("i"), text = el("span", "paper", s.text);
    fill.style.width = Math.round(100 * Math.min(1, value(s))) + "%";
    const grade = b && b.grade && el("span", "tag " + String(b.grade).toLowerCase(), b.grade);
    return el("li", wins(v, s) ? "won" : "", el("span", "no", rank ? rank(s) : i + 1),
      el("div", "", el("div", full ? "" : "short", text),
        el("div", "meta", grade, grade && " ", "Sentence " + s.number + " in ", s.title), full && b && b.why && el("div", "small", "Model: " + b.why)),
      el("div", "meter", two(value(s)), el("div", "", fill)));
  }));
}

// One row per paper, one box per sentence: where in the papers are the core sentences?
function map(v, found) {
  const texts = abstracts(v), list = found ? found.sentences : board(v), hidden = v.body.hide || [];
  const shown = found ? found.sentences.filter(s => s.shown) : board(v), titles = new Map();
  for (const p of [...(found ? found.papers : []), ...list]) if (!titles.has(p.doc_id)) titles.set(p.doc_id, p.title);
  const rows = [...titles].filter(([id]) => texts[id]).map(([id, title]) => {
    const boxes = texts[id].map((t, i) => {
      const me = { doc_id: id, number: i + 1 }, s = list.find(x => same(x, me)), gone = hidden.some(h => same(h, me));
      const box = el("div", "box" + (gone ? " gone" : "") + (shown.some(x => same(x, me)) ? " shown" : "") + (wins(v, me) ? " won" : ""));
      if (s) box.style.backgroundColor = "rgba(45,106,159," + (0.06 + 0.8 * s.score ** 1.6).toFixed(2) + ")";
      box.title = "Sentence " + (i + 1) + (s ? ", score " + two(s.score) : "") + ": " + t; return box;
    });
    const name = el("span", "paper", title); name.title = title;
    return el("div", "", name, el("div", "boxes", ...boxes));
  });
  if (!rows.length) return null;
  const m = el("div", "map", ...rows); m.setAttribute("role", "img");
  m.setAttribute("aria-label", "One box for each sentence. The list below has the same information."); return m;
}

function core(v) {
  if (!sentences(v).length) return null;
  const place = el("div"), note = el("p", "small"), pick = el("fieldset", "", el("legend", "small", "Rank by"));
  let all = false;
  const draw = () => {
    const found = v.finds[v.mode], list = found ? found.sentences : sentences(v);
    const swatch = (cls, text) => { const b = el("i", "box " + cls); if (!cls) b.style.background = "rgba(45,106,159,.7)"; return el("span", "", b, text); };
    let moved = null;
    const id = lead(v), at = f => f ? f.sentences.findIndex(s => same(s, id)) + 1 : 0;
    if (id && v.mode !== "learned" && at(found)) {
      const name = MODES.find(m => m[0] === v.mode)[1], here = at(found), lost = found.sentences[here - 1].shown ? "" : " The model would not have seen it.";
      moved = el("p", "moved", "Ranked by \u201c" + name + "\u201d, the deciding sentence is number " + here + " of " + list.length + "." + lost
        + (at(v.finds.learned) ? " With learned weights it is number " + at(v.finds.learned) + "." : ""));
    }
    const top = found ? list.filter(s => all || s.shown) : list;
    place.replaceChildren(...[moved, map(v, found), el("p", "key small", swatch("", "darker = higher score"), swatch("shown", unasked(v) ? "core sentence" : "core sentence for the model"),
        cited(v).length ? swatch("won", "decides the claim") : null, (v.body.hide || []).length ? swatch("gone", "hidden by you") : null),
      ranks(v, top, { rank: s => found ? s.rank : list.indexOf(s) + 1 }),
      found && found.sentences.length > top.length || all ? button("link", all ? "Show only the core sentences" : "Show all " + list.length + " sentences", () => { all = !all; draw(); }) : null].filter(Boolean));
  };
  for (const [key, name] of MODES) {
    const input = el("input"); input.type = "radio"; input.name = "mode"; input.value = key; input.checked = key === v.mode;
    input.onchange = async () => {
      try {
        note.textContent = "";
        if (!v.finds[key]) v.finds[key] = await post("/find", { ...v.body, mode: key });
        if (input.checked) { v.mode = key; draw(); }
      } catch (e) { note.textContent = e.message; pick.querySelector("[value=" + v.mode + "]").checked = true; }
    };
    pick.append(el("label", "", input, name));
  }
  draw();
  const f = v.finds.learned, n = f ? f.funnel.shown : board(v).length;
  return el("section", "card", el("h2", "", f ? f.funnel.sentences + " sentences competed for " + n + " places" : "The core sentences"), v.canFind ? pick : null, note, place,
    el("p", "small rule", "Every paper keeps one place, so a second opinion is not lost. The other places go to the best sentences of all papers. From one paper a search takes at most half of the sentences (rounded up)."
      + (tooFar(v) ? " This score mostly compares the sentences with each other, so there is always a best one, also when none is about the claim. That is why the code looks at the closeness before it asks the model." : "")));
}

// ---------------------------------------------------------------- 6. what the model saw

function saw(v) {
  const items = board(v), texts = abstracts(v), hidden = v.body.hide || [];
  if (!items.length) return null;
  if (unasked(v)) return el("details", "card", el("summary", "", "What the model saw", el("span", "small", "nothing, it was not asked")),
    el("div", "", el("p", "", tooFar(v) ? "The code stopped before the first question. " + (distance(v) || "Even the nearest sentence is too far from the claim.") + " With sentences this far from the claim, a question to the model would only cost time and money."
      : "No question was sent to the model. " + v.answer.reason.replace(/^Not checked: (.)/, (_, c) => "Reason: " + c))));
  const ids = [...new Set(items.map(i => i.doc_id))];
  const known = ids.filter(id => texts[id]), chars = known.flatMap(id => texts[id]).join("").length;
  const seen = items.filter(i => texts[i.doc_id]).reduce((n, i) => n + i.text.length, 0), total = known.reduce((n, id) => n + texts[id].length, 0);
  const body = el("div", "", el("p", "small", "Only these sentences and the titles were in the questions to the model. Each grey line is a sentence it did not get. You can open the full abstract, the model could not."));
  for (const id of ids) {
    const mine = items.filter(i => i.doc_id === id), sheet = el("section", "sheet"), place = el("div");
    let open = false;
    const draw = () => {
      const rows = texts[id] ? texts[id].map((t, k) => mine.find(i => i.number === k + 1) || { number: k + 1, text: t, unseen: true }) : [...mine].sort((x, y) => x.number - y.number);
      place.replaceChildren(...rows.map(i => {
        if (i.unseen && !open) {
          const line = el("div", "blank"); line.style.width = Math.min(88, 12 + i.text.length / 3.2) + "%"; line.title = hidden.some(h => same(h, { doc_id: id, number: i.number })) ? "hidden by you" : "not shown to the model"; return line;
        }
        const how = i.how && i.how !== "found" ? el("span", "tag", i.how) : null, grade = i.grade && el("span", "tag " + String(i.grade).toLowerCase(), i.grade);
        return el("div", "line", el("span", "id", i.id || ""), el("p", "paper" + (i.unseen ? " late" : ""), i.text, " ", grade, how && " ", how));
      }));
    };
    draw();
    const toggle = texts[id] && texts[id].length > mine.length ? button("link", "Open the full abstract", () => { open = !open; toggle.textContent = open ? "Show only what the model saw" : "Open the full abstract"; draw(); }) : null;
    sheet.append(el("h3", "", el("span", "paper", mine[0].title)), place, toggle || ""); body.append(sheet);
  }
  return el("details", "card", el("summary", "", "What the model saw", el("span", "small", items.length + (total ? " of the " + total + " sentences in these papers" : " sentences") + (chars ? ", " + Math.round(100 * seen / chars) + "% of the text" : ""))), body);
}

// ---------------------------------------------------------------- 7. the hunt

// What the steps of agent.py are called on the page.
const STEPS = {
  model: { answer: "grades the sentences and answers", stop: "grades the sentences and stops", look_around: "wants to see the sentences around",
           search: "wants to search with other words", grade: "grades only the new sentences" },
  code: { search: "searches papers", "read your papers": "reads your papers", "core sentences": "scores the sentences and lets them compete", floor: "checks if any sentence is about the claim",
          look_around: "opens the sentences around", gates: "checks the answer", "counter-check": "looks for the opposite", conflict: "finds a second, opposite answer",
          reject: "sends the reply back", failed: "stops, something failed" } };

function hunt(v) {
  const a = v.answer, steps = (a && a.steps) || [];
  if (!steps.length) return null;
  const list = el("ol", "hunt"); let round = null;
  for (const s of steps) {
    if (s.round !== undefined && s.round !== null && s.round !== round) { round = s.round; list.append(el("li", "round", typeof round === "number" ? (round ? "Round " + round : "Before the model is asked") : round)); }
    const facts = [s.ms >= 1 ? (s.ms >= 1000 ? (s.ms / 1000).toFixed(1) + " s" : Math.round(s.ms) + " ms") : "", s.tokens ? s.tokens.toLocaleString("en") + " tokens" : ""].filter(Boolean).join(", ");
    list.append(el("li", "", el("span", "tag " + (s.by === "model" ? "model" : "code"), s.by === "model" ? "Model" : "Code"),
      el("div", "", el("b", "", (STEPS[s.by] || {})[s.did] || s.did), s.text ? ": " + s.text : ""), el("span", "meta", facts)));
  }
  return el("details", "card", el("summary", "", "The hunt, step by step", el("span", "small", many(steps.length, "step") + ", " + many(a.calls || 0, "model call") + ", "
    + Number(a.tokens || 0).toLocaleString("en") + " tokens, " + a.seconds + " seconds")), el("div", "", el("p", "small", unasked(v) ? "All steps were done by code. The model was not asked." : "The model judges and chooses the next step. The code does the step, counts, and decides when to stop."), list));
}

// ---------------------------------------------------------------- put it together

function render(v) {
  if (v !== view) return;                                // an older check came back late
  const held = $("out").contains(document.activeElement) && document.activeElement;      // keep the place of a keyboard user
  $("out").replaceChildren(...[(sentences(v).length || v.answer) && funnel(v), result(v), why(v), checks(v), core(v), saw(v), hunt(v)].filter(Boolean));
  if (held) (held.name === "mode" && $("out").querySelector("[name=mode]:checked") || $("out")).focus({ preventScroll: true });
}

function start(body, more) {
  if (view && view.stop) view.stop();
  view = { body, finds: {}, mode: "learned", answer: null, canFind: true, ...more };
  return view;
}

// Search first and show it at once. Then ask for the verdict.
async function run(body, before) {
  const abort = new AbortController(), v = start(body, { before, stop: () => abort.abort() });
  const began = Date.now(), go = $("go"), clock = el("span");
  const tick = () => { clock.textContent = Math.round((Date.now() - began) / 1000) + " s"; };
  if ($("out").contains(document.activeElement)) $("out").focus({ preventScroll: true });     // the pressed button is about to disappear
  mark(null); tick(); go.disabled = true; const timer = setInterval(tick, 1000);
  v.wait = el("span", "verdict waiting", "Searching\u2026 ", clock);
  $("out").replaceChildren(el("div", "card", v.wait)); say("Searching.");
  if ($("out").getBoundingClientRect().top > innerHeight * 0.7 || before) $("out").scrollIntoView({ behavior: "smooth" });
  try {
    v.finds.learned = await post("/find", body, abort.signal); v.fresh = true;
    const next = tooFar(v) ? "No sentence is close enough to this claim, so the model is not asked" : "The model is judging " + many(v.finds.learned.funnel.shown, "core sentence");
    v.wait = el("span", "verdict waiting", next + "\u2026 ", clock);
    render(v); if (v === view) say(next + ".");
    v.answer = await post("/verify", body, abort.signal);
    render(v); if (v === view) say("Result: " + (VERDICT[v.answer.label] || "not checked") + ".");
  } catch (e) {
    if (e.name === "AbortError") return;
    v.stopped = e instanceof TypeError ? "The service could not be reached." : e.message; v.wait = null;
    if (v === view && !v.finds.learned) $("out").replaceChildren(el("div", "card", el("p", "", v.stopped), el("div", "row", button("plain", "Try again", () => run(body, before)))));
    else render(v);
    if (v === view) say(v.stopped);
  } finally { clearInterval(timer); if (v === view) go.disabled = false; }
}

// A recorded check: the answer is there at once; the search is repeated live, because it needs no model.
async function open(rec, scroll) {
  const a = rec.answer, texts = { ...a.abstracts, ...(a.source ? { [a.source.doc_id]: a.source.abstract } : {}) }, body = { claim: a.claim };
  const mine = (a.papers_read || []).filter(p => p.doc_id.startsWith("own-"));
  if (mine.length) body.papers = mine.map(p => ({ title: p.title, text: (texts[p.doc_id] || []).join(" ") }));
  const v = start(body, { recorded: rec, answer: a, canFind: !mine.length || body.papers.every(p => p.text) });
  $("go").disabled = false; mark(rec); render(v);
  if (scroll) $("out").scrollIntoView({ behavior: "smooth" });
  if (v.canFind) try { v.finds.learned = await post("/find", body); render(v); } catch (e) { /* the recording is enough */ }
}

function mark(rec) {
  for (const b of $("runs").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", b.run === rec);
    if (b.run === rec) $("runs").scrollLeft = b.offsetLeft - 8;      // the chosen one is never half outside
  }
}

// ---------------------------------------------------------------- my papers

function shelf(note) {
  try { localStorage.setItem("scicheck-papers", JSON.stringify(papers)); } catch (e) { /* kept until the page is closed */ }
  $("tab-own").textContent = "My papers" + (papers.length ? " (" + papers.length + ")" : "");
  $("shelf").replaceChildren(...papers.map((p, i) => {
    const b = button("link", "Remove", () => { papers.splice(i, 1); shelf(""); });
    b.setAttribute("aria-label", "Remove " + p.title); return el("li", "", el("span", "paper", p.title), b);
  }));
  $("p-note").textContent = note || "";
}

// Some characters are stored as two halves. A cut must not leave one half, the service refuses it.
const clip = (s, n) => s.slice(0, n).replace(/[\uD800-\uDBFF]$/, "");

function add(title, text) {
  title = clip(title.trim(), 300); text = text.trim();
  if (!text) return "Please paste some text first.";
  if (papers.length >= MAX_OWN) return "You can keep " + MAX_OWN + " papers. Remove one first.";
  const cut = text.length > 6000;
  papers.push({ title: title || "Paper " + (papers.length + 1), text: clip(text, 6000) });
  return cut ? "Added. Only the first 6,000 characters are used." : "Added.";
}

function tab(mine) {
  own = mine; $("own").hidden = !mine;
  $("tab-lib").setAttribute("aria-pressed", !mine); $("tab-own").setAttribute("aria-pressed", mine);
}

$("tab-lib").onclick = () => tab(false);
$("tab-own").onclick = () => tab(true);
$("p-add").onclick = () => { const n = add($("p-title").value, $("p-text").value); if (n.startsWith("Added")) { $("p-title").value = $("p-text").value = ""; } shelf(n); };
$("p-file").onchange = async e => {
  const notes = [];
  for (const f of e.target.files) {
    const lines = (await f.text()).split(/\r?\n/).filter(x => x.trim());
    const title = lines.length > 1 && lines[0].length <= 300 ? lines.shift().replace(/^[# ]+/, "") : f.name;
    notes.push(f.name + ": " + add(title, lines.join("\n")));
  }
  e.target.value = ""; shelf(notes.join(" "));
};
$("p-open").onclick = () => $("p-file").click();
$("ask").addEventListener("submit", e => {
  e.preventDefault();
  const claim = $("claim").value.trim();
  if (own && $("p-text").value.trim()) { $("p-add").click(); if ($("p-text").value) return; }     // text not added yet
  if (own && !papers.length) { shelf("Please add a paper first."); return; }
  if (claim.length > 2) run(own ? { claim, papers: papers.map(p => ({ title: p.title, text: p.text })) } : { claim }); else $("claim").focus();
});

// ---------------------------------------------------------------- start

shelf("");
fetch("/health").then(r => r.json()).then(h => {
  $("count").textContent = many(h.papers, "paper");
  $("tab-lib").textContent = (h.library === "scifact" ? "SciFact library" : "Library") + " (" + many(h.papers, "paper") + ")";
  $("status").textContent = h.model ? "" : "No model key is set here. New claims still get their core sentences, but no verdict. The recorded checks show complete results.";
}).catch(() => {});
fetch("/demo-runs").then(r => r.json()).then(runs => {
  if (!runs.length) return;
  $("examples").hidden = false;
  $("runs").append(...runs.map(rec => {
    const a = rec.answer, b = button("", "", () => open(rec, true)); b.run = rec;
    b.append(el("i", "dot " + a.label), a.claim.length > 46 ? a.claim.slice(0, 44) + "\u2026" : a.claim, el("span", "unseen", ", " + (VERDICT[a.label] || "not checked")));
    return el("li", "", b);
  }));
  if (!view) open(runs[0], false);                       // so the page shows a real result before anybody clicks
}).catch(() => {});
</script>
</body>
</html>
"""

# The names of the signals exist once, in core.py. "<" is written as \u003c, so no text can end the script.
PAGE = (_HTML.replace("__SIGNALS__", json.dumps({key: [name, about] for key, name, about in SIGNALS}).replace("<", "\\u003c"))
        .replace("__SHOW__", str(SHOW)))
