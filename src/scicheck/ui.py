"""The page, as one file without a build step. Text is always inserted as text, never as HTML."""

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SciCheck: does a paper really say this?</title>
<style>
  :root { --ink:#17202e; --soft:#5a6675; --line:#dfe4ea; --bg:#f7f8f6; --card:#fff; --accent:#1d5c4d;
          --yes:#1c7a4a; --yes-bg:#e6f4ec; --no:#b3372d; --no-bg:#fbeae8; --none:#525c69; --none-bg:#eceff2;
          --fail:#8a5a00; --fail-bg:#fdf3dc; --mark:#ffe58a; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif; }
  main { max-width:860px; margin:0 auto; padding:40px 20px 80px; }
  h1 { font-size:28px; line-height:1.25; margin:0 0 6px; letter-spacing:-.01em; }
  .lead { color:var(--soft); margin:0 0 26px; max-width:62ch; }
  .tabs { display:flex; gap:6px; margin-bottom:12px; }
  .tabs button { background:none; border:1px solid var(--line); color:var(--soft); border-radius:8px; padding:8px 14px; }
  .tabs button[aria-pressed=true] { background:var(--ink); border-color:var(--ink); color:#fff; }
  button { font:inherit; cursor:pointer; }
  form.ask { display:flex; gap:10px; }
  input[type=text], textarea { width:100%; font:inherit; color:inherit; padding:12px 14px; border:1px solid #c6ced8;
                               border-radius:10px; background:#fff; }
  input:focus, textarea:focus, button:focus-visible, summary:focus-visible { outline:3px solid #a8d3c8; outline-offset:1px; }
  .go { background:var(--accent); color:#fff; border:0; border-radius:10px; padding:12px 22px; font-weight:600; white-space:nowrap; }
  .go:disabled { opacity:.55; cursor:wait; }
  .examples { margin:18px 0 28px; }
  .examples h2 { font-size:14px; color:var(--soft); font-weight:600; margin:0 0 8px; }
  .examples button { display:block; width:100%; text-align:left; background:none; border:0; border-bottom:1px solid var(--line);
                     padding:9px 2px; color:var(--ink); }
  .examples button:hover { color:var(--accent); }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:22px 24px; margin-bottom:18px; }
  .claim { font-size:19px; font-weight:600; margin:0 0 12px; overflow-wrap:anywhere; }
  .verdict { display:inline-block; font-weight:600; border-radius:8px; padding:5px 12px; }
  .SUPPORT { color:var(--yes); background:var(--yes-bg); } .CONTRADICT { color:var(--no); background:var(--no-bg); }
  .NOT_ENOUGH_INFO { color:var(--none); background:var(--none-bg); } .not_checked { color:var(--fail); background:var(--fail-bg); }
  .paper { font-weight:600; margin:18px 0 6px; overflow-wrap:anywhere; }
  .abstract { margin:0; overflow-wrap:anywhere; } .abstract mark { background:var(--mark); padding:2px 0; }
  .small { color:var(--soft); font-size:14px; margin:10px 0 0; } .small a { color:var(--accent); }
  .recorded { border-left:4px solid #b9c2cc; padding-left:12px; color:var(--soft); font-size:14px; margin:0 0 14px; }
  details { margin-top:14px; } summary { cursor:pointer; color:var(--soft); font-size:14px; }
  ul, ol { margin:8px 0 0; padding-left:22px; font-size:15px; } li { margin:4px 0; overflow-wrap:anywhere; }
  .who { font-weight:600; }
  .own { margin:0 0 16px; } .own textarea { min-height:120px; margin-top:8px; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:10px; }
  .plain { background:#fff; border:1px solid #c6ced8; border-radius:8px; padding:8px 14px; }
  .shelf { list-style:none; padding:0; margin:0 0 14px; } .shelf li { display:flex; justify-content:space-between; gap:12px;
           border-bottom:1px solid var(--line); padding:8px 2px; }
  .shelf button { background:none; border:0; color:var(--no); }
  [hidden] { display:none !important; }
  @media (max-width:560px) { form.ask { flex-direction:column; } main { padding-top:24px; } .card { padding:18px 16px; } }
</style>
</head>
<body>
<main>
  <h1>Does a paper really say this?</h1>
  <p class="lead">Write a claim. SciCheck looks for a sentence that supports or contradicts it and shows you that sentence
  in the paper. If no sentence decides the claim, it says so.</p>

  <div class="tabs">
    <button type="button" id="tab-lib" aria-pressed="true">Paper library</button>
    <button type="button" id="tab-own" aria-pressed="false">My papers</button>
  </div>

  <section id="own" class="own" hidden>
    <ul class="shelf" id="shelf"></ul>
    <input type="text" id="p-title" maxlength="300" aria-label="Title of the paper" placeholder="Title of the paper">
    <textarea id="p-text" aria-label="Text of the paper" placeholder="Paste the abstract or a short part of the paper (6,000 characters at most)"></textarea>
    <div class="row">
      <button type="button" class="plain" id="p-add">Add paper</button>
      <button type="button" class="plain" id="p-open">Open text files</button><input type="file" id="p-file" accept=".txt,.md" multiple hidden>
      <span class="small" id="p-note"></span>
    </div>
    <p class="small">Your papers are kept in this browser only. When you check a claim, their text is sent to the
    language model provider. SciCheck does not store it.</p>
  </section>

  <form class="ask" id="ask">
    <input type="text" id="claim" maxlength="1000" autocomplete="off" aria-label="Claim"
           placeholder="ALDH1 expression is associated with better prognosis in breast cancer.">
    <button class="go" id="go">Check claim</button>
  </form>
  <p class="small" id="status"></p>

  <div class="examples" id="examples" hidden><h2>Recorded checks you can open without waiting</h2></div>
  <div id="out" aria-live="polite"></div>
</main>

<script>
const $ = id => document.getElementById(id);
const WORDS = { SUPPORT: "Supported by this sentence", CONTRADICT: "Contradicted by this sentence",
                NOT_ENOUGH_INFO: "No proof found" };
const MAX_OWN = 12;
let own = false, papers = [];
try { papers = JSON.parse(localStorage.getItem("scicheck-papers") || "[]"); } catch (e) { papers = []; }

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
}

function list(items, tag) { const l = el(tag || "ul"); items.forEach(i => l.append(i)); return l; }

function fold(title, body) { const d = el("details"); d.append(el("summary", "", title), body); return d; }

function show(a, recorded) {
  const card = el("article", "card");
  if (recorded) card.append(el("p", "recorded", "Recorded check from " + recorded.date + ", model " + a.model + ". " + (recorded.note || "")));
  card.append(el("p", "claim", a.claim));
  if (a.status === "not_checked") {
    card.append(el("span", "verdict not_checked", "Not checked"), el("p", "", a.reason + " This says nothing about the claim."));
  } else {
    card.append(el("span", "verdict " + a.label, WORDS[a.label]));
  }
  if (a.source) {
    card.append(el("p", "paper", a.source.title));
    const cited = new Set(a.source.sentences.map(s => s.number)), p = el("p", "abstract");
    a.source.abstract.forEach((s, i) => p.append(el(cited.has(i + 1) ? "mark" : "span", "", s), " "));
    card.append(p);
    const n = el("p", "small", "Marked: sentence " + [...cited].join(", ") + ", copied from the paper. ");
    if (!a.source.doc_id.startsWith("own-")) {
      const link = el("a", "", "Find this paper");
      link.href = "https://scholar.google.com/scholar?q=" + encodeURIComponent('"' + a.source.title + '"');
      link.target = "_blank"; link.rel = "noopener noreferrer";
      n.append(link);
    }
    card.append(n);
  } else if (a.status === "checked") {
    card.append(el("p", "", "None of the papers that were read decides this claim. That does not mean the claim is false."));
  }
  if (a.status === "checked" && a.reason) card.append(el("p", "small", "Explanation by the model (not a quote): " + a.reason));
  if (a.closest && a.closest.length)
    card.append(fold("Similar sentences, not evidence", list(a.closest.map(c => el("li", "", c.text + " (" + c.title + ")")))));
  card.append(fold("What happened, step by step", list(a.steps.map(s => {
    const li = el("li"); li.append(el("span", "who", s.by === "model" ? "Model: " : "Code: "),
      s.did + (s.text ? ": " + s.text : "") + (s.papers !== undefined ? " (" + s.papers + (s.papers === 1 ? " paper)" : " papers)") : "")); return li;
  }), "ol")));
  card.append(fold("Papers that were read (" + a.papers_read.length + ")", list(a.papers_read.map(p => el("li", "", p.title)))));
  card.append(el("p", "small", a.calls + (a.calls === 1 ? " model call, " : " model calls, ") + a.tokens + " tokens, " + a.seconds + " seconds"));
  $("out").replaceChildren(card);
}

async function check(claim) {
  const go = $("go"), began = Date.now(), wait = el("div", "card small", "");
  const tick = () => { wait.textContent = "Reading papers… " + Math.round((Date.now() - began) / 1000) + " s"; };
  wait.setAttribute("aria-live", "off"); tick(); $("out").replaceChildren(wait); go.disabled = true;
  const timer = setInterval(tick, 1000);
  try {
    const body = { claim: claim };
    if (own) body.papers = papers;
    const r = await fetch("/verify", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const d = await r.json();
    if (r.ok) show(d); else $("out").replaceChildren(el("div", "card", d.detail || "Something went wrong."));
  } catch (e) {
    $("out").replaceChildren(el("div", "card", "The service could not be reached. Please try again."));
  } finally { clearInterval(timer); go.disabled = false; }
}

function shelf(note) {
  try { localStorage.setItem("scicheck-papers", JSON.stringify(papers)); } catch (e) { /* kept until the page is closed */ }
  $("tab-own").textContent = "My papers" + (papers.length ? " (" + papers.length + ")" : "");
  $("shelf").replaceChildren(...papers.map((p, i) => {
    const li = el("li"), b = el("button", "", "Remove");
    b.type = "button"; b.setAttribute("aria-label", "Remove " + p.title);
    b.onclick = () => { papers.splice(i, 1); shelf(""); };
    li.append(el("span", "", p.title), b); return li;
  }));
  $("p-note").textContent = note || "";
}

function add(title, text) {
  title = title.trim().slice(0, 300); text = text.trim();
  if (!text) return "Please paste some text first.";
  if (papers.length >= MAX_OWN) return "You can keep " + MAX_OWN + " papers. Remove one first.";
  const cut = text.length > 6000;
  papers.push({ title: title || "Paper " + (papers.length + 1), text: text.slice(0, 6000) });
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
  if (claim.length > 2) check(claim); else $("claim").focus();
});
shelf("");
fetch("/health").then(r => r.json()).then(h => {
  const name = h.library === "scifact" ? "SciFact library" : "Library";
  $("tab-lib").textContent = name + " (" + h.papers.toLocaleString("en") + (h.papers === 1 ? " paper)" : " papers)");
  $("status").textContent = h.model ? "" : "No model key is set here, so new claims cannot be checked. The recorded checks below still work.";
}).catch(() => {});
fetch("/demo-runs").then(r => r.json()).then(runs => {
  if (!runs.length) return;
  $("examples").hidden = false;
  runs.forEach(run => { const b = el("button", "", run.answer.claim); b.type = "button";
    b.onclick = () => { show(run.answer, run); $("out").scrollIntoView({ behavior: "smooth" }); }; $("examples").append(b); });
}).catch(() => {});
</script>
</body>
</html>
"""
