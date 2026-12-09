"""Single-file demo page served at "/" by the FastAPI app.

No build step and no external assets: the page calls POST /verify and renders
the verdict, the cited sentence, the retrieval table and the step-by-step trace.
All dynamic text is inserted with textContent, never innerHTML.
"""

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SciCheck · evidence-grounded claim verification</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 36px 20px 72px; background: #f6f7f9; color: #1d2433;
         font: 16px/1.65 system-ui, -apple-system, "Segoe UI", "Noto Sans", sans-serif; }
  .wrap { max-width: 900px; margin: 0 auto; }
  h1 { font-size: 24px; margin: 0 0 4px; }
  .sub { color: #667085; margin: 0 0 22px; font-size: 14.5px; }
  form { display: flex; gap: 10px; }
  input[type=text] { flex: 1; padding: 12px 14px; font-size: 16px; border: 1px solid #d0d5dd;
                     border-radius: 10px; background: #fff; }
  input[type=text]:focus { outline: 2px solid #b9c9ff; border-color: #7a96ff; }
  button { padding: 12px 20px; font-size: 15px; border: 0; border-radius: 10px;
           background: #2f5bff; color: #fff; cursor: pointer; }
  button:disabled { opacity: .6; cursor: wait; }
  .samples { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 24px; }
  .samples button { background: #eef1f7; color: #344054; font-size: 13px; padding: 7px 12px;
                    border-radius: 999px; }
  .card { background: #fff; border: 1px solid #e4e7ec; border-radius: 14px; padding: 20px 22px;
          margin-bottom: 16px; }
  .claim { font-size: 18px; font-weight: 600; margin: 0 0 12px; }
  .badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 600;
           font-size: 14px; }
  .SUPPORT { background: #e7f6ec; color: #067647; }
  .CONTRADICT { background: #feeceb; color: #b42318; }
  .NOT_ENOUGH_INFO { background: #f2f4f7; color: #475467; }
  .meta { color: #667085; font-size: 13px; margin: 10px 0 0; }
  .sentence { margin: 14px 0 6px; padding: 12px 16px; border-left: 4px solid #2f5bff;
              background: #f5f7ff; border-radius: 0 8px 8px 0; }
  .tag { font-size: 12px; color: #667085; display: block; margin-bottom: 4px; }
  h2 { font-size: 14px; margin: 0 0 10px; color: #344054; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #f0f2f5; vertical-align: top; }
  th { color: #667085; font-weight: 500; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  ol.trace { margin: 0; padding-left: 20px; font-size: 13.5px; color: #344054; }
  ol.trace code { background: #f2f4f7; padding: 1px 6px; border-radius: 5px; font-size: 12.5px; }
  .err { color: #b42318; }
  .status { font-size: 12.5px; color: #667085; margin: 0 0 18px; }
  .foot { color: #98a2b3; font-size: 12.5px; margin-top: 26px; }
  a { color: #2f5bff; }
</style>
</head>
<body>
<div class="wrap">
  <h1>SciCheck</h1>
  <p class="sub">Enter a scientific claim. SciCheck searches a corpus of paper abstracts and answers
  <b>supported</b>, <b>refuted</b> or <b>not enough evidence</b>. Every verdict cites a specific
  sentence in a specific paper; when no sentence backs it, the system abstains.</p>
  <p class="status" id="status">Loading service status…</p>

  <form id="f">
    <input id="q" type="text" maxlength="1000" autocomplete="off"
           placeholder="e.g. ALDH1 expression is associated with poorer prognosis in breast cancer.">
    <button id="go" type="submit">Verify</button>
  </form>
  <div class="samples" id="samples"></div>
  <div id="out"></div>

  <p class="foot">Corpus: SciFact (5,183 biomedical abstracts) unless the operator mounted another one.
  API docs: <a href="/docs">/docs</a> · Health: <a href="/health">/health</a> ·
  Metrics: <a href="/metrics">/metrics</a></p>
</div>

<script>
const SAMPLES = [
  "ALDH1 expression is associated with poorer prognosis in breast cancer.",
  "ALDH1 expression is associated with better breast cancer outcomes.",
  "Activation of PPM1D suppresses p53 function.",
  "0-dimensional biomaterials show inductive properties."
];
const LABELS = { SUPPORT: "Supported", CONTRADICT: "Refuted", NOT_ENOUGH_INFO: "Not enough evidence" };

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
}

function render(d) {
  const out = document.getElementById("out");
  out.replaceChildren();
  const v = d.verdict || {};

  const card = el("div", "card");
  card.append(el("p", "claim", d.claim));
  card.append(el("span", "badge " + (LABELS[v.label] ? v.label : "NOT_ENOUGH_INFO"), LABELS[v.label] || v.label));
  const usage = d.usage || {};
  card.append(el("p", "meta",
    "confidence " + Number(v.confidence || 0).toFixed(2) + " · judged by " + (v.source || d.mode || "rules") +
    " · " + (d.latency_ms || 0) + " ms · " + (usage.calls || 0) + " LLM calls, " + (usage.total_tokens || 0) + " tokens"));
  if (v.reason) card.append(el("p", "", v.reason));
  if (d.budget_note) card.append(el("p", "meta", d.budget_note));
  if (d.document) {
    const prefix = v.label === "NOT_ENOUGH_INFO" ? "Closest paper (not sufficient as evidence): " : "Source: ";
    card.append(el("p", "meta", prefix + d.document.title + " · doc_id=" + d.document.doc_id));
  }
  (d.evidence || []).slice(0, 2).forEach(ev => {
    const s = el("div", "sentence");
    s.append(el("span", "tag", "Sentence " + ev.sentence_no));
    s.append(document.createTextNode(ev.text));
    card.append(s);
  });
  out.append(card);

  if ((d.candidates || []).length) {
    const c = el("div", "card");
    c.append(el("h2", "", "Hybrid retrieval: BM25 + vector search, fused"));
    const t = el("table");
    const hr = el("tr");
    [["#", ""], ["Paper", ""], ["Fused", "num"], ["BM25", "num"], ["Vector", "num"]]
      .forEach(([h, cls]) => hr.append(el("th", cls, h)));
    t.append(hr);
    d.candidates.forEach((row, i) => {
      const tr = el("tr");
      tr.append(el("td", "", i + 1), el("td", "", row.title),
                el("td", "num", Number(row.score).toFixed(3)),
                el("td", "num", Number(row.bm25).toFixed(3)),
                el("td", "num", Number(row.vector).toFixed(3)));
      t.append(tr);
    });
    c.append(t);
    out.append(c);
  }

  const steps = (d.trace && d.trace.steps) || [];
  if (steps.length) {
    const c = el("div", "card");
    c.append(el("h2", "", "Trace: what the system did, step by step"));
    const ol = el("ol", "trace");
    steps.forEach(s => {
      const li = el("li");
      li.append(el("code", "", s.stage + (s.tool ? " → " + s.tool : "")));
      li.append(document.createTextNode(" " + (s.decision || "") + (s.ok === false ? " (failed: " + (s.error || "") + ")" : "")));
      ol.append(li);
    });
    c.append(ol);
    out.append(c);
  }
}

async function ask(claim) {
  const out = document.getElementById("out");
  const go = document.getElementById("go");
  out.replaceChildren(el("div", "card meta", "Retrieving and verifying…"));
  go.disabled = true;
  try {
    const r = await fetch("/verify", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ claim: claim, include_trace: true })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : "HTTP " + r.status);
    render(d);
  } catch (e) {
    out.replaceChildren(el("div", "card err", "Error: " + (e.message || e)));
  } finally {
    go.disabled = false;
  }
}

document.getElementById("f").addEventListener("submit", e => {
  e.preventDefault();
  const claim = document.getElementById("q").value.trim();
  if (claim) ask(claim);
});
const box = document.getElementById("samples");
SAMPLES.forEach(s => {
  const b = el("button", "", s);
  b.type = "button";
  b.onclick = () => { document.getElementById("q").value = s; ask(s); };
  box.append(b);
});
fetch("/health").then(r => r.json()).then(h => {
  const llm = h.llm && h.llm.available ? "LLM agent on (" + h.llm.model + ")" : "offline rule verifier (no LLM key configured)";
  document.getElementById("status").textContent =
    "v" + h.version + " · " + h.documents + " papers, " + h.sentences + " sentences · retrieval: BM25 + " +
    h.retriever.mode + " · " + llm;
}).catch(() => { document.getElementById("status").textContent = ""; });
</script>
</body>
</html>
"""
