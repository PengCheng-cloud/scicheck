"""极简网页入口（只用 Python 标准库，不装任何前端依赖）。

    python -m scicheck.web              # 打开 http://127.0.0.1:8000
    python -m scicheck.web --port 8010

页面只做一件事：把命令行已经算好的结果排成一张卡片——
判定、理由、哪篇论文、哪一句、前后文、以及两路检索各自的分数。
没有多余交互，也没有「聊天」。
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .pipeline import Pipeline

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus.jsonl"

PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>科研小助手 · 用论文原文验证一个说法</title>
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 32px 20px 64px;
    font: 16px/1.7 "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
    background: #f6f7f9; color: #1d2433;
  }
  .wrap { max-width: 880px; margin: 0 auto; }
  h1 { font-size: 22px; margin: 0 0 6px; }
  .sub { color: #667085; margin: 0 0 24px; font-size: 14px; }
  form { display: flex; gap: 10px; margin-bottom: 12px; }
  input[type=text] {
    flex: 1; padding: 12px 14px; font-size: 16px;
    border: 1px solid #d0d5dd; border-radius: 10px; background: #fff;
  }
  input[type=text]:focus { outline: 2px solid #b9c9ff; border-color: #7a96ff; }
  button {
    padding: 12px 20px; font-size: 15px; border: 0; border-radius: 10px;
    background: #2f5bff; color: #fff; cursor: pointer;
  }
  button:disabled { opacity: .6; cursor: wait; }
  .hint { color: #667085; font-size: 13px; }
  .samples { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 26px; }
  .samples button {
    background: #eef1f7; color: #344054; font-size: 13px; padding: 7px 12px;
    border-radius: 999px;
  }
  .card {
    background: #fff; border: 1px solid #e4e7ec; border-radius: 14px;
    padding: 22px 24px; margin-bottom: 18px;
  }
  .badge {
    display: inline-block; padding: 4px 12px; border-radius: 999px;
    font-weight: 600; font-size: 14px;
  }
  .SUPPORT { background: #e7f6ec; color: #067647; }
  .CONTRADICT { background: #feeceb; color: #b42318; }
  .NOT_ENOUGH_INFO { background: #f2f4f7; color: #475467; }
  .claim { font-size: 18px; font-weight: 600; margin: 0 0 14px; }
  .reason { color: #344054; }
  .note { color: #b54708; font-size: 14px; }
  .meta { color: #667085; font-size: 13px; margin-top: 12px; }
  .sentence {
    margin: 14px 0 10px; padding: 14px 16px; border-left: 4px solid #2f5bff;
    background: #f5f7ff; border-radius: 0 8px 8px 0;
  }
  .sentence .tag { font-size: 12px; color: #667085; display: block; margin-bottom: 4px; }
  .context { color: #475467; font-size: 14px; margin-top: 8px; }
  .context mark { background: #fff1b8; padding: 0 2px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #f0f2f5; }
  th { color: #667085; font-weight: 500; }
  td.num { text-align: right; font-variant-numeric: tabular-nums; }
  .err { color: #b42318; }
  .foot { color: #98a2b3; font-size: 12px; margin-top: 26px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>科研小助手</h1>
  <p class="sub">输入一个说法，从本地论文库里找原句。判定只有三种：有支持 / 有反驳 / 论文里没提到。每条结论都必须指到具体论文的第几句。</p>

  <form id="f">
    <input id="q" type="text" placeholder="例如：他汀类药物能够降低低密度脂蛋白水平。" autocomplete="off">
    <button id="go" type="submit">验证</button>
  </form>
  <div class="samples" id="samples"></div>

  <div id="out"></div>
  <p class="foot">离线运行 · 规则判定 · 不调用外部模型</p>
</div>

<script>
const SAMPLES = [
  "他汀类药物能够降低血液中的低密度脂蛋白水平。",
  "咖啡因摄入会改善睡眠质量。",
  "他汀类药物能够治愈阿尔茨海默病。",
  "膳食纤维摄入能降低餐后血糖。"
];

function esc(s) {
  return (s || "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
}

function render(d) {
  const v = d.verdict;
  const cls = v.label;
  let html = '<div class="card">';
  html += '<p class="claim">' + esc(d.claim) + '</p>';
  html += '<span class="badge ' + cls + '">' + esc(v.label_zh) + '</span>';
  html += ' <span class="meta">置信度 ' + v.confidence.toFixed(2) + ' · 判定来源 ' + esc(v.source) + '</span>';
  html += '<p class="reason">' + esc(v.reason) + '</p>';
  (v.notes || []).forEach(n => { html += '<p class="note">注意：' + esc(n) + '</p>'; });

  if (d.document) {
    const label = (v.label === "NOT_ENOUGH_INFO") ? "最接近的段落（不足以作为证据）" : "出处";
    html += '<p class="meta">' + label + '：<b>' + esc(d.document.title) + '</b>'
         + ' · doc_id=' + esc(d.document.doc_id)
         + ' · 来源=' + esc(d.document.source || "unknown") + '</p>';
  }
  if (d.evidence && d.evidence.length) {
    const ev = d.evidence[0];
    html += '<div class="sentence"><span class="tag">原句（第 ' + ev.sentence_no + ' 句）</span>'
         + esc(ev.text) + '</div>';
    if (ev.context) {
      const ctx = esc(ev.context).split(esc(ev.text)).join('<mark>' + esc(ev.text) + '</mark>');
      html += '<div class="context">上下文：' + ctx + '</div>';
    }
    if (d.evidence.length > 1) {
      html += '<div class="context">补充句：' + esc(d.evidence[1].text) + '</div>';
    }
  }
  html += '<p class="meta">' + esc(d.mode_note || "") + '</p>';
  html += '</div>';

  if (d.candidates && d.candidates.length) {
    html += '<div class="card"><p class="meta" style="margin-top:0">' + esc(d.merge_note) + '</p>';
    html += '<table><thead><tr><th>#</th><th>论文</th><th class="num">总分</th>'
         + '<th class="num">BM25</th><th class="num">向量</th><th>命中方式</th></tr></thead><tbody>';
    d.candidates.forEach((c, i) => {
      html += '<tr><td>' + (i + 1) + '</td><td>' + esc(c.title) + '</td>'
           + '<td class="num">' + c.score.toFixed(3) + '</td>'
           + '<td class="num">' + c.bm25.toFixed(3) + '</td>'
           + '<td class="num">' + c.vector.toFixed(4) + '</td>'
           + '<td>' + esc(c.route) + '</td></tr>';
    });
    html += '</tbody></table></div>';
  }
  document.getElementById("out").innerHTML = html;
}

async function ask(claim) {
  const out = document.getElementById("out");
  const go = document.getElementById("go");
  out.innerHTML = '<div class="card hint">检索中…</div>';
  go.disabled = true;
  try {
    const r = await fetch("/api?claim=" + encodeURIComponent(claim));
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ("HTTP " + r.status));
    render(d);
  } catch (e) {
    out.innerHTML = '<div class="card err">出错了：' + esc(String(e.message || e)) + '</div>';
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
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = s;
  b.onclick = () => { document.getElementById("q").value = s; ask(s); };
  box.appendChild(b);
});
</script>
</body>
</html>
"""


def make_handler(pipeline: Pipeline):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api":
                claim = (parse_qs(parsed.query).get("claim") or [""])[0].strip()
                if not claim:
                    self._send(400, b'{"error":"claim \\u4e0d\\u80fd\\u4e3a\\u7a7a"}',
                               "application/json; charset=utf-8")
                    return
                try:
                    ans = pipeline.answer(claim, judge_mode="auto")
                    body = json.dumps(ans.to_dict(), ensure_ascii=False).encode("utf-8")
                    self._send(200, body, "application/json; charset=utf-8")
                except Exception as exc:  # 页面要能看到原因，而不是静默失败
                    body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                    self._send(500, body, "application/json; charset=utf-8")
                return
            self._send(404, b"not found", "text/plain; charset=utf-8")

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="极简网页入口")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    corpus = Path(args.corpus)
    if not corpus.exists():
        print(f"找不到论文库：{corpus}")
        return 2
    p = Pipeline.load(corpus)
    print(f"论文库：{len(p.docs)} 篇 / {len(p.sent_texts)} 句")
    print(f"打开浏览器访问：http://{args.host}:{args.port}")
    print("按 Ctrl+C 停止")

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(p))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
