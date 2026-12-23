"""命令行入口。

    python -m scicheck.cli "他汀类药物能降低低密度脂蛋白"
    python -m scicheck.cli --demo
    python -m scicheck.cli -i
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .config import PROJECT_ROOT, load_settings
from .judge import LABEL_CONTRADICT, LABEL_NEI, LABEL_SUPPORT
from .pipeline import Answer, Pipeline
from .trace import Trace

DEFAULT_CORPUS = PROJECT_ROOT / "data" / "corpus.jsonl"

MARKS = {
    LABEL_SUPPORT: "[有支持]",
    LABEL_CONTRADICT: "[有反驳]",
    LABEL_NEI: "[论文里没提到]",
}

DEMO_CLAIMS = [
    "他汀类药物能够降低血液中的低密度脂蛋白水平。",
    "咖啡因摄入会改善睡眠质量。",
    "他汀类药物能够治愈阿尔茨海默病。",
]


# 完整 SciFact 库上的三条演示说法（来自 dev 集，分别是 支持 / 反驳 / 没提到）
EN_DEMO_CLAIMS = [
    "ALDH1 expression is associated with poorer prognosis in breast cancer.",
    "Articles published in open access format are less likely to be cited than traditional journals.",
    "0-dimensional biomaterials show inductive properties.",
]


def demo_claims(corpus_dir: Path) -> List[str]:
    """从论文库旁边的测试集里取三条（支持 / 反驳 / 没提到）做演示。

    参数 corpus_dir：论文库所在目录。小样例库旁边是 eval_claims.jsonl，
    完整 SciFact 库旁边是 dev_claims.jsonl；都没有就用内置的三条中文说法。
    """
    import json

    for name in ("eval_claims.jsonl", "dev_claims.jsonl"):
        path = corpus_dir / name
        if not path.exists():
            continue
        if name == "dev_claims.jsonl":
            return list(EN_DEMO_CLAIMS)
        try:
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
                    if x.strip()]
            picked = []
            for label in ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"):
                row = next((r for r in rows if r["gold_label"] == label
                            and r.get("group") == "zh"), None)
                row = row or next(r for r in rows if r["gold_label"] == label)
                picked.append(row["claim"])
            return picked
        except Exception:
            continue
    return DEMO_CLAIMS


def _setup_stdout() -> None:
    # Windows 控制台默认编码可能不是 utf-8，中文和引号会变成乱码
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def render(ans: Answer, explain: bool = False) -> str:
    lines: List[str] = []
    lines.append("")
    lines.append(f"说法：{ans.claim}")
    v = ans.verdict
    lines.append(f"判定：{MARKS.get(v.label, v.label)}（置信度 {v.confidence:.2f}，来源：{v.source}）")
    lines.append(f"理由：{v.reason}")
    for n in v.notes:
        lines.append(f"  注意：{n}")

    if ans.doc and ans.evidence:
        ev = ans.evidence[0]
        lines.append("")
        if ans.verdict.label == LABEL_NEI:
            lines.append("最接近的段落（不足以作为证据）：")
            lines.append(f"      {ans.doc.title}")
        else:
            lines.append(f"出处：{ans.doc.title}")
        lines.append(f"      doc_id={ans.doc.doc_id}  数据来源={ans.doc.source or 'unknown'}")
        lines.append(f"原句（第 {ev.sid + 1} 句）：{ev.text}")
        lines.append(f"上下文：{ans.evidence_context(radius=1)}")
        if len(ans.evidence) > 1:
            for extra in ans.evidence[1:]:
                lines.append(f"补充句（第 {extra.sid + 1} 句）：{extra.text}")

    if explain and ans.candidates:
        lines.append("")
        lines.append(f"检索过程：{ans.merge_note}")
        lines.append(f"{'排名':<4}{'doc_id':<10}{'总分':>7}{'BM25':>9}{'向量':>8}  命中方式")
        for i, c in enumerate(ans.candidates, start=1):
            lines.append(
                f"{i:<4}{c.doc.doc_id:<10}{c.final_score:>7.3f}"
                f"{c.fused.bm25_raw:>9.3f}{c.fused.vec_raw:>8.3f}  {c.fused.reason}"
            )

    lines.append("")
    lines.append(f"模式：{ans.mode_note}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="scicheck",
        description="用论文原文验证一个说法：给结论 + 出处 + 原句上下文",
    )
    ap.add_argument("claim", nargs="?", help="要验证的说法")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="论文库 jsonl 路径")
    ap.add_argument("--top-k", type=int, default=5, help="展示前几篇候选论文")
    ap.add_argument("--judge", choices=["auto", "rules", "llm", "agent"], default="auto",
                    help="auto=有 key 用多轮 agent、没有就退回规则；llm=固定流程；rules=只用规则")
    ap.add_argument("--explain", action="store_true", help="打印检索过程（两路分数）")
    ap.add_argument("--retriever", choices=["auto", "dense", "hash"], default=None,
                    help="第二路检索：dense=embedding 模型 + FAISS，hash=哈希词袋（离线）")
    ap.add_argument("--embed-model", default=None, help="dense 模式用的模型名")
    ap.add_argument("--provider", default=None,
                    help="openai / deepseek / qwen / ollama，决定 base_url 与 model 的默认值")
    ap.add_argument("--base-url", default=None, help="覆盖 base_url")
    ap.add_argument("--model", default=None, help="覆盖 model")
    ap.add_argument("--trace", default=None, help="trace.json 输出路径（默认项目根 trace.json）")
    ap.add_argument("--demo", action="store_true", help="跑 3 条内置示例")
    ap.add_argument("-i", "--interactive", action="store_true", help="进入交互模式")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    _setup_stdout()
    args = build_parser().parse_args(argv)

    corpus = Path(args.corpus)
    if not corpus.exists():
        print(f"找不到论文库：{corpus}")
        print("先运行：python scripts/build_data.py（或者用仓库里已经准备好的 data/corpus.jsonl）")
        return 2

    p = Pipeline.load(corpus, retriever=args.retriever, embed_model=args.embed_model)
    n_sent = len(p.sent_texts)
    info = p.retriever_info()
    retr_text = f"{info['model']} + {info['index']}" if info["model"] else "哈希向量（离线）"
    settings = load_settings({
        "provider": args.provider,
        "base_url": args.base_url,
        "model": args.model,
    })
    mode_text = f"{settings.provider}/{settings.model}" if settings.available else "纯离线（规则判定）"
    trace_path = Path(args.trace) if args.trace else PROJECT_ROOT / "trace.json"
    print(f"论文库：{len(p.docs)} 篇摘要 / {n_sent} 个句子      模式：{mode_text}")
    print(f"检索：BM25 + {retr_text}")
    print(f"trace：{trace_path}")

    def run_one(claim: str) -> Answer:
        trace = Trace(project="scicheck", mode="llm" if settings.available else "rules")
        ans = p.answer(claim, top_k=args.top_k, judge_mode=args.judge,
                       settings=settings, trace=trace)
        trace.write(trace_path, result=ans.to_dict())
        return ans

    if args.demo or not (args.claim or args.interactive):
        for claim in demo_claims(corpus.parent):
            print(render(run_one(claim), explain=args.explain))
        if not args.interactive:
            print("\n用法：python -m scicheck.cli \"你的说法\"   或者 -i 进入交互模式")
        return 0

    if args.interactive:
        print("输入说法回车验证，输入 exit 退出。")
        while True:
            try:
                line = input("说法> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line.lower() in ("exit", "quit", "q"):
                break
            print(render(run_one(line), explain=args.explain))
        return 0

    print(render(run_one(args.claim), explain=args.explain))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
