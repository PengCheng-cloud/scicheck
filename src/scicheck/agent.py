"""多轮查证 Agent：模型自己决定下一步，证据够了才下结论。

和 orchestrator.py（固定流程：检索 → 可选改写 → 判定）的区别：这里每一轮都由
模型在四个动作里选一个，直到它下结论、弃权，或者轮次用完。

    search   换一个问法再检索，新的候选句加入证据池
    expand   展开某篇论文某一句的前后几句（解决「结论跨句、只看到半句」）
    answer   给出 SUPPORT / CONTRADICT，并引用证据池里的具体句子
    abstain  证据不足，判 NOT_ENOUGH_INFO

三条硬约束（不靠提示词，靠代码）：
    1. 只能引用「已经给它看过」的句子 —— 证据池就是引用白名单；
    2. 重复的动作（同一个问法、同一句的展开）不执行，只把原因反馈回去；
    3. 轮次有上限，到了上限仍没有结论就弃权，而不是硬答。

模型不可用、输出一直不合法、引用两次都没通过校验时，回落到规则判定。
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import tools
from .judge import LABEL_CONTRADICT, LABEL_NEI, LABEL_SUPPORT, Verdict
from .llm_client import LLMClient, LLMError, parse_json
from .locate import Evidence, coverage_score
from .pipeline import Answer, Candidate, Pipeline, _confidence
from .polarity import analyze
from .tokenize import tokenize
from .trace import Trace

DEFAULT_MAX_ROUNDS = 4
HARD_MAX_ROUNDS = 8
EXPAND_RADIUS = 2          # 展开时前后各看几句
MAX_DOCS_SHOWN = 6         # 给模型看的论文数上限（控制上下文长度）
MAX_BAD_CITATIONS = 2      # 引用校验失败几次后回落规则

SYSTEM = """你是严格的论文证据核查员。你要判断一条说法在给定论文句子里是被支持、被反驳，还是证据不足。
只能依据「已展示的句子」，不许使用外部知识，不许引用没有展示给你的句子。

每一轮只能选一个动作，只输出一个 JSON 对象：
{"action":"search","query":"换一种问法的检索词"}        候选和说法不相关，或关键实体没被检索到
{"action":"expand","doc_id":"文档id","sid":句子编号}    某句相关但信息不完整，想看它前后的句子
{"action":"answer","verdict":"SUPPORT 或 CONTRADICT","doc_id":"文档id","sentences":[句子编号],"reason":"不超过40字"}
{"action":"abstain","reason":"不超过40字"}             查过之后仍然没有能支持或反驳的句子

规则：
- 已展示的句子能直接判断时，立刻 answer，不要多查。
- answer 引用的 doc_id 和句子编号必须出自「已展示的句子」。
- 不要重复已经做过的 search 问法或 expand 位置。
- 最后一轮只能 answer 或 abstain。"""


def max_rounds_from_env(default: int = DEFAULT_MAX_ROUNDS) -> int:
    """轮次上限：环境变量 SCICHECK_AGENT_ROUNDS，夹在 1 ~ HARD_MAX_ROUNDS 之间。"""
    try:
        value = int(os.environ.get("SCICHECK_AGENT_ROUNDS", default))
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, HARD_MAX_ROUNDS))


def _norm_query(text: str) -> str:
    return " ".join(sorted(set(tokenize(text))))


class EvidencePool:
    """已经展示给模型的句子。它同时是引用白名单。

    shown: doc_id -> {sid, ...}；rows 保留每篇论文的检索信息，用来构造最终答案。
    """

    def __init__(self, pipeline: Pipeline, claim: str):
        self.pipeline = pipeline
        self.claim = claim
        self.rows: List[Candidate] = []
        self.shown: Dict[str, Set[int]] = {}

    def add_rows(self, rows: Sequence[Candidate]) -> int:
        """合并一次检索的结果，返回新增了多少个句子。"""
        before = sum(len(v) for v in self.shown.values())
        self.rows = tools.merge_rows(self.rows, rows)
        for row in rows:
            self.shown.setdefault(row.doc.doc_id, set()).update(e.sid for e in row.evidence)
        return sum(len(v) for v in self.shown.values()) - before

    def expand(self, doc_id: str, sid: int, radius: int = EXPAND_RADIUS) -> List[int]:
        """把 doc_id 第 sid 句前后各 radius 句加入证据池，返回新增的句子编号。"""
        row = self.row(doc_id)
        if row is None:
            raise ValueError(f"doc_id={doc_id} 不在已展示的论文里")
        n = len(row.doc.sentences)
        if not 0 <= sid < n:
            raise ValueError(f"句子编号 {sid} 超出范围（该文档共 {n} 句，编号 0~{n - 1}）")
        window = set(range(max(0, sid - radius), min(n, sid + radius + 1)))
        new = sorted(window - self.shown[doc_id])
        self.shown[doc_id].update(new)
        return new

    def row(self, doc_id: str) -> Optional[Candidate]:
        return next((r for r in self.rows if r.doc.doc_id == doc_id), None)

    def validate(self, doc_id: str, sids: Sequence[int]) -> Dict[str, Any]:
        """引用校验：论文必须展示过，句子编号必须在白名单里。"""
        if not doc_id:
            return {"valid": False, "reason": "没有给出 doc_id"}
        if not sids:
            return {"valid": False, "reason": "没有给出引用的句子编号"}
        if doc_id not in self.shown:
            return {"valid": False,
                    "reason": f"doc_id={doc_id} 没有展示过（可选：{sorted(self.shown)}）"}
        bad = [s for s in sids if s not in self.shown[doc_id]]
        if bad:
            return {"valid": False,
                    "reason": f"句子编号 {bad} 没有展示过（该文档可引用：{sorted(self.shown[doc_id])}）"}
        return {"valid": True, "reason": "引用通过本地编号校验", "doc_id": doc_id,
                "sentences": sorted(set(sids))}

    def evidence_for(self, doc_id: str, sids: Sequence[int]) -> List[Evidence]:
        """把被引用的句子变成 Evidence 对象（检索选出的直接复用，展开得到的现算）。"""
        row = self.row(doc_id)
        if row is None:
            return []
        known = {e.sid: e for e in row.evidence}
        p = self.pipeline
        claim_tokens = tokenize(self.claim)
        out: List[Evidence] = []
        for sid in sorted(set(sids)):
            if sid in known:
                out.append(known[sid])
                continue
            text = row.doc.sentences[sid]
            cov = coverage_score(claim_tokens, tokenize(text), p.idf, p.doc_index.oov_idf)
            out.append(Evidence(doc_idx=row.fused.doc_idx, sid=sid, text=text, score=round(cov, 6),
                                coverage=round(cov, 6),
                                polarity=analyze(text, focus=claim_tokens)))
        return out

    def render(self) -> str:
        """给模型看的证据池：按论文分组，每句带编号。"""
        lines: List[str] = []
        for row in self.rows[:MAX_DOCS_SHOWN]:
            lines.append(f"[文档] doc_id={row.doc.doc_id} 标题：{row.doc.title}")
            for sid in sorted(self.shown.get(row.doc.doc_id, ())):
                lines.append(f"  ({sid}) {row.doc.sentences[sid]}")
        return "\n".join(lines)


class ResearchAgent:
    """多轮查证 Agent。

    参数：
        pipeline    建好索引的 Pipeline（提供检索和规则兜底）
        settings    大模型配置
        client      可注入的 LLMClient（测试用）
        trace       轨迹记录器；每一轮的动作、反馈都会写进去
        max_rounds  模型最多决策几轮；None 时读 SCICHECK_AGENT_ROUNDS，默认 4
    """

    def __init__(self, pipeline: Pipeline, settings, client: Optional[LLMClient] = None,
                 trace: Optional[Trace] = None, max_rounds: Optional[int] = None):
        self.pipeline = pipeline
        self.settings = settings
        self.client = client or LLMClient(settings)
        self.trace = trace or Trace(project="scicheck", mode="agent")
        self.max_rounds = (max_rounds_from_env() if max_rounds is None
                           else max(1, min(int(max_rounds), HARD_MAX_ROUNDS)))

    # ------------------------------------------------------------------
    def run(self, claim: str, top_k: int = 5) -> Tuple[Answer, Trace]:
        trace = self.trace
        trace.set_mode("agent")
        pool = EvidencePool(self.pipeline, claim)

        payload, rows = tools.retrieve(self.pipeline, claim, top_k)
        trace.add_step("retrieve", "先用原始说法做一次两路检索（确定性工具）",
                       "retrieve", {"claim": claim, "top_k": top_k}, payload)
        if not rows:
            trace.set_mode("rules")
            verdict = Verdict(LABEL_NEI, 0.9, "论文库里没有任何段落能和这个说法匹配上。")
            return self._finish(Answer(claim, verdict, None, [], [], 0.0, "rules",
                                       "检索没有返回结果，直接弃权。",
                                       self.pipeline.merge_note()))
        pool.add_rows(rows)

        seen_queries = {_norm_query(claim)}
        seen_expands: Set[Tuple[str, int]] = set()
        history: List[str] = []
        feedback = ""
        bad_citations = 0
        bad_outputs = 0

        for round_no in range(1, self.max_rounds + 1):
            last = round_no == self.max_rounds
            try:
                action = self._decide(claim, pool, history, feedback, round_no, last)
            except LLMError as exc:
                bad_outputs += 1
                trace.add_step("decide", f"第 {round_no} 轮：模型输出不可用", "llm",
                               {"round": round_no}, None, ok=False, error=str(exc))
                if bad_outputs >= 2:
                    return self._degrade(claim, pool, f"模型输出不合法：{exc}")
                feedback = f"上一轮输出不合法：{exc}"
                continue

            name = action["action"]
            trace.add_step("decide", f"第 {round_no} 轮：模型选择 {name}", "llm",
                           {"round": round_no, "feedback": feedback}, action)
            feedback = ""

            if name == "abstain":
                return self._abstain(claim, pool, action.get("reason") or "模型认为证据不足。")

            if name == "answer":
                check = pool.validate(action["doc_id"], action["sids"])
                trace.add_step("validate_citation", "引用必须落在已展示句子的白名单内",
                               "validate_citation",
                               {"doc_id": action["doc_id"], "sids": action["sids"]},
                               check, ok=check["valid"])
                if check["valid"]:
                    return self._answer(claim, pool, action)
                bad_citations += 1
                if bad_citations >= MAX_BAD_CITATIONS:
                    return self._degrade(claim, pool, f"引用校验未通过：{check['reason']}")
                feedback = f"上一轮的引用无效：{check['reason']}"
                history.append(f"第{round_no}轮 answer 被拒绝：{check['reason']}")
                continue

            if last:   # 最后一轮还想继续查：不再执行，直接弃权
                trace.add_step("force_abstain", "轮次用完仍没有结论，按规则弃权", "guard",
                               {"round": round_no, "requested": name},
                               {"label": LABEL_NEI})
                return self._abstain(claim, pool, "查证轮次用完仍没有足够证据。", forced=True)

            if name == "search":
                key = _norm_query(action["query"])
                if not key or key in seen_queries:
                    feedback = "这个检索问法已经用过了，请换一种问法，或者 answer / abstain。"
                    trace.add_step("guard", "拦截重复的检索问法", "guard",
                                   {"query": action["query"]}, {"blocked": True}, ok=False,
                                   error="重复的检索问法")
                    history.append(f"第{round_no}轮 search「{action['query']}」重复，未执行")
                    continue
                seen_queries.add(key)
                payload2, rows2 = tools.rewrite_query(self.pipeline, action["query"], top_k)
                added = pool.add_rows(rows2)
                trace.add_step("search", f"按模型给的问法重新检索：{action['query']}",
                               "rewrite_query", {"query": action["query"]},
                               {"new_sentences": added,
                                "docs": [c["doc_id"] for c in payload2["candidates"]]})
                history.append(f"第{round_no}轮 search「{action['query']}」，新增 {added} 句")
                continue

            # expand
            pos = (action["doc_id"], action["sid"])
            if pos in seen_expands:
                feedback = "这个位置已经展开过了，请换一个位置，或者 answer / abstain。"
                trace.add_step("guard", "拦截重复的展开", "guard",
                               {"doc_id": pos[0], "sid": pos[1]}, {"blocked": True}, ok=False,
                               error="重复的展开位置")
                history.append(f"第{round_no}轮 expand {pos} 重复，未执行")
                continue
            try:
                new = pool.expand(*pos)
            except ValueError as exc:
                feedback = f"展开失败：{exc}"
                trace.add_step("expand", "展开某一句的上下文", "expand",
                               {"doc_id": pos[0], "sid": pos[1]}, None, ok=False, error=str(exc))
                history.append(f"第{round_no}轮 expand {pos} 失败：{exc}")
                continue
            seen_expands.add(pos)
            trace.add_step("expand", f"展开 {pos[0]} 第 {pos[1]} 句前后各 {EXPAND_RADIUS} 句",
                           "expand", {"doc_id": pos[0], "sid": pos[1]}, {"new_sids": new})
            history.append(f"第{round_no}轮 expand {pos[0]} 第{pos[1]}句，新增句子 {new}")

        return self._abstain(claim, pool, "查证轮次用完仍没有足够证据。", forced=True)

    # ------------------------------------------------------------------
    def _decide(self, claim: str, pool: EvidencePool, history: Sequence[str], feedback: str,
                round_no: int, last: bool) -> Dict[str, Any]:
        user = [f"说法：{claim}", "", "已展示的句子：", pool.render(), ""]
        if history:
            user += ["已经做过的动作：", *history, ""]
        if feedback:
            user += [f"注意：{feedback}", ""]
        user.append(f"现在是第 {round_no} 轮，共 {self.max_rounds} 轮。"
                    + ("这是最后一轮，只能 answer 或 abstain。" if last else ""))
        data = parse_json(self.client.chat(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": "\n".join(user)}],
            json_mode=True,
        ).text)

        name = str(data.get("action", "")).strip().lower()
        if name == "search":
            query = str(data.get("query", "")).strip()
            if not query:
                raise LLMError("search 没有给出 query")
            return {"action": "search", "query": query[:160]}
        if name == "expand":
            sid = data.get("sid")
            if isinstance(sid, bool) or not isinstance(sid, int):
                raise LLMError("expand 的 sid 必须是整数")
            return {"action": "expand", "doc_id": str(data.get("doc_id") or ""), "sid": sid}
        if name == "answer":
            label = str(data.get("verdict", "")).strip().upper()
            if label == LABEL_NEI:
                return {"action": "abstain", "reason": str(data.get("reason") or "")[:80]}
            if label not in (LABEL_SUPPORT, LABEL_CONTRADICT):
                raise LLMError(f"verdict 不在允许值内：{label or '空'}")
            sids = [s for s in (data.get("sentences") or [])
                    if isinstance(s, int) and not isinstance(s, bool)]
            return {"action": "answer", "label": label, "doc_id": str(data.get("doc_id") or ""),
                    "sids": sids, "reason": str(data.get("reason") or "")[:80]}
        if name == "abstain":
            return {"action": "abstain", "reason": str(data.get("reason") or "")[:80]}
        raise LLMError(f"未知 action：{name or '空'}")

    # ------------------------------------------------------------------
    def _answer(self, claim: str, pool: EvidencePool, action: Dict[str, Any],
                ) -> Tuple[Answer, Trace]:
        row = pool.row(action["doc_id"])
        chosen = pool.evidence_for(action["doc_id"], action["sids"])
        if row is None or not chosen:
            return self._degrade(claim, pool, "引用校验通过但证据句定位失败")
        verdict = Verdict(action["label"], _confidence(action["label"], chosen[0]),
                          action["reason"] or "大模型判定",
                          ["引用的句子已通过本地编号校验（doc_id + 句子序号）"], source="llm")
        answer = Answer(claim, verdict, row.doc, chosen, pool.rows, row.final_score, "agent",
                        "多轮查证 Agent 判定，引用已通过本地编号校验",
                        self.pipeline.merge_note())
        return self._finish(answer)

    def _abstain(self, claim: str, pool: EvidencePool, reason: str, forced: bool = False,
                 ) -> Tuple[Answer, Trace]:
        best = pool.rows[0]
        note = "轮次用完，按规则弃权" if forced else "模型判断证据不足"
        verdict = Verdict(LABEL_NEI, 0.7, reason, [note], source="llm")
        answer = Answer(claim, verdict, best.doc, best.evidence, pool.rows, best.final_score,
                        "agent", f"多轮查证 Agent：{note}", self.pipeline.merge_note())
        return self._finish(answer)

    def _degrade(self, claim: str, pool: EvidencePool, reason: str) -> Tuple[Answer, Trace]:
        trace = self.trace
        verdict, payload = tools.rule_verdict(self.pipeline, claim, pool.rows)
        trace.add_step("rule_verdict", "模型路径未走通，回落到规则判定（离线兜底基线）",
                       "rule_verdict", {"claim": claim}, payload)
        trace.set_mode("agent-degraded")
        trace.set_degraded(reason)
        best = pool.rows[0]
        answer = Answer(claim, verdict, best.doc, best.evidence, pool.rows, best.final_score,
                        "agent-degraded", f"模型路径未走通，已退回规则判定：{reason}",
                        self.pipeline.merge_note())
        return self._finish(answer)

    def _finish(self, answer: Answer) -> Tuple[Answer, Trace]:
        self.trace.record_usage(client=self.client)
        return answer, self.trace
