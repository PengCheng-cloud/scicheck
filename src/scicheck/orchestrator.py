"""编排器：模型在决策点做选择，检索/校验仍然由工具完成。

决策点：
    1. plan  —— 直接判定，还是换个检索问法再检索一次；
    2. judge —— 在候选证据句里给出三分类结论和引用编号。

工具：
    retrieve / rewrite_query / validate_citation / rule_verdict（兜底基线）。

没有 key、超时、输出不合法、引用校验不通过、超过 max_steps，一律回落到
规则判定，行为与原来的离线路径一致。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .hybrid import explain_merge
from .judge import (LABEL_CONTRADICT, LABEL_NEI, LABEL_SUPPORT, Verdict)
from .llm_client import LLMClient, LLMError, parse_json
from .pipeline import Answer, Candidate, Pipeline, _confidence
from .trace import Trace
from . import tools

VALID_LABELS = (LABEL_SUPPORT, LABEL_CONTRADICT, LABEL_NEI)
HARD_MAX_STEPS = 6

PLAN_SYSTEM = """你是论文核查流程的调度者。第 1 步已经用检索拿到候选论文和候选证据句。
你的任务只有一个：判断要不要先换一种检索问法重新检索。
如果候选里已经有看着能直接判断的段落，回答 {"action":"judge"}。
如果候选明显不相关、或说法里的关键实体没有被检索出来，回答
{"action":"rewrite","query":"改写后的检索问法"}。
只输出 JSON，不要解释。"""

JUDGE_SYSTEM = """你是严格的论文证据审核员。只能使用给定的句子，不许补充外部知识。
给定句子里没有能支持或反驳说法的内容时，回答 NOT_ENOUGH_INFO。
只输出 JSON：
{"verdict":"SUPPORT|CONTRADICT|NOT_ENOUGH_INFO","doc_id":"引用的文档 id","sentences":[句子编号整数],"reason":"不超过 40 字"}"""


def _format_candidates(payload: Dict[str, Any], limit: int = 3) -> str:
    lines: List[str] = []
    for cand in payload.get("candidates", [])[:limit]:
        lines.append(f"[文档] doc_id={cand['doc_id']} 标题：{cand['title']}")
        for sent in cand.get("sentences", []):
            lines.append(f"  ({sent['sid']}) {sent['text']}")
    return "\n".join(lines)


class ClaimOrchestrator:
    def __init__(self, pipeline: Pipeline, settings, client: Optional[LLMClient] = None,
                 trace: Optional[Trace] = None):
        self.pipeline = pipeline
        self.settings = settings
        self.client = client or LLMClient(settings)
        self.trace = trace or Trace(project="scicheck", mode="llm")

    # ------------------------------------------------------------------
    def run(self, claim: str, top_k: int = 5, judge_mode: str = "auto") -> Tuple[Answer, Trace]:
        trace = self.trace
        trace.set_mode("llm")
        max_steps = max(1, min(int(self.settings.max_steps or 4), HARD_MAX_STEPS))
        steps = 0

        payload, rows = tools.retrieve(self.pipeline, claim, top_k)
        trace.add_step(
            "retrieve",
            "先把说法送进两路检索，拿到候选论文和候选证据句（确定性工具，不交给模型）",
            "retrieve",
            {"claim": claim, "top_k": top_k},
            payload,
        )
        steps += 1

        if not rows:
            trace.set_mode("rules")
            verdict = Verdict(LABEL_NEI, 0.9, "论文库里没有任何段落能和这个说法匹配上。")
            answer = Answer(claim, verdict, None, [], [], 0.0, "rules",
                            "检索没有返回结果，直接弃权。", self.pipeline.merge_note())
            return self._finish(answer)

        plan: Optional[Dict[str, Any]] = None
        if steps < max_steps:
            try:
                plan = self._plan(claim, payload)
                trace.add_step("plan", "让模型决定：直接判定，还是换个问法再检索一次",
                               "llm", {"claim": claim}, plan)
            except LLMError as exc:
                trace.add_step("plan", "让模型决定：直接判定，还是换个问法再检索一次",
                               "llm", {"claim": claim}, None, ok=False, error=str(exc))
            steps += 1

        if plan and plan.get("action") == "rewrite" and steps < max_steps:
            query = plan["query"]
            try:
                payload2, rows2 = tools.rewrite_query(self.pipeline, query, top_k)
                trace.add_step("rewrite_query", f"模型认为原问法不够贴切，改用：{query}",
                               "rewrite_query", {"query": query}, payload2)
                rows = tools.merge_rows(rows, rows2)
                payload = tools.serialize_rows(rows)
                steps += 1
            except Exception as exc:  # 检索本身异常，保留原候选继续判定
                trace.add_step("rewrite_query", "按模型改写的问法重新检索",
                               "rewrite_query", {"query": query}, None, ok=False, error=str(exc))

        judged: Optional[Dict[str, Any]] = None
        feedback = ""
        attempts = 0
        last_error = ""

        while attempts < 2:
            if steps >= max_steps:
                return self._degrade(claim, rows, "超过 max_steps 仍未取得合法判定")
            try:
                judged = self._judge(claim, payload, feedback)
            except LLMError as exc:
                steps += 1
                attempts += 1
                last_error = str(exc)
                trace.add_step("judge", "让模型给出三分类结论和引用句编号",
                               "llm", {"claim": claim, "feedback": feedback}, None,
                               ok=False, error=last_error)
                if attempts >= 2:
                    return self._degrade(claim, rows, f"模型输出不合法：{last_error}")
                feedback = f"上一次输出不合法：{last_error}"
                continue

            steps += 1
            trace.add_step("judge", "让模型给出三分类结论和引用句编号",
                           "llm", {"claim": claim, "feedback": feedback}, judged)

            if judged["label"] == LABEL_NEI:
                break

            check = tools.validate_citation(rows, judged["doc_id"], judged["sids"])
            trace.add_step("validate_citation", "模型给的引用必须落在本轮候选的证据白名单内",
                           "validate_citation",
                           {"doc_id": judged["doc_id"], "sids": judged["sids"]},
                           check, ok=check["valid"])
            if check["valid"]:
                break

            attempts += 1
            if attempts >= 2:
                return self._degrade(claim, rows, f"引用校验未通过：{check['reason']}")
            feedback = check["reason"]

        if judged is None:
            return self._degrade(claim, rows, "超过 max_steps 仍未取得合法判定")

        if judged["label"] == LABEL_NEI:
            verdict = Verdict(LABEL_NEI, 0.7, judged["reason"] or "模型认为证据不足。",
                              ["判定来自大模型"], source="llm")
            best = rows[0]
            answer = Answer(claim, verdict, best.doc, best.evidence, rows, best.final_score,
                            "llm", "大模型判定，模型认为证据不足", self.pipeline.merge_note())
            return self._finish(answer)

        target = next((c for c in rows if c.doc.doc_id == judged["doc_id"]), None)
        chosen = [e for e in target.evidence if e.sid in set(judged["sids"])] if target else []
        if target is None or not chosen:
            return self._degrade(claim, rows, "引用校验通过但证据句定位失败")

        verdict = Verdict(judged["label"], _confidence(judged["label"], chosen[0]),
                          judged["reason"] or "大模型判定",
                          ["参考句已通过本地编号校验（doc_id + 句子序号）"],
                          source="llm")
        answer = Answer(claim, verdict, target.doc, chosen, rows, target.final_score,
                        "llm", "大模型判定，引用已通过本地编号校验", self.pipeline.merge_note())
        return self._finish(answer)

    # ------------------------------------------------------------------
    def _plan(self, claim: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = parse_json(self.client.chat(
            [
                {"role": "system", "content": PLAN_SYSTEM},
                {"role": "user", "content": f"说法：{claim}\n\n候选：\n{_format_candidates(payload)}"},
            ],
            json_mode=True,
        ).text)
        action = str(data.get("action", "")).strip().lower()
        if action == "judge":
            return {"action": "judge"}
        if action == "rewrite":
            query = str(data.get("query", "")).strip()
            if not query:
                raise LLMError("改问法动作没有给出 query")
            return {"action": "rewrite", "query": query[:120]}
        raise LLMError(f"未知 action：{action or '空'}")

    def _judge(self, claim: str, payload: Dict[str, Any], feedback: str = "") -> Dict[str, Any]:
        user = f"说法：{claim}\n\n可引用的句子：\n{_format_candidates(payload)}"
        if feedback:
            user += f"\n\n上一次的问题：{feedback}\n请重新给出 doc_id 和句子编号。"
        data = parse_json(self.client.chat(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user},
            ],
            json_mode=True,
        ).text)

        label = str(data.get("verdict", "")).strip().upper()
        if label not in VALID_LABELS:
            raise LLMError(f"verdict 不在允许值内：{label or '空'}")
        raw_sids = data.get("sentences") or []
        sids = [int(s) for s in raw_sids if isinstance(s, int) and not isinstance(s, bool)]
        return {
            "label": label,
            "doc_id": str(data.get("doc_id") or ""),
            "sids": sids,
            "reason": str(data.get("reason") or "")[:80],
        }

    # ------------------------------------------------------------------
    def _degrade(self, claim: str, rows: Sequence[Candidate], reason: str) -> Tuple[Answer, Trace]:
        trace = self.trace
        verdict, payload = tools.rule_verdict(self.pipeline, claim, rows)
        trace.add_step("rule_verdict", "模型路径未走通，回落到规则判定（离线兜底基线）",
                       "rule_verdict", {"claim": claim}, payload)
        trace.set_mode("llm-degraded")
        trace.set_degraded(reason)
        best = rows[0]
        answer = Answer(claim, verdict, best.doc, best.evidence, rows, best.final_score,
                        "llm-degraded", f"模型路径未走通，已退回规则判定：{reason}",
                        self.pipeline.merge_note())
        return self._finish(answer)

    def _finish(self, answer: Answer) -> Tuple[Answer, Trace]:
        self.trace.record_usage(client=self.client)
        return answer, self.trace
