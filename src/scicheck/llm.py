"""可选的大模型判定（OpenAI 兼容接口）。

没有 key、请求超时、返回不合法，一律返回 None，由调用方退回规则判定。
真正的 HTTP 细节（超时、429/5xx 退避、JSON 解析、用量统计）都在 llm_client 里，
这里只保留「可选判定」这一层语义。

配置读取见 config.py：环境变量或 config.local.json。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .config import load_settings
from .corpus import Document
from .llm_client import LLMClient, LLMError, parse_json
from .locate import Evidence

VALID_LABELS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")


def is_configured() -> bool:
    try:
        return load_settings().available
    except Exception:
        return False


def _chat(messages: List[dict]) -> Optional[str]:
    try:
        settings = load_settings()
    except Exception:
        return None
    if not settings.available:
        return None
    try:
        return LLMClient(settings).chat(messages, json_mode=True).text
    except LLMError:
        return None


SYSTEM_PROMPT = """你是一个严格的论文证据审核员。你只能使用给定的句子来回答，
不许补充任何外部知识。如果给定句子里没有能支持或反驳说法的内容，就回答 NOT_ENOUGH_INFO。
必须输出 JSON，字段：verdict（SUPPORT / CONTRADICT / NOT_ENOUGH_INFO）、
doc_id（引用的文档 id）、sentences（引用的句子编号数组，元素是给定句子前的整数）、
reason（不超过 40 字，说明依据）。"""


def _format_candidates(candidates: Sequence[Tuple[Document, Sequence[Evidence]]]) -> str:
    lines = []
    for i, (doc, evs) in enumerate(candidates, start=1):
        lines.append(f"[文档 {i}] doc_id={doc.doc_id} 标题：{doc.title}")
        for e in evs:
            lines.append(f"  ({e.sid}) {e.text}")
    return "\n".join(lines)


def verdict_from_abstract(claim: str, doc: Document) -> Optional[str]:
    """「笨办法」：把整段摘要直接丢给模型，不给句子编号。仅在有 key 时可用。"""
    if not is_configured():
        return None
    messages = [
        {"role": "system", "content": "你是一个论文审稿人。根据给定摘要判断说法是支持、反驳还是无法判断。"
                                      "只输出 JSON：{\"verdict\": \"SUPPORT|CONTRADICT|NOT_ENOUGH_INFO\"}"},
        {"role": "user", "content": f"说法：{claim}\n\n摘要（{doc.title}）：{doc.abstract}"},
    ]
    content = _chat(messages)
    if not content:
        return None
    try:
        label = str(parse_json(content).get("verdict", "")).upper()
    except LLMError:
        return None
    return label if label in VALID_LABELS else None


def judge(
    claim: str,
    candidates: Sequence[Tuple[Document, Sequence[Evidence]]],
) -> Optional[Dict[str, object]]:
    """返回 {"label", "doc_id", "sids", "reason"}；任何异常都返回 None。"""
    if not is_configured() or not candidates:
        return None

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"说法：{claim}\n\n可引用的句子：\n{_format_candidates(candidates)}",
        },
    ]
    content = _chat(messages)
    if not content:
        return None
    try:
        obj = parse_json(content)
    except LLMError:
        return None

    label = str(obj.get("verdict", "")).upper()
    if label not in VALID_LABELS:
        return None

    doc_id = str(obj.get("doc_id", ""))
    sids = obj.get("sentences") or []

    # 证据约束：模型只能引用「这次检索到、并且真实存在」的句子
    valid: Dict[str, set] = {doc.doc_id: {e.sid for e in evs} for doc, evs in candidates}
    if label != "NOT_ENOUGH_INFO":
        if doc_id not in valid or not sids:
            return None
        if not all(isinstance(s, int) and s in valid[doc_id] for s in sids):
            return None

    return {
        "label": label,
        "doc_id": doc_id,
        "sids": [int(s) for s in sids if isinstance(s, int)],
        "reason": str(obj.get("reason", ""))[:80],
    }
