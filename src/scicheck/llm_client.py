"""OpenAI 兼容客户端（只用标准库 urllib）。

能力：
- 超时；
- 429 / 5xx / 网络错误按指数退避重试（最多 max_retries 次）；
- json_mode 时带 response_format，服务端不支持就去掉再试一次；
- 从响应的 usage 里累计 token 用量。

任何异常统一抛 ``LLMError``，调用方只需要处理这一种。
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from .config import Settings

RETRYABLE_STATUS = (429, 500, 502, 503, 504)


class LLMError(Exception):
    """模型接口调用失败（超时、HTTP 错误、返回不合法等）。"""


class _RetryableError(Exception):
    pass


class _FormatUnsupported(Exception):
    pass


@dataclass
class ChatResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""


def parse_json(text: str) -> Dict[str, Any]:
    """解析模型返回的 JSON；容忍外面裹了一层文字。"""
    text = (text or "").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("模型返回不是合法 JSON")
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"模型返回的 JSON 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("模型返回的 JSON 不是对象")
    return data


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        sleep: Optional[Callable[[float], None]] = None,
    ):
        self.settings = settings
        self._sleep = sleep or time.sleep
        # 用量统计（只统计成功的调用）
        self.calls = 0
        self.attempts = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    @property
    def available(self) -> bool:
        return self.settings.available

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        json_mode: bool = False,
        temperature: Optional[float] = None,
    ) -> ChatResult:
        if not self.available:
            raise LLMError("未配置模型接口（没有 api_key）")

        payload: Dict[str, Any] = {
            "model": self.settings.model,
            "messages": list(messages),
            "temperature": self.settings.temperature if temperature is None else temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        retries = 0
        format_retried = False
        last_error = ""

        while True:
            try:
                data = self._post_once(payload)
                return self._to_result(data)
            except _FormatUnsupported:
                if format_retried or "response_format" not in payload:
                    raise LLMError("接口不支持 response_format，且无法回退")
                payload.pop("response_format", None)
                format_retried = True
                continue
            except _RetryableError as exc:
                last_error = str(exc)
                if retries >= self.settings.max_retries:
                    raise LLMError(f"重试 {retries} 次后仍失败：{last_error}") from exc
                self._sleep(0.5 * (2 ** retries))
                retries += 1
                continue

    # ------------------------------------------------------------------
    def _post_once(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.settings.base_url}/chat/completions"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.api_key}",
                # 有些网关/中转站会直接拒绝默认的 Python-urllib 标识（403）
                "User-Agent": "Mozilla/5.0 (compatible; scicheck)",
                "Accept": "application/json",
            },
            method="POST",
        )
        self.attempts += 1
        try:
            with urllib.request.urlopen(request, timeout=self.settings.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if exc.code in RETRYABLE_STATUS:
                raise _RetryableError(f"HTTP {exc.code}：{body[:200]}") from exc
            if exc.code == 400 and "response_format" in body:
                raise _FormatUnsupported() from exc
            raise LLMError(f"模型接口 HTTP {exc.code}：{body[:300]}") from exc
        except http.client.IncompleteRead as exc:
            # 有的中转站声明的长度比实际多几个字节：收到的内容是完整 JSON 就直接用，否则重试
            raw = exc.partial.decode("utf-8", errors="replace")
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                raise _RetryableError(f"回答没有传完：{exc}") from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            raise _RetryableError(f"连不上模型接口：{exc}") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError("模型接口返回的不是 JSON") from exc
        if not isinstance(data, dict):
            raise LLMError("模型接口返回结构不符合预期")
        return data

    def _to_result(self, data: Dict[str, Any]) -> ChatResult:
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"模型接口返回结构不符合预期：{str(data)[:300]}") from exc
        usage = data.get("usage") or {}
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))

        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total
        return ChatResult(
            text=str(text),
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            model=str(data.get("model", self.settings.model)),
        )


def usage_snapshot(client: Optional[LLMClient]) -> Dict[str, int]:
    if client is None:
        return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "calls": client.calls,
        "prompt_tokens": client.prompt_tokens,
        "completion_tokens": client.completion_tokens,
        "total_tokens": client.total_tokens,
    }
