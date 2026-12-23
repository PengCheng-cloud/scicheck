"""Call the language model over HTTP, using only the standard library.

Two kinds of failure are kept apart, because they mean different things:
    Unavailable  the model could not be asked (no key, busy, network, time over)
    BadOutput    the model answered, but not in the format we asked for
"""

from __future__ import annotations

import http.client
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional

from .config import Settings

BUSY = (429, 500, 502, 503, 504)     # worth trying again
MAX_CHARS_PER_TOKEN = 6              # English has about 4 characters per token, measured 3.3 to 4.9 in the runs of v2


class Unavailable(Exception):
    """The model could not be asked. This says nothing about the claim."""


class BadOutput(Exception):
    """The model answered in a form we cannot use."""


class _Incomplete(Exception):
    """The question or the answer was lost on the way. Worth trying again."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: the key would be sent to the new address too."""

    def redirect_request(self, *_):
        return None


class LLMClient:
    """take: called before every HTTP call; returns False when the daily budget is used up."""

    def __init__(self, settings: Settings, retries: int = 2, take: Callable[[], bool] = lambda: True,
                 sleep: Callable[[float], None] = time.sleep):
        self.settings = settings
        self.retries = retries
        self._take = take
        self._sleep = sleep
        self.calls = 0
        self.tokens = 0
        self.model = ""              # name reported by the server, not the one we asked for

    def ask(self, messages: List[Dict[str, str]], deadline: float) -> Dict:
        """Send the messages, return the JSON object in the answer.

        deadline: time.monotonic() value after which we stop, even in the middle of an answer.
        """
        if not self.settings.available:
            raise Unavailable("no API key is set")
        body = {"model": self.settings.model, "messages": messages, "temperature": 0,
                "response_format": {"type": "json_object"}}
        for attempt in range(self.retries + 1):
            if attempt:
                self._sleep(min(0.5 * 2 ** (attempt - 1), max(0.0, deadline - time.monotonic())))
            if time.monotonic() >= deadline:
                raise Unavailable("the time limit was reached")
            if not self._take():
                raise Unavailable("the daily limit of model calls is used up")
            self.calls += 1
            try:
                return self._read(self._post(body, deadline), sum(len(m["content"]) for m in messages))
            except urllib.error.HTTPError as e:
                if e.code not in BUSY:
                    raise Unavailable("the model refused the key" if e.code in (401, 403)
                                      else f"the model returned an error (HTTP {e.code})") from e
                reason = "the model is busy" if e.code == 429 else f"the model has a problem (HTTP {e.code})"
            except TimeoutError as e:
                if time.monotonic() >= deadline:
                    raise Unavailable("the time limit was reached") from e
                reason = "the model did not answer in time"
            except _Incomplete as e:
                reason = str(e)
            except (OSError, http.client.HTTPException, ValueError):     # ValueError: a broken address
                reason = "the connection to the model failed"
        raise Unavailable(reason)

    def _post(self, body: Dict, deadline: float) -> bytes:
        request = urllib.request.Request(
            f"{self.settings.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (scicheck)",
                     "Authorization": f"Bearer {self.settings.api_key}"})
        wait = max(0.1, deadline - time.monotonic())
        result: queue.Queue = queue.Queue(1)

        def call() -> None:
            try:
                with urllib.request.build_opener(_NoRedirect).open(request, timeout=wait) as response:
                    result.put(response.read())
            except http.client.IncompleteRead as e:
                result.put(e.partial)                # maybe complete anyway; _read will see
            except Exception as e:
                result.put(e)

        # The call runs in its own thread and we wait only until the deadline. A timeout on
        # the connection alone is not enough: it starts again with every piece that arrives.
        threading.Thread(target=call, daemon=True).start()
        try:
            got = result.get(timeout=wait)
        except queue.Empty:
            raise TimeoutError from None
        if isinstance(got, Exception):
            raise got
        return got

    def _read(self, raw: bytes, sent: int) -> Dict:
        """sent: number of characters we sent, to notice when the service passed on only a part."""
        try:
            data = json.loads(raw)
            text = data["choices"][0]["message"]["content"]
            self.model = str(data.get("model") or self.settings.model)
            usage = data.get("usage") or {}
            self.tokens += int(usage.get("total_tokens") or 0)
            received = int(usage.get("prompt_tokens") or 0)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise _Incomplete("the model service sent an incomplete answer") from e
        # This happened in a real run: the papers got lost, and the model invented some of its own.
        if 0 < received < sent / MAX_CHARS_PER_TOKEN:
            raise _Incomplete("the model service did not pass on the whole question")
        if not isinstance(text, str):
            raise BadOutput("the answer was not text")
        start, end = text.find("{"), text.rfind("}")
        try:
            answer = json.loads(text[start:end + 1])
        except ValueError as e:
            raise BadOutput("the answer was not a JSON object") from e
        if not isinstance(answer, dict):
            raise BadOutput("the answer was not a JSON object")
        return answer
