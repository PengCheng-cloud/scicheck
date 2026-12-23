"""Call the language model over HTTP, using only the standard library.

Two kinds of failure are kept apart, because they mean different things:
    Unavailable  the model could not be asked (no key, busy, network, time over)
    BadOutput    the model answered, but not in the format we asked for
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional

from .config import Settings

BUSY = (429, 500, 502, 503, 504)     # worth trying again


class Unavailable(Exception):
    """The model could not be asked. This says nothing about the claim."""


class BadOutput(Exception):
    """The model answered in a form we cannot use."""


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
                return self._read(self._post(body, deadline))
            except urllib.error.HTTPError as e:
                if e.code not in BUSY:
                    raise Unavailable("the model refused the key" if e.code in (401, 403)
                                      else f"the model returned an error (HTTP {e.code})") from e
                reason = "the model is busy" if e.code == 429 else f"the model has a problem (HTTP {e.code})"
            except TimeoutError as e:
                if time.monotonic() >= deadline:
                    raise Unavailable("the time limit was reached") from e
                reason = "the model did not answer in time"
            except (OSError, http.client.HTTPException):
                reason = "the connection to the model failed"
        raise Unavailable(reason)

    def _post(self, body: Dict, deadline: float) -> bytes:
        request = urllib.request.Request(
            f"{self.settings.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (scicheck)",
                     "Authorization": f"Bearer {self.settings.api_key}"})
        wait = max(0.1, deadline - time.monotonic())
        parts = []
        with urllib.request.urlopen(request, timeout=wait) as response:
            while True:                              # read in parts, so a slow answer cannot run for ever
                if time.monotonic() >= deadline:
                    raise TimeoutError
                part = response.read1(65536)
                if not part:
                    return b"".join(parts)
                parts.append(part)

    def _read(self, raw: bytes) -> Dict:
        try:
            data = json.loads(raw)
            text = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise http.client.HTTPException("incomplete answer") from e     # cut off: try again
        self.model = str(data.get("model") or self.settings.model)
        self.tokens += int((data.get("usage") or {}).get("total_tokens") or 0)
        start, end = (text or "").find("{"), (text or "").rfind("}")
        try:
            answer = json.loads(text[start:end + 1])
        except (ValueError, TypeError) as e:
            raise BadOutput("the answer was not a JSON object") from e
        if not isinstance(answer, dict):
            raise BadOutput("the answer was not a JSON object")
        return answer
