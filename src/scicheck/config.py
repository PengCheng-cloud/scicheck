"""Where the model settings come from.

Order: environment variables (SCICHECK_*), then config.local.json, then the preset.
If SCICHECK_PROVIDER is set, the file is not used at all: a new key must never go to the old saved address.
The key is never written into code. config.local.json is ignored by git.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config.local.json"

# Every provider speaks the same "OpenAI-compatible" protocol, so switching is only a setting.
PRESETS = {
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
}


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str
    api_key: str = ""

    @property
    def available(self) -> bool:
        return bool(self.api_key)


def load_settings(env: Optional[Mapping[str, str]] = None) -> Settings:
    env = os.environ if env is None else env
    try:
        saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if env.get("SCICHECK_PROVIDER"):
        saved = {}

    def pick(name: str, default: str = "") -> str:
        return (env.get(f"SCICHECK_{name.upper()}") or str(saved.get(name) or "") or default).strip()

    provider = pick("provider", "deepseek").lower()
    if provider not in PRESETS:
        raise ValueError(f"unknown provider '{provider}', use one of {sorted(PRESETS)}")
    base_url, model = PRESETS[provider]
    base_url = pick("base_url", base_url).rstrip("/")
    if not base_url.startswith(("http://", "https://")) or not base_url.isascii():
        raise ValueError(f"the model address must start with http:// or https:// and have no special characters, not '{base_url[:40]}'")
    key = pick("api_key")
    if not all("!" <= c <= "~" for c in key):         # it goes into an HTTP header; never print the key itself
        raise ValueError("the API key contains a space, a line break or a special character, please copy it again")
    return Settings(base_url=base_url, model=pick("model", model), api_key=key)
