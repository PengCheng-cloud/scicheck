"""配置层：base_url / model / api_key 的加载顺序。

优先级（高 → 低）：
    CLI 参数 > SCICHECK_* 环境变量 > OPENAI_* 环境变量 > config.local.json > provider 预设

默认 provider 是 openai；没有 api_key 时 ``Settings.available`` 为 False，
整条链路自动走原有的规则判定。真实 key 只放在环境变量或 config.local.json，
两份文件都不入库。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config.local.json"

PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "key_required": True},
    "deepseek": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat", "key_required": True},
    "qwen": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
             "model": "qwen-plus", "key_required": True},
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "qwen2.5:7b", "key_required": False},
}

DEFAULT_PROVIDER = "openai"


@dataclass
class Settings:
    provider: str = DEFAULT_PROVIDER
    base_url: str = PROVIDER_PRESETS[DEFAULT_PROVIDER]["base_url"]
    model: str = PROVIDER_PRESETS[DEFAULT_PROVIDER]["model"]
    api_key: str = ""
    timeout: float = 30.0
    max_retries: int = 2
    max_steps: int = 4
    temperature: float = 0.0
    key_required: bool = True

    @property
    def available(self) -> bool:
        """能不能调用模型。ollama 是本地服务，不要求 key。"""
        return bool(self.api_key) or not self.key_required


def _read_config_file(project_root: Optional[Path]) -> Dict[str, Any]:
    path = (project_root / "config.local.json") if project_root else CONFIG_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _pick(*values):
    for value in values:
        if value is not None and value != "":
            return value
    return None


def load_settings(
    cli_overrides: Optional[Mapping[str, Any]] = None,
    project_root: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Settings:
    """按优先级合并配置。任何字段缺失都退回 provider 预设。"""
    env = os.environ if env is None else env
    cli = dict(cli_overrides or {})
    file_cfg = _read_config_file(project_root)

    provider = str(
        _pick(cli.get("provider"), env.get("SCICHECK_PROVIDER"),
              file_cfg.get("provider"), DEFAULT_PROVIDER)
    ).lower()
    preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS[DEFAULT_PROVIDER])

    base_url = str(
        _pick(cli.get("base_url"), env.get("SCICHECK_BASE_URL"), env.get("OPENAI_BASE_URL"),
              file_cfg.get("base_url"), preset["base_url"])
    ).rstrip("/")
    model = str(
        _pick(cli.get("model"), env.get("SCICHECK_MODEL"), env.get("OPENAI_MODEL"),
              file_cfg.get("model"), preset["model"])
    )
    api_key = str(
        _pick(cli.get("api_key"), env.get("SCICHECK_API_KEY"), env.get("OPENAI_API_KEY"),
              file_cfg.get("api_key"), "") or ""
    ).strip()

    timeout = float(
        _pick(cli.get("timeout"), env.get("SCICHECK_TIMEOUT"), env.get("OPENAI_TIMEOUT"),
              file_cfg.get("timeout"), 30.0)
    )
    max_retries = int(_pick(cli.get("max_retries"), file_cfg.get("max_retries"), 2))
    max_steps = int(
        _pick(cli.get("max_steps"), env.get("SCICHECK_MAX_STEPS"),
              file_cfg.get("max_steps"), 4)
    )
    temperature = float(_pick(file_cfg.get("temperature"), 0.0))

    return Settings(
        provider=provider,
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout=timeout,
        max_retries=max_retries,
        max_steps=max_steps,
        temperature=temperature,
        key_required=bool(preset.get("key_required", True)),
    )


def is_available(settings: Optional[Settings] = None) -> bool:
    return (settings or load_settings()).available
