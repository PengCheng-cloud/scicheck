"""运行轨迹：把每一步决策和工具出入参写成 JSON。

字段固定，三个项目一致：
    project / mode / degraded / degraded_reason / started_at / steps / usage / result
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Trace:
    def __init__(self, project: str = "scicheck", mode: str = "rules"):
        self.project = project
        self.mode = mode
        self.degraded = False
        self.degraded_reason = ""
        self.started_at = _now()
        self.steps: List[Dict[str, Any]] = []
        self.usage: Dict[str, int] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def add_step(
        self,
        stage: str,
        decision: str,
        tool: str = "",
        input: Optional[Any] = None,
        output: Optional[Any] = None,
        ok: bool = True,
        error: str = "",
    ) -> Dict[str, Any]:
        step = {
            "index": len(self.steps) + 1,
            "stage": stage,
            "decision": decision,
            "tool": tool,
            "input": input,
            "output": output,
            "ok": ok,
            "error": error,
        }
        self.steps.append(step)
        return step

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def set_degraded(self, reason: str) -> None:
        self.degraded = True
        self.degraded_reason = reason
        if self.mode in ("agent", "agent-degraded"):
            self.mode = "agent-degraded"
        else:
            self.mode = "llm-degraded" if mode_is_llm(self.mode) else self.mode

    def record_usage(self, usage: Optional[Dict[str, int]] = None, client=None) -> None:
        if usage is not None:
            self.usage.update({k: int(usage.get(k, 0)) for k in self.usage})
            return
        if client is not None:
            self.usage = {
                "calls": int(getattr(client, "calls", 0) or 0),
                "prompt_tokens": int(getattr(client, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(client, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(client, "total_tokens", 0) or 0),
            }

    def to_dict(self, result: Optional[Any] = None) -> Dict[str, Any]:
        return {
            "project": self.project,
            "mode": self.mode,
            "degraded": self.degraded,
            "degraded_reason": self.degraded_reason,
            "started_at": self.started_at,
            "steps": self.steps,
            "usage": dict(self.usage),
            "result": result,
        }

    def write(self, path: str | Path, result: Optional[Any] = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(result), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return path


def mode_is_llm(mode: str) -> bool:
    return mode in ("llm", "llm-degraded", "agent", "agent-degraded")
