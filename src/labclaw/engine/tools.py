"""Tool registry for bounded agentic sub-loops."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from labclaw.llm.types import ToolDef


@dataclass
class RegisteredTool:
    definition: ToolDef
    handler: Callable[[dict[str, Any]], Any]


class ToolRegistry:
    """Stores callable tools and exports JSON-schema definitions for LLM providers."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[[dict[str, Any]], Any],
    ) -> None:
        self._tools[name] = RegisteredTool(
            definition=ToolDef(name=name, description=description, parameters=parameters),
            handler=handler,
        )

    def definitions(self) -> list[ToolDef]:
        return [t.definition for t in self._tools.values()]

    def has(self, name: str) -> bool:
        return name in self._tools

    def invoke(self, name: str, arguments: dict[str, Any]) -> tuple[bool, Any]:
        """Execute a registered tool and return (ok, payload)."""
        tool = self._tools.get(name)
        if tool is None:
            return False, {"error": f"Unknown tool '{name}'"}
        result = tool.handler(arguments)
        return True, result

    @staticmethod
    def serialize_output(payload: Any, *, max_chars: int = 16000) -> str:
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        if len(text) > max_chars:
            return text[: max_chars - 64] + "\n...[truncated by labclaw tool output budget]"
        return text
