import copy
import logging
from dataclasses import dataclass
from typing import Any

from support_agent.data.gateway import DataUnavailable, Gateway
from support_agent.tools import customer, service
from support_agent.tools.base import CaseContext, IncidentSource, Tool, ToolEnv, ToolError

log = logging.getLogger(__name__)

# Fixed order: the tool list is part of the prompt cache prefix.
TOOLS: tuple[Tool, ...] = (*customer.TOOLS, *service.TOOLS)


@dataclass
class ToolOutcome:
    content: str
    is_error: bool


def _schema(tool: Tool) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": {
            "type": "object",
            "properties": tool.properties,
            "required": list(tool.properties),
            "additionalProperties": False,
        },
        "strict": True,
    }


def _check_args(tool: Tool, args: object) -> dict[str, Any]:
    if not isinstance(args, dict) or set(args) != set(tool.properties):
        raise ToolError(f"{tool.name} takes exactly these arguments: {list(tool.properties)}.")
    for key, spec in tool.properties.items():
        if spec["type"] == "string" and not isinstance(args[key], str):
            raise ToolError(f"{key} must be a string.")
    return args


class ToolRegistry:
    def __init__(self, gateway: Gateway, incidents: IncidentSource, tool_call_limit: int) -> None:
        self._env = ToolEnv(gateway, incidents)
        self._limit = tool_call_limit
        self._tools = {t.name: t for t in TOOLS}
        self._schemas = [_schema(t) for t in TOOLS]

    def schemas(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._schemas)

    async def call(self, name: str, args: dict[str, Any], ctx: CaseContext) -> ToolOutcome:
        async with ctx.lock:
            return await self._call(name, args, ctx)

    async def _call(self, name: str, args: dict[str, Any], ctx: CaseContext) -> ToolOutcome:
        ctx.tool_calls += 1
        if ctx.tool_calls > self._limit:
            return ToolOutcome(
                f"Tool call limit of {self._limit} reached. Draft with the data you have and "
                "state what could not be checked.",
                True,
            )
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutcome(f"Unknown tool: {name}.", True)
        try:
            return ToolOutcome(await tool.handler(self._env, _check_args(tool, args), ctx), False)
        except ToolError as e:
            return ToolOutcome(str(e), True)
        except DataUnavailable as e:
            ctx.unavailable.add(e.source)
            return ToolOutcome(
                f"Data source '{e.source}' is unavailable right now. Do not guess this data: "
                "say it could not be checked.",
                True,
            )
        except Exception:
            log.exception("tool %s failed", name)
            return ToolOutcome(
                f"{name} failed with an internal error. Do not guess this data: "
                "say it could not be checked.",
                True,
            )
