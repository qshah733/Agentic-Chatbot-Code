from dataclasses import dataclass
from typing import Callable, Dict, Any, List, Optional


@dataclass
class Tool:
    name: str
    description: str
    args_schema: Dict[str, str]   # simple type hints for LLM
    func: Callable[..., Dict[str, Any]]


_TOOLS: Dict[str, Tool] = {}


def register_tool(tool: Tool) -> None:
    _TOOLS[tool.name] = tool


def call_tool(name: str, **kwargs) -> Dict[str, Any]:
    if name not in _TOOLS:
        raise ValueError(f"Unknown tool: {name}. Available: {list(_TOOLS.keys())}")
    return _TOOLS[name].func(**kwargs)


def list_tool_specs() -> List[Dict[str, Any]]:
    """
    Specs provided to LLM so it can choose tools and args.
    """
    return [
        {
            "name": t.name,
            "description": t.description,
            "args_schema": t.args_schema
        }
        for t in _TOOLS.values()
    ]
