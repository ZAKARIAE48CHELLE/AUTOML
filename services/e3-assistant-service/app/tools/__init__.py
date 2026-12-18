"""E3 tool registry: typed, authorized, logged tools over E1/E2/E4 public APIs."""
from .dispatcher import dispatch
from .read_tools import register_read_tools
from .registry import Registry, Tool, ToolContext, ToolDenied, ToolResult


def build_registry(knowledge_rag=None) -> Registry:
    reg = Registry()
    register_read_tools(reg)
    try:
        from .workflow_tools import register_workflow_tools
    except ImportError:  # pragma: no cover - workflow tools are added in phase 3
        return reg
    register_workflow_tools(reg)
    from .admin_tools import register_admin_tools
    from .preprocessing_tools import register_preprocessing_tools
    register_preprocessing_tools(reg)
    register_admin_tools(reg)
    from .auto_tools import register_auto_tools
    register_auto_tools(reg)
    from .knowledge_tools import register_knowledge_tools
    register_knowledge_tools(reg, knowledge_rag)
    return reg


__all__ = ["Registry", "Tool", "ToolContext", "ToolDenied", "ToolResult", "dispatch", "build_registry"]
