"""Graph orchestration: LangGraph when available, a minimal built-in runner otherwise.

The pipeline is defined once with `add_node / add_edge / add_conditional_edges`.
If `langgraph` imports, it compiles to a real LangGraph StateGraph. If not (not
installed, or blocked by the OS), the same definition runs on `MiniGraph`, which
implements just the subset used here: nodes return partial state updates, which
are merged into the state, and edges pick the next node.
"""
from __future__ import annotations

from typing import Any, Callable

END = "__end__"

try:  # pragma: no cover - depends on the environment
    from langgraph.graph import END as LG_END
    from langgraph.graph import START as LG_START
    from langgraph.graph import StateGraph

    LANGGRAPH_AVAILABLE = True
    LANGGRAPH_IMPORT_ERROR = ""
except Exception as exc:  # ImportError, or OSError when a DLL is blocked
    LANGGRAPH_AVAILABLE = False
    LANGGRAPH_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


class GraphBuilder:
    def __init__(self, state_schema: type, prefer_langgraph: bool = True) -> None:
        self.state_schema = state_schema
        self.use_langgraph = prefer_langgraph and LANGGRAPH_AVAILABLE
        self.nodes: dict[str, Callable[[dict], dict]] = {}
        self.edges: dict[str, str] = {}
        self.conditional: dict[str, tuple[Callable[[dict], str], dict[str, str]]] = {}
        self.entry: str | None = None

    @property
    def engine(self) -> str:
        return "langgraph" if self.use_langgraph else "builtin"

    def add_node(self, name: str, fn: Callable[[dict], dict]) -> None:
        self.nodes[name] = fn

    def set_entry(self, name: str) -> None:
        self.entry = name

    def add_edge(self, src: str, dst: str) -> None:
        self.edges[src] = dst

    def add_conditional_edges(self, src: str, router: Callable[[dict], str], mapping: dict[str, str]) -> None:
        self.conditional[src] = (router, mapping)

    def compile(self):
        if self.use_langgraph:
            g = StateGraph(self.state_schema)
            for name, fn in self.nodes.items():
                g.add_node(name, fn)
            g.add_edge(LG_START, self.entry)
            conv = lambda d: LG_END if d == END else d  # noqa: E731
            for src, dst in self.edges.items():
                g.add_edge(src, conv(dst))
            for src, (router, mapping) in self.conditional.items():
                g.add_conditional_edges(src, router, {k: conv(v) for k, v in mapping.items()})
            return _LangGraphRunner(g.compile())
        return MiniGraph(self.nodes, self.edges, self.conditional, self.entry)


class _LangGraphRunner:
    def __init__(self, compiled: Any) -> None:
        self.compiled = compiled

    def invoke(self, state: dict, max_steps: int = 50) -> dict:
        return self.compiled.invoke(state, {"recursion_limit": max_steps})


class MiniGraph:
    def __init__(self, nodes, edges, conditional, entry) -> None:
        self.nodes, self.edges, self.conditional, self.entry = nodes, edges, conditional, entry

    def invoke(self, state: dict, max_steps: int = 50) -> dict:
        state = dict(state)
        current = self.entry
        for _ in range(max_steps):
            if current == END:
                return state
            state.update(self.nodes[current](state) or {})
            if current in self.conditional:
                router, mapping = self.conditional[current]
                current = mapping[router(state)]
            else:
                current = self.edges.get(current, END)
        raise RuntimeError(f"Graph did not finish within {max_steps} steps.")
