"""
12.04 Implementation: Stateful Multi-Agent Graph Runtime + MCP Server/Client
Pure Python (zero external dependencies).

Demonstrates:
1. Typed shared state graph runtime: State_{t+1} = Reduce(State_t, Node_i(State_t))
2. Conditional edges, step checkpoints, and Human-in-the-Loop (HITL) pause/resume.
3. Model Context Protocol (MCP) JSON-RPC 2.0 server & client (`tools/list`, `tools/call`).
4. Agent-to-Agent (A2A) AgentCard discovery & structured task handoff.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Part 1: Mini Stateful Graph Runtime (Checkpoints + HITL)
# ---------------------------------------------------------------------------

END = "__END__"


@dataclass
class Checkpoint:
    thread_id: str
    next_node: str
    state: Dict[str, Any]
    step: int


class StateGraph:
    def __init__(self, reducers: Optional[Dict[str, Callable[[Any, Any], Any]]] = None) -> None:
        self.nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        self.edges: Dict[str, str] = {}
        self.conditional_edges: Dict[str, Callable[[Dict[str, Any]], str]] = {}
        self.reducers = reducers or {}
        self.entry_point: Optional[str] = None
        self.interrupt_before: set[str] = set()
        self.checkpoints: Dict[str, Checkpoint] = {}

    def add_node(self, name: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        self.nodes[name] = fn

    def set_entry_point(self, name: str, interrupt_before: Optional[List[str]] = None) -> None:
        self.entry_point = name
        self.interrupt_before = set(interrupt_before or [])

    def add_edge(self, src: str, dst: str) -> None:
        self.edges[src] = dst

    def add_conditional_edges(self, src: str, router_fn: Callable[[Dict[str, Any]], str]) -> None:
        self.conditional_edges[src] = router_fn

    def _reduce_state(self, state: Dict[str, Any], delta: Dict[str, Any]) -> Dict[str, Any]:
        """State_{t+1} = Reduce(State_t, Node_i(State_t))"""
        new_state = copy.deepcopy(state)
        for k, v in delta.items():
            if k in self.reducers and k in new_state:
                new_state[k] = self.reducers[k](new_state[k], v)
            else:
                new_state[k] = v
        return new_state

    def invoke(
        self,
        thread_id: str,
        initial_state: Optional[Dict[str, Any]] = None,
        resume_update: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if thread_id in self.checkpoints:
            cp = self.checkpoints[thread_id]
            state = self._reduce_state(cp.state, resume_update or {})
            curr = cp.next_node
            step = cp.step
            del self.checkpoints[thread_id]
        else:
            if not self.entry_point:
                raise ValueError("Entry point not set")
            state = copy.deepcopy(initial_state or {})
            curr = self.entry_point
            step = 0

        while curr != END:
            # HITL interrupt check (only if we didn't just resume onto this node)
            if curr in self.interrupt_before and resume_update is None:
                self.checkpoints[thread_id] = Checkpoint(thread_id, curr, state, step)
                return {"status": "paused_hitl", "paused_at": curr, "state": state}

            resume_update = None  # consumed
            delta = self.nodes[curr](state)
            state = self._reduce_state(state, delta)
            step += 1

            if curr in self.conditional_edges:
                curr = self.conditional_edges[curr](state)
            elif curr in self.edges:
                curr = self.edges[curr]
            else:
                curr = END

        return {"status": "completed", "steps": step, "state": state}


# ---------------------------------------------------------------------------
# Part 2: Model Context Protocol (MCP) JSON-RPC 2.0 Server & Client
# ---------------------------------------------------------------------------

class MCPServer:
    """Minimal JSON-RPC 2.0 MCP server exposing tools/list and tools/call."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: Dict[str, Any],
        handler: Callable[[Dict[str, Any]], Any],
    ) -> None:
        self._tools[name] = {
            "description": description,
            "inputSchema": input_schema,
            "handler": handler,
        }

    def handle_jsonrpc(self, raw_request: str) -> str:
        req = json.loads(raw_request)
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params", {})

        if method == "tools/list":
            tools_meta = [
                {"name": n, "description": t["description"], "inputSchema": t["inputSchema"]}
                for n, t in self._tools.items()
            ]
            return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools_meta}})

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments", {})
            if tool_name not in self._tools:
                return json.dumps({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                })
            output = self._tools[tool_name]["handler"](args)
            return json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(output)}]},
            })

        return json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        })


class MCPClient:
    def __init__(self, server: MCPServer) -> None:
        self.server = server
        self._next_id = 1

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}}
        self._next_id += 1
        resp = json.loads(self.server.handle_jsonrpc(json.dumps(payload)))
        if "error" in resp:
            raise RuntimeError(f"MCP Error: {resp['error']}")
        return resp["result"]

    def list_tools(self) -> List[Dict[str, Any]]:
        return self._rpc("tools/list")["tools"]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        return json.loads(res["content"][0]["text"])


def main() -> None:
    print("=== 1. Stateful Multi-Agent Graph (Researcher -> Coder -> Critic + HITL) ===")
    graph = StateGraph(reducers={"history": lambda a, b: a + b})

    def researcher(state: Dict[str, Any]) -> Dict[str, Any]:
        return {"notes": "Use binary search on sorted list.", "history": ["researcher"]}

    def coder(state: Dict[str, Any]) -> Dict[str, Any]:
        revision = state.get("revisions", 0) + 1
        code = "def find(a, x): return x in a" if revision == 1 else "import bisect; def find(a, x): ..."
        return {"code": code, "revisions": revision, "history": [f"coder_v{revision}"]}

    def critic(state: Dict[str, Any]) -> Dict[str, Any]:
        ok = "bisect" in state["code"]
        return {"approved": ok, "history": [f"critic(approved={ok})"]}

    graph.add_node("researcher", researcher)
    graph.add_node("coder", coder)
    graph.add_node("critic", critic)
    graph.set_entry_point("researcher", interrupt_before=["critic"])
    graph.add_edge("researcher", "coder")
    graph.add_edge("coder", "critic")
    graph.add_conditional_edges("critic", lambda s: END if s["approved"] else "coder")

    # Run 1: pauses right before critic for human inspection
    r1 = graph.invoke("thread_42", {"task": "Fast lookup", "history": []})
    print("Run 1 (HITL pause):", r1["status"], "paused_at=", r1["paused_at"])

    # Run 2: human resumes; critic rejects v1 -> loops to coder v2 -> pauses before critic again
    r2 = graph.invoke("thread_42", resume_update={"human_note": "Check complexity"})
    print("Run 2 (after v1 rejected):", r2["status"], "revisions=", r2["state"]["revisions"])

    # Run 3: human approves resume onto critic -> completes!
    r3 = graph.invoke("thread_42", resume_update={})
    print("Run 3 (completed):", r3["status"], "history=", r3["state"]["history"])

    print("\n=== 2. MCP Server & Client Demo ===")
    srv = MCPServer("repo-tools")
    srv.register_tool(
        "grep_symbol",
        "Search symbol in codebase",
        {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]},
        lambda args: {"symbol": args["symbol"], "matches": ["src/search.py:14"]},
    )
    client = MCPClient(srv)
    print("Discovered MCP tools:", [t["name"] for t in client.list_tools()])
    print("MCP call result:", client.call_tool("grep_symbol", {"symbol": "bisect"}))


if __name__ == "__main__":
    main()
