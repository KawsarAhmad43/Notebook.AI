"""
Exercise 12.4.2: Build a Working MCP Server & Client Agent

Complete the TODOs below to implement JSON-RPC 2.0 `tools/list` and `tools/call`
handling in `MiniMCPServer` and `MiniMCPClient`, then run `python exercises/verify_ex_02.py`.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List


class MiniMCPServer:
    def __init__(self) -> None:
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register_tool(
        self,
        name: str,
        description: str,
        schema: Dict[str, Any],
        handler: Callable[[Dict[str, Any]], Any],
    ) -> None:
        self._tools[name] = {"description": description, "inputSchema": schema, "handler": handler}

    def handle_request(self, raw_json: str) -> str:
        """
        TODO 1:
        Parse `raw_json` as JSON-RPC 2.0: {"jsonrpc": "2.0", "id": ..., "method": ..., "params": {...}}
        Support:
        - "tools/list": return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [...]}}
          where each tool entry has {"name", "description", "inputSchema"}.
        - "tools/call": look up params["name"], call handler(params.get("arguments", {})),
          and return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(out)}]}}.
          If tool name is unknown, return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "..."}}.
        - Any other method: return JSON-RPC error with code -32601.
        """
        # TODO: replace with your implementation
        raise NotImplementedError("Implement MiniMCPServer.handle_request")


class MiniMCPClient:
    def __init__(self, server: MiniMCPServer) -> None:
        self.server = server
        self._id = 1

    def list_tools(self) -> List[Dict[str, Any]]:
        """TODO 2: Send a `tools/list` JSON-RPC request and return the list of tools."""
        raise NotImplementedError("Implement MiniMCPClient.list_tools")

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        """TODO 3: Send a `tools/call` JSON-RPC request, raise RuntimeError on error, and return parsed output."""
        raise NotImplementedError("Implement MiniMCPClient.call_tool")
