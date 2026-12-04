"""Verification suite for Exercise 12.4.2."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_02_mcp_server_client import MiniMCPClient, MiniMCPServer


def test_mcp_server_and_client() -> None:
    srv = MiniMCPServer()
    srv.register_tool(
        "add_numbers",
        "Add two integers",
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        lambda args: {"sum": args["a"] + args["b"]},
    )

    client = MiniMCPClient(srv)
    tools = client.list_tools()
    assert len(tools) == 1 and tools[0]["name"] == "add_numbers"

    out = client.call_tool("add_numbers", {"a": 17, "b": 25})
    assert out == {"sum": 42}

    try:
        client.call_tool("missing_tool", {})
        raise AssertionError("Expected RuntimeError for unknown tool")
    except RuntimeError:
        pass
    print("[PASS] MiniMCPServer & MiniMCPClient")


if __name__ == "__main__":
    test_mcp_server_and_client()
    print("\nAll Exercise 12.4.2 checks passed!")
