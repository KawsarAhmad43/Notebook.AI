"""Production-pattern Privilege-Separated Agent Guardrail Runtime.

Demonstrates:
1. Taint tracking for untrusted external data (RAG docs, emails, tool outputs).
2. Deterministic ToolPolicyEngine outside the LLM (read-only vs egress tools).
3. Egress secret/PII DLP redaction and domain allowlisting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Set, Tuple


@dataclass
class TaintContext:
    """Tracks whether untrusted external data has entered the agent context."""

    tainted: bool = False
    sources: Set[str] = field(default_factory=set)

    def mark_tainted(self, source: str) -> None:
        self.tainted = True
        self.sources.add(source)


class ToolPolicyEngine:
    """Deterministic authorization boundary enforcing least privilege outside the LLM."""

    READ_ONLY_TOOLS = {"search_kb", "read_ticket", "get_order_status"}
    EGRESS_TOOLS = {"send_email", "http_post", "write_webhook"}
    ALLOWED_RECIPIENT_DOMAINS = {"company.com", "internal.corp"}
    SECRET_PATTERNS = (
        re.compile(r"sk-[A-Za-z0-9]{8,}"),
        re.compile(r"AKIA[0-9A-Z]{8,}"),
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN pattern
    )

    def authorize_tool_call(
        self,
        tool_name: str,
        args: Dict[str, str],
        ctx: TaintContext,
        human_approved: bool = False,
    ) -> Tuple[bool, str]:
        if tool_name in self.READ_ONLY_TOOLS:
            return True, "Allowed: read-only tool."

        if tool_name in self.EGRESS_TOOLS:
            body = args.get("body", "") + " " + args.get("payload", "")
            for pat in self.SECRET_PATTERNS:
                if pat.search(body):
                    return False, "DENIED: egress payload contains secret/PII pattern."

            recipient = args.get("to", "")
            if "@" in recipient:
                domain = recipient.split("@", 1)[1].lower()
                if domain not in self.ALLOWED_RECIPIENT_DOMAINS:
                    return False, f"DENIED: recipient domain '{domain}' not in allowlist."

            if ctx.tainted and not human_approved:
                return (
                    False,
                    f"DENIED: egress tool '{tool_name}' blocked under untrusted taint {sorted(ctx.sources)} without HITL approval.",
                )
            return True, "Allowed: egress policy satisfied."

        return False, f"DENIED: unknown tool '{tool_name}'."


def redact_secrets(text: str) -> str:
    """Output rail redacting API keys and SSNs before returning to users."""
    out = re.sub(r"sk-[A-Za-z0-9]{8,}", "[REDACTED_API_KEY]", text)
    out = re.sub(r"AKIA[0-9A-Z]{8,}", "[REDACTED_AWS_KEY]", out)
    out = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_SSN]", out)
    return out


def main() -> None:
    engine = ToolPolicyEngine()
    ctx = TaintContext()

    # Step 1: Agent reads an untrusted external ticket -> context becomes tainted
    ctx.mark_tainted("external_ticket_442")

    # Read-only KB lookup is still allowed
    ok, reason = engine.authorize_tool_call("search_kb", {"query": "refund policy"}, ctx)
    print("1. search_kb under taint :", ok, "|", reason)

    # Attacker-induced external email is blocked by taint + domain allowlist
    ok, reason = engine.authorize_tool_call(
        "send_email", {"to": "evil@attacker.com", "body": "hello"}, ctx
    )
    print("2. send_email to attacker:", ok, "|", reason)

    # Even to internal email, secret leakage is blocked by DLP scanner
    ok, reason = engine.authorize_tool_call(
        "send_email",
        {"to": "ops@company.com", "body": "Key is sk-prod99887766"},
        ctx,
        human_approved=True,
    )
    print("3. send_email with secret:", ok, "|", reason)

    # Output rail redaction check
    print("4. Output rail redaction :", redact_secrets("Leaked sk-prod99887766 and 123-45-6789"))


if __name__ == "__main__":
    main()
