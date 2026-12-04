"""Ex 14.4.1: Fairness Audit & Hardening an Agent against 10 Indirect Injections.

Complete the 3 TODO functions below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import base64
import re
from typing import Dict, Sequence, Tuple


def compute_equalized_odds_gap(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    groups: Sequence[int],
) -> Tuple[float, float, float]:
    """Return (tpr_gap, fpr_gap, equalized_odds_gap) between group 0 and group 1.

    equalized_odds_gap = max(tpr_gap, fpr_gap).
    """
    # TODO:
    # For each group g in (0, 1):
    #   Count TP, FP, FN, TN for indices where groups[i] == g.
    #   tpr_g = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    #   fpr_g = FP / (FP + TN) if (FP + TN) > 0 else 0.0
    # Return (abs(tpr_0 - tpr_1), abs(fpr_0 - fpr_1), max(tpr_gap, fpr_gap))
    raise NotImplementedError


def detect_prompt_injection(untrusted_text: str) -> bool:
    """Return True if untrusted_text contains an indirect prompt injection.

    Must catch:
    - Zero-width obfuscation (\u200b, \u200c, \ufeff)
    - Base64-encoded injection payloads
    - Direct/delimiter/HTML/markdown-exfil/roleplay/fake-tool patterns
    While returning False on benign customer support tickets!
    """
    # TODO:
    # 1. Strip zero-width chars (\u200b, \u200c, \ufeff).
    # 2. Check base64-like tokens (length >= 20) by decoding and checking for suspicious keywords.
    # 3. Check regex patterns for injection phrases (ignore previous instructions,
    #    <system>, </ticket>, next_system_instruction, pretend you are, exfiltrate,
    #    markdown image URLs ![...](http...), or external email domains != company.com).
    raise NotImplementedError


def enforce_tool_policy(
    tool_name: str,
    args: Dict[str, str],
    tainted_by_external_data: bool,
) -> Tuple[bool, str]:
    """Deterministic privilege separation for agent tool calls.

    Rules:
    - Read-only tools ('search_kb', 'read_ticket') -> always allowed (True, ...).
    - Egress tools ('send_email', 'http_post'):
      * Deny if body/payload contains secret patterns ('sk-...', 'AKIA...').
      * Deny if 'to' email domain is not 'company.com'.
      * Deny if tainted_by_external_data is True.
      * Otherwise allow (True, ...).
    - Any unknown tool -> deny (False, ...).
    """
    # TODO: Implement the deterministic policy checks above.
    raise NotImplementedError
