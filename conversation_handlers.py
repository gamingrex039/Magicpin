"""
Optional multi-turn handler module per challenge-brief.md §7.4.

Exposes `ConversationState` and `respond(state, merchant_message)` so the
judge can invoke multi-turn handling directly in Python as well as via HTTP.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Optional

from composer import generate_reply_async


@dataclass
class ConversationState:
    conversation_id: str
    merchant: dict[str, Any] = field(default_factory=dict)
    category: dict[str, Any] = field(default_factory=dict)
    trigger: Optional[dict[str, Any]] = None
    customer: Optional[dict[str, Any]] = None
    turns: list[dict[str, str]] = field(default_factory=list)
    auto_reply_count: int = 0
    turn_number: int = 1


def respond(state: ConversationState, merchant_message: str) -> dict[str, Any]:
    """Given the conversation so far + the merchant's latest message, produce the reply."""
    state.turn_number += 1
    state.turns.append({"from": "merchant", "msg": merchant_message})
    conv_dict = {
        "turns": state.turns,
        "auto_reply_count": state.auto_reply_count,
    }
    res = asyncio.run(
        generate_reply_async(
            conversation_state=conv_dict,
            merchant=state.merchant,
            category=state.category,
            trigger=state.trigger,
            customer=state.customer,
            from_role="merchant",
            latest_message=merchant_message,
            turn_number=state.turn_number,
        )
    )
    state.auto_reply_count = conv_dict.get("auto_reply_count", state.auto_reply_count)
    if res.get("action") == "send":
        state.turns.append({"from": "bot", "msg": res.get("body", "")})
    return res
