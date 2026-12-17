"""Vision, geometry, and policy helpers for auto food sharing (`自动分享食物`).

Registration-free module shared by `action/food_share.py` and offline tests. All coordinates
operate on normalized 1280x720 frames returned by `Runtime.capture()`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SharePromptState = Literal["ready", "offering", "none"]
FoodShareRole = Literal["giver", "receiver"]

# Bottom-center interaction prompt `T 分享` / `T 退出分享`.
BOTTOM_PROMPT_ROI: tuple[int, int, int, int] = (560, 670, 190, 50)
# Incoming gift option row on the right (`F ... / 收下`), excluding the player-name row below.
ACCEPT_PROMPT_ROI: tuple[int, int, int, int] = (840, 405, 250, 75)

EXIT_SHARE_KEYWORD = "退出分享"
SHARE_KEYWORD = "分享"
ACCEPT_KEYWORD = "收下"


@dataclass(frozen=True)
class FoodSharePolicy:
    """Resolved user configuration for the auto food sharing loop."""

    role: FoodShareRole = "giver"
    max_cycles: int = 0  # 0 = infinite loop


def normalize_role(raw: object) -> FoodShareRole:
    text = str(raw or "giver").strip().lower()
    if text in ("receiver", "receive", "accept", "accept_only", "接收方", "接收"):
        return "receiver"
    return "giver"


def normalize_max_cycles(raw: object) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, (int, float)):
        return max(0, min(9999, int(raw)))
    text = str(raw or "").strip().lower()
    if text in ("", "0", "infinite", "inf", "unlimited", "forever", "∞"):
        return 0
    try:
        return max(0, min(9999, int(text)))
    except ValueError:
        return 0


def parse_food_share_policy(params: dict[str, object]) -> FoodSharePolicy:
    """Parse `FoodSharePolicy` from `custom_action_param` with safe defaults."""
    return FoodSharePolicy(
        role=normalize_role(params.get("role", "giver")),
        max_cycles=normalize_max_cycles(params.get("max_cycles", 0)),
    )


def classify_share_prompt(text: str) -> SharePromptState:
    """Classify the bottom prompt OCR text into `ready`, `offering`, or `none`."""
    compact = "".join(text.split())
    if EXIT_SHARE_KEYWORD in compact:
        return "offering"
    if SHARE_KEYWORD in compact:
        return "ready"
    return "none"


def is_accept_prompt_text(text: str) -> bool:
    """Return True when OCR text contains the incoming-gift `收下` option."""
    compact = "".join(text.split())
    return ACCEPT_KEYWORD in compact
