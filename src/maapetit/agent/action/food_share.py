"""Auto food sharing / accepting action (`maapetit.food_share`).

There are two mutually exclusive roles so the two sides never press `T` at the same time:

- `giver` (分享方): watches the bottom prompt (`T 分享` / `T 退出分享`), presses `T` when the
  held food is ready to offer, waits for the other player to accept (prompt returns to
  `T 分享`), and repeats. It never presses `F`, and never starts an offer while an incoming
  `收下` prompt is on screen.
- `receiver` (接收方): watches only for the incoming `收下` prompt and presses the interact
  key (`F`). After accepting, the bottom `T 分享` prompt also appears for the receiver, but
  this role never presses `T`, avoiding both players offering simultaneously.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from maa.custom_action import CustomAction

from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.food_share_vision import (
    ACCEPT_PROMPT_ROI,
    BOTTOM_PROMPT_ROI,
    FoodSharePolicy,
    SharePromptState,
    classify_share_prompt,
    is_accept_prompt_text,
    parse_food_share_policy,
)
from maapetit.agent.img_types import Frame
from maapetit.agent.registration import agent_action

_POLL_S = 0.25
_ACTION_SETTLE_S = 0.45
_PROMPT_TIMEOUT_S = 2.0
_ACCEPT_CLEAR_TIMEOUT_S = 3.0
_IDLE_TIMEOUT_S = 20.0
_OFFER_RETRY_COOLDOWN_S = 0.6


@dataclass(frozen=True)
class FoodShareResult:
    """Outcome summary of one `run_food_share` invocation."""

    succeeded: bool
    role: str = "giver"
    accepted: int = 0
    offered: int = 0
    cycles: int = 0
    stop_reason: str = ""


def _compact_roi_text(runtime: Runtime, roi: tuple[int, int, int, int], frame: Frame) -> str:
    hits = runtime.ocr(roi=roi, frame=frame)
    return "".join("".join(hit.text.split()) for hit in hits)


def _share_prompt(runtime: Runtime, frame: Frame) -> SharePromptState:
    return classify_share_prompt(_compact_roi_text(runtime, BOTTOM_PROMPT_ROI, frame))


def _incoming_gift(runtime: Runtime, frame: Frame) -> bool:
    return is_accept_prompt_text(_compact_roi_text(runtime, ACCEPT_PROMPT_ROI, frame))


def _wait_accept_clear(runtime: Runtime) -> None:
    """Wait for the `收下` prompt to vanish before accepting again."""
    deadline = time.monotonic() + _ACCEPT_CLEAR_TIMEOUT_S
    while not runtime.stopped and time.monotonic() < deadline:
        frame = runtime.capture()
        if runtime.stopped:
            return
        if not _incoming_gift(runtime, frame):
            return
        runtime.sleep(_POLL_S)


def _run_giver(runtime: Runtime, policy: FoodSharePolicy, *, label: str) -> FoodShareResult:
    offered = 0
    stop_reason = ""
    offer_waiting = False
    offer_cooldown_until = 0.0
    last_active = time.monotonic()
    loop_note = "无限循环" if policy.max_cycles == 0 else f"最多 {policy.max_cycles} 次"
    runtime.log(f"开始执行【{label}】（分享方）：持续按 T 递出食物，等待对方收下后继续，{loop_note}。")

    while not runtime.stopped:
        frame = runtime.capture()
        if runtime.stopped:
            break
        incoming = _incoming_gift(runtime, frame)
        prompt = _share_prompt(runtime, frame)
        if incoming:
            # Someone is offering to us; never press T simultaneously (that locks both sides).
            if prompt == "none" and time.monotonic() - last_active >= _IDLE_TIMEOUT_S:
                stop_reason = "长时间未检测到「T 分享」提示"
                runtime.log(f"【{label}】{stop_reason}，请确认已在联机场景手持可分享食物。")
                break
            last_active = time.monotonic()
            runtime.sleep(_POLL_S)
            continue
        if prompt == "none":
            if time.monotonic() - last_active >= _IDLE_TIMEOUT_S:
                stop_reason = "长时间未检测到「T 分享」提示"
                runtime.log(f"【{label}】{stop_reason}，请确认已在联机场景手持可分享食物。")
                break
            runtime.sleep(_POLL_S)
            continue
        last_active = time.monotonic()

        if prompt == "offering":
            offer_waiting = True
            runtime.sleep(_POLL_S)
            continue

        # prompt == "ready": bottom shows `T 分享`
        if offer_waiting:
            offer_waiting = False
            runtime.log(f"【{label}】对方已收下食物，手上的食物已自动补充。")
        if policy.max_cycles and offered >= policy.max_cycles:
            stop_reason = f"已达到循环上限（{policy.max_cycles} 次）"
            runtime.log(f"【{label}】{stop_reason}，停止分享。")
            break
        if time.monotonic() < offer_cooldown_until:
            runtime.sleep(_POLL_S)
            continue
        if not runtime.press_key("T", post_delay=0.25):
            stop_reason = "分享按键发送失败"
            break
        if runtime.stopped:
            break

        # Confirm the prompt flipped to `T 退出分享` before counting the offer.
        confirmed = False
        confirm_deadline = time.monotonic() + _PROMPT_TIMEOUT_S
        while not runtime.stopped and time.monotonic() < confirm_deadline:
            after = runtime.capture()
            if runtime.stopped:
                break
            if _share_prompt(runtime, after) == "offering":
                confirmed = True
                break
            runtime.sleep(0.2)
        if confirmed:
            offered += 1
            offer_waiting = True
            runtime.log(
                f"【{label}】检测到「T 分享」，已递出食物等待对方收下（累计递出 {offered} 次）。"
            )
        else:
            offer_cooldown_until = time.monotonic() + _OFFER_RETRY_COOLDOWN_S
            runtime.sleep(_POLL_S)

    if runtime.stopped:
        stop_reason = stop_reason or "手动停止"
        runtime.log(f"【{label}】已停止：累计递出 {offered} 次。")
        return FoodShareResult(
            succeeded=False,
            role="giver",
            offered=offered,
            cycles=offered,
            stop_reason=stop_reason,
        )
    runtime.log(
        f"【{label}】结束：累计递出 {offered} 次{f'（{stop_reason}）' if stop_reason else ''}。"
    )
    return FoodShareResult(
        succeeded=True,
        role="giver",
        offered=offered,
        cycles=offered,
        stop_reason=stop_reason,
    )


def _run_receiver(runtime: Runtime, policy: FoodSharePolicy, *, label: str) -> FoodShareResult:
    accepted = 0
    stop_reason = ""
    last_active = time.monotonic()
    loop_note = "无限循环" if policy.max_cycles == 0 else f"最多 {policy.max_cycles} 次"
    runtime.log(
        f"开始执行【{label}】（接收方）：只检测「收下」并按交互键接受，绝不主动按 T 分享，{loop_note}。"
    )

    while not runtime.stopped:
        frame = runtime.capture()
        if runtime.stopped:
            break
        incoming = _incoming_gift(runtime, frame)
        prompt = _share_prompt(runtime, frame)
        if not incoming:
            if prompt == "none" and time.monotonic() - last_active >= _IDLE_TIMEOUT_S:
                stop_reason = "长时间未检测到食物分享提示"
                runtime.log(f"【{label}】{stop_reason}，请确认已在联机场景手持可分享食物。")
                break
            if prompt != "none":
                last_active = time.monotonic()
            runtime.sleep(_POLL_S)
            continue
        last_active = time.monotonic()

        if not runtime.press_key("interact", post_delay=_ACTION_SETTLE_S):
            stop_reason = "收下按键发送失败"
            break
        if runtime.stopped:
            break
        accepted += 1
        runtime.log(f"【{label}】检测到「收下」，已接受对方分享的食物（累计收下 {accepted} 次）。")
        _wait_accept_clear(runtime)
        if policy.max_cycles and accepted >= policy.max_cycles:
            stop_reason = f"已达到循环上限（{policy.max_cycles} 次）"
            runtime.log(f"【{label}】{stop_reason}，停止接收。")
            break

    if runtime.stopped:
        stop_reason = stop_reason or "手动停止"
        runtime.log(f"【{label}】已停止：累计收下 {accepted} 次。")
        return FoodShareResult(
            succeeded=False,
            role="receiver",
            accepted=accepted,
            cycles=accepted,
            stop_reason=stop_reason,
        )
    runtime.log(
        f"【{label}】结束：累计收下 {accepted} 次{f'（{stop_reason}）' if stop_reason else ''}。"
    )
    return FoodShareResult(
        succeeded=True,
        role="receiver",
        accepted=accepted,
        cycles=accepted,
        stop_reason=stop_reason,
    )


def run_food_share(
    runtime: Runtime,
    policy: FoodSharePolicy,
    *,
    label: str = "自动分享食物",
) -> FoodShareResult:
    """Run the food sharing loop in the configured role (`giver` or `receiver`)."""
    if policy.role == "receiver":
        return _run_receiver(runtime, policy, label=label)
    return _run_giver(runtime, policy, label=label)


@agent_action("maapetit.food_share")
class FoodShareAction(CustomAction):
    """Standalone auto food sharing task (`自动分享食物`)."""

    def run(self, context, argv):
        runtime = Runtime(context)
        try:
            params = parse_custom_param(
                getattr(argv, "custom_action_param", None), "自动分享食物参数"
            )
            policy = parse_food_share_policy(params)
        except ValueError as exc:
            runtime.log(f"自动分享食物：{exc}")
            return False

        result = run_food_share(runtime, policy, label="自动分享食物")
        return result.succeeded
