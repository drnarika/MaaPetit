"""Offline unit tests for auto food sharing vision, policy, and action runner."""
from __future__ import annotations

import numpy as np

from maapetit.agent import food_share_vision as fsv
from maapetit.agent.action import food_share as fs


class _FakeHit:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeRuntime:
    def __init__(self, *, prompt: str = "ready", incoming: bool = False) -> None:
        self.prompt = prompt
        self.incoming = incoming
        self.accept_polls = 0
        self.pressed: list[str] = []
        self.logs: list[str] = []
        self.stopped = False

    def capture(self) -> np.ndarray:
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def ocr(self, *, roi: tuple[int, int, int, int], frame: np.ndarray) -> list[_FakeHit]:
        if roi == fsv.BOTTOM_PROMPT_ROI:
            if self.prompt == "ready":
                return [_FakeHit("T 分享")]
            if self.prompt == "offering":
                return [_FakeHit("T"), _FakeHit("退出分享")]
            return []
        if roi == fsv.ACCEPT_PROMPT_ROI:
            return [_FakeHit("收下")] if self.incoming else []
        return []

    def press_key(self, target: str, *, post_delay: float = 0.0) -> bool:
        self.pressed.append(target)
        if target == "T":
            if self.prompt == "ready":
                self.prompt = "offering"
            elif self.prompt == "offering":
                self.prompt = "ready"
        elif target == "interact" and self.incoming:
            self.incoming = False
        return True

    def log(self, text: str, **kwargs: object) -> None:
        self.logs.append(text)

    def sleep(self, seconds: float) -> None:
        return None


class _GiverRuntime(_FakeRuntime):
    """Simulates the receiver accepting our offer a few polls after `T 退出分享` appears."""

    def sleep(self, seconds: float) -> None:
        if self.prompt == "offering":
            self.accept_polls += 1
            if self.accept_polls >= 2:
                self.prompt = "ready"


class _ReceiverRuntime(_FakeRuntime):
    """Simulates the giver offering a new meal a few polls after each `F` accept."""

    def __init__(self, offers: int) -> None:
        super().__init__(prompt="ready", incoming=False)
        self.remaining_offers = offers
        self.wait_polls = 0

    def press_key(self, target: str, *, post_delay: float = 0.0) -> bool:
        ok = super().press_key(target, post_delay=post_delay)
        if target == "interact":
            self.incoming = False
            self.wait_polls = 0
            if self.remaining_offers > 0:
                self.remaining_offers -= 1
        return ok

    def sleep(self, seconds: float) -> None:
        if self.incoming:
            return
        if self.remaining_offers > 0 and self.prompt == "ready":
            self.wait_polls += 1
            if self.wait_polls >= 2:
                self.incoming = True
                self.wait_polls = 0


def test_policy_parsing_defaults_and_overrides() -> None:
    default = fsv.parse_food_share_policy({})
    assert default.role == "giver"
    assert default.max_cycles == 0

    receiver = fsv.parse_food_share_policy({"role": "receiver", "max_cycles": "50"})
    assert receiver.role == "receiver"
    assert receiver.max_cycles == 50

    assert fsv.parse_food_share_policy({"role": "接收方"}).role == "receiver"
    assert fsv.parse_food_share_policy({"max_cycles": "infinite"}).max_cycles == 0
    assert fsv.parse_food_share_policy({"max_cycles": "bogus"}).max_cycles == 0
    assert fsv.parse_food_share_policy({"max_cycles": 99999}).max_cycles == 9999


def test_share_prompt_classification() -> None:
    assert fsv.classify_share_prompt("T 分享") == "ready"
    assert fsv.classify_share_prompt("T退出分享") == "offering"
    assert fsv.classify_share_prompt("退出分享") == "offering"
    assert fsv.classify_share_prompt("") == "none"
    assert fsv.is_accept_prompt_text("收下") is True
    assert fsv.is_accept_prompt_text("F 收下") is True
    assert fsv.is_accept_prompt_text("T 分享") is False


def test_giver_offers_repeatedly_until_cycle_limit() -> None:
    rt = _GiverRuntime(prompt="ready", incoming=False)
    policy = fsv.FoodSharePolicy(role="giver", max_cycles=3)

    result = fs.run_food_share(rt, policy)  # type: ignore[arg-type]

    assert result.succeeded is True
    assert result.role == "giver"
    assert result.offered == 3
    assert result.accepted == 0
    assert result.cycles == 3
    assert "循环上限" in result.stop_reason
    assert rt.pressed == ["T", "T", "T"]
    assert any("对方已收下" in line for line in rt.logs)


def test_giver_never_presses_t_while_incoming_gift_is_pending() -> None:
    rt = _FakeRuntime(prompt="ready", incoming=True)
    rt.stopped = True  # don't loop for the idle timeout

    # Simulate one loop iteration where incoming blocks offering, then stop.
    calls = {"n": 0}
    orig_capture = rt.capture

    def capture() -> np.ndarray:
        calls["n"] += 1
        if calls["n"] >= 2:
            rt.stopped = True
        return orig_capture()

    rt.capture = capture  # type: ignore[method-assign]
    fs.run_food_share(rt, fsv.FoodSharePolicy(role="giver"))  # type: ignore[arg-type]
    assert rt.pressed == []


def test_receiver_only_accepts_and_never_presses_t() -> None:
    rt = _ReceiverRuntime(offers=3)
    policy = fsv.FoodSharePolicy(role="receiver", max_cycles=3)

    result = fs.run_food_share(rt, policy)  # type: ignore[arg-type]

    assert result.succeeded is True
    assert result.role == "receiver"
    assert result.accepted == 3
    assert result.offered == 0
    assert result.cycles == 3
    assert "循环上限" in result.stop_reason
    assert rt.pressed == ["interact", "interact", "interact"]
    assert "T" not in rt.pressed


def test_receiver_ignores_ready_share_prompt_when_no_incoming() -> None:
    rt = _FakeRuntime(prompt="ready", incoming=False)
    calls = {"n": 0}
    orig_capture = rt.capture

    def capture() -> np.ndarray:
        calls["n"] += 1
        if calls["n"] >= 3:
            rt.stopped = True
        return orig_capture()

    rt.capture = capture  # type: ignore[method-assign]
    result = fs.run_food_share(rt, fsv.FoodSharePolicy(role="receiver"))  # type: ignore[arg-type]
    assert result.succeeded is False
    assert rt.pressed == []
