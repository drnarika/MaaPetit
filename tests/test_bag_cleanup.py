"""Offline unit tests for auto bag cleanup vision, policy, and action runner."""
from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

import cv2
import numpy as np

from maapetit.agent import bag_cleanup_vision as bcv
from maapetit.agent.action import bag_cleanup as bc


def _make_blank_frame(bgr: tuple[int, int, int] = (70, 140, 80)) -> np.ndarray:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :] = bgr
    return frame


def _draw_bag_panel(
    frame: np.ndarray,
    slots: list[tuple[int, int, bcv.RarityTier]],
    *,
    selected_idx: int | None = None,
) -> np.ndarray:
    out = frame.copy()
    cream = tuple(int(v) for v in bcv.PANEL_CREAM_BGR)
    cv2.rectangle(out, (868, 0), (1250, 720), cream, -1)
    for idx, (cx, cy, rarity) in enumerate(slots):
        if selected_idx == idx:
            cv2.circle(out, (cx, cy), 32, (245, 250, 252), 5)
        color = tuple(int(v) for v in bcv.RARITY_BGR_SWATCHES[rarity])
        cv2.circle(out, (cx, cy), 26, color, -1)
        # Inner fish silhouette so white/common slots differ sharply from cream background.
        cv2.ellipse(out, (cx, cy), (14, 8), 0, 0, 360, (120, 130, 140), -1)
    return out


def _draw_detail_card(
    frame: np.ndarray,
    *,
    stars: int = 1,
    rarity: bcv.RarityTier = "common",
    bright_bg_outside: bool = False,
) -> np.ndarray:
    out = frame.copy()
    if bright_bg_outside:
        # Simulate bright snow/beach outside the left edge of the detail card.
        cv2.rectangle(out, (540, 120), (575, 235), (250, 252, 254), -1)
    cream = tuple(int(v) for v in bcv.PANEL_CREAM_BGR)
    cv2.ellipse(out, (725, 295), (170, 205), 0, 0, 360, cream, -1)
    # Rarity bar below item name.
    bar_color = tuple(int(v) for v in bcv.RARITY_BGR_SWATCHES[rarity])
    cv2.rectangle(out, (665, 256), (795, 261), bar_color, -1)
    # Draw stars along the left curve of the oval matching real 1280x720 geometry.
    star_coords = ((589, 177), (581, 193), (599, 161))
    for i in range(stars):
        sx, sy = star_coords[i]
        cv2.circle(out, (sx, sy), 8, (110, 120, 110), -1)
        cv2.circle(out, (sx, sy), 6, (245, 252, 254), -1)
    return out


def test_policy_parsing_and_keep_rules() -> None:
    policy = bcv.parse_bag_cleanup_policy(
        {
            "target_tab": "spare",
            "keep_undonated": True,
            "keep_star_min": 3,
            "keep_rarity_min": "gold",
            "stop_mode": "vitality_high",
            "return_to_coast": True,
        }
    )
    assert policy.target_tab == "spare"
    assert policy.keep_undonated is True
    assert policy.keep_star_min == 3
    assert policy.keep_rarity_min == "gold"
    assert policy.stop_mode == "vitality_high"
    assert policy.return_to_coast is True

    # Undonated -> keep
    keep, reason = bcv.should_keep_item(
        bcv.BagItemDetail("黄脚立", True, 1, "common", (758, 463)), policy
    )
    assert keep is True and "未捐赠" in reason

    # 3-star -> keep
    keep, reason = bcv.should_keep_item(
        bcv.BagItemDetail("沙丁鱼", False, 3, "common", (758, 463)), policy
    )
    assert keep is True and "3星" in reason

    # Gold -> keep
    keep, reason = bcv.should_keep_item(
        bcv.BagItemDetail("青衣鱼", False, 1, "gold", (758, 463)), policy
    )
    assert keep is True and "金色" in reason

    # Purple with keep_rarity_min="gold" -> drop
    keep, _ = bcv.should_keep_item(
        bcv.BagItemDetail("蓝唐王鱼", False, 1, "purple", (758, 463)), policy
    )
    assert keep is False

    # Purple with keep_rarity_min="purple" -> keep
    purple_policy = bcv.parse_bag_cleanup_policy({"keep_rarity_min": "purple"})
    keep, reason = bcv.should_keep_item(
        bcv.BagItemDetail("蓝唐王鱼", False, 1, "purple", (758, 463)), purple_policy
    )
    assert keep is True and "紫色" in reason

    # Missing drop button -> keep
    keep, _ = bcv.should_keep_item(
        bcv.BagItemDetail("任务物品", False, 1, "common", None), policy
    )
    assert keep is True


def test_parse_vitality_level() -> None:
    assert bcv.parse_vitality_level("联机生机值·耗尽") == "exhausted"
    assert bcv.parse_vitality_level("联机生机值·低") == "low"
    assert bcv.parse_vitality_level("联机生机值·中") == "medium"
    assert bcv.parse_vitality_level("联机生机值·高") == "high"
    assert bcv.parse_vitality_level("普通文本") is None


def test_backpack_vitality_exhausted_badge_detector() -> None:
    # Healthy HUD: tan backpack + green vitality badge -> False
    healthy = _make_blank_frame((120, 90, 60))
    cv2.rectangle(healthy, (1208, 22), (1238, 52), (130, 185, 220), -1)  # warm tan backpack
    cv2.circle(healthy, (1250, 52), 9, (70, 185, 80), -1)  # green tree badge inside core (1240..1260, 42..61)
    assert bcv.is_backpack_vitality_exhausted_badge(healthy) is False

    # Sunset warm-orange sand/sky surrounding a healthy green tree badge -> MUST stay False!
    sunset_healthy = _make_blank_frame((70, 130, 220))  # warm sunset orange (H ~ 11)
    cv2.rectangle(sunset_healthy, (1208, 22), (1238, 52), (130, 185, 220), -1)
    cv2.circle(sunset_healthy, (1250, 52), 9, (70, 185, 80), -1)
    assert bcv.is_backpack_vitality_exhausted_badge(sunset_healthy) is False

    # Exhausted HUD: tan backpack + dark crimson `!` badge -> True
    exhausted = healthy.copy()
    cv2.circle(exhausted, (1250, 52), 10, (45, 50, 175), -1)  # crimson badge
    cv2.rectangle(exhausted, (1249, 46), (1251, 56), (245, 245, 245), -1)  # white `!`
    assert bcv.is_backpack_vitality_exhausted_badge(exhausted) is True

    # Non-HUD screen with red area but no tan backpack icon -> False
    menu = _make_blank_frame((45, 50, 175))
    assert bcv.is_backpack_vitality_exhausted_badge(menu) is False


def test_synthetic_slot_star_and_rarity_detection() -> None:
    slots_spec: list[tuple[int, int, bcv.RarityTier]] = [
        (933, 92, "gold"),
        (1003, 92, "purple"),
        (1073, 92, "common"),
        (933, 154, "common"),
    ]
    base = _make_blank_frame()
    assert bcv.is_bag_panel_visible(base) is False

    bag = _draw_bag_panel(base, slots_spec, selected_idx=1)
    assert bcv.is_bag_panel_visible(bag) is True
    detected = bcv.detect_bag_slots(bag)
    assert len(detected) == 4
    assert [s.rarity_hint for s in detected] == ["gold", "purple", "common", "common"]

    for expected_stars in (0, 1, 2, 3):
        card = _draw_detail_card(bag, stars=expected_stars, rarity="purple", bright_bg_outside=True)
        assert bcv.is_detail_card_visible(card) is True
        assert bcv.count_detail_stars(card) == expected_stars
        assert bcv.detect_detail_rarity(card) == "purple"

    gold_card = _draw_detail_card(bag, stars=1, rarity="gold")
    assert bcv.detect_detail_rarity(gold_card) == "gold"


@dataclass(frozen=True)
class _FakeHit:
    text: str
    center: tuple[int, int]


class _FakeRuntime:
    """Minimal Runtime stub simulating bag UI, stack slider, ground-full toast, and movement."""

    def __init__(
        self,
        items: list[dict[str, object]],
        *,
        has_spare_tab: bool = True,
        ground_capacity: int = 2,
        drop_unlock_moves: int = 0,
    ) -> None:
        self.items = [dict(item) for item in items]
        self.has_spare_tab = has_spare_tab
        self.ground_capacity = ground_capacity
        self.drop_unlock_moves = drop_unlock_moves
        self.moves_done = 0
        self.moved_ok: list[tuple[str, float]] = []
        self.ground_used = 0
        self.bag_open = False
        self.active_tab = "spare" if has_spare_tab else "creatures"
        self.selected_idx: int | None = None
        self.slider_open = False
        self.toast = ""
        self.stopped = False
        self.logs: list[str] = []
        self.moved_dirs: list[str] = []
        self.blocked_dirs: set[str] = {"left"}
        self.vitality = "exhausted"
        self.scene_seed = 0
        self.controller = object()

    def log(self, text: str, *, detail: bool = False, after_stop: bool = False) -> None:
        self.logs.append(text)

    def sleep(self, seconds: float) -> None:
        pass

    def _slot_coords(self, idx: int) -> tuple[int, int]:
        row, col = divmod(idx, 4)
        return (933 + col * 70, 92 + row * 62)

    def capture(self) -> np.ndarray:
        bg_val = 60 + (self.scene_seed * 25) % 120
        frame = _make_blank_frame((bg_val, 140, 80))
        if not self.bag_open:
            return frame
        active_slots: list[tuple[int, int, bcv.RarityTier]] = []
        sel_pos: int | None = None
        for idx, item in enumerate(self.items):
            if item.get("dropped"):
                continue
            cx, cy = self._slot_coords(idx)
            if self.selected_idx == idx:
                sel_pos = len(active_slots)
            active_slots.append((cx, cy, item["rarity"]))  # type: ignore[arg-type]
        frame = _draw_bag_panel(frame, active_slots, selected_idx=sel_pos)
        if self.selected_idx is not None and not self.items[self.selected_idx].get("dropped"):
            item = self.items[self.selected_idx]
            frame = _draw_detail_card(
                frame,
                stars=int(item["stars"]),  # type: ignore[arg-type]
                rarity=item["rarity"],  # type: ignore[arg-type]
            )
        return frame

    def press_key(self, target: str, *, post_delay: float = 0.0) -> bool:
        if target == "backpack":
            self.bag_open = True
            self.selected_idx = None
            self.slider_open = False
            self.toast = ""
            # Compact dropped slots on reopen, matching real game behavior.
            self.items = [it for it in self.items if not it.get("dropped")]
            return True
        if target == "menu":
            self.bag_open = False
            self.selected_idx = None
            self.slider_open = False
            self.toast = ""
            return True
        return True

    def hold_key(self, direction: str, seconds: float) -> bool:
        self.moved_dirs.append(direction)
        if direction not in self.blocked_dirs:
            self.moves_done += 1
            self.moved_ok.append((direction, float(seconds)))
            self.scene_seed += 1
            self.ground_used = 0
            self.toast = ""
        return True

    def scroll(self, x: int, y: int, **kwargs: object) -> bool:
        return True

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> bool:
        self.toast = ""
        if not self.bag_open:
            return False
        # Clicking a slot inside grid
        for idx, item in enumerate(self.items):
            if item.get("dropped"):
                continue
            cx, cy = self._slot_coords(idx)
            if abs(x - cx) <= 28 and abs(y - cy) <= 28:
                self.selected_idx = idx
                self.slider_open = False
                return True
        # Clicking initial drop button (y ~ 463)
        if self.selected_idx is not None and 430 <= y <= 490 and 620 <= x <= 860:
            item = self.items[self.selected_idx]
            if int(item.get("count", 1)) > 1 and not self.slider_open:  # type: ignore[arg-type]
                self.slider_open = True
                return True
            return self._attempt_drop()
        # Clicking stack confirm drop button (y ~ 533)
        if self.selected_idx is not None and self.slider_open and 500 <= y <= 565 and 620 <= x <= 860:
            return self._attempt_drop()
        return True

    def _attempt_drop(self) -> bool:
        assert self.selected_idx is not None
        if self.moves_done < self.drop_unlock_moves or self.ground_used >= self.ground_capacity:
            self.toast = "周围没有空间堆放物品了"
            self.slider_open = False
            return True
        self.ground_used += 1
        self.items[self.selected_idx]["dropped"] = True
        self.selected_idx = None
        self.slider_open = False
        if self.ground_used >= 2:
            self.vitality = "high"
        return True

    def ocr(self, *, roi: tuple[int, int, int, int], frame: np.ndarray) -> list[_FakeHit]:
        if roi == bcv.VITALITY_BANNER_ROI and self.bag_open and self.has_spare_tab:
            label = {"exhausted": "耗尽", "low": "低", "medium": "中", "high": "高"}[self.vitality]
            return [_FakeHit(f"联机生机值·{label}", (120, 35))]
        if roi == bcv.DETAIL_NAME_ROI and self.selected_idx is not None:
            return [_FakeHit(str(self.items[self.selected_idx]["name"]), (730, 235))]
        return []

    def find_text(
        self,
        keywords: tuple[str, ...],
        *,
        roi: tuple[int, int, int, int],
        frame: np.ndarray,
    ) -> _FakeHit | None:
        if roi == bcv.BAG_HEADER_ROI:
            header = "备用" if self.active_tab == "spare" else "生物"
            return _FakeHit(header, (930, 25)) if any(k in header for k in keywords) else None
        if roi == bcv.GROUND_FULL_TOAST_ROI:
            return _FakeHit(self.toast, (640, 155)) if self.toast and any(k in self.toast for k in keywords) else None
        if self.selected_idx is None:
            return None
        item = self.items[self.selected_idx]
        if roi == bcv.DETAIL_UNDONATED_ROI:
            return _FakeHit("未捐赠", (590, 130)) if item.get("undonated") else None
        if roi == bcv.DETAIL_ACTIONS_ROI and not self.slider_open:
            return _FakeHit("丢在地上", (758, 463)) if item.get("droppable", True) else None
        if roi == bcv.DETAIL_SLIDER_CANCEL_ROI and self.slider_open:
            return _FakeHit("取消", (734, 592))
        if roi == bcv.DETAIL_CONFIRM_DROP_ROI and self.slider_open:
            return _FakeHit("丢在地上", (734, 533))
        return None


def test_run_bag_cleanup_filters_reposition_and_return() -> None:
    rt = _FakeRuntime(
        items=[
            {"name": "青衣鱼", "undonated": True, "stars": 1, "rarity": "gold", "count": 1},
            {"name": "沙丁鱼", "undonated": False, "stars": 3, "rarity": "common", "count": 1},
            {"name": "红衫鱼", "undonated": False, "stars": 1, "rarity": "common", "count": 18},
            {"name": "遮目鱼", "undonated": False, "stars": 1, "rarity": "common", "count": 1},
            {"name": "银鲳", "undonated": False, "stars": 2, "rarity": "common", "count": 12},
        ],
        ground_capacity=2,
    )
    policy = bcv.BagCleanupPolicy(
        target_tab="spare",
        keep_undonated=True,
        keep_star_min=3,
        keep_rarity_min="gold",
        stop_mode="all",
        return_to_coast=True,
    )
    with (
        patch.object(bc, "segment_open_ocean", return_value=np.zeros((720, 1280), dtype=np.uint8)),
        patch.object(bc, "detect_ocean_side", return_value=None),
        patch.object(bc, "relative_camera"),
        patch.object(bc, "return_to_coast_via_map", return_value=("right", True, "玩家")) as mock_ret,
    ):
        res = bc.run_bag_cleanup(rt, object(), policy)  # type: ignore[arg-type]

    assert res.succeeded is True
    assert res.dropped_stacks == 3  # 红衫鱼(stack), 遮目鱼(single), 银鲳(after reposition!)
    assert res.repositions == 1
    assert res.returned_to_coast is True
    assert rt.bag_open is False
    # Left was blocked by obstacle, so it automatically fell back to backward!
    assert "left" in rt.moved_dirs and "backward" in rt.moved_dirs
    mock_ret.assert_called_once()
    remaining_names = [it["name"] for it in rt.items if not it.get("dropped")]
    assert remaining_names == ["青衣鱼", "沙丁鱼"]


def test_run_bag_cleanup_stops_at_vitality_high() -> None:
    rt = _FakeRuntime(
        items=[
            {"name": "鱼A", "undonated": False, "stars": 1, "rarity": "common", "count": 5},
            {"name": "鱼B", "undonated": False, "stars": 1, "rarity": "common", "count": 5},
            {"name": "鱼C", "undonated": False, "stars": 1, "rarity": "common", "count": 5},
        ],
        ground_capacity=5,
    )
    policy = bcv.BagCleanupPolicy(stop_mode="vitality_high")
    res = bc.run_bag_cleanup(rt, None, policy)  # type: ignore[arg-type]
    assert res.succeeded is True
    assert res.dropped_stacks == 2
    assert res.vitality_level == "high"
    assert "恢复至高" in res.stop_reason


def test_run_bag_cleanup_skips_when_spare_tab_missing() -> None:
    rt = _FakeRuntime(
        items=[{"name": "个人鱼", "undonated": False, "stars": 1, "rarity": "common", "count": 1}],
        has_spare_tab=False,
    )
    res = bc.run_bag_cleanup(rt, None, bcv.BagCleanupPolicy(target_tab="spare"))  # type: ignore[arg-type]
    assert res.succeeded is True
    assert res.dropped_stacks == 0
    assert rt.bag_open is False


def test_default_policy_cleans_entire_bag_even_when_vitality_already_high() -> None:
    rt = _FakeRuntime(
        items=[
            {"name": "鱼A", "undonated": False, "stars": 1, "rarity": "common", "count": 5},
            {"name": "鱼B", "undonated": False, "stars": 1, "rarity": "common", "count": 5},
            {"name": "鱼C", "undonated": False, "stars": 1, "rarity": "common", "count": 5},
        ],
        ground_capacity=5,
    )
    rt.vitality = "high"
    default_policy = bcv.parse_bag_cleanup_policy({})
    assert default_policy.stop_mode == "all"
    res = bc.run_bag_cleanup(rt, None, default_policy)  # type: ignore[arg-type]
    assert res.succeeded is True
    assert res.dropped_stacks == 3


def test_backtrack_to_coast_replays_inverse_steps_and_stops_on_ocean() -> None:
    rt = _FakeRuntime(items=[])
    rt.blocked_dirs = set()
    ocean_calls = {"n": 0}

    def _fake_ocean_visible(_frame: np.ndarray) -> bool:
        ocean_calls["n"] += 1
        # After 2 chunks of inverse walking, ocean appears.
        return ocean_calls["n"] >= 2

    with patch.object(bc, "_is_ocean_visible_now", side_effect=_fake_ocean_visible):
        ok = bc._backtrack_to_coast(
            rt,  # type: ignore[arg-type]
            walk_steps=[("right", 1.0), ("backward", 0.4)],
            label="测试",
        )
    assert ok is True
    # Replays ("backward" -> "forward") first, then ("right" -> "left").
    assert rt.moved_dirs == ["forward", "left"]


def test_map_return_friend_planet_name_discovery_and_heading_probe() -> None:
    from types import SimpleNamespace
    from maapetit.agent.navigation import beacon_nav as bn_mod
    from maapetit.agent.navigation import map_return as mr_mod

    # 1) Offscreen edge tag "◀长息" discovers both direction and player name.
    frame = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
    rt_hint = SimpleNamespace(
        ocr=lambda roi=None, frame=None: [_FakeHit("◀长息", (32, 540))],
    )
    direction, discovered = mr_mod.extract_offscreen_player_hint(rt_hint, frame)  # type: ignore[arg-type]
    assert (direction, discovered) == ("west", "长息")

    # 2) Unique floating player name without an orange arrow is located directly,
    #    while noisy low-confidence/huge building OCR boxes ("HRE", "mm") are ignored.
    rx, ry, rw, rh = mr_mod.MAP_VIEWPORT_ROI
    friend_map = np.full((720, 1280, 3), (92, 152, 96), dtype=np.uint8)
    # Paint west ocean touching viewport edge.
    cv2.rectangle(friend_map, (rx, ry), (rx + 120, ry + rh), (210, 150, 50), -1)
    rt_noisy = SimpleNamespace(
        ocr=lambda roi=None, frame=None: [
            SimpleNamespace(text="HRE", center=(587, 229), box=(558, 183, 58, 93), score=0.766),
            SimpleNamespace(text="mm", center=(566, 277), box=(101, 55, 931, 444), score=0.620),
        ],
    )
    assert mr_mod._scan_map_player(rt_noisy, friend_map, cached_name=None) == (None, None, None)  # type: ignore[arg-type]

    rt_unique = SimpleNamespace(
        ocr=lambda roi=None, frame=None: [
            SimpleNamespace(text="长息", center=(670, 223), box=(652, 213, 37, 20), score=1.0),
        ],
    )
    xy, mode, name = mr_mod._scan_map_player(rt_unique, friend_map, cached_name=None)  # type: ignore[arg-type]
    assert xy is not None and mode == "name" and name == "长息"

    # 3) Heading probe without arrow computes heading from two same-viewport M-map captures.
    map_state = {"open": True, "pos_calls": 0}
    yaws: list[int] = []
    sea_oc = np.zeros((720, 1280), dtype=np.uint8)
    sea_oc[360:, :640] = 255
    empty_oc = np.zeros((720, 1280), dtype=np.uint8)
    sea_f = np.full((720, 1280, 3), (185, 115, 25), dtype=np.uint8)
    land_f = np.full((720, 1280, 3), (80, 130, 80), dtype=np.uint8)
    walk_phase = {"n": 0}

    def _cap() -> np.ndarray:
        if map_state["open"]:
            return friend_map
        walk_phase["n"] += 1
        # During the final directed walk (after calibration probe), arrive at coast.
        if walk_phase["n"] >= 12:
            return sea_f
        v = (80 + walk_phase["n"] * 9) % 220
        return np.full((720, 1280, 3), (v, 130, 80), dtype=np.uint8)

    def _ocr(roi=None, frame=None):
        if not map_state["open"]:
            return ()
        map_state["pos_calls"] += 1
        # Sample 1: (670, 220); Sample 2 after walking forward: (670, 180) -> moved North (heading 0°).
        return [_FakeHit("长息", (670, 220))] if map_state["pos_calls"] == 1 else [_FakeHit("长息", (670, 180))]

    class _FakeAdapter:
        def __init__(self) -> None:
            self.bindings = {"forward": "W"}
            self.events: list[str] = []

        def _down(self, b: str) -> None:
            self.events.append(f"down:{b}")

        def _up(self, b: str) -> None:
            self.events.append(f"up:{b}")

        def release(self) -> None:
            pass

    rt_probe = SimpleNamespace(
        stopped=False,
        controller=object(),
        capture=_cap,
        sleep=lambda _s: None,
        log=lambda *a, **kw: None,
        find_text=lambda kw, roi=None, frame=None: (950, 40) if map_state["open"] and "区域负荷" in str(kw) else None,
        press_key=lambda k, post_delay=0.0: map_state.__setitem__("open", not map_state["open"]) if k == bn_mod.VK_M else None,
        click=lambda *a, **kw: None,
        swipe=lambda *a, **kw: None,
        ocr=_ocr,
    )
    with (
        patch.object(bn_mod, "open_map", side_effect=lambda _rt: (map_state.__setitem__("open", True) or True)),
        patch.object(mr_mod, "relative_camera", side_effect=lambda _c, dx, dy, **_kw: yaws.append(dx) if dx else None),
        patch("maapetit.agent.coastal_vision.extend_ocean_with_surf", side_effect=lambda _f, oc: oc),
        patch("maapetit.agent.coastal_vision.detect_ocean_side", return_value="left"),
    ):
        side, ok, uname = mr_mod.return_to_coast_via_map(
            rt_probe,  # type: ignore[arg-type]
            _FakeAdapter(),  # type: ignore[arg-type]
            segment_fn=lambda f: sea_oc if f is sea_f else empty_oc,
        )
    assert (side, ok, uname) == ("left", True, "长息")
    # Moved North (0°), west coast is at 270° -> must turn left (-90° ≈ -720px).
    assert sum(yaws) < -500


def test_ocean_away_direction_prefers_inland_when_sea_is_on_top() -> None:
    mask = np.zeros((720, 1280), dtype=np.uint8)
    mask[0:260, :] = 255
    order = bcv.ocean_away_direction_order(mask)
    assert order[0] == "backward"
    assert order[-1] == "forward"


def test_ocean_away_direction_left_right_and_bottom() -> None:
    left = np.zeros((720, 1280), dtype=np.uint8)
    left[:, :300] = 255
    assert bcv.ocean_away_direction_order(left)[0] == "right"

    right = np.zeros((720, 1280), dtype=np.uint8)
    right[:, 980:] = 255
    assert bcv.ocean_away_direction_order(right)[0] == "left"

    bottom = np.zeros((720, 1280), dtype=np.uint8)
    bottom[520:, :] = 255
    assert bcv.ocean_away_direction_order(bottom)[0] == "forward"


def test_ocean_away_direction_falls_back_to_spiral_without_ocean() -> None:
    empty = np.zeros((720, 1280), dtype=np.uint8)
    assert bcv.ocean_away_direction_order(empty, attempt_index=0)[0] == "left"
    assert bcv.ocean_away_direction_order(None, attempt_index=1)[0] == "backward"


def test_reposition_preferred_dir_avoid_steering_into_visible_ocean() -> None:
    rt = _FakeRuntime(
        items=[{"name": "鱼A", "undonated": False, "stars": 1, "rarity": "common", "count": 1}],
        ground_capacity=1,
    )
    rt.blocked_dirs = {"right"}
    ocean = np.zeros((720, 1280), dtype=np.uint8)
    ocean[0:260, :700] = 255  # sea at top-left -> away order: backward, right, left, forward
    with patch.object(bc, "segment_open_ocean", return_value=ocean):
        moved = bc._reposition_for_drop(
            rt, 0, label="test", preferred_dir="right", walk_seconds=1.15  # type: ignore[arg-type]
        )
    # `right` is blocked; the next candidate must be away from the sea (`backward`),
    # never the toward-ocean fallback `forward` from the old hard-coded rotation.
    assert moved == "backward"
    assert rt.moved_ok and rt.moved_ok[0][0] == "backward"


def test_reposition_flips_preferred_dir_when_it_points_into_ocean() -> None:
    rt = _FakeRuntime(
        items=[{"name": "鱼A", "undonated": False, "stars": 1, "rarity": "common", "count": 1}],
        ground_capacity=1,
    )
    rt.blocked_dirs = set()
    ocean = np.zeros((720, 1280), dtype=np.uint8)
    ocean[0:260, :700] = 255
    with patch.object(bc, "segment_open_ocean", return_value=ocean):
        moved = bc._reposition_for_drop(
            rt, 0, label="test", preferred_dir="forward", walk_seconds=1.15  # type: ignore[arg-type]
        )
    assert moved == "backward"


def test_run_bag_cleanup_escapes_large_forbidden_zone_with_consistent_direction() -> None:
    rt = _FakeRuntime(
        items=[{"name": "鱼A", "undonated": False, "stars": 1, "rarity": "common", "count": 1}],
        ground_capacity=1,
        drop_unlock_moves=17,
    )
    policy = bcv.BagCleanupPolicy(target_tab="spare", max_repositions=32)

    res = bc.run_bag_cleanup(rt, None, policy)  # type: ignore[arg-type]

    assert res.succeeded is True
    assert res.dropped_stacks == 1
    assert res.repositions == 17
    ok_dirs = [direction for direction, _ in rt.moved_ok]
    # The first two local moves may follow ocean/spiral order; escape mode then locks
    # onto one consistent direction instead of oscillating between opposite sides.
    assert len(ok_dirs) == 17
    assert len(set(ok_dirs[2:])) == 1
    assert any(seconds > bc._REPOSITION_WALK_S for _, seconds in rt.moved_ok)
    assert any("长距离换位" in line for line in rt.logs)
