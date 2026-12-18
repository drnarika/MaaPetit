"""Auto bag cleanup action (`maapetit.bag_cleanup`) and reusable runner for coastal fishing.

Opens the backpack (`E`), scans occupied slots dynamically, inspects each item's detail card
(undonated badge, star count, rarity bar, drop button), drops eligible stacks onto the ground,
automatically repositions when 「周围没有空间堆放物品了」 appears, and optionally returns to
the coastline via M-map navigation.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from maa.custom_action import CustomAction

from maapetit.agent.bag_cleanup_vision import (
    BAG_HEADER_CREATURES_KEYWORDS,
    BAG_HEADER_ROI,
    BAG_HEADER_SPARE_KEYWORDS,
    BAG_SCROLL_POINT,
    BAG_TAB_CREATURES_CLICK,
    BAG_TAB_SPARE_CLICK,
    CANCEL_BUTTON_KEYWORDS,
    DETAIL_ACTIONS_ROI,
    DETAIL_CONFIRM_DROP_ROI,
    DETAIL_NAME_ROI,
    DETAIL_SLIDER_CANCEL_ROI,
    DETAIL_UNDONATED_ROI,
    DROP_BUTTON_KEYWORDS,
    GROUND_FULL_KEYWORDS,
    GROUND_FULL_TOAST_ROI,
    UNDONATED_KEYWORDS,
    VITALITY_BANNER_ROI,
    BagCleanupPolicy,
    BagItemDetail,
    BagSlot,
    VitalityLevel,
    count_detail_stars,
    detect_bag_slots,
    detect_detail_rarity,
    grid_diff_score,
    is_bag_panel_visible,
    is_detail_card_visible,
    ocean_away_direction_order,
    ocean_away_direction_order_or_none,
    parse_bag_cleanup_policy,
    parse_vitality_level,
    should_keep_item,
    slot_still_occupied,
)
from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.coastal_vision import detect_ocean_side, extend_ocean_with_surf, segment_open_ocean
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.img_types import Frame
from maapetit.agent.navigation.controller import ForegroundInput, relative_camera
from maapetit.agent.navigation.map_return import make_coast_visible_checker, return_to_coast_via_map
from maapetit.agent.registration import agent_action

_KEEP_MATCH_RADIUS_PX = 24
_SCROLL_DIFF_MIN = 3.5
_MAX_SCROLL_PAGES = 12
_MAX_SLOTS_PER_RUN = 160
_REPOSITION_WALK_S = 1.15
_REPOSITION_MOTION_MIN_MAD = 4.5
_ESCAPE_AFTER_FULL = 3
_ESCAPE_MID_WALK_AFTER_STEPS = 12
_ESCAPE_LONG_WALK_AFTER_STEPS = 20
_ESCAPE_WALK_MID_S = 2.4
_ESCAPE_WALK_LONG_S = 4.0
_BACKTRACK_CHUNK_S = 0.45
_COAST_MAP_DIRECT_WALK_S = 7.5
_HORIZON_SCAN_STEPS = 12
_HORIZON_SCAN_STEP_DX = 240
_HORIZON_WALK_MAX_S = 8.0
_HORIZON_WALK_STEP_S = 0.30
_OPPOSITE_DIR: dict[str, str] = {
    "left": "right",
    "right": "left",
    "forward": "backward",
    "backward": "forward",
}


@dataclass(frozen=True)
class BagCleanupResult:
    """Outcome summary of one `run_bag_cleanup` invocation."""

    succeeded: bool
    dropped_stacks: int = 0
    kept_stacks: int = 0
    repositions: int = 0
    vitality_level: VitalityLevel | None = None
    returned_to_coast: bool = False
    stop_reason: str = ""


def _read_vitality(runtime: Runtime, frame: Frame) -> VitalityLevel | None:
    hits = runtime.ocr(roi=VITALITY_BANNER_ROI, frame=frame)
    if not hits:
        return None
    joined = "".join(hit.text for hit in hits)
    return parse_vitality_level(joined)


def _header_matches_tab(runtime: Runtime, frame: Frame, target_tab: str) -> bool:
    keywords = BAG_HEADER_SPARE_KEYWORDS if target_tab == "spare" else BAG_HEADER_CREATURES_KEYWORDS
    return runtime.find_text(keywords, roi=BAG_HEADER_ROI, frame=frame) is not None


def _ensure_bag_open(runtime: Runtime, *, label: str) -> Frame | None:
    """Ensure the backpack panel is open and return its current frame."""
    frame = runtime.capture()
    if runtime.stopped:
        return None
    if is_bag_panel_visible(frame):
        return frame
    for attempt in range(3):
        if runtime.stopped:
            return None
        if not runtime.press_key("backpack", post_delay=0.75):
            if attempt < 2:
                runtime.sleep(0.35)
                continue
            return None
        frame = runtime.capture()
        if runtime.stopped:
            return None
        if is_bag_panel_visible(frame):
            return frame
        runtime.sleep(0.35)
    runtime.log(f"【{label}】未能打开背包界面，请确认当前位于主画面且背包键位正确。")
    return None


def _ensure_target_tab(runtime: Runtime, frame: Frame, target_tab: str, *, label: str) -> Frame | None:
    """Verify the expected bag tab (`备用` or `生物`) is active, switching once if needed."""
    if _header_matches_tab(runtime, frame, target_tab):
        return frame
    click_xy = BAG_TAB_SPARE_CLICK if target_tab == "spare" else BAG_TAB_CREATURES_CLICK
    tab_cn = "备用" if target_tab == "spare" else "生物"
    runtime.click(click_xy[0], click_xy[1], post_delay=0.55)
    if runtime.stopped:
        return None
    frame = runtime.capture()
    if runtime.stopped:
        return None
    if _header_matches_tab(runtime, frame, target_tab):
        return frame
    runtime.log(f"【{label}】未识别到「{tab_cn}」背包页签（可能不在联机星球或界面未就绪），安全退出。")
    return None


def _close_bag(runtime: Runtime) -> None:
    """Close the backpack panel cleanly without exiting the game."""
    for _ in range(3):
        if runtime.stopped:
            return
        frame = runtime.capture()
        if runtime.stopped or not is_bag_panel_visible(frame):
            return
        runtime.press_key("menu", post_delay=0.5)


def _inspect_selected_detail(runtime: Runtime, frame: Frame, slot: BagSlot) -> BagItemDetail:
    """Read name, donation status, stars, rarity, and drop button from an open detail card."""
    name_hits = sorted(runtime.ocr(roi=DETAIL_NAME_ROI, frame=frame), key=lambda hit: hit.center[1])
    name = "".join(name_hits[0].text.split()) if name_hits else "未知物品"
    undonated = runtime.find_text(UNDONATED_KEYWORDS, roi=DETAIL_UNDONATED_ROI, frame=frame) is not None
    stars = count_detail_stars(frame)
    rarity = detect_detail_rarity(frame, fallback=slot.rarity_hint)
    drop_hit = runtime.find_text(DROP_BUTTON_KEYWORDS, roi=DETAIL_ACTIONS_ROI, frame=frame)
    return BagItemDetail(
        name=name,
        undonated=undonated,
        stars=stars,
        rarity=rarity,
        drop_center=drop_hit.center if drop_hit is not None else None,
    )


def _has_ground_full_toast(runtime: Runtime, frame: Frame) -> bool:
    return runtime.find_text(GROUND_FULL_KEYWORDS, roi=GROUND_FULL_TOAST_ROI, frame=frame) is not None


def _drop_selected_item(
    runtime: Runtime,
    slot: BagSlot,
    drop_center: tuple[int, int],
) -> tuple[str, Frame]:
    """Click `丢在地上` (and stack confirmation if shown).

    Returns `(status, latest_frame)` where status is `"dropped"`, `"ground_full"`, or `"failed"`.
    """
    if not runtime.click(drop_center[0], drop_center[1], post_delay=0.38):
        return "failed", runtime.capture()
    if runtime.stopped:
        return "failed", runtime.capture()

    frame = runtime.capture()
    if runtime.stopped:
        return "failed", frame
    if _has_ground_full_toast(runtime, frame):
        return "ground_full", frame

    # Stacked items (count >= 2) open a quantity slider (defaulting to max stack) with a
    # lowered 「丢在地上」 + 「取消」 button pair. Single items drop immediately on the 1st click.
    cancel_hit = runtime.find_text(CANCEL_BUTTON_KEYWORDS, roi=DETAIL_SLIDER_CANCEL_ROI, frame=frame)
    if cancel_hit is not None:
        confirm_hit = runtime.find_text(DROP_BUTTON_KEYWORDS, roi=DETAIL_CONFIRM_DROP_ROI, frame=frame)
        confirm_xy = confirm_hit.center if confirm_hit is not None else (drop_center[0], min(700, drop_center[1] + 70))
        if not runtime.click(confirm_xy[0], confirm_xy[1], post_delay=0.38):
            return "failed", runtime.capture()
        if runtime.stopped:
            return "failed", runtime.capture()
        frame = runtime.capture()
        if runtime.stopped:
            return "failed", frame
        if _has_ground_full_toast(runtime, frame):
            return "ground_full", frame

    # Give the bag slot a brief moment to settle, then verify whether the item was actually dropped.
    if is_detail_card_visible(frame) and slot_still_occupied(frame, slot):
        runtime.sleep(0.25)
        if runtime.stopped:
            return "failed", frame
        frame = runtime.capture()
        if runtime.stopped:
            return "failed", frame
        if _has_ground_full_toast(runtime, frame):
            return "ground_full", frame
        if is_detail_card_visible(frame) and slot_still_occupied(frame, slot):
            # Item remained untouched with the card still open -> ground around player is full/blocked.
            return "ground_full", frame

    return "dropped", frame


def _ocean_away_directions(frame: Frame) -> tuple[str, ...] | None:
    try:
        ocean = segment_open_ocean(frame)
    except Exception:
        ocean = None
    return ocean_away_direction_order_or_none(ocean)


def _candidate_move_directions(frame: Frame, attempt_index: int) -> tuple[str, ...]:
    """Order candidate WASD directions away from the dominant visible ocean mass."""
    order = _ocean_away_directions(frame)
    if order is not None:
        return order
    return ocean_away_direction_order(None, attempt_index=attempt_index)


def _preferred_direction_order(preferred: str) -> tuple[str, ...]:
    """Keep moving along `preferred` inland direction; try perpendicular directions if blocked."""
    orders: dict[str, tuple[str, ...]] = {
        "backward": ("backward", "left", "right", "forward"),
        "forward": ("forward", "left", "right", "backward"),
        "left": ("left", "forward", "backward", "right"),
        "right": ("right", "forward", "backward", "left"),
    }
    return orders.get(preferred, ("backward", "left", "right", "forward"))


def _escape_walk_seconds(escape_steps: int) -> float:
    """Escalate stride length only after many consistent escape steps across a huge forbidden zone."""
    if escape_steps <= _ESCAPE_MID_WALK_AFTER_STEPS:
        return _REPOSITION_WALK_S
    if escape_steps <= _ESCAPE_LONG_WALK_AFTER_STEPS:
        return _ESCAPE_WALK_MID_S
    return _ESCAPE_WALK_LONG_S


def _reposition_for_drop(
    runtime: Runtime,
    attempt_index: int,
    *,
    label: str,
    preferred_dir: str | None = None,
    walk_seconds: float = _REPOSITION_WALK_S,
) -> str | None:
    """Move a short distance to clear ground space, returning the moved direction or `None`."""
    before = runtime.capture()
    if runtime.stopped:
        return None
    away_order = _ocean_away_directions(before)
    if preferred_dir is not None:
        # Never keep pushing into the ocean: if the locked direction now points toward the
        # visible sea, switch to the most-away direction and order fallbacks by ocean-away.
        if away_order is not None:
            if preferred_dir == away_order[-1]:
                preferred_dir = away_order[0]
            directions = (preferred_dir,) + tuple(d for d in away_order if d != preferred_dir)
        else:
            directions = _preferred_direction_order(preferred_dir)
    elif away_order is not None:
        directions = away_order
    else:
        directions = ocean_away_direction_order(None, attempt_index=attempt_index)
    for direction in directions:
        if runtime.stopped:
            return None
        if not runtime.hold_key(direction, walk_seconds):
            continue
        runtime.sleep(0.25)
        if runtime.stopped:
            return None
        after = runtime.capture()
        if runtime.stopped:
            return None
        mad = float(np.mean(cv2.absdiff(before, after))) if before.shape == after.shape else 0.0
        if mad >= _REPOSITION_MOTION_MIN_MAD:
            if walk_seconds > _REPOSITION_WALK_S + 0.05:
                runtime.log(
                    f"【{label}】地面空间已满，已向 {direction} 长距离换位"
                    f"（{walk_seconds:.1f}s，画面变化 {mad:.1f}），继续寻找可丢弃地面。"
                )
            else:
                runtime.log(f"【{label}】地面空间已满，已向 {direction} 换位（画面变化 {mad:.1f}），继续理包。")
            return direction
        before = after
    runtime.log(f"【{label}】尝试四个方向换位均受阻，停止继续丢弃。")
    return None


def _is_kept_center(slot: BagSlot, kept_centers: list[tuple[int, int]]) -> bool:
    return any(
        abs(slot.cx - kx) <= _KEEP_MATCH_RADIUS_PX and abs(slot.cy - ky) <= _KEEP_MATCH_RADIUS_PX
        for kx, ky in kept_centers
    )


def _is_ocean_visible_now(frame: Frame) -> bool:
    """Return True when open ocean (with surf) is cleanly visible on either side of the screen."""
    try:
        oc = segment_open_ocean(frame)
        eff = extend_ocean_with_surf(frame, oc) if frame.ndim == 3 and oc.shape == frame.shape[:2] else oc
        return detect_ocean_side(frame, ocean_mask=eff) is not None
    except Exception:
        return False


def _backtrack_to_coast(
    runtime: Runtime,
    walk_steps: Sequence[tuple[str, float]],
    *,
    label: str,
) -> bool:
    """Replay the inverse of inland/reposition walk steps, stopping as soon as ocean reappears."""
    if not walk_steps:
        return False
    runtime.log(f"【{label}】尝试按原路逆向退回海岸（共 {len(walk_steps)} 段位移）……")
    for direction, duration_s in reversed(walk_steps):
        opposite = _OPPOSITE_DIR.get(direction)
        if not opposite or duration_s <= 0.0:
            continue
        remaining = float(duration_s)
        while remaining > 0.05 and not runtime.stopped:
            chunk = min(_BACKTRACK_CHUNK_S, remaining)
            if not runtime.hold_key(opposite, chunk):
                return False
            runtime.sleep(0.15)
            if runtime.stopped:
                return False
            frame = runtime.capture()
            if runtime.stopped:
                return False
            if _is_ocean_visible_now(frame):
                runtime.log(f"【{label}】逆向回退已重新看到海岸。")
                return True
            remaining -= chunk
    return False


def _horizon_ocean_ratio(frame: Frame) -> float:
    """Estimate visible non-sky ocean ratio in the lower 62% of a gently raised horizon frame."""
    try:
        oc = segment_open_ocean(frame)
    except Exception:
        return 0.0
    if oc.size == 0 or oc.ndim < 2:
        return 0.0
    oh, ow = int(oc.shape[0]), int(oc.shape[1])
    y0 = max(0, min(oh - 1, int(round(oh * 0.38))))
    band = oc[y0:, :] > 0
    if band.size == 0:
        return 0.0
    if frame.ndim == 3 and frame.shape[2] >= 3:
        fy0 = max(0, min(frame.shape[0] - 1, int(round(frame.shape[0] * 0.38))))
        bgr_band = frame[fy0:, :]
        if bgr_band.size > 0:
            if bgr_band.shape[:2] != band.shape:
                bgr_band = cv2.resize(bgr_band, (ow, band.shape[0]), interpolation=cv2.INTER_NEAREST)
            hsv = cv2.cvtColor(bgr_band, cv2.COLOR_BGR2HSV)
            sky_like = (hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 122) & (hsv[:, :, 1] <= 115) & (hsv[:, :, 2] >= 210)
            band = band & (~sky_like)
    return float(np.mean(band))


def _scan_horizon_and_walk_to_coast(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    label: str,
) -> bool:
    """Gently raise camera, sweep 360° for distant ocean, then walk toward the shoreline."""
    if runtime.stopped:
        return False
    runtime.log(f"【{label}】尝试 360° 抬头远望找海……")
    up_chunks = 3
    for _ in range(up_chunks):
        if runtime.stopped:
            return False
        relative_camera(runtime.controller, 0, -220)
        runtime.sleep(0.05)

    best_step = 0
    best_ratio = 0.0
    locked_early = False
    try:
        for step_idx in range(1, _HORIZON_SCAN_STEPS + 1):
            if runtime.stopped:
                return False
            relative_camera(runtime.controller, _HORIZON_SCAN_STEP_DX, 0)
            runtime.sleep(0.08)
            frame = runtime.capture()
            if runtime.stopped:
                return False
            ratio = _horizon_ocean_ratio(frame)
            if ratio > best_ratio:
                best_ratio = ratio
                best_step = step_idx
            if ratio >= 0.08:
                locked_early = True
                break
        if best_ratio < 0.015:
            return False
        if not locked_early:
            for _ in range(_HORIZON_SCAN_STEPS - best_step):
                if runtime.stopped:
                    return False
                relative_camera(runtime.controller, -_HORIZON_SCAN_STEP_DX, 0)
                runtime.sleep(0.05)
    finally:
        if not runtime.stopped:
            for _ in range(up_chunks + 2):
                relative_camera(runtime.controller, 0, 220)
                runtime.sleep(0.05)

    if runtime.stopped:
        return False
    coast_check = make_coast_visible_checker(segment_open_ocean)
    topdown_streak = 0

    def _arrived_at_waterline(frame: Frame) -> bool:
        nonlocal topdown_streak
        if coast_check(frame):
            return True
        # After pitching back to top-down, facing straight into the sea puts deep water
        # across the upper 40-50% (total_oc >= 0.14) while y >= 48% is sand under feet.
        try:
            oc = segment_open_ocean(frame)
            ratio = float(np.mean(oc > 0)) if oc.size > 0 else 0.0
        except Exception:
            ratio = 0.0
        if ratio >= 0.14:
            topdown_streak += 1
            return topdown_streak >= 2
        topdown_streak = 0
        return False

    fwd_b = adapter.bindings.get("forward")
    if fwd_b is None:
        return False
    prev_f = runtime.capture()
    if _arrived_at_waterline(prev_f):
        return True
    stall_ticks = 0
    max_ticks = max(1, int(round(_HORIZON_WALK_MAX_S / _HORIZON_WALK_STEP_S)))
    adapter._down(fwd_b)
    try:
        for _ in range(max_ticks):
            if runtime.stopped:
                return False
            runtime.sleep(_HORIZON_WALK_STEP_S)
            if runtime.stopped:
                return False
            cur_f = runtime.capture()
            if _arrived_at_waterline(cur_f):
                runtime.log(f"【{label}】抬头远望直行已返回海岸。")
                return True
            mad = float(np.mean(cv2.absdiff(prev_f, cur_f))) if prev_f.shape == cur_f.shape else 999.0
            prev_f = cur_f
            if mad < 1.5:
                stall_ticks += 1
                if stall_ticks >= 4:
                    return False
            else:
                stall_ticks = 0
    finally:
        try:
            if not runtime.stopped:
                adapter._up(fwd_b)
        finally:
            adapter.release()
    return False


def _return_to_coast_after_cleanup(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    label: str,
    walk_steps: Sequence[tuple[str, float]] = (),
) -> bool:
    """Return to the visible coastline via backtrack -> 360° horizon scan -> M-map bearing."""
    frame = runtime.capture()
    if runtime.stopped:
        return False
    if _is_ocean_visible_now(frame):
        runtime.log(f"【{label}】当前视野已在海岸附近，无需返海。")
        return True

    if walk_steps and _backtrack_to_coast(runtime, walk_steps, label=label):
        return True
    if runtime.stopped:
        return False

    if _scan_horizon_and_walk_to_coast(runtime, adapter, label=label):
        return True
    if runtime.stopped:
        return False

    runtime.log(f"【{label}】远望未见海岸，正在通过 M 地图返回海边……")
    _, ok, _ = return_to_coast_via_map(
        runtime,
        adapter,
        label=label,
        max_direct_walk_s=_COAST_MAP_DIRECT_WALK_S,
    )
    if ok:
        runtime.log(f"【{label}】已通过 M 地图返回海边。")
        return True

    runtime.log(f"【{label}】未能确认海岸视野，请检查当前位置。")
    return False


def run_bag_cleanup(
    runtime: Runtime,
    adapter: ForegroundInput | None,
    policy: BagCleanupPolicy,
    *,
    label: str = "自动理包",
    initial_walk_steps: Sequence[tuple[str, float]] = (),
) -> BagCleanupResult:
    """Execute one complete auto bag cleanup run using the given `BagCleanupPolicy`."""
    dropped_stacks = 0
    kept_stacks = 0
    repositions = 0
    consecutive_full = 0
    escape_dir: str | None = None
    escape_steps = 0
    vitality_level: VitalityLevel | None = None
    stop_reason = ""
    scroll_pages = 0
    inspected_total = 0
    walk_steps: list[tuple[str, float]] = list(initial_walk_steps)

    tab_cn = "备用（联机背包）" if policy.target_tab == "spare" else "生物"
    star_note = f"保留 ≥{policy.keep_star_min}星" if policy.keep_star_min > 0 else "不按星级保留"
    rarity_note = {
        "none": "不按品质保留",
        "gold": "保留金色",
        "purple": "保留紫/金色",
    }[policy.keep_rarity_min]
    stop_note = "联机生机值恢复至高即停" if policy.stop_mode == "vitality_high" else "清完可丢弃物品"
    runtime.log(
        f"开始执行【{label}】：目标「{tab_cn}」，"
        f"{'保留未捐赠' if policy.keep_undonated else '不保留未捐赠'}，{star_note}，{rarity_note}，"
        f"停止策略：{stop_note}。"
    )

    frame = _ensure_bag_open(runtime, label=label)
    if frame is None:
        return BagCleanupResult(succeeded=False, stop_reason="未能打开背包")

    try:
        frame = _ensure_target_tab(runtime, frame, policy.target_tab, label=label)
        if frame is None:
            return BagCleanupResult(succeeded=True, stop_reason="未找到目标背包页签")

        kept_centers: list[tuple[int, int]] = []
        reopen_skip_prefix = 0
        while not runtime.stopped and inspected_total < _MAX_SLOTS_PER_RUN:
            if policy.target_tab == "spare":
                vitality_level = _read_vitality(runtime, frame)
                if policy.stop_mode == "vitality_high" and vitality_level == "high":
                    stop_reason = "联机生机值已恢复至高"
                    runtime.log(f"【{label}】检测到「联机生机值·高」，达到目标并停止理包。")
                    break

            slots = detect_bag_slots(frame)
            if reopen_skip_prefix > 0:
                for kept_slot in slots[:reopen_skip_prefix]:
                    kept_centers.append((kept_slot.cx, kept_slot.cy))
                reopen_skip_prefix = 0
            pending = [s for s in slots if not _is_kept_center(s, kept_centers)]
            if not pending:
                # Try scrolling down if the visible grid looks full (possible extra rows below).
                if len(slots) >= 28 and scroll_pages < _MAX_SCROLL_PAGES:
                    before_scroll = frame
                    runtime.scroll(
                        BAG_SCROLL_POINT[0],
                        BAG_SCROLL_POINT[1],
                        dy=-240,
                        steps=4,
                        post_delay=0.45,
                    )
                    if runtime.stopped:
                        break
                    after_scroll = runtime.capture()
                    if runtime.stopped:
                        break
                    if grid_diff_score(before_scroll, after_scroll) >= _SCROLL_DIFF_MIN:
                        scroll_pages += 1
                        kept_centers.clear()
                        frame = after_scroll
                        continue
                stop_reason = "已处理完所有可丢弃物品"
                break

            slot = pending[0]
            inspected_total += 1
            if not runtime.click(slot.cx, slot.cy, post_delay=0.35):
                stop_reason = "点击背包格子失败"
                break
            if runtime.stopped:
                break

            detail_frame = runtime.capture()
            if runtime.stopped:
                break
            if not is_detail_card_visible(detail_frame):
                # Retry click once in case the previous click only dismissed an overlay.
                runtime.click(slot.cx, slot.cy, post_delay=0.40)
                if runtime.stopped:
                    break
                detail_frame = runtime.capture()
                if runtime.stopped:
                    break
                if not is_detail_card_visible(detail_frame):
                    kept_centers.append((slot.cx, slot.cy))
                    frame = detail_frame
                    continue

            detail = _inspect_selected_detail(runtime, detail_frame, slot)
            keep, reason = should_keep_item(detail, policy)
            if keep:
                kept_centers.append((slot.cx, slot.cy))
                kept_stacks += 1
                runtime.log(
                    f"【{label}】保留「{detail.name}」（{reason}，{detail.stars}星·{detail.rarity}）。",
                    detail=True,
                )
                frame = detail_frame
                continue

            assert detail.drop_center is not None
            drop_status, after_frame = _drop_selected_item(runtime, slot, detail.drop_center)
            if runtime.stopped:
                break

            if drop_status == "dropped":
                dropped_stacks += 1
                consecutive_full = 0
                escape_dir = None
                escape_steps = 0
                runtime.log(
                    f"【{label}】已丢弃「{detail.name}」（{detail.stars}星·{detail.rarity}，累计 {dropped_stacks} 组）。"
                )
                frame = after_frame
                continue

            if drop_status == "ground_full":
                consecutive_full += 1
                if repositions >= policy.max_repositions:
                    stop_reason = f"已达最大换位次数（{policy.max_repositions} 次）"
                    runtime.log(f"【{label}】{stop_reason}，停止理包。")
                    break
                _close_bag(runtime)
                if runtime.stopped:
                    break
                escape_mode = consecutive_full >= _ESCAPE_AFTER_FULL
                if escape_mode:
                    escape_steps += 1
                    walk_seconds = _escape_walk_seconds(escape_steps)
                    moved_dir = _reposition_for_drop(
                        runtime,
                        repositions,
                        label=label,
                        preferred_dir=escape_dir,
                        walk_seconds=walk_seconds,
                    )
                    if moved_dir is not None:
                        escape_dir = moved_dir
                else:
                    walk_seconds = _REPOSITION_WALK_S
                    moved_dir = _reposition_for_drop(runtime, repositions, label=label)
                if moved_dir is None:
                    stop_reason = "换位受阻，无法找到新的丢弃空地"
                    break
                walk_steps.append((moved_dir, walk_seconds))
                repositions += 1
                reopened = _ensure_bag_open(runtime, label=label)
                if reopened is None or runtime.stopped:
                    stop_reason = "换位后未能重新打开背包"
                    break
                reopened = _ensure_target_tab(runtime, reopened, policy.target_tab, label=label)
                if reopened is None or runtime.stopped:
                    stop_reason = "换位后未能切回目标背包页签"
                    break
                # Reopening compacts remaining items upward in the same order: skip the leading
                # slots already verified as kept on page 0 instead of re-clicking them.
                reopen_skip_prefix = len(kept_centers) if scroll_pages == 0 else 0
                kept_centers.clear()
                scroll_pages = 0
                frame = reopened
                continue

            # Unexpected click failure — skip this slot rather than looping infinitely.
            kept_centers.append((slot.cx, slot.cy))
            frame = after_frame
    finally:
        if not runtime.stopped:
            _close_bag(runtime)

    if runtime.stopped:
        return BagCleanupResult(
            succeeded=False,
            dropped_stacks=dropped_stacks,
            kept_stacks=kept_stacks,
            repositions=repositions,
            vitality_level=vitality_level,
            stop_reason="手动停止",
        )

    returned_to_coast = False
    if policy.return_to_coast:
        nav_adapter = adapter if adapter is not None else runtime._foreground_input()
        returned_to_coast = _return_to_coast_after_cleanup(
            runtime,
            nav_adapter,
            label=label,
            walk_steps=walk_steps,
        )

    runtime.log(
        f"【{label}】结束：共丢弃 {dropped_stacks} 组，保留 {kept_stacks} 组，换位 {repositions} 次"
        f"{f'（{stop_reason}）' if stop_reason else ''}。"
    )
    return BagCleanupResult(
        succeeded=True,
        dropped_stacks=dropped_stacks,
        kept_stacks=kept_stacks,
        repositions=repositions,
        vitality_level=vitality_level,
        returned_to_coast=returned_to_coast,
        stop_reason=stop_reason,
    )


@agent_action("maapetit.bag_cleanup")
class BagCleanupAction(CustomAction):
    """Standalone auto bag cleanup task (`自动理包`)."""

    def run(self, context, argv):
        runtime = Runtime(context)
        try:
            params = parse_custom_param(getattr(argv, "custom_action_param", None), "自动理包参数")
            policy = parse_bag_cleanup_policy(params)
        except ValueError as exc:
            runtime.log(f"自动理包：{exc}")
            return False

        result = run_bag_cleanup(runtime, None, policy, label="自动理包")
        return result.succeeded
