"""Vision, geometry, and keep-policy helpers for auto bag cleanup (`自动理包`).

Registration-free module shared by `action/bag_cleanup.py`, `action/coastal_fishing.py`,
and offline tests. All coordinates operate on normalized 1280x720 frames returned by
`Runtime.capture()`, with dynamic detection for curved bag slots, detail-card stars,
rarity bars, undonated badges, drop buttons, and ground-full toasts so 16:9, 16:10,
and 21:9 aspect ratios work reliably.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from maapetit.agent.game_view import hud_roi
from maapetit.agent.img_types import F32Array, Frame

TargetBagTab = Literal["spare", "creatures"]
RarityTier = Literal["common", "blue", "purple", "gold"]
KeepRarityMin = Literal["none", "gold", "purple"]
CleanupStopMode = Literal["all", "vitality_high"]
VitalityLevel = Literal["exhausted", "low", "medium", "high"]

# Right-side backpack panel search ROIs in normalized 1280x720 coordinates.
BAG_HEADER_ROI: tuple[int, int, int, int] = (865, 0, 210, 65)
BAG_PANEL_BG_SAMPLE_ROI: tuple[int, int, int, int] = (888, 56, 18, 22)
BAG_GRID_ROI: tuple[int, int, int, int] = (868, 50, 322, 612)
BAG_TABS_ROI: tuple[int, int, int, int] = (1192, 160, 72, 420)
BAG_BOTTOM_BAR_ROI: tuple[int, int, int, int] = (920, 650, 290, 68)
BAG_SCROLL_POINT: tuple[int, int] = (1030, 380)

# Right sidebar tab approximate click centers (1280x720, 16:10 / 16:9 compatible).
# Confirmed in live multiplayer bag: Tab 0 = 备用 (~y=202), Tab 3 = 生物 (~y=369).
BAG_TAB_SPARE_CLICK: tuple[int, int] = (1224, 202)
BAG_TAB_CREATURES_CLICK: tuple[int, int] = (1224, 369)

# Detail card ROIs (left of the backpack panel).
DETAIL_CARD_ROI: tuple[int, int, int, int] = (530, 85, 365, 555)
DETAIL_UNDONATED_ROI: tuple[int, int, int, int] = (525, 90, 145, 78)
DETAIL_STARS_ROI: tuple[int, int, int, int] = (552, 120, 68, 120)
DETAIL_NAME_ROI: tuple[int, int, int, int] = (625, 195, 220, 90)
DETAIL_RARITY_BAR_SCAN_ROI: tuple[int, int, int, int] = (670, 220, 120, 75)
DETAIL_ACTIONS_ROI: tuple[int, int, int, int] = (595, 415, 285, 225)
DETAIL_CONFIRM_DROP_ROI: tuple[int, int, int, int] = (595, 488, 285, 155)
DETAIL_SLIDER_CANCEL_ROI: tuple[int, int, int, int] = (595, 545, 285, 95)

# Top-left multiplayer vitality banner & upper-center ground-full toast ROIs.
VITALITY_BANNER_ROI: tuple[int, int, int, int] = (10, 5, 340, 88)
GROUND_FULL_TOAST_ROI: tuple[int, int, int, int] = (440, 105, 400, 115)
# Top-right main HUD `E 背包` icon and its bottom-right multiplayer vitality tree-core badge.
# Healthy vitality shows a solid green tree (`green >= 240`, `crimson == 0`); exhausted vitality
# turns the tree core dark crimson `!` (`crimson >= 150`, `green <= 50`).
HUD_BACKPACK_ICON_ROI: tuple[int, int, int, int] = (1206, 20, 34, 34)
HUD_BACKPACK_VITALITY_BADGE_ROI: tuple[int, int, int, int] = (1240, 42, 20, 19)

# Keywords (CN + EN fallback).
BAG_HEADER_SPARE_KEYWORDS: tuple[str, ...] = ("备用",)
BAG_HEADER_CREATURES_KEYWORDS: tuple[str, ...] = ("生物",)
BAG_OPEN_ANCHOR_KEYWORDS: tuple[str, ...] = ("默认顺序", "备用", "生物", "消耗品", "服装", "家具")
UNDONATED_KEYWORDS: tuple[str, ...] = ("未捐赠",)
DROP_BUTTON_KEYWORDS: tuple[str, ...] = ("丢在地上", "丢到地上")
CANCEL_BUTTON_KEYWORDS: tuple[str, ...] = ("取消",)
GROUND_FULL_KEYWORDS: tuple[str, ...] = (
    "周围没有空间堆放物品",
    "没有空间堆放",
    "空间堆放物品",
    "无法堆放",
)

# Reference BGR swatches matching the game's 4-tier item rarity palette
# (identical to `recipe_vision.SWATCHES`: common/grey, blue, purple, gold).
RARITY_BGR_SWATCHES: dict[RarityTier, tuple[float, float, float]] = {
    "common": (198.0, 203.0, 203.0),
    "blue": (187.0, 181.0, 132.0),
    "purple": (163.0, 134.0, 155.0),
    "gold": (72.0, 167.0, 205.0),
}
RARITY_RANK: dict[RarityTier, int] = {
    "common": 0,
    "blue": 1,
    "purple": 2,
    "gold": 3,
}
PANEL_CREAM_BGR = np.asarray((205.0, 225.0, 228.0), dtype=np.float32)


@dataclass(frozen=True)
class BagSlot:
    """One occupied circular slot detected inside the backpack grid."""

    cx: int
    cy: int
    width: int
    height: int
    area: int
    rarity_hint: RarityTier


@dataclass(frozen=True)
class BagItemDetail:
    """Inspected properties of the currently selected backpack item."""

    name: str
    undonated: bool
    stars: int
    rarity: RarityTier
    drop_center: tuple[int, int] | None


@dataclass(frozen=True)
class BagCleanupPolicy:
    """Resolved user configuration for auto bag cleanup."""

    target_tab: TargetBagTab = "spare"
    keep_undonated: bool = True
    keep_star_min: int = 3  # 0=drop all, 2=keep 2★+, 3=keep 3★
    keep_rarity_min: KeepRarityMin = "gold"  # "none" | "gold" | "purple"
    stop_mode: CleanupStopMode = "all"  # "all" | "vitality_high"
    return_to_coast: bool = False
    max_repositions: int = 32


def normalize_target_tab(raw: object) -> TargetBagTab:
    val = str(raw or "spare").strip().lower()
    if val in ("creatures", "creature", "生物"):
        return "creatures"
    return "spare"


def normalize_keep_star_min(raw: object) -> int:
    if isinstance(raw, bool):
        return 3 if raw else 0
    if isinstance(raw, (int, float)):
        val = int(raw)
        return val if val in (0, 1, 2, 3) else 3
    text = str(raw or "").strip().lower()
    if text in ("0", "none", "all", "off", "false"):
        return 0
    if text in ("2", "2+", "star2"):
        return 2
    if text in ("3", "3+", "star3"):
        return 3
    return 3


def normalize_keep_rarity_min(raw: object) -> KeepRarityMin:
    val = str(raw or "gold").strip().lower()
    if val in ("none", "all", "off", "false"):
        return "none"
    if val in ("purple", "purple_plus"):
        return "purple"
    return "gold"


def normalize_stop_mode(raw: object) -> CleanupStopMode:
    val = str(raw or "all").strip().lower()
    if val in ("vitality_high", "vitality", "high"):
        return "vitality_high"
    return "all"


def parse_bag_cleanup_policy(params: dict[str, object]) -> BagCleanupPolicy:
    """Parse `BagCleanupPolicy` from `custom_action_param` with safe defaults."""
    raw_undonated = params.get("keep_undonated", True)
    keep_undonated = (
        raw_undonated
        if isinstance(raw_undonated, bool)
        else str(raw_undonated).strip().lower() not in ("false", "0", "no", "off")
    )
    raw_return = params.get("return_to_coast", False)
    return_to_coast = (
        raw_return
        if isinstance(raw_return, bool)
        else str(raw_return).strip().lower() in ("true", "1", "yes", "on")
    )
    raw_max_repo = params.get("max_repositions", 32)
    try:
        max_repositions = max(1, min(50, int(str(raw_max_repo))))
    except (TypeError, ValueError):
        max_repositions = 32
    return BagCleanupPolicy(
        target_tab=normalize_target_tab(params.get("target_tab", "spare")),
        keep_undonated=keep_undonated,
        keep_star_min=normalize_keep_star_min(params.get("keep_star_min", 3)),
        keep_rarity_min=normalize_keep_rarity_min(params.get("keep_rarity_min", "gold")),
        stop_mode=normalize_stop_mode(params.get("stop_mode", "all")),
        return_to_coast=return_to_coast,
        max_repositions=max_repositions,
    )


def should_keep_item(detail: BagItemDetail, policy: BagCleanupPolicy) -> tuple[bool, str]:
    """Evaluate keep rules for a selected item. Returns `(should_keep, reason)`."""
    if detail.drop_center is None:
        return True, "无丢在地上按钮"
    if policy.keep_undonated and detail.undonated:
        return True, "未捐赠"
    if policy.keep_star_min > 0 and detail.stars >= policy.keep_star_min:
        return True, f"{detail.stars}星"
    if policy.keep_rarity_min == "gold" and detail.rarity == "gold":
        return True, "金色品质"
    if policy.keep_rarity_min == "purple" and detail.rarity in ("purple", "gold"):
        return True, "紫色及以上品质"
    return False, ""


def classify_rarity_bgr(bgr: tuple[float, float, float] | F32Array) -> RarityTier:
    """Classify a sampled BGR color into the nearest game rarity tier."""
    vec = np.asarray(bgr, dtype=np.float32).reshape(3)
    best_tier: RarityTier = "common"
    best_dist = float("inf")
    for tier, swatch in RARITY_BGR_SWATCHES.items():
        dist = float(np.linalg.norm(vec - np.asarray(swatch, dtype=np.float32)))
        if dist < best_dist:
            best_dist = dist
            best_tier = tier
    return best_tier


def _sample_panel_bg(frame: Frame) -> F32Array:
    h, w = frame.shape[:2]
    x, y, rw, rh = BAG_PANEL_BG_SAMPLE_ROI
    x0, y0 = max(0, min(w - 1, x)), max(0, min(h - 1, y))
    x1, y1 = max(x0 + 1, min(w, x + rw)), max(y0 + 1, min(h, y + rh))
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0:
        return PANEL_CREAM_BGR.copy()
    med = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
    # Sanity check: right-side backpack scroll is always warm cream (~BGR 205, 225, 228).
    if float(np.linalg.norm(med - PANEL_CREAM_BGR)) > 55.0:
        return PANEL_CREAM_BGR.copy()
    return med


def is_bag_panel_visible(frame: Frame) -> bool:
    """Fast zero-OCR check that the right-side cream backpack panel is on screen."""
    if frame.ndim != 3 or frame.shape[0] < 360 or frame.shape[1] < 640:
        return False
    h, w = frame.shape[:2]
    # Sample multiple interior cream background spots along the panel margins & bottom bar.
    samples = (
        frame[int(h * 0.08) : int(h * 0.12), int(w * 0.695) : int(w * 0.715)],
        frame[int(h * 0.85) : int(h * 0.90), int(w * 0.70) : int(w * 0.73)],
        frame[int(h * 0.86) : int(h * 0.91), int(w * 0.91) : int(w * 0.94)],
    )
    hits = 0
    for patch in samples:
        if patch.size == 0:
            continue
        med = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
        if float(np.linalg.norm(med - PANEL_CREAM_BGR)) <= 32.0:
            hits += 1
    return hits >= 2


def _estimate_slot_rarity_hint(frame: Frame, cx: int, cy: int, radius: int) -> RarityTier:
    """Sample upper/side ring inside a slot circle to estimate its rarity background."""
    h, w = frame.shape[:2]
    r = max(12, min(26, radius))
    pts: list[F32Array] = []
    # Upper-right & right-lower quadrant of circle avoids the top-left stars and bottom-right stack count.
    for dx, dy in (
        (int(r * 0.55), -int(r * 0.55)),
        (int(r * 0.70), -int(r * 0.20)),
        (0, -int(r * 0.78)),
        (-int(r * 0.72), int(r * 0.25)),
        (0, int(r * 0.75)),
    ):
        px, py = cx + dx, cy + dy
        if 0 <= px < w and 0 <= py < h:
            pts.append(frame[py, px].astype(np.float32))
    if not pts:
        return "common"
    # Pick the sample closest to any known rarity swatch (rejects foreground creature pixels).
    best_tier: RarityTier = "common"
    best_dist = float("inf")
    for p in pts:
        for tier, swatch in RARITY_BGR_SWATCHES.items():
            d = float(np.linalg.norm(p - np.asarray(swatch, dtype=np.float32)))
            if d < best_dist:
                best_dist = d
                best_tier = tier
    return best_tier


def detect_bag_slots(frame: Frame) -> list[BagSlot]:
    """Detect all occupied circular item slots in the visible backpack grid (row-major)."""
    if frame.ndim != 3 or frame.shape[0] < 360 or frame.shape[1] < 640:
        return []
    h, w = frame.shape[:2]
    gx, gy, gw, gh = BAG_GRID_ROI
    x0, y0 = max(0, min(w - 1, gx)), max(0, min(h - 1, gy))
    x1, y1 = max(x0 + 1, min(w, gx + gw)), max(y0 + 1, min(h, gy + gh))
    panel = frame[y0:y1, x0:x1]
    if panel.size == 0:
        return []

    bg = _sample_panel_bg(frame)
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    # Exclude the bright cream-white selection halo so a selected slot never merges with neighbors.
    selection_ring = (hsv[:, :, 2] >= 238) & (hsv[:, :, 1] <= 38)
    diff = np.linalg.norm(panel.astype(np.float32) - bg, axis=2)
    mask = ((diff > 18.0) & (~selection_ring)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), dtype=np.uint8))

    n_cc, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    raw: list[BagSlot] = []
    for i in range(1, n_cc):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        # Circular slot bounding box in 1280x720 is ~57x52 (16:10) to ~62x62 (16:9), area ~2200..3600.
        if not (1200 <= area <= 5500 and 38 <= bw <= 78 and 38 <= bh <= 78):
            continue
        aspect = bw / float(max(1, bh))
        if not (0.72 <= aspect <= 1.38):
            continue
        cx = int(round(float(centroids[i][0]) + x0))
        cy = int(round(float(centroids[i][1]) + y0))
        # Verify the slot interior genuinely differs from empty-slot faint circles (empty <= 4, occupied >= 28).
        r_chk = max(10, min(20, min(bw, bh) // 3))
        sub = frame[max(0, cy - r_chk) : min(h, cy + r_chk), max(0, cx - r_chk) : min(w, cx + r_chk)]
        if sub.size == 0:
            continue
        mean_diff = float(np.linalg.norm(sub.astype(np.float32) - bg, axis=2).mean())
        if mean_diff < 18.0:
            continue
        hint = _estimate_slot_rarity_hint(frame, cx, cy, min(bw, bh) // 2)
        raw.append(BagSlot(cx=cx, cy=cy, width=bw, height=bh, area=area, rarity_hint=hint))

    if not raw:
        return []
    # Cluster into rows (slots in the same row are within ~24px vertically despite curved layout).
    raw.sort(key=lambda s: s.cy)
    rows: list[list[BagSlot]] = []
    for slot in raw:
        if rows and abs(slot.cy - rows[-1][0].cy) <= 26:
            rows[-1].append(slot)
        else:
            rows.append([slot])
    ordered: list[BagSlot] = []
    for row in rows:
        row.sort(key=lambda s: s.cx)
        ordered.extend(row)
    return ordered


def is_detail_card_visible(frame: Frame) -> bool:
    """Check whether the cream detail oval on the left of the bag is currently open."""
    if frame.ndim != 3 or frame.shape[0] < 360 or frame.shape[1] < 640:
        return False
    # Sample interior cream area of the detail oval (below the item icon & above buttons).
    patches = (
        frame[315:365, 610:665],
        frame[315:365, 790:840],
    )
    for patch in patches:
        if patch.size == 0:
            return False
        med = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
        if float(np.linalg.norm(med - PANEL_CREAM_BGR)) > 26.0:
            return False
    return True


def count_detail_stars(frame: Frame) -> int:
    """Count the bright four-pointed cream stars (0..3) along the detail card's left rim.

    On real captures each star has a very bright cream interior (V >= 242, S <= 75)
    spanning ~80..150 px, surrounded by a darker olive/brown outline that separates it
    from both the cream oval and outdoor snow/beach backgrounds.
    """
    if not is_detail_card_visible(frame):
        return 0
    h, w = frame.shape[:2]
    rx, ry, rw, rh = DETAIL_STARS_ROI
    x0, y0 = max(0, min(w - 1, rx)), max(0, min(h - 1, ry))
    x1, y1 = max(x0 + 1, min(w, rx + rw)), max(y0 + 1, min(h, ry + rh))
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return 0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Bright cream star body: high V, low-to-moderate S, slightly warm (R >= B - 5).
    b = roi[:, :, 0].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    bright = ((hsv[:, :, 2] >= 240) & (hsv[:, :, 1] <= 75) & (r >= b - 4)).astype(np.uint8)
    n_cc, _, stats, centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)

    stars: list[tuple[float, float]] = []
    for i in range(1, n_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if not (45 <= area <= 260 and 8 <= bw <= 26 and 8 <= bh <= 26):
            continue
        aspect = bw / float(max(1, bh))
        if not (0.60 <= aspect <= 1.65):
            continue
        cx = float(centroids[i][0]) + x0
        cy = float(centroids[i][1]) + y0
        # Verify the star sits on the detail oval's left curve (just right of the star is cream oval).
        chk_x0 = min(w - 1, int(round(cx + 12)))
        chk_x1 = min(w, chk_x0 + 18)
        chk_y0 = max(0, int(round(cy)) - 4)
        chk_y1 = min(h, int(round(cy)) + 5)
        right_patch = frame[chk_y0:chk_y1, chk_x0:chk_x1]
        if right_patch.size == 0:
            continue
        right_med = np.median(right_patch.reshape(-1, 3), axis=0).astype(np.float32)
        if float(np.linalg.norm(right_med - PANEL_CREAM_BGR)) > 36.0:
            continue
        stars.append((cx, cy))

    return min(3, len(stars))


def detect_detail_rarity(frame: Frame, *, fallback: RarityTier = "common") -> RarityTier:
    """Detect item rarity from the horizontal colored stripe below the item name."""
    if not is_detail_card_visible(frame):
        return fallback
    h, w = frame.shape[:2]
    rx, ry, rw, rh = DETAIL_RARITY_BAR_SCAN_ROI
    x0, y0 = max(0, min(w - 1, rx)), max(0, min(h - 1, ry))
    x1, y1 = max(x0 + 1, min(w, rx + rw)), max(y0 + 1, min(h, ry + rh))
    band = frame[y0:y1, x0:x1]
    if band.size == 0:
        return fallback

    # The rarity bar is a uniform 3..6px tall horizontal line spanning the full scan width
    # whose color matches one of the 4 rarity swatches and differs cleanly from the cream card.
    row_means = band.mean(axis=1).astype(np.float32)  # (rh, 3)
    row_stds = band.std(axis=1).mean(axis=1)  # (rh,)
    best_tier: RarityTier | None = None
    best_dist = 42.0
    for r_idx in range(row_means.shape[0]):
        if float(row_stds[r_idx]) > 14.0:
            continue
        color = row_means[r_idx]
        # Skip cream background rows.
        if float(np.linalg.norm(color - PANEL_CREAM_BGR)) < 16.0:
            continue
        for tier, swatch in RARITY_BGR_SWATCHES.items():
            d = float(np.linalg.norm(color - np.asarray(swatch, dtype=np.float32)))
            if d < best_dist:
                best_dist = d
                best_tier = tier
    return best_tier if best_tier is not None else fallback


def is_backpack_vitality_exhausted_badge(frame: Frame, *, horizontal_scale: float = 1.0) -> bool:
    """Zero-OCR detector for the permanent crimson `!` vitality-exhausted badge on the HUD `E 背包` icon.

    Tightly inspects only the tree badge core `(1240, 42, 20, 19)` (`380 px`), requiring:
    1. Warm-tan backpack icon above-left (rejects menus / loading screens);
    2. True crimson pixels (`H <= 6 or H >= 170`, `S >= 120`, `R - G >= 50`, `R >= 115`) so warm
       sunset sand or orange background reflections cannot trigger;
    3. Absence of the normal green tree inside the core (`green_px <= 70` vs `250+` when healthy).
    """
    if frame.ndim != 3 or frame.shape[0] < 360 or frame.shape[1] < 640:
        return False
    h, w = frame.shape[:2]
    sx, sy = w / 1280.0, h / 720.0
    hs = max(0.4, min(1.0, float(horizontal_scale)))

    def _crop(roi: tuple[int, int, int, int]) -> Frame:
        rx, ry, rw, rh = hud_roi(roi, hs) if hs < 0.999 else roi
        x0 = max(0, min(w - 1, int(round(rx * sx))))
        y0 = max(0, min(h - 1, int(round(ry * sy))))
        x1 = max(x0 + 1, min(w, int(round((rx + rw) * sx))))
        y1 = max(y0 + 1, min(h, int(round((ry + rh) * sy))))
        return frame[y0:y1, x0:x1]

    bag_patch = _crop(HUD_BACKPACK_ICON_ROI)
    badge_patch = _crop(HUD_BACKPACK_VITALITY_BADGE_ROI)
    if bag_patch.size == 0 or badge_patch.size == 0:
        return False

    area_scale = sx * sy * hs
    bhsv = cv2.cvtColor(bag_patch, cv2.COLOR_BGR2HSV)
    tan_px = int(
        np.count_nonzero(
            (bhsv[:, :, 0] >= 12) & (bhsv[:, :, 0] <= 32) & (bhsv[:, :, 1] >= 55) & (bhsv[:, :, 2] >= 140)
        )
    )
    if tan_px < int(round(350 * area_scale)):
        return False

    hsv = cv2.cvtColor(badge_patch, cv2.COLOR_BGR2HSV)
    g_ch = badge_patch[:, :, 1].astype(np.int16)
    r_ch = badge_patch[:, :, 2].astype(np.int16)
    crimson_u8 = (
        ((hsv[:, :, 0] <= 6) | (hsv[:, :, 0] >= 170))
        & (hsv[:, :, 1] >= 120)
        & ((r_ch - g_ch) >= 50)
        & (r_ch >= 115)
    ).astype(np.uint8)
    crimson_px = int(np.count_nonzero(crimson_u8))
    if crimson_px < int(round(90 * area_scale)):
        return False

    green_px = int(
        np.count_nonzero(
            (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 95)
        )
    )
    if green_px > int(round(70 * area_scale)):
        return False

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(crimson_u8, connectivity=8)
    max_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_cc > 1 else 0
    return max_cc >= int(round(65 * area_scale))


def parse_vitality_level(text: str) -> VitalityLevel | None:
    """Parse multiplayer vitality level from OCR text of the top-left banner."""
    compact = "".join(text.split())
    if "生机值" not in compact and "生态值" not in compact:
        return None
    if "耗尽" in compact:
        return "exhausted"
    if "·低" in compact or compact.endswith("低") or "生机值低" in compact:
        return "low"
    if "·中" in compact or compact.endswith("中") or "生机值中" in compact:
        return "medium"
    if "·高" in compact or "·满" in compact or compact.endswith("高") or "生机值高" in compact:
        return "high"
    return None


def grid_diff_score(frame_a: Frame, frame_b: Frame) -> float:
    """Mean pixel difference inside the backpack grid ROI (for scroll/drop verification)."""
    if frame_a.shape != frame_b.shape or frame_a.ndim != 3:
        return 0.0
    gx, gy, gw, gh = BAG_GRID_ROI
    h, w = frame_a.shape[:2]
    x0, y0 = max(0, min(w - 1, gx)), max(0, min(h - 1, gy))
    x1, y1 = max(x0 + 1, min(w, gx + gw)), max(y0 + 1, min(h, gy + gh))
    a = frame_a[y0:y1, x0:x1]
    b = frame_b[y0:y1, x0:x1]
    if a.size == 0:
        return 0.0
    return float(np.mean(cv2.absdiff(a, b)))


_MOVE_RING: tuple[str, ...] = ("left", "backward", "right", "forward")
_MOVE_TIE_ORDER: tuple[str, ...] = ("backward", "left", "right", "forward")


def _spiral_primary_dir(attempt_index: int) -> str:
    """Return the primary direction for `attempt_index` along a non-revisiting expanding spiral."""
    remaining = max(0, int(attempt_index))
    leg = 0
    while True:
        leg_len = (leg // 2) + 1
        if remaining < leg_len:
            return _MOVE_RING[leg % 4]
        remaining -= leg_len
        leg += 1


def _spiral_direction_order(attempt_index: int) -> tuple[str, ...]:
    primary = _spiral_primary_dir(attempt_index)
    idx = _MOVE_RING.index(primary)
    return _MOVE_RING[idx:] + _MOVE_RING[:idx]


def ocean_away_direction_order_or_none(
    ocean_mask: Frame | None,
) -> tuple[str, ...] | None:
    """Order WASD directions away from the dominant ocean mass, or `None` if no reliable ocean."""
    if ocean_mask is None or ocean_mask.ndim != 2 or ocean_mask.size == 0:
        return None
    h, w = ocean_mask.shape
    if h < 2 or w < 2:
        return None
    ys, xs = np.nonzero(ocean_mask > 0)
    if xs.size == 0 or xs.size < max(6000, int(0.006 * h * w)):
        return None
    cx = (float(xs.mean()) / float(w - 1)) * 2.0 - 1.0
    cy = (float(ys.mean()) / float(h - 1)) * 2.0 - 1.0
    away_x, away_y = -cx, -cy
    if abs(away_x) < 0.06 and abs(away_y) < 0.06:
        return None
    scores = {
        "left": -away_x,
        "right": away_x,
        "forward": -away_y,
        "backward": away_y,
    }
    return tuple(
        sorted(
            _MOVE_RING,
            key=lambda direction: (-scores[direction], _MOVE_TIE_ORDER.index(direction)),
        )
    )


def ocean_away_direction_order(
    ocean_mask: Frame | None,
    *,
    attempt_index: int = 0,
) -> tuple[str, ...]:
    """Order WASD directions away from the dominant ocean mass in screen space.

    Uses the ocean mask centroid relative to the screen centre so ocean across the TOP
    yields `backward` first (inland) instead of sideways moves along the shoreline, ocean
    on the left yields `right`, ocean on the right yields `left`, and ocean at the bottom
    yields `forward`. Falls back to a non-revisiting spiral when no meaningful ocean is seen.
    """
    order = ocean_away_direction_order_or_none(ocean_mask)
    if order is None:
        return _spiral_direction_order(attempt_index)
    return order


def slot_still_occupied(frame: Frame, slot: BagSlot) -> bool:
    """Return True if the slot position still contains an item (vs empty cream circle)."""
    if frame.ndim != 3:
        return False
    h, w = frame.shape[:2]
    bg = _sample_panel_bg(frame)
    r = 16
    sub = frame[max(0, slot.cy - r) : min(h, slot.cy + r), max(0, slot.cx - r) : min(w, slot.cx + r)]
    if sub.size == 0:
        return False
    return float(np.linalg.norm(sub.astype(np.float32) - bg, axis=2).mean()) >= 18.0
