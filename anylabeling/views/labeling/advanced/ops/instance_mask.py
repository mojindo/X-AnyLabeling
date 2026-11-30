"""Label-filtered mask display (Advanced → Instance Occlusion)."""

from __future__ import annotations

from typing import FrozenSet, Tuple

_MASKABLE_SHAPE_TYPES = frozenset(
    {"polygon", "rectangle", "rotation", "quadrilateral", "circle"}
)


def instance_occlusion_state(canvas) -> Tuple[bool, FrozenSet[str]]:
    """Return whether instance occlusion mode is on and the selected labels."""
    ref = getattr(canvas, "_advanced_labeling_widget_ref", None)
    if ref is None:
        return False, frozenset()
    parent = ref()
    if parent is None:
        return False, frozenset()
    if not getattr(parent, "_instance_occlusion_active", False):
        return False, frozenset()
    raw = getattr(parent, "_instance_occlusion_labels", None) or set()
    labels = frozenset(str(x).strip() for x in raw if str(x).strip())
    return True, labels


def shape_mask_geometry_ok(shape, canvas) -> bool:
    """Same eligibility rules as View → Show Masks (geometry and visibility)."""
    if not getattr(shape, "visible", True):
        return False
    if getattr(shape, "_brush_using_mask", False):
        return False
    st = getattr(shape, "shape_type", None)
    if st not in _MASKABLE_SHAPE_TYPES:
        return False
    npts = len(getattr(shape, "points", None) or [])
    if st == "polygon" and npts < 3:
        return False
    if st in ("rectangle", "rotation", "circle") and npts < 2:
        return False
    if st == "quadrilateral" and npts < 4:
        return False
    hide_bg = getattr(canvas, "_hide_backround", False)
    selected = getattr(shape, "selected", False)
    if not ((selected or not hide_bg) and canvas.is_visible(shape)):
        return False
    return True


def mask_painting_enabled(canvas) -> bool:
    active, _ = instance_occlusion_state(canvas)
    return bool(getattr(canvas, "show_masks", False)) or active


def should_draw_shape_mask(shape, canvas) -> bool:
    """Draw mask when Show Masks is on, or instance occlusion includes this label."""
    if not shape_mask_geometry_ok(shape, canvas):
        return False
    active, allowed = instance_occlusion_state(canvas)
    if active:
        if not allowed:
            return False
        lab = str(getattr(shape, "label", "") or "").strip()
        return lab in allowed
    return bool(getattr(canvas, "show_masks", False))