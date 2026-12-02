"""Label-filtered mask display (Advanced → Instance Occlusion)."""

from __future__ import annotations

from typing import Any, FrozenSet, List, Tuple

_MASKABLE_SHAPE_TYPES = frozenset(
    {"polygon", "rectangle", "rotation", "quadrilateral", "circle"}
)


def _labeling_widget(canvas) -> Any:
    ref = getattr(canvas, "_advanced_labeling_widget_ref", None)
    if ref is None:
        return None
    return ref() if callable(ref) else None


def instance_occlusion_dialog_open(canvas) -> bool:
    """True while the Instance Occlusion panel is visible."""
    parent = _labeling_widget(canvas)
    if parent is None:
        return False
    dlg = getattr(parent, "_instance_occlusion_dialog", None)
    if dlg is None:
        return False
    try:
        return bool(dlg.isVisible())
    except RuntimeError:
        return False


def instance_occlusion_passive_canvas(canvas) -> bool:
    """Mask peel only; skip vertex/edge hover hit tests."""
    return instance_occlusion_dialog_open(canvas)


def instance_occlusion_state(canvas) -> Tuple[bool, FrozenSet[str]]:
    """Return whether instance occlusion mode is on and the selected labels."""
    parent = _labeling_widget(canvas)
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


def _mask_sort_by_area_enabled(canvas) -> bool:
    active, _ = instance_occlusion_state(canvas)
    if not active:
        return False
    parent = _labeling_widget(canvas)
    if parent is None:
        return True
    return bool(getattr(parent, "_instance_occlusion_mask_area_sort", True))


def _shape_mask_bbox_area(shape) -> float:
    try:
        rect = shape.bounding_rect()
        return float(rect.width() * rect.height())
    except Exception:
        return 0.0


def shape_mask_region_contains(shape, point) -> bool:
    """Hit test in image coords (filled mask region)."""
    st = getattr(shape, "shape_type", "")
    try:
        if st == "polygon":
            return bool(shape.make_path().contains(point))
        points = getattr(shape, "points", None) or []
        if len(points) > 1:
            return bool(shape.contains_point(point))
    except Exception:
        return False
    return False


def peel_suppressed_shape_ids_at_point(canvas, point) -> frozenset:
    """All mask shapes under *point* (multi-layer peel)."""
    out: set[int] = set()
    for shape in getattr(canvas, "shapes", None) or []:
        if not should_draw_shape_mask(shape, canvas):
            continue
        if shape_mask_region_contains(shape, point):
            out.add(id(shape))
    return frozenset(out)


def mask_shape_peel_suppressed(canvas, shape) -> bool:
    if not instance_occlusion_passive_canvas(canvas):
        return False
    suppress = getattr(canvas, "_instance_mask_peel_suppress", frozenset())
    return id(shape) in suppress


def clear_mask_peel_state(canvas) -> None:
    if getattr(canvas, "_instance_mask_peel_suppress", frozenset()):
        canvas._instance_mask_peel_suppress = frozenset()
        canvas.update()


def update_mask_peel_at_point(canvas, point) -> None:
    if not instance_occlusion_passive_canvas(canvas):
        clear_mask_peel_state(canvas)
        return
    new_ids = peel_suppressed_shape_ids_at_point(canvas, point)
    prev = getattr(canvas, "_instance_mask_peel_suppress", frozenset())
    if new_ids != prev:
        canvas._instance_mask_peel_suppress = new_ids
        canvas.update()


def mask_shapes_in_draw_order(canvas) -> List:
    """
    Shapes to paint as masks this frame.

    Instance occlusion (default): larger masks first (below), smaller on top.
    Otherwise: ``canvas.shapes`` list order.
    """
    indexed = [
        (idx, shape)
        for idx, shape in enumerate(getattr(canvas, "shapes", None) or [])
        if should_draw_shape_mask(shape, canvas)
        and not mask_shape_peel_suppressed(canvas, shape)
    ]
    if _mask_sort_by_area_enabled(canvas) and len(indexed) > 1:
        indexed.sort(
            key=lambda pair: (-_shape_mask_bbox_area(pair[1]), pair[0])
        )
    return [shape for _, shape in indexed]