"""Pre-flight checks before annotation compare / model evaluation batch runs."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from anylabeling.views.labeling.advanced.ops.merged_yolo_export_mapping_io import (
    flatten_mappings,
    load_mapping_document,
)
from anylabeling.views.labeling.advanced.compare.i18n import tr_preflight


def _tp(text: str) -> str:
    return tr_preflight(text)


def load_merged_label_map(
    mapping_path: str,
    classes: List[str],
) -> Tuple[Dict[str, str], List[str], Optional[str]]:
    """Load YAML mapping → dataset_label → export_class. Returns (map, warnings, error)."""
    data, err = load_mapping_document(mapping_path)
    if err:
        return {}, [], err
    mappings = data.get("mappings")
    if mappings is None and isinstance(data.get("mapping"), dict):
        mappings = data.get("mapping")
    if not mappings:
        flat = data.get("label_to_export")
        if isinstance(flat, dict):
            return dict(flat), [], None
        return {}, [], _tp("Mapping file has no mappings section.")
    try:
        flat = flatten_mappings(mappings)
    except ValueError as exc:
        return {}, [], str(exc)
    warnings: List[str] = []
    class_set = {str(c).strip() for c in classes if str(c).strip()}
    file_classes = data.get("classes")
    if isinstance(file_classes, list) and class_set:
        file_names = [str(x).strip() for x in file_classes if str(x).strip()]
        if file_names and file_names != list(classes):
            warnings.append(
                _tp(
                    "classes in the mapping file differ from the selected "
                    "classes.txt."
                )
            )
    applied = {
        ds: ex
        for ds, ex in flat.items()
        if not class_set or ex in class_set
    }
    skipped = len(flat) - len(applied)
    if skipped:
        warnings.append(
            _tp("%1 mapping(s) point to export classes not in classes.txt.").replace(
                "%1", str(skipped)
            )
        )
    if flat and not applied:
        warnings.append(_tp("No mappings apply to the selected classes.txt."))
    return applied, warnings, None


def preflight_compare_batch(
    *,
    merged_mode: bool,
    classes: List[str],
    gt_labels: Set[str],
    label_to_export: Optional[Dict[str, str]] = None,
    gt_label_counts: Optional[Dict[str, int]] = None,
) -> Tuple[Optional[str], List[str]]:
    """
    Return (blocking_error, warnings). *warnings* need explicit user continue.
    """
    class_set = {str(c).strip() for c in classes if str(c).strip()}
    if not class_set:
        return _tp("classes.txt is empty."), []

    warnings: List[str] = []
    label_to_export = dict(label_to_export or {})
    counts = gt_label_counts or {}

    if merged_mode:
        if not label_to_export:
            return _tp("Merged export mode requires a valid label mapping."), []
        export_in_map = {ex for ex in label_to_export.values() if ex}
        extra_in_txt = class_set - export_in_map
        missing_in_txt = export_in_map - class_set
        if extra_in_txt:
            names = ", ".join(sorted(extra_in_txt)[:12]) + (
                "…" if len(extra_in_txt) > 12 else ""
            )
            warnings.append(
                _tp(
                    "classes.txt has names not used as export classes in the "
                    "mapping: %1"
                ).replace("%1", names)
            )
        if missing_in_txt:
            names = ", ".join(sorted(missing_in_txt)[:12]) + (
                "…" if len(missing_in_txt) > 12 else ""
            )
            warnings.append(
                _tp(
                    "Mapping defines export classes missing from classes.txt: %1"
                ).replace("%1", names)
            )
        skipped: List[str] = []
        for lbl in sorted(gt_labels):
            if lbl and lbl not in label_to_export:
                skipped.append(lbl)
        if skipped:
            parts = []
            for lbl in skipped[:20]:
                n = counts.get(lbl, 0)
                if n:
                    parts.append(f"{lbl} ({n} boxes)")
                else:
                    parts.append(lbl)
            tail = "…" if len(skipped) > 20 else ""
            summary = ", ".join(parts) + tail
            warnings.append(
                _tp("GT labels not listed in the mapping will be skipped: %1").replace(
                    "%1", summary
                )
            )
    else:
        overlap = gt_labels & class_set
        if gt_labels and not overlap:
            warnings.append(
                _tp(
                    "No GT label names appear in classes.txt (fine-grained GT with "
                    "merged classes.txt?). Enable merged export mode or fix "
                    "classes.txt."
                )
            )
        skipped_gt = gt_labels - class_set
        if skipped_gt:
            parts = []
            for lbl in sorted(skipped_gt)[:20]:
                n = counts.get(lbl, 0)
                parts.append(f"{lbl} ({n} boxes)" if n else lbl)
            summary = ", ".join(parts) + (
                "…" if len(skipped_gt) > 20 else ""
            )
            warnings.append(
                _tp("GT labels outside classes.txt will not participate: %1").replace(
                    "%1", summary
                )
            )
        unused_train = class_set - gt_labels
        if unused_train:
            warnings.append(
                _tp(
                    "classes.txt includes classes with no GT boxes in this project; "
                    "predictions for them will still be checked for misses."
                )
            )

    return None, warnings