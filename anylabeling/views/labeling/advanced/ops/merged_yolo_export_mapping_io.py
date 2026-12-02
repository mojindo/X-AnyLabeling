"""Save / load merged YOLO export label mappings as YAML."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import yaml

MAPPING_SCHEMA_VERSION = 1


def mappings_by_class(
    label_to_export: Dict[str, str],
) -> Dict[str, List[str]]:
    by_class: Dict[str, List[str]] = {}
    for dataset_label, export_class in label_to_export.items():
        ds = str(dataset_label).strip()
        ex = str(export_class).strip()
        if not ds or not ex:
            continue
        by_class.setdefault(ex, []).append(ds)
    for names in by_class.values():
        names.sort(key=str.casefold)
    return dict(sorted(by_class.items(), key=lambda kv: kv[0].casefold()))


def flatten_mappings(mappings: Dict[str, Any]) -> Dict[str, str]:
    """Convert export_class -> [dataset labels] into dataset -> export_class."""
    flat: Dict[str, str] = {}
    if not isinstance(mappings, dict):
        return flat
    for export_class, labels in mappings.items():
        ex = str(export_class).strip()
        if not ex:
            continue
        if not isinstance(labels, (list, tuple)):
            continue
        for raw in labels:
            ds = str(raw).strip()
            if not ds:
                continue
            if ds in flat and flat[ds] != ex:
                raise ValueError(
                    f"Dataset label '{ds}' is assigned to both "
                    f"'{flat[ds]}' and '{ex}'."
                )
            flat[ds] = ex
    return flat


def build_mapping_document(
    *,
    classes_file: Optional[str],
    mode: str,
    export_classes: List[str],
    label_to_export: Dict[str, str],
) -> dict:
    return {
        "version": MAPPING_SCHEMA_VERSION,
        "mode": mode,
        "classes_file": classes_file or "",
        "classes": list(export_classes),
        "mappings": mappings_by_class(label_to_export),
    }


def load_mapping_document(
    path: str,
) -> Tuple[Dict[str, Any], Optional[str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        return {}, "Invalid mapping file: root must be a mapping."
    return data, None


def apply_mapping_document(
    data: dict,
    *,
    export_classes: List[str],
    known_dataset_labels: Optional[List[str]] = None,
) -> Tuple[Dict[str, str], List[str], Optional[str]]:
    """
    Return (label_to_export, warning messages, optional export mode).
    """
    warnings: List[str] = []
    valid_export = set(export_classes)

    mappings = data.get("mappings")
    if mappings is None and isinstance(data.get("mapping"), dict):
        mappings = data.get("mapping")
    if mappings is None:
        flat = data.get("label_to_export")
        if isinstance(flat, dict):
            mappings = {
                v: [k for k, val in flat.items() if val == v]
                for v in set(flat.values())
            }
    try:
        flat_map = flatten_mappings(mappings or {})
    except ValueError as exc:
        warnings.append(str(exc))
        return {}, warnings, None

    file_classes = data.get("classes")
    if isinstance(file_classes, list) and export_classes:
        file_names = [str(x).strip() for x in file_classes if str(x).strip()]
        if file_names != export_classes:
            warnings.append(
                "classes list in the mapping file differs from the loaded "
                "classes.txt; only matching export class names are applied."
            )

    known = (
        set(str(x).strip() for x in (known_dataset_labels or []) if str(x).strip())
        if known_dataset_labels is not None
        else None
    )

    applied: Dict[str, str] = {}
    skipped_export = 0
    skipped_unknown = 0
    for dataset_label, export_class in flat_map.items():
        if export_classes and export_class not in valid_export:
            skipped_export += 1
            continue
        if known is not None and dataset_label not in known:
            skipped_unknown += 1
            continue
        applied[dataset_label] = export_class

    if skipped_export:
        warnings.append(
            f"{skipped_export} mapping(s) skipped (export class not in "
            f"classes.txt)."
        )
    if skipped_unknown:
        warnings.append(
            f"{skipped_unknown} mapping(s) skipped (label not in current dataset)."
        )
    if not applied and flat_map:
        warnings.append("No mappings could be applied.")

    mode = data.get("mode")
    mode_out = mode if mode in ("hbb", "obb", "seg") else None

    return applied, warnings, mode_out


def save_mapping_document(path: str, document: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            document,
            f,
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
        )