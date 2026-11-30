"""Disk cache for Annotation Inspector crops."""

from __future__ import annotations

import json
import os
import os.path as osp
import shutil
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from anylabeling.config import get_work_directory
from anylabeling.views.labeling.classifier.utils import get_label_file_path
from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.advanced.batch_annotation_check.checks.aux_config import (
    AuxCheckConfig,
)
from anylabeling.views.labeling.advanced.batch_annotation_check.checks.stat_outlier import (
    run_stat_outlier_check,
)
from anylabeling.views.labeling.advanced.batch_annotation_check.cropper import (
    CROP_MODE_HBB,
    crop_output_extension,
    crop_shape_to_array,
    make_shape_key,
    read_image_bgr,
    shape_eligible_for_crop_mode,
    shape_relative_geometry,
    shape_to_bbox,
    write_crop_image,
)


@dataclass(frozen=True)
class CropItem:
    image_path: str
    label_json_path: str
    shape_index: int
    label: str
    shape_type: str
    bbox: Dict[str, int]  # xmin,ymin,xmax,ymax
    crop_path: str
    shape_key: str = ""
    stat_suspect: bool = False
    stat_reason: Optional[str] = None


def _shape_key_for_item_dict(i: Dict[str, Any]) -> str:
    key = str(i.get("shape_key") or "").strip()
    if key:
        return key
    return make_shape_key(
        label=i.get("label", ""),
        shape_type=i.get("shape_type", ""),
        points=i.get("points"),
        bbox=i.get("bbox") if isinstance(i.get("bbox"), dict) else None,
    )


def new_session_cache_dir() -> str:
    root = get_work_directory()
    sid = str(uuid.uuid4())
    return osp.join(root, "xanylabeling_data", "annotation_inspector", sid)


def _same_image_path(a: object, b: object) -> bool:
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    try:
        return osp.normcase(osp.normpath(osp.abspath(a))) == osp.normcase(
            osp.normpath(osp.abspath(b))
        )
    except Exception:
        return str(a) == str(b)


def _replace_items_for_image_keep_order(
    old_items: List[Dict[str, Any]],
    image_path: str,
    new_items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Put new_items where this image's crops were, not at the end of the list."""
    insert_pos = len(old_items)
    for i, it in enumerate(old_items):
        if isinstance(it, dict) and _same_image_path(it.get("image_path"), image_path):
            insert_pos = i
            break
    filtered = [
        it
        for it in old_items
        if isinstance(it, dict)
        and not _same_image_path(it.get("image_path"), image_path)
    ]
    return filtered[:insert_pos] + list(new_items) + filtered[insert_pos:]


def _geom_from_bbox_fallback(
    bbox: Dict[str, Any], image_w: int, image_h: int
) -> Optional[Dict[str, float]]:
    try:
        xmin = int(bbox["xmin"])
        ymin = int(bbox["ymin"])
        xmax = int(bbox["xmax"])
        ymax = int(bbox["ymax"])
    except (KeyError, TypeError, ValueError):
        return None
    iw = max(1, int(image_w))
    ih = max(1, int(image_h))
    w = float(max(0, xmax - xmin))
    h = float(max(0, ymax - ymin))
    long_px = max(w, h)
    short_px = min(w, h)
    denom = float(max(iw, ih))
    return {
        "rel_long": long_px / denom,
        "rel_short": short_px / denom,
        "rel_aspect": long_px / short_px if short_px > 1e-6 else 0.0,
        "rel_area": (w * h) / float(iw * ih),
    }


def _ensure_item_geometry(it: Dict[str, Any]) -> None:
    geom = it.get("geom")
    if isinstance(geom, dict) and geom.get("rel_area") is not None:
        return
    if isinstance(geom, dict) and geom:
        bbox = it.get("bbox")
        iw = it.get("image_w")
        ih = it.get("image_h")
        if isinstance(bbox, dict) and iw is not None and ih is not None:
            try:
                patched = _geom_from_bbox_fallback(bbox, int(iw), int(ih))
            except (TypeError, ValueError):
                patched = None
            if patched:
                geom.update(patched)
                return
    bbox = it.get("bbox")
    iw = it.get("image_w")
    ih = it.get("image_h")
    if not isinstance(bbox, dict) or iw is None or ih is None:
        return
    try:
        geom = _geom_from_bbox_fallback(bbox, int(iw), int(ih))
    except (TypeError, ValueError):
        return
    if geom:
        it["geom"] = geom


def _crop_item_from_dict(i: Dict[str, Any]) -> Optional[CropItem]:
    try:
        return CropItem(
            image_path=i["image_path"],
            label_json_path=i["label_json_path"],
            shape_index=int(i["shape_index"]),
            label=str(i.get("label", "")),
            shape_type=str(i.get("shape_type", "")),
            bbox=dict(i.get("bbox") or {}),
            crop_path=i["crop_path"],
            shape_key=_shape_key_for_item_dict(i),
            stat_suspect=bool(i.get("stat_suspect")),
            stat_reason=(
                str(i["stat_reason"]) if i.get("stat_reason") else None
            ),
        )
    except Exception:
        return None


def _clamp_padding_px(value: object, *, default: int = 4) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = int(default)
    return max(0, min(256, n))


class InspectorCache:
    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self.crops_dir = osp.join(root_dir, "crops")
        self.index_path = osp.join(root_dir, "index.json")
        self._index: Dict[str, Any] = {}
        self._index_mtime: Optional[float] = None
        os.makedirs(self.crops_dir, exist_ok=True)

    def index_padding_px(self) -> int:
        self.load_index()
        return _clamp_padding_px(self._index.get("padding_px", 4))

    def load_index(self) -> Dict[str, Any]:
        try:
            mtime = osp.getmtime(self.index_path) if osp.isfile(self.index_path) else None
        except Exception:
            mtime = None
        # Avoid re-reading index.json on every image switch if unchanged.
        if self._index and (mtime is not None) and (self._index_mtime == mtime):
            return self._index
        if osp.isfile(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as f:
                self._index = json.load(f)
            self._index_mtime = mtime
        else:
            self._index = {"version": 1, "items": []}
            self._index_mtime = None
        self._normalize_index_paths()
        return self._index

    def _normalize_index_paths(self) -> None:
        """Make imported cache portable across machines/paths."""
        idx = self._index
        if not isinstance(idx, dict):
            return
        items = idx.get("items")
        if not isinstance(items, list):
            return
        for it in items:
            if not isinstance(it, dict):
                continue
            cp = it.get("crop_path")
            if isinstance(cp, str) and cp:
                if not osp.isfile(cp):
                    bn = osp.basename(cp)
                    cand = osp.join(self.crops_dir, bn)
                    if osp.isfile(cand):
                        it["crop_path"] = cand
            ip = it.get("image_path")
            if isinstance(ip, str) and ip:
                it.setdefault("image_basename", osp.basename(ip))
    def is_valid_cache_dir(self) -> bool:
        """Best-effort validation for an imported cache directory."""
        try:
            if not osp.isdir(self.root_dir):
                return False
            if not osp.isfile(self.index_path):
                return False
            if not osp.isdir(self.crops_dir):
                return False
            idx = self.load_index()
            items = idx.get("items") if isinstance(idx, dict) else None
            return isinstance(items, list)
        except Exception:
            return False

    def save_index(self) -> None:
        os.makedirs(osp.dirname(self.index_path), exist_ok=True)
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self._index, f, indent=2, ensure_ascii=False)
        try:
            self._index_mtime = osp.getmtime(self.index_path)
        except Exception:
            self._index_mtime = None

    def get_aux_check_config(self) -> AuxCheckConfig:
        self.load_index()
        return AuxCheckConfig.from_dict(
            self._index.get("aux_check") if isinstance(self._index, dict) else None
        )

    def set_aux_check_config(self, cfg: AuxCheckConfig) -> None:
        self.load_index()
        if isinstance(self._index, dict):
            self._index["aux_check"] = cfg.to_dict()
            self.save_index()

    def apply_aux_stat_check(self, cfg: Optional[AuxCheckConfig] = None) -> Tuple[int, int]:
        """Run statistical outlier detection; returns (suspect_count, skipped_labels)."""
        self.load_index()
        if cfg is None:
            cfg = self.get_aux_check_config()
        items = self._index.get("items") or []
        if not isinstance(items, list):
            return 0, 0
        for it in items:
            if isinstance(it, dict):
                _ensure_item_geometry(it)
        n_suspect, n_skip = run_stat_outlier_check(items, cfg.stat)
        if isinstance(self._index, dict):
            self._index["aux_check"] = cfg.to_dict()
        self.save_index()
        return n_suspect, n_skip

    def _iter_crop_items(self, *, suspects_only: Optional[bool]) -> List[CropItem]:
        self.load_index()
        out: List[CropItem] = []
        for i in self._index.get("items", []) or []:
            if not isinstance(i, dict):
                continue
            flagged = bool(i.get("stat_suspect"))
            if suspects_only is True and not flagged:
                continue
            if suspects_only is False and flagged:
                continue
            item = _crop_item_from_dict(i)
            if item is not None:
                out.append(item)
        return out

    def get_typical_crop_items(self) -> List[CropItem]:
        """Crops that passed statistical review (excludes suspect mislabels)."""
        return self._iter_crop_items(suspects_only=False)

    def get_suspect_crop_items(self) -> List[CropItem]:
        """Crops flagged as suspect mislabels by auxiliary checks."""
        return self._iter_crop_items(suspects_only=True)

    def get_all_crop_items(self) -> List[CropItem]:
        """All indexed crops (typical + suspect)."""
        return self._iter_crop_items(suspects_only=None)

    def clear(self) -> None:
        try:
            shutil.rmtree(self.root_dir, ignore_errors=True)
        except Exception as e:
            logger.warning("Failed to clear inspector cache: %s", e)

    def export_to(self, dst_dir: str) -> None:
        if not dst_dir:
            return
        if osp.abspath(dst_dir) == osp.abspath(self.root_dir):
            return
        if osp.exists(dst_dir) and os.listdir(dst_dir):
            raise ValueError("Destination directory is not empty.")
        shutil.copytree(self.root_dir, dst_dir, dirs_exist_ok=True)

    def export_crops_to(
        self,
        dst_dir: str,
        *,
        suspects_only: Optional[bool] = None,
    ) -> int:
        """Copy crop thumbnails into ``dst_dir``. Returns file count.

        *suspects_only* ``False`` = typical only, ``True`` = suspects only, ``None`` = all.
        """
        if not dst_dir:
            return 0
        os.makedirs(dst_dir, exist_ok=True)
        self.load_index()
        copied = 0
        seen: set[str] = set()
        for it in self._index.get("items") or []:
            if not isinstance(it, dict):
                continue
            flagged = bool(it.get("stat_suspect"))
            if suspects_only is True and not flagged:
                continue
            if suspects_only is False and flagged:
                continue
            cp = str(it.get("crop_path") or "")
            if not cp or cp in seen or not osp.isfile(cp):
                continue
            seen.add(cp)
            dest = osp.join(dst_dir, osp.basename(cp))
            if osp.abspath(cp) == osp.abspath(dest):
                continue
            shutil.copy2(cp, dest)
            copied += 1
        return copied

    def clear_session_crops(self) -> None:
        """Remove all crop files and index entries for this session (keep cache folder)."""
        self.load_index()
        for it in self._index.get("items") or []:
            if not isinstance(it, dict):
                continue
            cp = it.get("crop_path")
            if isinstance(cp, str) and cp and osp.isfile(cp):
                try:
                    os.remove(cp)
                except Exception:
                    pass
        if isinstance(self._index, dict):
            self._index["items"] = []
            self._index.setdefault("errors", [])
        self.save_index()

    def build_index(
        self,
        image_paths: Sequence[str],
        *,
        output_dir: Optional[str],
        labels_filter: Sequence[str],
        force: bool = False,
        padding_px: int = 4,
        jpeg_quality: int = 85,
        crop_mode: str = CROP_MODE_HBB,
        obb_rectify: bool = False,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Build crops for all images for selected labels."""
        labels_set = {l for l in labels_filter if isinstance(l, str) and l}
        mode = str(crop_mode or CROP_MODE_HBB).lower()
        padding_px = _clamp_padding_px(padding_px)
        if force or not self._index:
            self._index = {"version": 1, "items": [], "errors": []}
        items: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []

        total = len(image_paths)
        for i_img, image_path in enumerate(image_paths, start=1):
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Canceled")
            if on_progress is not None:
                try:
                    on_progress(i_img, total, image_path)
                except Exception:
                    pass
            label_json_path = get_label_file_path(image_path, output_dir)
            if not osp.isfile(label_json_path):
                continue
            try:
                with open(label_json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                errors.append(
                    {"image": image_path, "label_json": label_json_path, "error": str(e)}
                )
                continue
            shapes = data.get("shapes") or []
            if not isinstance(shapes, list) or not shapes:
                continue
            iw, ih = data.get("imageWidth"), data.get("imageHeight")
            try:
                iw = int(iw)
                ih = int(ih)
            except Exception:
                iw = ih = None
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Canceled")
            try:
                img_bgr = read_image_bgr(image_path)
            except Exception as e:
                errors.append({"image": image_path, "error": str(e)})
                continue
            if iw is None or ih is None:
                ih, iw = img_bgr.shape[:2]

            base = osp.splitext(osp.basename(image_path))[0]
            for idx, s in enumerate(shapes):
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Canceled")
                try:
                    label = s.get("label")
                    if labels_set and label not in labels_set:
                        continue
                    points = s.get("points") or []
                    if not isinstance(points, list):
                        continue
                except Exception:
                    continue
                shape_type = str(s.get("shape_type", "") or "")
                if not shape_eligible_for_crop_mode(shape_type, mode):
                    continue
                crop = crop_shape_to_array(
                    img_bgr,
                    shape_type=shape_type,
                    points=points,
                    img_w=iw,
                    img_h=ih,
                    crop_mode=mode,
                    obb_rectify=bool(obb_rectify),
                    padding_px=padding_px,
                )
                if crop is None or crop.size == 0:
                    continue
                ext = crop_output_extension(mode, shape_type)
                fn = f"{base}__{idx:06d}{ext}"
                out_path = osp.join(self.crops_dir, fn)
                write_crop_image(
                    out_path,
                    crop,
                    jpeg_quality=jpeg_quality,
                )
                bbox = shape_to_bbox(points, iw, ih, padding_px=padding_px)
                if bbox is None:
                    continue
                shape_key = make_shape_key(
                    label=label,
                    shape_type=shape_type,
                    points=points,
                )
                geom = shape_relative_geometry(
                    shape_type, points, iw, ih, mode
                )
                items.append(
                    dict(
                        image_path=image_path,
                        image_basename=osp.basename(image_path),
                        label_json_path=label_json_path,
                        shape_index=idx,
                        shape_key=shape_key,
                        label=str(label),
                        shape_type=shape_type,
                        image_w=int(iw),
                        image_h=int(ih),
                        geom=geom,
                        bbox=dict(
                            xmin=bbox.xmin,
                            ymin=bbox.ymin,
                            xmax=bbox.xmax,
                            ymax=bbox.ymax,
                        ),
                        crop_path=out_path,
                        stat_suspect=False,
                    )
                )

        self._index["items"] = items
        self._index["errors"] = errors
        self._index["labels_filter"] = list(labels_set)
        self._index["crop_mode"] = mode
        self._index["obb_rectify"] = bool(obb_rectify)
        self._index["padding_px"] = int(padding_px)
        self.save_index()

    def update_for_image(
        self,
        image_path: str,
        *,
        output_dir: Optional[str],
        labels_filter: Sequence[str],
        padding_px: Optional[int] = None,
        crop_mode: Optional[str] = None,
        obb_rectify: Optional[bool] = None,
    ) -> None:
        """Rebuild cache entries for a single image."""
        self.load_index()
        if crop_mode is None:
            crop_mode = str(self._index.get("crop_mode") or CROP_MODE_HBB)
        if obb_rectify is None:
            obb_rectify = bool(self._index.get("obb_rectify"))
        if padding_px is None:
            padding_px = self.index_padding_px()
        else:
            padding_px = _clamp_padding_px(padding_px)
        snapshot = list(self._index.get("items") or [])
        self.build_index(
            [image_path],
            output_dir=output_dir,
            labels_filter=labels_filter,
            force=False,
            padding_px=padding_px,
            crop_mode=crop_mode,
            obb_rectify=bool(obb_rectify),
        )
        new_items = list(self._index.get("items") or [])
        self._index["items"] = _replace_items_for_image_keep_order(
            snapshot, image_path, new_items
        )
        self.save_index()

    def update_for_image_live(
        self,
        image_path: str,
        *,
        output_dir: Optional[str],
        labels_filter: Sequence[str],
        shapes: Sequence[Dict[str, Any]],
        image_w: int,
        image_h: int,
        padding_px: Optional[int] = None,
        jpeg_quality: int = 85,
        crop_mode: Optional[str] = None,
        obb_rectify: Optional[bool] = None,
    ) -> None:
        """Update crops for a single image from in-memory shapes (unsaved)."""
        self.load_index()
        mode = str(
            crop_mode if crop_mode is not None else self._index.get("crop_mode") or CROP_MODE_HBB
        )
        rectify = (
            bool(obb_rectify)
            if obb_rectify is not None
            else bool(self._index.get("obb_rectify"))
        )
        if padding_px is None:
            padding_px = self.index_padding_px()
        else:
            padding_px = _clamp_padding_px(padding_px)
        snapshot = list(self._index.get("items") or [])
        labels_set = {l for l in labels_filter if isinstance(l, str) and l}
        label_json_path = get_label_file_path(image_path, output_dir)

        base = osp.splitext(osp.basename(image_path))[0]
        try:
            for fn in os.listdir(self.crops_dir):
                if fn.startswith(f"{base}__") and (
                    fn.lower().endswith(".jpg") or fn.lower().endswith(".png")
                ):
                    try:
                        os.remove(osp.join(self.crops_dir, fn))
                    except Exception:
                        pass
        except Exception:
            pass

        try:
            img_bgr = read_image_bgr(image_path)
        except Exception as e:
            self._index.setdefault("errors", []).append(
                {"image": image_path, "error": str(e)}
            )
            self.save_index()
            return

        new_items: List[Dict[str, Any]] = []
        for idx, s in enumerate(shapes):
            try:
                label = s.get("label")
                if labels_set and label not in labels_set:
                    continue
                points = s.get("points") or []
                if not isinstance(points, list):
                    continue
            except Exception:
                continue
            shape_type = str(s.get("shape_type", "") or "")
            if not shape_eligible_for_crop_mode(shape_type, mode):
                continue
            crop = crop_shape_to_array(
                img_bgr,
                shape_type=shape_type,
                points=points,
                img_w=int(image_w),
                img_h=int(image_h),
                crop_mode=mode,
                obb_rectify=rectify,
                padding_px=padding_px,
            )
            if crop is None or crop.size == 0:
                continue
            ext = crop_output_extension(mode, shape_type)
            fn = f"{base}__{idx:06d}{ext}"
            out_path = osp.join(self.crops_dir, fn)
            write_crop_image(out_path, crop, jpeg_quality=jpeg_quality)
            bbox = shape_to_bbox(
                points, int(image_w), int(image_h), padding_px=padding_px
            )
            if bbox is None:
                continue
            shape_key = make_shape_key(
                label=label,
                shape_type=shape_type,
                points=points,
            )
            geom = shape_relative_geometry(
                shape_type, points, int(image_w), int(image_h), mode
            )
            new_items.append(
                dict(
                    image_path=image_path,
                    image_basename=osp.basename(image_path),
                    label_json_path=label_json_path,
                    shape_index=idx,
                    shape_key=shape_key,
                    label=str(label),
                    shape_type=shape_type,
                    image_w=int(image_w),
                    image_h=int(image_h),
                    geom=geom,
                    bbox=dict(
                        xmin=bbox.xmin,
                        ymin=bbox.ymin,
                        xmax=bbox.xmax,
                        ymax=bbox.ymax,
                    ),
                    crop_path=out_path,
                    stat_suspect=False,
                )
            )

        self._index["items"] = _replace_items_for_image_keep_order(
            snapshot, image_path, new_items
        )
        self._index["labels_filter"] = list(labels_set)
        self._index["crop_mode"] = mode
        self._index["obb_rectify"] = rectify
        self._index["padding_px"] = int(padding_px)
        self.save_index()

    def get_items_for_image(self, image_path: str) -> List[CropItem]:
        self.load_index()
        out: List[CropItem] = []
        target_base = osp.basename(image_path or "")
        for i in self._index.get("items", []) or []:
            ip = i.get("image_path")
            ib = i.get("image_basename") or (
                osp.basename(ip) if isinstance(ip, str) else ""
            )
            if ip != image_path and ib != target_base:
                continue
            item = _crop_item_from_dict(i)
            if item is not None:
                out.append(item)
        return out

