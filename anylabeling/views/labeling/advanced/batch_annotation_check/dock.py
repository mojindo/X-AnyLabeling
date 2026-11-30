from __future__ import annotations

import os.path as osp
from typing import Iterable, List, Optional

from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import Qt

from collections import OrderedDict

import cv2
import numpy as np


def pixmap_from_file(path: str) -> Optional[QtGui.QPixmap]:
    """Load a pixmap; fall back to OpenCV when Qt cannot open Unicode paths."""
    if not path or not osp.isfile(path):
        return None
    pm = QtGui.QPixmap(path)
    if not pm.isNull():
        return pm
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 2:
            h, w = img.shape
            qimg = QtGui.QImage(
                img.data,
                w,
                h,
                img.strides[0],
                QtGui.QImage.Format.Format_Grayscale8,
            ).copy()
        elif img.shape[2] == 4:
            rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
            h, w = rgba.shape[:2]
            qimg = QtGui.QImage(
                rgba.data,
                w,
                h,
                rgba.strides[0],
                QtGui.QImage.Format.Format_RGBA8888,
            ).copy()
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            qimg = QtGui.QImage(
                rgb.data,
                w,
                h,
                rgb.strides[0],
                QtGui.QImage.Format.Format_RGB888,
            ).copy()
        return QtGui.QPixmap.fromImage(qimg)
    except Exception:
        return None


class AnnotationInspectorDock(QtWidgets.QDockWidget):
    # image_path, label_json_path, shape_index, shape_key
    inspectorItemClicked = QtCore.pyqtSignal(str, str, int, str)
    dockAboutToClose = QtCore.pyqtSignal()
    exportTypicalCropsRequested = QtCore.pyqtSignal()
    exportSuspectCropsRequested = QtCore.pyqtSignal()
    clearSessionCropsRequested = QtCore.pyqtSignal()
    endBatchCheckRequested = QtCore.pyqtSignal()

    _ROLE_CROP_CLICK = Qt.ItemDataRole.UserRole
    _ROLE_CROP_ORPHAN = Qt.ItemDataRole.UserRole + 1

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("BatchAnnotationCheckDock")
        self.setWindowTitle(self.tr("Batch Annotation Check"))
        self.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.setMinimumWidth(280)

        root = QtWidgets.QWidget(self)
        root_layout = QtWidgets.QVBoxLayout(root)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        self._hint = QtWidgets.QLabel(
            self.tr("Click a crop to open its image and highlight the annotation.")
        )
        self._hint.setStyleSheet("color: #666;")
        self._hint.setWordWrap(True)
        root_layout.addWidget(self._hint)

        self._typical_section = QtWidgets.QLabel(
            self.tr("Typical crops (excludes suspects)")
        )
        self._typical_section.setStyleSheet("font-weight: 600;")

        self._fp_list = QtWidgets.QListWidget()
        self._fp_list.setViewMode(QtWidgets.QListWidget.ViewMode.IconMode)
        self._fp_list.setFlow(QtWidgets.QListWidget.Flow.LeftToRight)
        self._fp_list.setWrapping(True)
        self._fp_list.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self._fp_list.setMovement(QtWidgets.QListWidget.Movement.Static)
        self._fp_list.setSpacing(8)
        self._fp_list.setIconSize(QtCore.QSize(96, 96))
        self._fp_list.setUniformItemSizes(True)
        self._fp_list.setWordWrap(True)
        self._fp_list.setVerticalScrollMode(
            QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self._fp_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._fp_list.setMinimumHeight(120)
        self._fp_list.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self._fp_list.itemClicked.connect(self._on_fp_item_clicked)

        fp_block = QtWidgets.QWidget()
        fp_block_layout = QtWidgets.QVBoxLayout(fp_block)
        fp_block_layout.setContentsMargins(0, 0, 0, 0)
        fp_block_layout.setSpacing(6)
        fp_block_layout.addWidget(self._typical_section)
        fp_block_layout.addWidget(self._fp_list, 1)

        self._suspect_hint = QtWidgets.QLabel(
            self.tr(
                "Suspect mislabels: flagged by auxiliary checks. "
                "Click to open the image and highlight the annotation."
            )
        )
        self._suspect_hint.setStyleSheet("color: #666;")
        self._suspect_hint.setWordWrap(True)

        self._suspect_list = QtWidgets.QListWidget()
        self._suspect_list.setViewMode(QtWidgets.QListWidget.ViewMode.IconMode)
        self._suspect_list.setFlow(QtWidgets.QListWidget.Flow.LeftToRight)
        self._suspect_list.setWrapping(True)
        self._suspect_list.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self._suspect_list.setMovement(QtWidgets.QListWidget.Movement.Static)
        self._suspect_list.setSpacing(8)
        self._suspect_list.setIconSize(QtCore.QSize(96, 96))
        self._suspect_list.setUniformItemSizes(True)
        self._suspect_list.setWordWrap(True)
        self._suspect_list.setVerticalScrollMode(
            QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self._suspect_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._suspect_list.setMinimumHeight(80)
        self._suspect_list.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self._suspect_list.itemClicked.connect(self._on_crop_item_clicked)

        suspect_block = QtWidgets.QWidget()
        suspect_block_layout = QtWidgets.QVBoxLayout(suspect_block)
        suspect_block_layout.setContentsMargins(0, 0, 0, 0)
        suspect_block_layout.setSpacing(6)
        suspect_block_layout.addWidget(self._suspect_hint)
        suspect_block_layout.addWidget(self._suspect_list, 1)

        self._lists_splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        self._lists_splitter.setChildrenCollapsible(False)
        self._lists_splitter.setHandleWidth(6)
        self._lists_splitter.addWidget(fp_block)
        self._lists_splitter.addWidget(suspect_block)
        self._lists_splitter.setStretchFactor(0, 1)
        self._lists_splitter.setStretchFactor(1, 1)
        self._lists_splitter.setSizes([340, 260])

        root_layout.addWidget(self._lists_splitter, 1)

        session_row = QtWidgets.QHBoxLayout()
        self._export_typical_btn = QtWidgets.QPushButton(
            self.tr("Export typical crops…")
        )
        self._export_typical_btn.setToolTip(
            self.tr(
                "Copy typical (non-suspect) session crop thumbnails to a folder."
            )
        )
        self._export_typical_btn.clicked.connect(
            self.exportTypicalCropsRequested.emit
        )
        session_row.addWidget(self._export_typical_btn)

        self._export_suspect_btn = QtWidgets.QPushButton(
            self.tr("Export suspect crops…")
        )
        self._export_suspect_btn.setToolTip(
            self.tr(
                "Copy suspect mislabel session crop thumbnails to a folder."
            )
        )
        self._export_suspect_btn.clicked.connect(
            self.exportSuspectCropsRequested.emit
        )
        session_row.addWidget(self._export_suspect_btn)

        self._clear_crops_btn = QtWidgets.QPushButton(
            self.tr("Clear session crops")
        )
        self._clear_crops_btn.setToolTip(
            self.tr("Delete all thumbnails generated in this batch-check session.")
        )
        self._clear_crops_btn.clicked.connect(
            self.clearSessionCropsRequested.emit
        )
        session_row.addWidget(self._clear_crops_btn)

        self._end_check_btn = QtWidgets.QPushButton(
            self.tr("End Batch Check")
        )
        self._end_check_btn.setToolTip(
            self.tr(
                "Close batch annotation check (you can also use the Advanced menu toggle)."
            )
        )
        self._end_check_btn.clicked.connect(self.endBatchCheckRequested.emit)
        session_row.addWidget(self._end_check_btn)
        session_row.addStretch(1)
        root_layout.addLayout(session_row)

        self.setWidget(root)

        # LRU cache for scaled QIcons to avoid disk decode on large lists.
        self._icon_cache: "OrderedDict[str, QtGui.QIcon]" = OrderedDict()
        self._icon_cache_max = 600
        self._icon_job_token = 0
        self._fp_icon_jobs: List[tuple[int, QtWidgets.QListWidgetItem, str]] = []
        self._suspect_icon_jobs: List[
            tuple[int, QtWidgets.QListWidgetItem, str]
        ] = []
        self._icon_loader_timer: Optional[QtCore.QTimer] = None
        self._fp_highlight_item: Optional[QtWidgets.QListWidgetItem] = None
        self._fp_highlight_saved_bg: Optional[QtGui.QBrush] = None

    def _icon_for_path(self, path: str) -> Optional[QtGui.QIcon]:
        if not path or not osp.isfile(path):
            return None
        icon = self._icon_cache.get(path)
        if icon is not None:
            self._icon_cache.move_to_end(path)
            return icon
        pm = pixmap_from_file(path)
        if pm is None or pm.isNull():
            return None
        pm = pm.scaled(
            96,
            96,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        icon = QtGui.QIcon(pm)
        self._icon_cache[path] = icon
        while len(self._icon_cache) > int(self._icon_cache_max):
            self._icon_cache.popitem(last=False)
        return icon

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.dockAboutToClose.emit()
        super().closeEvent(event)

    def _stop_icon_loader(self) -> None:
        if self._icon_loader_timer is not None:
            try:
                self._icon_loader_timer.stop()
            except Exception:
                pass
            self._icon_loader_timer = None

    def clear_items(self) -> None:
        self.clear_fp_highlight()
        self._icon_job_token += 1
        self._fp_icon_jobs = []
        self._suspect_icon_jobs = []
        self._stop_icon_loader()

        self._fp_list.clear()
        self._suspect_list.clear()

    def _drain_icon_jobs(self) -> None:
        token = self._icon_job_token
        batch = 24
        drained = 0
        while drained < batch and self._fp_icon_jobs:
            t, item, path = self._fp_icon_jobs.pop(0)
            if t != token:
                drained += 1
                continue
            try:
                if item.listWidget() is not self._fp_list:
                    drained += 1
                    continue
            except Exception:
                drained += 1
                continue
            ic = self._icon_for_path(path)
            if ic is not None:
                item.setIcon(ic)
            drained += 1

        while drained < batch and self._suspect_icon_jobs:
            t, item, path = self._suspect_icon_jobs.pop(0)
            if t != token:
                drained += 1
                continue
            try:
                if item.listWidget() is not self._suspect_list:
                    drained += 1
                    continue
            except Exception:
                drained += 1
                continue
            ic = self._icon_for_path(path)
            if ic is not None:
                item.setIcon(ic)
            drained += 1

        if not self._fp_icon_jobs and not self._suspect_icon_jobs:
            self._stop_icon_loader()

    def _ensure_icon_timer(self) -> None:
        if self._icon_loader_timer is None:
            self._icon_loader_timer = QtCore.QTimer(self)
            self._icon_loader_timer.setInterval(0)
            self._icon_loader_timer.timeout.connect(self._drain_icon_jobs)
            self._icon_loader_timer.start()

    def _on_crop_item_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        data = item.data(self._ROLE_CROP_CLICK)
        if not isinstance(data, tuple) or len(data) < 3:
            return
        if bool(item.data(self._ROLE_CROP_ORPHAN)):
            return
        image_path = str(data[0])
        label_json_path = str(data[1])
        shape_index = int(data[2])
        shape_key = str(data[3]) if len(data) >= 4 else ""
        self.focus_crop_thumbnail(
            image_path,
            shape_index,
            shape_key=shape_key,
            suspect_list=item.listWidget() is self._suspect_list,
        )
        self.inspectorItemClicked.emit(
            image_path, label_json_path, shape_index, shape_key
        )

    def _on_fp_item_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        self._on_crop_item_clicked(item)

    def _schedule_restore_list_scroll(
        self, list_widget: QtWidgets.QListWidget, y: int
    ) -> None:
        """Keep viewport after refresh (e.g. delete shape/crop rebuild)."""

        def _apply() -> None:
            sb = list_widget.verticalScrollBar()
            sb.setValue(min(max(0, int(y)), sb.maximum()))

        QtCore.QTimer.singleShot(0, _apply)

    def _paths_same_file(self, a: str, b: str) -> bool:
        try:
            return osp.normcase(osp.normpath(osp.abspath(a))) == osp.normcase(
                osp.normpath(osp.abspath(b))
            )
        except Exception:
            return str(a) == str(b)

    def clear_fp_highlight(self) -> None:
        """Remove selection highlight from the crop grid (restore prior row background)."""
        if self._fp_highlight_item is not None:
            try:
                if self._fp_highlight_item.listWidget() == self._fp_list:
                    if self._fp_highlight_saved_bg is not None:
                        self._fp_highlight_item.setBackground(
                            self._fp_highlight_saved_bg
                        )
                    else:
                        self._fp_highlight_item.setBackground(QtGui.QBrush())
            except Exception:
                pass
        self._fp_highlight_item = None
        self._fp_highlight_saved_bg = None

    def focus_crop_thumbnail(
        self,
        image_path: str,
        shape_index: int,
        *,
        shape_key: str = "",
        suspect_list: bool = False,
    ) -> None:
        """Scroll to the matching thumbnail and highlight it."""

        if not image_path:
            return
        if not shape_key and int(shape_index) < 0:
            return

        list_widget = self._suspect_list if suspect_list else self._fp_list

        def _do() -> None:
            target_si = int(shape_index)
            target_key = str(shape_key or "")
            self.clear_fp_highlight()
            for row in range(list_widget.count()):
                lw_item = list_widget.item(row)
                if lw_item is None:
                    continue
                if bool(lw_item.data(self._ROLE_CROP_ORPHAN)):
                    continue
                data = lw_item.data(self._ROLE_CROP_CLICK)
                if not isinstance(data, tuple) or len(data) < 3:
                    continue
                ip, _lj, si = data[0], data[1], data[2]
                sk = str(data[3]) if len(data) >= 4 else ""
                if not self._paths_same_file(str(ip), str(image_path)):
                    continue
                if target_key:
                    if sk != target_key:
                        continue
                elif int(si) != target_si:
                    continue
                self._fp_highlight_saved_bg = lw_item.background()
                self._fp_highlight_item = lw_item
                lw_item.setBackground(
                    QtGui.QBrush(QtGui.QColor(70, 150, 255, 140))
                )
                list_widget.setCurrentItem(lw_item)
                list_widget.scrollToItem(
                    lw_item,
                    QtWidgets.QAbstractItemView.ScrollHint.PositionAtCenter,
                )
                return

        QtCore.QTimer.singleShot(0, _do)

    def focus_fp_crop(
        self, image_path: str, shape_index: int, *, shape_key: str = ""
    ) -> None:
        self.focus_crop_thumbnail(
            image_path, shape_index, shape_key=shape_key, suspect_list=False
        )

    def mark_fp_orphans_by_keys(self, shape_keys: Iterable[str]) -> None:
        """Gray out crop tiles whose shapes were deleted — no list rebuild."""
        keys = {str(k) for k in (shape_keys or []) if str(k)}
        if not keys:
            return
        for list_widget in (self._fp_list, self._suspect_list):
            for row in range(list_widget.count()):
                lw_item = list_widget.item(row)
                if lw_item is None:
                    continue
                data = lw_item.data(self._ROLE_CROP_CLICK)
                if not isinstance(data, tuple) or len(data) < 4:
                    continue
                sk = str(data[3] or "")
                if sk not in keys:
                    continue
                lw_item.setData(self._ROLE_CROP_ORPHAN, True)
                lw_item.setBackground(
                    QtGui.QBrush(QtGui.QColor(120, 120, 120, 90))
                )
                tip = lw_item.toolTip() or ""
                if "deleted" not in tip.lower():
                    lw_item.setToolTip(
                        (tip + "\n" if tip else "")
                        + self.tr("Annotation deleted (crop kept for reference)")
                    )
                if self._fp_highlight_item is lw_item:
                    self._fp_highlight_item = None
                    self._fp_highlight_saved_bg = None

    def set_items(self, items: Iterable[object]) -> None:
        """
        items should provide fields:
          - image_path, label_json_path, shape_index, crop_path, label (optional)
          - shape_key (optional but preferred for stable binding)
        """
        self.clear_fp_highlight()
        fp_scroll_y = self._fp_list.verticalScrollBar().value()
        self._fp_list.clear()
        self._fp_icon_jobs = []
        self._stop_icon_loader()
        token = self._icon_job_token

        item_list = sorted(
            list(items),
            key=lambda it: (
                str(getattr(it, "label", "")).lower(),
                str(getattr(it, "image_path", "")),
            ),
        )

        for it in item_list:
            try:
                image_path = getattr(it, "image_path")
                label_json_path = getattr(it, "label_json_path")
                shape_index = int(getattr(it, "shape_index"))
                crop_path = getattr(it, "crop_path")
                label = str(getattr(it, "label", ""))
                shape_key = str(getattr(it, "shape_key", "") or "")
                if not shape_key:
                    from anylabeling.views.labeling.advanced.batch_annotation_check.cropper import (
                        make_shape_key,
                    )

                    shape_key = make_shape_key(
                        label=label,
                        shape_type=getattr(it, "shape_type", ""),
                        bbox=getattr(it, "bbox", None),
                    )
            except Exception:
                continue

            base = osp.basename(str(image_path))
            short = base if len(base) <= 18 else base[:15] + "…"
            text = f"{label}\n{short}" if label else short

            lw_item = QtWidgets.QListWidgetItem(text)
            lw_item.setTextAlignment(
                int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            )
            lw_item.setSizeHint(QtCore.QSize(110, 124))
            lw_item.setData(
                self._ROLE_CROP_CLICK,
                (
                    str(image_path),
                    str(label_json_path),
                    int(shape_index),
                    str(shape_key),
                ),
            )
            lw_item.setData(self._ROLE_CROP_ORPHAN, False)
            tip_lines = [str(image_path), str(crop_path)]
            lw_item.setToolTip("\n".join(tip_lines))

            if crop_path:
                self._fp_icon_jobs.append((token, lw_item, str(crop_path)))
            self._fp_list.addItem(lw_item)

        self._schedule_restore_list_scroll(self._fp_list, fp_scroll_y)

        if self._fp_icon_jobs:
            self._ensure_icon_timer()

    def set_suspect_items(self, items: Iterable[object]) -> None:
        suspect_scroll_y = self._suspect_list.verticalScrollBar().value()
        self._suspect_list.clear()
        self._suspect_icon_jobs = []
        token = self._icon_job_token

        item_list = sorted(
            list(items),
            key=lambda it: (
                str(getattr(it, "label", "")).lower(),
                str(getattr(it, "image_path", "")),
            ),
        )

        for it in item_list:
            try:
                image_path = getattr(it, "image_path")
                label_json_path = getattr(it, "label_json_path")
                shape_index = int(getattr(it, "shape_index"))
                crop_path = getattr(it, "crop_path")
                label = str(getattr(it, "label", ""))
                shape_key = str(getattr(it, "shape_key", "") or "")
            except Exception:
                continue

            base = osp.basename(str(image_path))
            short = base if len(base) <= 18 else base[:15] + "…"
            text = f"{label}\n{short}" if label else short

            lw_item = QtWidgets.QListWidgetItem(text)
            lw_item.setTextAlignment(
                int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            )
            lw_item.setSizeHint(QtCore.QSize(110, 124))
            lw_item.setData(
                self._ROLE_CROP_CLICK,
                (
                    str(image_path),
                    str(label_json_path),
                    int(shape_index),
                    str(shape_key),
                ),
            )
            lw_item.setData(self._ROLE_CROP_ORPHAN, False)
            tip_lines = [str(image_path), str(crop_path)]
            reason = getattr(it, "stat_reason", None)
            if reason:
                tip_lines.append(str(reason))
            lw_item.setToolTip("\n".join(tip_lines))
            lw_item.setBackground(QtGui.QBrush(QtGui.QColor(255, 140, 60, 100)))

            if crop_path:
                self._suspect_icon_jobs.append(
                    (token, lw_item, str(crop_path))
                )
            self._suspect_list.addItem(lw_item)

        self._schedule_restore_list_scroll(self._suspect_list, suspect_scroll_y)

        if self._suspect_icon_jobs or self._fp_icon_jobs:
            self._ensure_icon_timer()
