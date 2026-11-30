"""Batch annotation check handlers — bound onto LabelingWidget by advanced.bootstrap."""
from __future__ import annotations

import os.path as osp
from typing import Any, Dict, List, Optional

from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMessageBox

from anylabeling.views.labeling.advanced.batch_annotation_check.cache import (
    InspectorCache,
    new_session_cache_dir,
)
from anylabeling.views.labeling.advanced.batch_annotation_check.cropper import (
    CROP_MODE_HBB,
    CROP_MODE_OBB,
    CROP_MODE_SEG,
)
from anylabeling.views.labeling.advanced.batch_annotation_check.checks.aux_config import (
    AuxCheckConfig,
)
from anylabeling.views.labeling.advanced.batch_annotation_check.dock import (
    AnnotationInspectorDock,
)
from anylabeling.views.labeling.advanced.batch_annotation_check.select_labels_dialog import (
    prompt_select_inspector_labels,
)
from anylabeling.views.labeling.logger import logger


class InspectorBuildWorker(QtCore.QObject):
    progress = QtCore.pyqtSignal(int, int, str)
    finished = QtCore.pyqtSignal(bool, str)

    def __init__(
        self,
        *,
        cache: InspectorCache,
        image_paths: list,
        output_dir: Optional[str],
        labels_filter: list,
        crop_mode: str = CROP_MODE_HBB,
        obb_rectify: bool = False,
        padding_px: int = 4,
    ) -> None:
        super().__init__()
        self._cache = cache
        self._image_paths = image_paths
        self._output_dir = output_dir
        self._labels_filter = labels_filter
        self._crop_mode = str(crop_mode or CROP_MODE_HBB)
        self._obb_rectify = bool(obb_rectify)
        self._padding_px = max(0, min(256, int(padding_px)))
        self._cancel = False

    def request_cancel(self) -> None:
        self._cancel = True

    def _should_cancel(self) -> bool:
        return bool(self._cancel)

    @QtCore.pyqtSlot()
    def run(self) -> None:
        try:
            self._cache.build_index(
                self._image_paths,
                output_dir=self._output_dir,
                labels_filter=self._labels_filter,
                force=True,
                crop_mode=self._crop_mode,
                obb_rectify=self._obb_rectify,
                padding_px=self._padding_px,
                on_progress=lambda i, n, p: self.progress.emit(i, n, p),
                should_cancel=self._should_cancel,
            )
            self.finished.emit(True, "")
        except Exception as e:
            self.finished.emit(False, str(e))


class _BatchCheckWidgetMethods:
    """Mixin-style methods; install() attaches them to a LabelingWidget instance."""

    def toggle_annotation_inspector(self, checked: bool) -> None:
        if checked:
            self._enable_annotation_inspector()
        else:
            self._disable_annotation_inspector()


    def _enable_annotation_inspector(self) -> None:
        if self._inspector_enabled:
            return
        if not self.image_list:
            QMessageBox.information(
                self,
                self.tr("No images loaded"),
                self.tr(
                    "Please load an image folder before using Batch Annotation Check."
                ),
            )
            self.actions.batch_annotation_check.setChecked(False)
            return
        picked = self._prompt_select_inspector_labels()
        if not picked:
            self.actions.batch_annotation_check.setChecked(False)
            return
        (
            labels,
            crop_mode,
            obb_rectify,
            range_start,
            range_end,
            padding_px,
            aux_cfg,
        ) = picked
        self._inspector_crop_mode = crop_mode
        self._inspector_obb_rectify = obb_rectify
        self._inspector_range_start = int(range_start)
        self._inspector_range_end = int(range_end)
        self._inspector_padding_px = int(padding_px)
        self._inspector_aux_config = aux_cfg

        # Choose: import existing cache dir or build a new session cache.
        choice = QMessageBox(self)
        choice.setWindowTitle(self.tr("Batch Annotation Check"))
        choice.setIcon(QMessageBox.Icon.Question)
        choice.setText(
            self.tr(
                "Use an existing crop cache, or build a new cache for the selected labels?"
            )
        )
        btn_import = choice.addButton(
            self.tr("Import cache…"), QMessageBox.ButtonRole.ActionRole
        )
        btn_build = choice.addButton(
            self.tr("Build new"), QMessageBox.ButtonRole.AcceptRole
        )
        btn_cancel = choice.addButton(
            self.tr("Cancel"), QMessageBox.ButtonRole.RejectRole
        )
        choice.setDefaultButton(btn_build)
        choice.exec()

        clicked = choice.clickedButton()
        if clicked is btn_cancel:
            self.actions.batch_annotation_check.setChecked(False)
            return

        if clicked is btn_import:
            cache_dir = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                self.tr("Select Batch Annotation Check cache directory"),
                "",
                QtWidgets.QFileDialog.Option.ShowDirsOnly
                | QtWidgets.QFileDialog.Option.DontResolveSymlinks,
            )
            if not cache_dir:
                self.actions.batch_annotation_check.setChecked(False)
                return
            cache = InspectorCache(cache_dir)
            if not cache.is_valid_cache_dir():
                QMessageBox.warning(
                    self,
                    self.tr("Batch Annotation Check"),
                    self.tr(
                        "Invalid cache directory. Expect index.json and crops/ under the folder."
                    ),
                )
                self.actions.batch_annotation_check.setChecked(False)
                return
            idx = cache.load_index()
            lf = idx.get("labels_filter") if isinstance(idx, dict) else None
            self._inspector_cache = cache
            self._inspector_labels_filter = (
                [x for x in lf if isinstance(x, str) and x] if isinstance(lf, list) else list(labels)
            )
            self._inspector_crop_mode = str(
                idx.get("crop_mode") if isinstance(idx, dict) else CROP_MODE_HBB
            ) or CROP_MODE_HBB
            self._inspector_obb_rectify = bool(
                idx.get("obb_rectify") if isinstance(idx, dict) else False
            )
            try:
                self._inspector_padding_px = int(
                    idx.get("padding_px", 4) if isinstance(idx, dict) else 4
                )
            except (TypeError, ValueError):
                self._inspector_padding_px = 4
            self._inspector_padding_px = max(
                0, min(256, int(self._inspector_padding_px))
            )
            self._inspector_aux_config = cache.get_aux_check_config()
            self._run_inspector_aux_checks()
            self._inspector_enabled = True
            dock = self._ensure_inspector_dock()
            dock.show()
            self._refresh_inspector_for_current_image()
            return

        # Build new cache
        cache_dir = new_session_cache_dir()
        self._inspector_cache = InspectorCache(cache_dir)
        self._inspector_labels_filter = list(labels)
        self._start_inspector_preprocess()


    def _disable_annotation_inspector(self) -> None:
        self._inspector_enabled = False
        if self._inspector_dock is not None:
            host = self._find_dock_host()
            if host is not None:
                try:
                    host.removeDockWidget(self._inspector_dock)
                except Exception:
                    pass
            try:
                self._inspector_dock.deleteLater()
            except Exception:
                pass
            self._inspector_dock = None
        if self._inspector_progress is not None:
            try:
                self._inspector_progress.close()
            except Exception:
                pass
            self._inspector_progress = None
        if self._inspector_thread is not None:
            try:
                self._inspector_thread.quit()
                self._inspector_thread.wait(500)
            except Exception:
                pass
            self._inspector_thread = None
        self._inspector_worker = None
        if self._inspector_cache is not None:
            # keep cache for close/save prompt; disable only hides UI
            pass


    def _inspector_image_index_bounds(self) -> tuple:
        """Return (current 1-based index, total image count)."""
        total = len(self.image_list or [])
        if total <= 0:
            return 1, 0
        idx0 = 0
        if self.filename:
            try:
                idx0 = int(self.fn_to_index.get(str(self.filename), 0))
            except Exception:
                idx0 = 0
        if idx0 < 0:
            idx0 = 0
        if idx0 >= total:
            idx0 = total - 1
        return idx0 + 1, total

    def _inspector_image_paths_in_range(
        self, start_1: int, end_1: int
    ) -> list:
        paths = list(self.image_list or [])
        n = len(paths)
        if n == 0:
            return []
        start = max(1, min(int(start_1), n))
        end = max(1, min(int(end_1), n))
        if start > end:
            start, end = end, start
        return paths[start - 1 : end]

    def _prompt_select_inspector_labels(self) -> Optional[tuple]:
        labels: List[str] = []
        try:
            for i in range(self.unique_label_list.count()):
                it = self.unique_label_list.item(i)
                if it is None:
                    continue
                v = it.data(Qt.ItemDataRole.UserRole)
                if isinstance(v, str) and v.strip():
                    labels.append(v.strip())
        except Exception:
            labels = []
        cur_idx, img_total = self._inspector_image_index_bounds()
        return prompt_select_inspector_labels(
            self,
            labels=labels,
            img_total=img_total,
            current_index_1=cur_idx,
        )

    def _run_inspector_aux_checks(self) -> None:
        cache = getattr(self, "_inspector_cache", None)
        if cache is None:
            return
        aux: AuxCheckConfig = (
            getattr(self, "_inspector_aux_config", None) or AuxCheckConfig()
        )
        try:
            cache.set_aux_check_config(aux)
            if aux.stat.enabled:
                cache.apply_aux_stat_check(aux)
        except Exception as e:
            logger.warning("Auxiliary check failed: %s", e)

    def _ensure_inspector_dock(self) -> AnnotationInspectorDock:
        if self._inspector_dock is not None:
            return self._inspector_dock
        dock = AnnotationInspectorDock(self)
        dock.inspectorItemClicked.connect(self._on_inspector_item_clicked)
        dock.dockAboutToClose.connect(self._on_inspector_dock_close)
        dock.exportTypicalCropsRequested.connect(
            lambda: self._on_inspector_export_crops(suspects_only=False)
        )
        dock.exportSuspectCropsRequested.connect(
            lambda: self._on_inspector_export_crops(suspects_only=True)
        )
        dock.clearSessionCropsRequested.connect(
            self._on_inspector_clear_session_crops
        )
        dock.endBatchCheckRequested.connect(self._on_inspector_end_from_dock)
        host = self._find_dock_host()
        if host is not None:
            host.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        else:
            dock.setFloating(True)
        self._inspector_dock = dock
        return dock

    def _find_dock_host(self):
        w = self
        while w is not None:
            if hasattr(w, "addDockWidget") and hasattr(w, "removeDockWidget"):
                return w
            try:
                w = w.parent()
            except Exception:
                w = getattr(w, "parent", None)
        return None


    def _abort_inspector_build_return_to_labels(self) -> None:
        """Discard partial build cache and run label + import/build flow again."""
        self._inspector_worker = None
        self._inspector_thread = None
        if self._inspector_cache is not None:
            try:
                self._inspector_cache.clear()
            except Exception:
                pass
            self._inspector_cache = None
        self._inspector_labels_filter = []
        self._inspector_enabled = False
        try:
            self.actions.batch_annotation_check.setChecked(True)
        except Exception:
            pass
        QtCore.QTimer.singleShot(0, self._enable_annotation_inspector)


    def _start_inspector_preprocess(self) -> None:
        if self._inspector_cache is None:
            return

        range_start = int(getattr(self, "_inspector_range_start", 1) or 1)
        range_end = int(
            getattr(self, "_inspector_range_end", len(self.image_list))
            or len(self.image_list)
        )
        image_paths = self._inspector_image_paths_in_range(
            range_start, range_end
        )
        if not image_paths:
            QMessageBox.warning(
                self,
                self.tr("Batch Annotation Check"),
                self.tr("No images in the selected index range."),
            )
            self.actions.batch_annotation_check.setChecked(False)
            return

        progress = QtWidgets.QProgressDialog(
            self.tr("Building Batch Annotation Check cache..."),
            self.tr("Cancel"),
            0,
            max(1, len(image_paths)),
            self,
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        self._inspector_progress = progress

        worker = InspectorBuildWorker(
            cache=self._inspector_cache,
            image_paths=image_paths,
            output_dir=self.output_dir,
            labels_filter=list(self._inspector_labels_filter),
            crop_mode=str(
                getattr(self, "_inspector_crop_mode", None) or CROP_MODE_HBB
            ),
            obb_rectify=bool(getattr(self, "_inspector_obb_rectify", False)),
            padding_px=int(getattr(self, "_inspector_padding_px", 4) or 4),
        )
        thread = QtCore.QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_inspector_progress)
        worker.finished.connect(self._on_inspector_preprocess_done)
        # DirectConnection: worker lives on the worker thread but run() blocks its event
        # loop, so QueuedConnection would never deliver request_cancel until build finishes.
        _direct = Qt.ConnectionType.DirectConnection
        progress.canceled.connect(worker.request_cancel, _direct)
        progress.rejected.connect(worker.request_cancel, _direct)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)

        self._inspector_thread = thread
        self._inspector_worker = worker
        thread.start()


    def _on_inspector_progress(self, i: int, n: int, path: str) -> None:
        if self._inspector_progress is None:
            return
        self._inspector_progress.setMaximum(max(1, int(n)))
        self._inspector_progress.setValue(max(0, int(i)))
        self._inspector_progress.setLabelText(
            self.tr("Building cache: %d/%d\n%s") % (i, n, path)
        )


    def _on_inspector_preprocess_done(self, ok: bool, err: str) -> None:
        if self._inspector_progress is not None:
            try:
                self._inspector_progress.close()
            except Exception:
                pass
            self._inspector_progress = None

        if not ok:
            err_norm = (err or "").strip().lower()
            if err_norm in ("canceled", "cancelled"):
                self._abort_inspector_build_return_to_labels()
                return
            QMessageBox.warning(
                self,
                self.tr("Batch Annotation Check"),
                self.tr("Failed to build cache: %s") % err,
            )
            self.actions.batch_annotation_check.setChecked(False)
            return

        try:
            self._inspector_cache.set_aux_check_config(
                getattr(self, "_inspector_aux_config", None) or AuxCheckConfig()
            )
        except Exception:
            pass
        self._run_inspector_aux_checks()
        self._inspector_enabled = True
        dock = self._ensure_inspector_dock()
        dock.show()
        self._refresh_inspector_for_current_image()


    def _refresh_inspector_for_current_image(self) -> None:
        if not self._inspector_enabled or self._inspector_cache is None:
            return
        dock = self._ensure_inspector_dock()
        typical = self._inspector_cache.get_typical_crop_items()
        suspects = self._inspector_cache.get_suspect_crop_items()
        dock.set_items(typical)
        dock.set_suspect_items(suspects)


    def _inspector_live_rebuild_current_image(self) -> None:
        """Rebuild inspector crops for current image from in-memory shapes."""
        if not getattr(self, "_inspector_enabled", False) or not self._inspector_cache:
            return
        if not self.filename or not hasattr(self, "image") or self.image.isNull():
            return
        try:
            # IMPORTANT: Use canvas.shapes order so that shape_index aligns with
            # click-to-highlight logic (canvas.shapes[shape_index]).
            shapes_live = []
            for s in getattr(self.canvas, "shapes", []) or []:
                try:
                    if not getattr(s, "label", None):
                        continue
                    if s.label in (
                        AutoLabelingMode.OBJECT,
                        AutoLabelingMode.ADD,
                        AutoLabelingMode.REMOVE,
                    ):
                        continue
                    shapes_live.append(s.to_dict())
                except Exception:
                    continue
            self._inspector_cache.update_for_image_live(
                self.filename,
                output_dir=self.output_dir,
                labels_filter=list(self._inspector_labels_filter),
                shapes=shapes_live,
                image_w=int(self.image.width()),
                image_h=int(self.image.height()),
                padding_px=int(getattr(self, "_inspector_padding_px", 4) or 4),
            )
            self._run_inspector_aux_checks()
            self._refresh_inspector_for_current_image()
        except Exception:
            pass


    def _paths_refer_same_image(self, a: str, b: str) -> bool:
        try:
            return osp.normcase(osp.normpath(osp.abspath(str(a)))) == osp.normcase(
                osp.normpath(osp.abspath(str(b)))
            )
        except Exception:
            return str(a) == str(b)


    def _load_file_for_inspector_crop_nav(self, image_path: str) -> bool:
        """Switch main image for crop click without rebuilding thumbnail lists.

        ``load_file`` may return False after deferring to the file-list selection
        change (which triggers a nested ``load_file``). Keep the suppress flag
        for that nested call; clear leftovers afterward.
        """
        self._inspector_suppress_list_refresh_on_load = True
        try:
            ok = bool(self.load_file(image_path))
            if ok:
                return True
            return self._paths_refer_same_image(
                getattr(self, "filename", "") or "", image_path
            )
        finally:
            self._inspector_suppress_list_refresh_on_load = False


    def _find_shape_for_inspector_crop(
        self, *, shape_key: str, shape_index: int
    ):
        """Resolve crop → live shape by stable shape_key (not list index)."""
        from anylabeling.views.labeling.advanced.batch_annotation_check.cropper import (
            shape_bbox_key_from_shape,
            shape_key_from_shape,
        )

        shapes = list(getattr(self.canvas, "shapes", None) or [])
        key = str(shape_key or "").strip()
        if key:
            for shape in shapes:
                try:
                    if shape_key_from_shape(shape) == key:
                        return shape
                except Exception:
                    continue
            # Old cache rows may only have padded-bbox keys.
            if "\x1fb:" in key:
                try:
                    iw = int(self.image.width()) if hasattr(self, "image") else 0
                    ih = int(self.image.height()) if hasattr(self, "image") else 0
                except Exception:
                    iw, ih = 0, 0
                if iw > 0 and ih > 0:
                    for shape in shapes:
                        try:
                            if shape_bbox_key_from_shape(shape, iw, ih) == key:
                                return shape
                        except Exception:
                            continue
            return None
        # Legacy caches without shape_key: index is best-effort only.
        idx = int(shape_index)
        if 0 <= idx < len(shapes):
            return shapes[idx]
        return None

    def _on_inspector_item_clicked(
        self,
        image_path: str,
        _label_json_path: str,
        shape_index: int,
        shape_key: str = "",
    ) -> None:
        if not image_path:
            return
        if not self._paths_refer_same_image(
            getattr(self, "filename", "") or "", image_path
        ):
            if not self._load_file_for_inspector_crop_nav(image_path):
                return

        shape = self._find_shape_for_inspector_crop(
            shape_key=shape_key, shape_index=shape_index
        )
        if shape is None:
            return
        self.canvas.select_shapes([shape])
        if getattr(self.canvas, "show_masks", False):
            try:
                self.canvas.set_inspector_mask_suppressed(shape)
            except Exception:
                pass

    def _inspector_after_shapes_deleted(self, deleted_keys: list) -> None:
        """Keep crop grid as-is; only mark deleted bindings orphaned."""
        if not getattr(self, "_inspector_enabled", False):
            return
        dock = getattr(self, "_inspector_dock", None)
        if dock is None or not deleted_keys:
            return
        try:
            dock.mark_fp_orphans_by_keys(deleted_keys)
        except Exception:
            pass
        # Intentionally do NOT call _refresh_inspector_for_current_image /
        # _inspector_live_rebuild_current_image — list rebuild is too costly.


    def _on_inspector_export_crops(self, *, suspects_only: bool) -> None:
        if not self._inspector_enabled or self._inspector_cache is None:
            return
        if suspects_only:
            title = self.tr("Export suspect crop thumbnails")
            ok_tpl = self.tr("Exported %d suspect crop file(s) to:\n%s")
        else:
            title = self.tr("Export typical crop thumbnails")
            ok_tpl = self.tr("Exported %d typical crop file(s) to:\n%s")
        dst_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            title,
            "",
            QtWidgets.QFileDialog.Option.ShowDirsOnly
            | QtWidgets.QFileDialog.Option.DontResolveSymlinks,
        )
        if not dst_dir:
            return
        try:
            n = self._inspector_cache.export_crops_to(
                dst_dir, suspects_only=suspects_only
            )
        except Exception as e:
            QMessageBox.warning(
                self,
                self.tr("Batch Annotation Check"),
                self.tr("Failed to export crops: %s") % e,
            )
            return
        QMessageBox.information(
            self,
            self.tr("Batch Annotation Check"),
            ok_tpl % (n, dst_dir),
        )

    def _on_inspector_clear_session_crops(self) -> None:
        if not self._inspector_enabled or self._inspector_cache is None:
            return
        reply = QMessageBox.question(
            self,
            self.tr("Batch Annotation Check"),
            self.tr(
                "Delete all crop thumbnails built in this session? "
                "The cache folder will be kept but the grid will be cleared."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            self._inspector_cache.clear_session_crops()
        except Exception as e:
            QMessageBox.warning(
                self,
                self.tr("Batch Annotation Check"),
                self.tr("Failed to clear crops: %s") % e,
            )
            return
        self._refresh_inspector_for_current_image()

    def _on_inspector_end_from_dock(self) -> None:
        """End batch check from the dock (same as closing the panel)."""
        dock = getattr(self, "_inspector_dock", None)
        if dock is not None:
            dock.close()

    def _on_inspector_dock_close(self) -> None:
        if self._inspector_cache is not None and osp.isdir(
            self._inspector_cache.root_dir
        ):
            msg = QMessageBox(self)
            msg.setWindowTitle(self.tr("Batch Annotation Check"))
            msg.setIcon(QMessageBox.Icon.Question)
            msg.setText(self.tr("Save Annotation Inspector cache directory?"))
            btn_save = msg.addButton(
                self.tr("Save As..."), QMessageBox.ButtonRole.AcceptRole
            )
            btn_discard = msg.addButton(
                self.tr("Don't Save"), QMessageBox.ButtonRole.DestructiveRole
            )
            btn_cancel = msg.addButton(
                self.tr("Cancel"), QMessageBox.ButtonRole.RejectRole
            )
            msg.setDefaultButton(btn_save)
            msg.exec()

            clicked = msg.clickedButton()
            if clicked is btn_cancel:
                # reopen dock and keep enabled
                if self._inspector_dock is not None:
                    self._inspector_dock.show()
                try:
                    self.actions.batch_annotation_check.setChecked(True)
                except Exception:
                    pass
                return
            if clicked is btn_save:
                dst_parent = QtWidgets.QFileDialog.getExistingDirectory(
                    self,
                    self.tr("Select a directory to save cache"),
                    "",
                )
                if not dst_parent:
                    if self._inspector_dock is not None:
                        self._inspector_dock.show()
                    try:
                        self.actions.batch_annotation_check.setChecked(True)
                    except Exception:
                        pass
                    return
                base = osp.basename(self._inspector_cache.root_dir.rstrip("/\\"))
                dst_dir = osp.join(dst_parent, base)
                if osp.exists(dst_dir):
                    k = 1
                    while osp.exists(f"{dst_dir}_{k}"):
                        k += 1
                    dst_dir = f"{dst_dir}_{k}"
                try:
                    self._inspector_cache.export_to(dst_dir)
                except Exception:
                    if self._inspector_dock is not None:
                        self._inspector_dock.show()
                    try:
                        self.actions.batch_annotation_check.setChecked(True)
                    except Exception:
                        pass
                    return
                try:
                    self._inspector_cache.clear()
                except Exception:
                    pass
            else:
                try:
                    self._inspector_cache.clear()
                except Exception:
                    pass

        self._inspector_cache = None
        self._inspector_enabled = False
        try:
            self.actions.batch_annotation_check.setChecked(False)
        except Exception:
            pass

    # Help



def install(widget) -> None:
    import types

    for name in dir(_BatchCheckWidgetMethods):
        if name.startswith("_") and name not in (
            # keep private helpers
        ):
            pass
        attr = getattr(_BatchCheckWidgetMethods, name, None)
        if name.startswith("__"):
            continue
        if callable(attr):
            setattr(widget, name, types.MethodType(attr, widget))

    # Wrap delete so crop↔shape binding stays stable without refreshing the grid.
    if not getattr(widget, "_inspector_delete_wrapped", False):
        original_delete = widget.delete_selected_shape

        def _delete_selected_shape_with_inspector(self_w):
            from anylabeling.views.labeling.advanced.batch_annotation_check.cropper import (
                shape_bbox_key_from_shape,
                shape_key_from_shape,
            )

            deleted_keys = []
            try:
                shapes_to_delete = list(
                    getattr(self_w.canvas, "selected_shapes", None) or []
                )
                group_fn = getattr(
                    self_w.canvas, "_active_group_shapes", None
                )
                if callable(group_fn):
                    group = list(group_fn() or [])
                    if group:
                        shapes_to_delete = group
                iw = ih = 0
                try:
                    iw = int(self_w.image.width())
                    ih = int(self_w.image.height())
                except Exception:
                    pass
                for shape in shapes_to_delete:
                    deleted_keys.append(shape_key_from_shape(shape))
                    if iw > 0 and ih > 0:
                        deleted_keys.append(
                            shape_bbox_key_from_shape(shape, iw, ih)
                        )
            except Exception:
                deleted_keys = []
            original_delete()
            try:
                self_w._inspector_after_shapes_deleted(deleted_keys)
            except Exception:
                pass

        widget.delete_selected_shape = types.MethodType(
            _delete_selected_shape_with_inspector, widget
        )
        widget._inspector_delete_wrapped = True
