"""Shared helpers for compare / model-eval configuration dialogs."""

from __future__ import annotations

import os.path as osp
from typing import Dict, List, Optional, Tuple

from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from anylabeling.views.labeling.utils.style import get_spinbox_style

from anylabeling.views.labeling.advanced.compare.annotation_compare import (
    CompareSettings,
    DetValMetrics,
    load_classes_file,
)
from anylabeling.views.labeling.advanced.compare.annotation_compare_io import (
    collect_gt_label_box_counts,
    collect_gt_labels_from_images,
)
from anylabeling.views.labeling.advanced.compare.compare_preflight import (
    load_merged_label_map,
    preflight_compare_batch,
)
from anylabeling.views.labeling.advanced.compare.i18n import (
    project_browse_start,
    tr_batch_summary,
    tr_compare_dialog,
)


def slice_image_paths_by_index_range(
    image_paths: List[str],
    from_one: int,
    to_one: int,
) -> List[str]:
    """Return inclusive 1-based slice [from_one, to_one] of image_paths."""
    if not image_paths:
        return []
    if from_one < 1 or to_one < from_one:
        return []
    start = from_one - 1
    end = min(to_one, len(image_paths))
    if start >= len(image_paths):
        return []
    return list(image_paths[start:end])


def add_merged_mapping_row(
    form,
    dialog,
    *,
    tr,
) -> Tuple[QCheckBox, QLineEdit, QPushButton]:
    merged_cb = QCheckBox(tr("Use merged-export label mapping"))
    form.addRow(tr("Mode:"), merged_cb)

    mapping_edit = QLineEdit()
    map_row = QWidget()
    map_layout = QHBoxLayout(map_row)
    map_layout.setContentsMargins(0, 0, 0, 0)
    map_layout.addWidget(mapping_edit, 1)
    map_browse = QPushButton(tr("Browse…"))
    map_layout.addWidget(map_browse)
    form.addRow(tr("Label mapping (YAML):"), map_row)

    def _sync_enabled() -> None:
        on = merged_cb.isChecked()
        mapping_edit.setEnabled(on)
        map_browse.setEnabled(on)

    merged_cb.toggled.connect(lambda _: _sync_enabled())
    _sync_enabled()

    def _browse_mapping() -> None:
        start = project_browse_start(dialog.parent_widget, mapping_edit.text())
        path, _ = QFileDialog.getOpenFileName(
            dialog,
            tr("Select label mapping YAML"),
            start or ".",
            tr("YAML files (*.yaml *.yml);;All files (*)"),
        )
        if path:
            mapping_edit.setText(path)

    map_browse.clicked.connect(_browse_mapping)
    return merged_cb, mapping_edit, map_browse


PredEdgeFilterWidgets = Tuple[
    QCheckBox,
    QDoubleSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QCheckBox,
    QCheckBox,
    QCheckBox,
]


def add_pred_edge_filter_rows(
    form: QFormLayout,
) -> PredEdgeFilterWidgets:
    """Checkbox + edge margin + aspect ratio for prediction edge filter."""
    td = tr_compare_dialog
    filter_cb = QCheckBox(
        td("Enable prediction edge filter (missed labels / false alarms only)")
    )
    filter_cb.setToolTip(
        td(
            "When enabled, edge-touching elongated predictions still match "
            "ground truth (false-label / miss checks unchanged). They will not "
            "be added as missed-label or false-alarm marks when unmatched."
        )
    )
    form.addRow(td("Prediction filter:"), filter_cb)

    params = QWidget()
    row = QHBoxLayout(params)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(QLabel(td("Edge margin (px):")))
    margin_spin = QDoubleSpinBox()
    margin_spin.setRange(0.0, 500.0)
    margin_spin.setSingleStep(1.0)
    margin_spin.setDecimals(1)
    margin_spin.setValue(5.0)
    margin_spin.setStyleSheet(get_spinbox_style())
    row.addWidget(margin_spin)
    row.addSpacing(12)
    row.addWidget(QLabel(td("Aspect ratio >")))
    aspect_spin = QDoubleSpinBox()
    aspect_spin.setRange(1.01, 50.0)
    aspect_spin.setSingleStep(0.5)
    aspect_spin.setDecimals(2)
    aspect_spin.setValue(3.0)
    aspect_spin.setStyleSheet(get_spinbox_style())
    row.addWidget(aspect_spin)
    row.addStretch(1)

    edge_row = QWidget()
    edge_layout = QHBoxLayout(edge_row)
    edge_layout.setContentsMargins(0, 0, 0, 0)
    edge_layout.addWidget(QLabel(td("Edges:")))
    edge_left_cb = QCheckBox(td("Left"))
    edge_right_cb = QCheckBox(td("Right"))
    edge_top_cb = QCheckBox(td("Top"))
    edge_bottom_cb = QCheckBox(td("Bottom"))
    edge_left_cb.setChecked(True)
    edge_right_cb.setChecked(True)
    edge_top_cb.setChecked(False)
    edge_bottom_cb.setChecked(False)
    for cb in (edge_left_cb, edge_right_cb, edge_top_cb, edge_bottom_cb):
        edge_layout.addWidget(cb)
    edge_layout.addStretch(1)

    params_box = QWidget()
    params_layout = QVBoxLayout(params_box)
    params_layout.setContentsMargins(0, 0, 0, 0)
    params_layout.setSpacing(6)
    params_layout.addWidget(params)
    params_layout.addWidget(edge_row)
    form.addRow("", params_box)

    def _sync_filter_params(enabled: bool) -> None:
        params_box.setEnabled(enabled)
        margin_spin.setEnabled(enabled)
        aspect_spin.setEnabled(enabled)
        for cb in (edge_left_cb, edge_right_cb, edge_top_cb, edge_bottom_cb):
            cb.setEnabled(enabled)

    filter_cb.toggled.connect(_sync_filter_params)
    _sync_filter_params(filter_cb.isChecked())
    return (
        filter_cb,
        margin_spin,
        aspect_spin,
        edge_left_cb,
        edge_right_cb,
        edge_top_cb,
        edge_bottom_cb,
    )


def pred_filter_settings_from_ui(
    filter_cb: QCheckBox,
    margin_spin: QDoubleSpinBox,
    aspect_spin: QDoubleSpinBox,
    edge_left_cb: QCheckBox,
    edge_right_cb: QCheckBox,
    edge_top_cb: QCheckBox,
    edge_bottom_cb: QCheckBox,
) -> Tuple[bool, float, float, bool, bool, bool, bool]:
    return (
        bool(filter_cb.isChecked()),
        float(margin_spin.value()),
        float(aspect_spin.value()),
        bool(edge_left_cb.isChecked()),
        bool(edge_right_cb.isChecked()),
        bool(edge_top_cb.isChecked()),
        bool(edge_bottom_cb.isChecked()),
    )


def pred_edge_filter_edges_valid(settings: CompareSettings) -> bool:
    if not settings.pred_edge_filter_enabled:
        return True
    return bool(
        settings.pred_edge_filter_left
        or settings.pred_edge_filter_right
        or settings.pred_edge_filter_top
        or settings.pred_edge_filter_bottom
    )


def prepare_compare_settings(
    dialog,
    *,
    base: CompareSettings,
    merged_cb: QCheckBox,
    mapping_edit: QLineEdit,
    classes_path: str,
    image_paths: List[str],
    output_dir: Optional[str],
    tr,
) -> Tuple[Optional[CompareSettings], bool]:
    """
    Validate, preflight, return (settings, ok). Shows message boxes on failure.
    """
    merged = bool(merged_cb.isChecked())
    classes = load_classes_file(classes_path)
    if not classes:
        QMessageBox.warning(
            dialog, tr("Compare"), tr("Please select a valid classes.txt file.")
        )
        return None, False

    label_to_export: Dict[str, str] = {}
    map_warnings: List[str] = []

    if merged:
        mapping_path = (mapping_edit.text() or "").strip()
        if not mapping_path or not osp.isfile(mapping_path):
            QMessageBox.warning(
                dialog,
                tr("Compare"),
                tr("Merged mode requires a label mapping YAML file."),
            )
            return None, False
        label_to_export, map_warnings, err = load_merged_label_map(
            mapping_path, classes
        )
        if err:
            QMessageBox.critical(dialog, tr("Compare"), err)
            return None, False

    gt_labels = collect_gt_labels_from_images(image_paths, output_dir)
    gt_counts = collect_gt_label_box_counts(image_paths, output_dir)
    block_err, pre_warnings = preflight_compare_batch(
        merged_mode=merged,
        classes=classes,
        gt_labels=gt_labels,
        label_to_export=label_to_export,
        gt_label_counts=gt_counts,
    )
    warnings = list(map_warnings) + list(pre_warnings)
    if block_err:
        QMessageBox.critical(dialog, tr("Compare"), block_err)
        return None, False
    if warnings:
        text = tr(
            "Please review before continuing:\n\n• "
        ) + "\n• ".join(warnings)
        reply = QMessageBox.warning(
            dialog,
            tr("Compare"),
            text,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Ok:
            return None, False

    settings = CompareSettings(
        match_mode=base.match_mode,
        match_thresh=base.match_thresh,
        dedup_ios_thresh=base.dedup_ios_thresh,
        same_class_only=base.same_class_only,
        check_fp=base.check_fp,
        check_fn=base.check_fn,
        review_mode=base.review_mode,
        merged_mode=merged,
        label_to_export=label_to_export,
        pred_edge_filter_enabled=base.pred_edge_filter_enabled,
        pred_edge_filter_margin=base.pred_edge_filter_margin,
        pred_edge_filter_aspect=base.pred_edge_filter_aspect,
        pred_edge_filter_left=base.pred_edge_filter_left,
        pred_edge_filter_right=base.pred_edge_filter_right,
        pred_edge_filter_top=base.pred_edge_filter_top,
        pred_edge_filter_bottom=base.pred_edge_filter_bottom,
    )
    return settings, True


def format_val_metrics_summary(metrics: DetValMetrics) -> str:
    mode = (metrics.match_mode or "iou").upper()
    return tr_batch_summary(
        "YOLO-val metrics (overlap=%s):\n"
        "  Precision: %s\n"
        "  Recall: %s\n"
        "  mAP50: %s\n"
        "  mAP50-95: %s\n"
        "  (%d images, %d GT, %d pred, %d class(es))"
    ) % (
        mode,
        f"{metrics.precision:.4f}",
        f"{metrics.recall:.4f}",
        f"{metrics.map50:.4f}",
        f"{metrics.map50_95:.4f}",
        metrics.num_images,
        metrics.num_gt,
        metrics.num_pred,
        metrics.num_classes,
    )


def format_batch_result_summary(result: object, *, model_eval: bool) -> str:
    st = getattr(result, "stats_total", None)
    if st is None:
        return ""
    if model_eval:
        msg = tr_batch_summary(
            "Processed %d image(s).\n"
            "Matched: %d, misses: %d, false alarms: %d.\n"
            "Backup: %s"
        ) % (
            getattr(result, "images_processed", 0),
            st.matched,
            st.suspect_fp,
            st.suspect_fn,
            getattr(result, "backup_dir", ""),
        )
    else:
        msg = tr_batch_summary(
            "Processed %d image(s).\n"
            "Matched: %d, suspect missed labels: %d, suspect false labels: %d.\n"
            "Backup: %s"
        ) % (
            getattr(result, "images_processed", 0),
            st.matched,
            st.suspect_fn,
            st.suspect_fp,
            getattr(result, "backup_dir", ""),
        )
    created = getattr(result, "created_labels", 0) or 0
    if created:
        msg += "\n" + tr_batch_summary(
            "Created %d empty label file(s) for images without JSON."
        ) % created
    val_metrics = getattr(result, "val_metrics", None)
    if val_metrics is not None:
        msg += "\n\n" + format_val_metrics_summary(val_metrics)
    errors = getattr(result, "errors", None) or []
    if errors:
        msg += "\n\n" + tr_batch_summary("%d warning(s).") % len(errors)
    return msg