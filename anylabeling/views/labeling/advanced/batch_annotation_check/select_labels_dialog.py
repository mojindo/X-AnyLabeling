"""Dialog: label selection + crop settings + auxiliary check options."""

from __future__ import annotations

from typing import List, Optional, Tuple

from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt

from anylabeling.views.labeling.advanced.batch_annotation_check.checks.aux_config import (
    AuxCheckConfig,
    StatOutlierConfig,
)
from anylabeling.views.labeling.advanced.batch_annotation_check.cropper import (
    CROP_MODE_HBB,
    CROP_MODE_OBB,
    CROP_MODE_SEG,
)


InspectorPickResult = Tuple[
    List[str],
    str,
    bool,
    int,
    int,
    int,
    AuxCheckConfig,
]


class SelectInspectorLabelsDialog(QtWidgets.QDialog):
    def __init__(
        self,
        parent,
        *,
        labels: List[str],
        img_total: int,
        current_index_1: int,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Select labels"))
        self.setModal(True)
        self._result: Optional[InspectorPickResult] = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        layout.addWidget(
            self._label(
                self.tr("Select one or more labels to inspect."),
            )
        )
        mode_hint = self._label(
            self.tr(
                "Crop mode: HBB = axis-aligned box; OBB = rotated box (PNG); "
                "SEG = polygon mask (PNG)."
            ),
            muted=True,
        )
        layout.addWidget(mode_hint)

        mode_row = QtWidgets.QHBoxLayout()
        self._rb_hbb = QtWidgets.QRadioButton(self.tr("HBB (horizontal box)"))
        self._rb_obb = QtWidgets.QRadioButton(self.tr("OBB (oriented box)"))
        self._rb_seg = QtWidgets.QRadioButton(self.tr("SEG (segmentation)"))
        self._rb_hbb.setChecked(True)
        mode_row.addWidget(self._rb_hbb)
        mode_row.addWidget(self._rb_obb)
        mode_row.addWidget(self._rb_seg)
        mode_row.addStretch(1)
        layout.addLayout(mode_row)

        self._obb_rectify_cb = QtWidgets.QCheckBox(
            self.tr("OBB: rectify to upright (0°/180°, HBB-like)")
        )
        self._obb_rectify_cb.setEnabled(False)
        self._rb_obb.toggled.connect(
            lambda c: self._obb_rectify_cb.setEnabled(c)
        )
        layout.addWidget(self._obb_rectify_cb)

        layout.addWidget(
            self._label(
                self.tr(
                    "Image index range (1 = first in folder, inclusive). "
                    "Only images in this range are included when building the cache."
                ),
                muted=True,
            )
        )
        range_row = QtWidgets.QHBoxLayout()
        range_row.addWidget(QtWidgets.QLabel(self.tr("From:")))
        self._spin_from = QtWidgets.QSpinBox()
        self._spin_from.setRange(1, max(1, img_total))
        self._spin_from.setValue(1)
        range_row.addWidget(self._spin_from)
        range_row.addWidget(QtWidgets.QLabel(self.tr("To:")))
        self._spin_to = QtWidgets.QSpinBox()
        self._spin_to.setRange(1, max(1, img_total))
        self._spin_to.setValue(max(1, img_total))
        range_row.addWidget(self._spin_to)
        range_row.addWidget(
            QtWidgets.QLabel(self.tr("Total: {n}").format(n=img_total))
        )
        range_row.addStretch(1)
        layout.addLayout(range_row)

        pad_row = QtWidgets.QHBoxLayout()
        pad_row.addWidget(QtWidgets.QLabel(self.tr("Crop padding (px):")))
        self._spin_padding = QtWidgets.QSpinBox()
        self._spin_padding.setRange(0, 256)
        self._spin_padding.setValue(4)
        pad_row.addWidget(self._spin_padding)
        pad_row.addStretch(1)
        layout.addLayout(pad_row)

        aux_box = QtWidgets.QGroupBox(self.tr("Auxiliary checks"))
        aux_layout = QtWidgets.QVBoxLayout(aux_box)

        self._stat_cb = QtWidgets.QCheckBox(self.tr("Statistical metrics (size outliers)"))
        self._stat_cb.setChecked(True)
        self._stat_cb.setToolTip(
            self.tr(
                "Per label: relative area and aspect ratio are z-scored, "
                "binned, and grouped into dense scale modes. Tiny islands and "
                "tail distances within large islands are flagged."
            )
        )
        aux_layout.addWidget(self._stat_cb)

        stat_grid = QtWidgets.QGridLayout()
        row = 0
        stat_grid.addWidget(QtWidgets.QLabel(self.tr("Min samples per label:")), row, 0)
        self._stat_min = QtWidgets.QSpinBox()
        self._stat_min.setRange(3, 500000)
        self._stat_min.setValue(15)
        self._stat_min.setToolTip(
            self.tr(
                "Skip statistical check for this label when instance count is below this."
            )
        )
        stat_grid.addWidget(self._stat_min, row, 1)
        row += 1
        stat_grid.addWidget(
            QtWidgets.QLabel(self.tr("Min island size (instances):")), row, 0
        )
        self._stat_island = QtWidgets.QSpinBox()
        self._stat_island.setRange(1, 500000)
        self._stat_island.setValue(15)
        self._stat_island.setToolTip(
            self.tr(
                "Connected grid regions with fewer instances are treated as suspect."
            )
        )
        stat_grid.addWidget(self._stat_island, row, 1)
        row += 1
        stat_grid.addWidget(
            QtWidgets.QLabel(self.tr("Grid bins per axis:")), row, 0
        )
        self._stat_bins = QtWidgets.QSpinBox()
        self._stat_bins.setRange(4, 128)
        self._stat_bins.setValue(20)
        stat_grid.addWidget(self._stat_bins, row, 1)
        row += 1
        stat_grid.addWidget(
            QtWidgets.QLabel(self.tr("Large-island tail percentile:")), row, 0
        )
        self._stat_pct = QtWidgets.QDoubleSpinBox()
        self._stat_pct.setRange(50.0, 99.9)
        self._stat_pct.setDecimals(1)
        self._stat_pct.setValue(99.0)
        self._stat_pct.setToolTip(
            self.tr(
                "Within each large island, instances farther than this "
                "in-cluster distance percentile are also flagged."
            )
        )
        stat_grid.addWidget(self._stat_pct, row, 1)
        row += 1
        metrics_row = QtWidgets.QHBoxLayout()
        self._use_area = QtWidgets.QCheckBox(self.tr("Relative area"))
        self._use_area.setToolTip(
            self.tr(
                "Bounding-box area divided by image area (scale within the image)."
            )
        )
        self._use_aspect = QtWidgets.QCheckBox(self.tr("Aspect ratio"))
        self._use_aspect.setToolTip(
            self.tr("Long side divided by short side (shape, scale-invariant).")
        )
        self._use_area.setChecked(True)
        self._use_aspect.setChecked(True)
        metrics_row.addWidget(self._use_area)
        metrics_row.addWidget(self._use_aspect)
        stat_grid.addLayout(metrics_row, row, 0, 1, 2)
        aux_layout.addLayout(stat_grid)

        self._feature_cb = QtWidgets.QCheckBox(self.tr("Image feature check (coming soon)"))
        self._feature_cb.setEnabled(False)
        aux_layout.addWidget(self._feature_cb)

        self._vlm_cb = QtWidgets.QCheckBox(self.tr("Multimodal model check (coming soon)"))
        self._vlm_cb.setEnabled(False)
        aux_layout.addWidget(self._vlm_cb)

        layout.addWidget(aux_box)

        self._list = QtWidgets.QListWidget()
        self._list.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.MultiSelection
        )
        for t in labels:
            self._list.addItem(QtWidgets.QListWidgetItem(t))
        layout.addWidget(self._list, 1)

        btn_row = QtWidgets.QHBoxLayout()
        ok = QtWidgets.QPushButton(self.tr("OK"))
        cancel = QtWidgets.QPushButton(self.tr("Cancel"))
        ok.clicked.connect(self._accept)
        cancel.clicked.connect(self.reject)
        btn_row.addStretch(1)
        btn_row.addWidget(ok)
        btn_row.addWidget(cancel)
        layout.addLayout(btn_row)

        self.setMinimumSize(480, 580)

    def _label(self, text: str, *, muted: bool = False) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setWordWrap(True)
        if muted:
            lbl.setStyleSheet("color: #666;")
        return lbl

    def _accept(self) -> None:
        if self._spin_from.value() > self._spin_to.value():
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Batch Annotation Check"),
                self.tr(
                    "Invalid image range: start index must not be greater than end."
                ),
            )
            return
        selected = [it.text() for it in self._list.selectedItems() if it.text().strip()]
        if not selected:
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Batch Annotation Check"),
                self.tr("No labels selected."),
            )
            return
        if self._stat_cb.isChecked() and not (
            self._use_area.isChecked() or self._use_aspect.isChecked()
        ):
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Batch Annotation Check"),
                self.tr(
                    "Select at least one metric (relative area or aspect ratio)."
                ),
            )
            return
        if self._rb_obb.isChecked():
            crop_mode = CROP_MODE_OBB
        elif self._rb_seg.isChecked():
            crop_mode = CROP_MODE_SEG
        else:
            crop_mode = CROP_MODE_HBB
        obb_rectify = bool(
            self._obb_rectify_cb.isChecked() and crop_mode == CROP_MODE_OBB
        )
        stat = StatOutlierConfig(
            enabled=self._stat_cb.isChecked(),
            use_rel_area=self._use_area.isChecked(),
            use_rel_aspect=self._use_aspect.isChecked(),
            min_samples=int(self._stat_min.value()),
            min_cluster_size=int(self._stat_island.value()),
            grid_bins=int(self._stat_bins.value()),
            within_island_percentile=float(self._stat_pct.value()),
        )
        aux = AuxCheckConfig(
            stat=stat,
            feature_check_enabled=False,
            vlm_check_enabled=False,
        )
        self._result = (
            selected,
            crop_mode,
            obb_rectify,
            int(self._spin_from.value()),
            int(self._spin_to.value()),
            int(self._spin_padding.value()),
            aux,
        )
        self.accept()

    def result_data(self) -> Optional[InspectorPickResult]:
        return self._result


def prompt_select_inspector_labels(
    parent,
    *,
    labels: List[str],
    img_total: int,
    current_index_1: int,
) -> Optional[InspectorPickResult]:
    dlg = SelectInspectorLabelsDialog(
        parent,
        labels=labels,
        img_total=img_total,
        current_index_1=current_index_1,
    )
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return dlg.result_data()