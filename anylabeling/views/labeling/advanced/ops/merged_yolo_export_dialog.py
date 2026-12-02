"""Map many dataset labels to fewer YOLO classes, then run standard YOLO export."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from anylabeling.views.labeling.advanced.ops.label_jump import (
    collect_available_labels_with_counts,
    fuzzy_match_label,
)
from anylabeling.views.labeling.advanced.ops.merged_yolo_export_mapping_io import (
    apply_mapping_document,
    build_mapping_document,
    load_mapping_document,
    save_mapping_document,
)
from anylabeling.views.labeling.label_converter import LabelConverter
from anylabeling.views.labeling.utils import export as export_utils
from anylabeling.views.labeling.utils.style import (
    get_cancel_btn_style,
    get_dialog_style,
    get_lineedit_style,
    get_ok_btn_style,
)


def open_merged_yolo_export_dialog(parent) -> None:
    dlg = MergedYoloExportDialog(parent)
    dlg.exec()


class MergedYoloExportDialog(QDialog):
    """Pick classes.txt, assign each export class a disjoint set of dataset labels."""

    _MODES = (
        ("hbb", "HBB (det)"),
        ("obb", "OBB"),
        ("seg", "SEG"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._parent = parent
        self.setWindowTitle(self.tr("Merged YOLO Export"))
        self.setMinimumSize(720, 520)
        self.setStyleSheet(get_dialog_style())

        self._classes_path: Optional[str] = None
        self._export_classes: List[str] = []
        self._dataset_labels: List[Tuple[str, int]] = []
        # dataset label -> export class name
        self._label_to_export: Dict[str, str] = {}
        self._current_export_class: Optional[str] = None
        self._syncing = False

        self._build_ui()
        self._reload_dataset_labels()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        tip = QLabel(
            self.tr(
                "Choose a classes.txt (export class order = YOLO class id). "
                "For each export class, check dataset labels to merge into it. "
                "Each dataset label can belong to at most one export class. "
                "Unmapped labels are omitted from export."
            )
        )
        tip.setWordWrap(True)
        layout.addWidget(tip)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel(self.tr("Format:")))
        self.mode_combo = QComboBox()
        for mode_id, label in self._MODES:
            self.mode_combo.addItem(label, mode_id)
        mode_row.addWidget(self.mode_combo)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        classes_row = QHBoxLayout()
        classes_row.addWidget(QLabel(self.tr("classes.txt:")))
        self.classes_edit = QLineEdit()
        self.classes_edit.setReadOnly(True)
        self.classes_edit.setStyleSheet(get_lineedit_style())
        classes_row.addWidget(self.classes_edit, 1)
        browse_classes = QPushButton(self.tr("Browse…"))
        browse_classes.setStyleSheet(get_cancel_btn_style())
        browse_classes.clicked.connect(self._browse_classes)
        classes_row.addWidget(browse_classes)
        layout.addLayout(classes_row)

        map_row = QHBoxLayout()
        self.inspect_hint = QLabel(
            self.tr("Inspection: hover an export class to see mapped dataset labels.")
        )
        self.inspect_hint.setWordWrap(True)
        map_row.addWidget(self.inspect_hint, 1)
        import_map_btn = QPushButton(self.tr("Import mapping…"))
        import_map_btn.setStyleSheet(get_cancel_btn_style())
        import_map_btn.clicked.connect(self._import_mapping)
        export_map_btn = QPushButton(self.tr("Export mapping…"))
        export_map_btn.setStyleSheet(get_cancel_btn_style())
        export_map_btn.clicked.connect(self._export_mapping)
        map_row.addWidget(import_map_btn)
        map_row.addWidget(export_map_btn)
        layout.addLayout(map_row)

        body = QHBoxLayout()
        body.setSpacing(12)

        left_col = QVBoxLayout()
        left_col.addWidget(QLabel(self.tr("Export classes")))
        self.export_class_list = QListWidget()
        self.export_class_list.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.export_class_list.currentRowChanged.connect(
            self._on_export_class_changed
        )
        self.export_class_list.setMouseTracking(True)
        self.export_class_list.viewport().setMouseTracking(True)
        left_col.addWidget(self.export_class_list, 1)
        body.addLayout(left_col, 1)

        right_col = QVBoxLayout()
        self.assign_title = QLabel()
        right_col.addWidget(self.assign_title)

        search_row = QHBoxLayout()
        search_row.addWidget(QLabel(self.tr("Search:")))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(self.tr("Filter dataset labels…"))
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setStyleSheet(get_lineedit_style())
        self.search_edit.textChanged.connect(self._apply_label_filter)
        search_row.addWidget(self.search_edit, 1)
        right_col.addLayout(search_row)

        self.dataset_label_list = QListWidget()
        self.dataset_label_list.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection
        )
        self.dataset_label_list.itemChanged.connect(self._on_label_item_changed)
        right_col.addWidget(self.dataset_label_list, 1)
        body.addLayout(right_col, 2)

        layout.addLayout(body, 1)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel = QPushButton(self.tr("Cancel"))
        cancel.setStyleSheet(get_cancel_btn_style())
        cancel.clicked.connect(self.reject)
        export_btn = QPushButton(self.tr("Export…"))
        export_btn.setStyleSheet(get_ok_btn_style())
        export_btn.clicked.connect(self._on_export)
        btn_row.addWidget(cancel)
        btn_row.addWidget(export_btn)
        layout.addLayout(btn_row)

        self._update_status()

    def _reload_dataset_labels(self) -> None:
        parent = self._parent
        seed: List[str] = []
        if parent is not None and hasattr(parent, "unique_label_list"):
            ulist = parent.unique_label_list
            for row in range(ulist.count()):
                item = ulist.item(row)
                label = item.data(Qt.ItemDataRole.UserRole)
                if label is not None and str(label).strip():
                    seed.append(str(label).strip())

        image_list = list(getattr(parent, "image_list", []) or [])
        output_dir = getattr(parent, "output_dir", None)
        self._dataset_labels = collect_available_labels_with_counts(
            image_list, output_dir=output_dir, seed_labels=seed
        )

    def _browse_classes(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Select classes file"),
            self.classes_edit.text() or "",
            self.tr("Classes Files (*.txt);;All Files (*)"),
        )
        if not path:
            return
        self._load_classes_file(path)

    def _load_classes_file(self, path: str) -> None:
        try:
            classes = LabelConverter(classes_file=path).classes
        except Exception as exc:
            QMessageBox.warning(
                self,
                self.tr("Merged YOLO Export"),
                self.tr("Failed to load classes file:\n{}").format(str(exc)),
            )
            return
        if not classes:
            QMessageBox.warning(
                self,
                self.tr("Merged YOLO Export"),
                self.tr("The classes file is empty."),
            )
            return
        self._classes_path = path
        self.classes_edit.setText(path)
        self._export_classes = list(classes)
        # Drop mappings to classes no longer in the file
        valid = set(self._export_classes)
        self._label_to_export = {
            k: v for k, v in self._label_to_export.items() if v in valid
        }
        self._fill_export_class_list()
        if self._export_classes:
            self.export_class_list.setCurrentRow(0)

    def _fill_export_class_list(self) -> None:
        self.export_class_list.blockSignals(True)
        self.export_class_list.clear()
        for idx, name in enumerate(self._export_classes):
            mapped_n = sum(
                1 for v in self._label_to_export.values() if v == name
            )
            text = self.tr("{name} (id {idx}, {n} labels)").format(
                name=name, idx=idx, n=mapped_n
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setToolTip(self._tooltip_for_export_class(name))
            self.export_class_list.addItem(item)
        self.export_class_list.blockSignals(False)

    def _tooltip_for_export_class(self, export_name: str) -> str:
        labels = sorted(
            (
                dataset_label
                for dataset_label, owner in self._label_to_export.items()
                if owner == export_name
            ),
            key=str.casefold,
        )
        if not labels:
            return self.tr("(No dataset labels mapped)")
        max_show = 50
        shown = labels[:max_show]
        text = "\n".join(shown)
        if len(labels) > max_show:
            text += "\n" + self.tr("… and {n} more").format(
                n=len(labels) - max_show
            )
        return text

    def _on_export_class_changed(self, _row: int) -> None:
        item = self.export_class_list.currentItem()
        self._current_export_class = (
            str(item.data(Qt.ItemDataRole.UserRole)).strip()
            if item
            else None
        )
        self._refresh_dataset_label_list()
        self._update_assign_title()

    def _update_assign_title(self) -> None:
        name = self._current_export_class
        if not name:
            self.assign_title.setText(
                self.tr("Select an export class to assign dataset labels.")
            )
            return
        self.assign_title.setText(
            self.tr("Dataset labels for export class «{name}»:").format(
                name=name
            )
        )

    def _refresh_dataset_label_list(self) -> None:
        current = self._current_export_class
        self._syncing = True
        self.dataset_label_list.blockSignals(True)
        self.dataset_label_list.clear()
        for name, count in self._dataset_labels:
            owner = self._label_to_export.get(name)
            display = self.tr("{label} ({count})").format(
                label=name, count=count
            )
            if owner and owner != current:
                display += self.tr(" → {owner}").format(owner=owner)
            item = QListWidgetItem(display)
            item.setData(Qt.ItemDataRole.UserRole, name)
            flags = (
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            if owner and owner != current:
                flags = Qt.ItemFlag.ItemIsEnabled
            item.setFlags(flags)
            checked = owner == current if current else False
            item.setCheckState(
                Qt.CheckState.Checked
                if checked
                else Qt.CheckState.Unchecked
            )
            self.dataset_label_list.addItem(item)
        self.dataset_label_list.blockSignals(False)
        self._syncing = False
        self._apply_label_filter()
        self._update_status()

    def _on_label_item_changed(self, item: QListWidgetItem) -> None:
        if self._syncing or not self._current_export_class:
            return
        name = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
        if not name:
            return
        if item.checkState() == Qt.CheckState.Checked:
            self._label_to_export[name] = self._current_export_class
        else:
            if self._label_to_export.get(name) == self._current_export_class:
                del self._label_to_export[name]
        self._fill_export_class_list()
        row = self.export_class_list.currentRow()
        self._refresh_dataset_label_list()
        if row >= 0:
            self.export_class_list.setCurrentRow(row)

    def _apply_label_filter(self) -> None:
        query = self.search_edit.text().strip()
        for row in range(self.dataset_label_list.count()):
            item = self.dataset_label_list.item(row)
            name = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
            visible = fuzzy_match_label(name, query)
            item.setHidden(not visible)

    def _update_status(self) -> None:
        n = len(self._label_to_export)
        self.status_label.setText(
            self.tr("Mapped dataset labels: {n}").format(n=n)
        )

    def _dataset_label_names(self) -> List[str]:
        return [name for name, _ in self._dataset_labels]

    def _import_mapping(self) -> None:
        if not self._export_classes:
            QMessageBox.information(
                self,
                self.tr("Merged YOLO Export"),
                self.tr("Load classes.txt before importing a mapping file."),
            )
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Import mapping"),
            "",
            self.tr("YAML mapping (*.yaml *.yml);;All Files (*)"),
        )
        if not path:
            return
        data, err = load_mapping_document(path)
        if err:
            QMessageBox.warning(self, self.tr("Merged YOLO Export"), err)
            return
        applied, warnings, mode_hint = apply_mapping_document(
            data,
            export_classes=self._export_classes,
            known_dataset_labels=self._dataset_label_names(),
        )
        if mode_hint:
            idx = self.mode_combo.findData(mode_hint)
            if idx >= 0:
                self.mode_combo.setCurrentIndex(idx)
        self._label_to_export = applied
        self._fill_export_class_list()
        row = self.export_class_list.currentRow()
        if row < 0 and self._export_classes:
            self.export_class_list.setCurrentRow(0)
        elif row >= 0:
            self._on_export_class_changed(row)
        else:
            self._refresh_dataset_label_list()
        if warnings:
            QMessageBox.information(
                self,
                self.tr("Merged YOLO Export"),
                self.tr("Mapping imported with notes:\n{}").format(
                    "\n".join(warnings)
                ),
            )

    def _export_mapping(self) -> None:
        if not self._export_classes:
            QMessageBox.information(
                self,
                self.tr("Merged YOLO Export"),
                self.tr("Load classes.txt before exporting a mapping file."),
            )
            return
        if not self._label_to_export:
            QMessageBox.information(
                self,
                self.tr("Merged YOLO Export"),
                self.tr("No mappings to export."),
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("Export mapping"),
            "merged_yolo_mapping.yaml",
            self.tr("YAML mapping (*.yaml *.yml);;All Files (*)"),
        )
        if not path:
            return
        if not path.lower().endswith((".yaml", ".yml")):
            path += ".yaml"
        mode = str(self.mode_combo.currentData() or "hbb")
        doc = build_mapping_document(
            classes_file=self._classes_path,
            mode=mode,
            export_classes=self._export_classes,
            label_to_export=dict(self._label_to_export),
        )
        try:
            save_mapping_document(path, doc)
        except OSError as exc:
            QMessageBox.warning(
                self,
                self.tr("Merged YOLO Export"),
                self.tr("Failed to save mapping file:\n{}").format(str(exc)),
            )
            return
        QMessageBox.information(
            self,
            self.tr("Merged YOLO Export"),
            self.tr("Mapping saved to:\n{}").format(path),
        )

    def _on_export(self) -> None:
        if not self._classes_path or not self._export_classes:
            QMessageBox.information(
                self,
                self.tr("Merged YOLO Export"),
                self.tr("Please select a valid classes.txt first."),
            )
            return
        if not self._label_to_export:
            QMessageBox.information(
                self,
                self.tr("Merged YOLO Export"),
                self.tr("Assign at least one dataset label to an export class."),
            )
            return
        mode = str(self.mode_combo.currentData())
        parent = self._parent
        if parent is None:
            return
        self.accept()
        export_utils.export_merged_yolo_annotation(
            parent,
            mode,
            self._classes_path,
            dict(self._label_to_export),
        )