"""Advanced dialog: show shape masks only for selected instance labels."""

from __future__ import annotations

from typing import List, Set

from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from anylabeling.views.labeling.advanced.ops.instance_mask import (
    clear_mask_peel_state,
)
from anylabeling.views.labeling.advanced.ops.label_jump import (
    collect_available_labels_with_counts,
    fuzzy_match_label,
)
from anylabeling.views.labeling.utils.style import (
    get_cancel_btn_style,
    get_dialog_style,
    get_lineedit_style,
)


class InstanceOcclusionDialog(QDialog):
    """Non-modal panel; selected labels use the same mask rendering as Show Masks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Instance Occlusion"))
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setModal(False)
        self.setMinimumSize(320, 360)
        self.setStyleSheet(get_dialog_style())

        self._parent = parent
        self._syncing = False
        self._build_ui()
        self.refresh_labels()

    def closeEvent(self, event) -> None:
        self._set_mode_active(False)
        parent = self._parent
        if parent is not None:
            canvas = getattr(parent, "canvas", None)
            if canvas is not None:
                clear_mask_peel_state(canvas)
        super().closeEvent(event)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 16, 16, 16)

        self._tip_label = QLabel()
        self._tip_label.setWordWrap(True)
        layout.addWidget(self._tip_label)

        search_row = QHBoxLayout()
        search_row.addWidget(QLabel(self.tr("Search:")))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(
            self.tr("Fuzzy filter labels (e.g. car, c a r, red car)…")
        )
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setStyleSheet(get_lineedit_style())
        self.search_edit.textChanged.connect(self._apply_label_filter)
        search_row.addWidget(self.search_edit, 1)
        layout.addLayout(search_row)

        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection
        )
        self.list_widget.setUniformItemSizes(True)
        self.list_widget.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.list_widget, 1)

        select_row = QHBoxLayout()
        self.select_all_btn = QPushButton(self.tr("Select All"))
        self.select_all_btn.setStyleSheet(get_cancel_btn_style())
        self.select_all_btn.clicked.connect(self._select_all)
        self.clear_btn = QPushButton(self.tr("Clear"))
        self.clear_btn.setStyleSheet(get_cancel_btn_style())
        self.clear_btn.clicked.connect(self._clear_selection)
        self.refresh_btn = QPushButton(self.tr("Refresh Labels"))
        self.refresh_btn.setStyleSheet(get_cancel_btn_style())
        self.refresh_btn.setToolTip(
            self.tr("Reload labels from the open dataset.")
        )
        self.refresh_btn.clicked.connect(self.refresh_labels)
        select_row.addWidget(self.select_all_btn)
        select_row.addWidget(self.clear_btn)
        select_row.addWidget(self.refresh_btn)
        select_row.addStretch()
        layout.addLayout(select_row)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.retranslate_ui()

    def retranslate_ui(self) -> None:
        self.setWindowTitle(self.tr("Instance Occlusion"))
        self._tip_label.setText(
            self.tr(
                "Select one or more instance labels. Only checked labels "
                "show semi-transparent masks on the canvas (same as "
                "View → Show Masks); other labels are drawn without masks."
            )
        )
        self.search_edit.setPlaceholderText(
            self.tr("Fuzzy filter labels (e.g. car, c a r, red car)…")
        )
        self.select_all_btn.setText(self.tr("Select All"))
        self.clear_btn.setText(self.tr("Clear"))
        self.refresh_btn.setText(self.tr("Refresh Labels"))
        self.refresh_btn.setToolTip(
            self.tr("Reload labels from the open dataset.")
        )
        if not self.selected_labels():
            self.status_label.setText(self.tr("Select at least one label."))

    def changeEvent(self, event: QtCore.QEvent) -> None:
        if event.type() == QtCore.QEvent.Type.LanguageChange:
            self.retranslate_ui()
        super().changeEvent(event)

    def refresh_labels(self) -> None:
        previous = set(self.selected_labels())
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
        labels_with_counts = collect_available_labels_with_counts(
            image_list, output_dir=output_dir, seed_labels=seed
        )

        self._syncing = True
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for name, count in labels_with_counts:
            text = self.tr("{label} ({count})").format(label=name, count=count)
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setFlags(
                item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
            )
            item.setCheckState(
                Qt.CheckState.Checked
                if name in previous
                else Qt.CheckState.Unchecked
            )
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)
        self._syncing = False
        self._apply_label_filter()
        self._sync_parent_and_canvas()

    def selected_labels(self) -> List[str]:
        out: List[str] = []
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            if item.checkState() == Qt.CheckState.Checked:
                name = item.data(Qt.ItemDataRole.UserRole) or item.text()
                text = str(name).strip()
                if text:
                    out.append(text)
        return out

    def _apply_label_filter(self) -> None:
        query = self.search_edit.text().strip()
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            name = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
            if not query:
                item.setHidden(False)
                continue
            item.setHidden(not fuzzy_match_label(query, name))

    def _select_all(self) -> None:
        self._syncing = True
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            if not item.isHidden():
                item.setCheckState(Qt.CheckState.Checked)
        self._syncing = False
        self._sync_parent_and_canvas()

    def _clear_selection(self) -> None:
        self._syncing = True
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            if not item.isHidden():
                item.setCheckState(Qt.CheckState.Unchecked)
        self._syncing = False
        self._sync_parent_and_canvas()

    def _on_item_changed(self, _item: QListWidgetItem) -> None:
        if self._syncing:
            return
        self._sync_parent_and_canvas()

    def _set_mode_active(self, active: bool) -> None:
        parent = self._parent
        if parent is None:
            return
        parent._instance_occlusion_active = active
        if not active:
            parent._instance_occlusion_labels = set()
        canvas = getattr(parent, "canvas", None)
        if canvas is not None:
            canvas.update()

    def _sync_parent_and_canvas(self) -> None:
        parent = self._parent
        if parent is None:
            return
        labels: Set[str] = set(self.selected_labels())
        parent._instance_occlusion_labels = labels
        active = bool(labels)
        parent._instance_occlusion_active = active
        if active:
            self.status_label.setText(
                self.tr("{count} label(s) showing masks.").format(count=len(labels))
            )
        else:
            self.status_label.setText(self.tr("Select at least one label."))
        canvas = getattr(parent, "canvas", None)
        if canvas is not None:
            canvas.update()


def open_instance_occlusion_dialog(parent) -> InstanceOcclusionDialog:
    existing = getattr(parent, "_instance_occlusion_dialog", None)
    if existing is not None:
        try:
            if existing.isVisible():
                existing.raise_()
                existing.activateWindow()
                return existing
        except RuntimeError:
            existing = None

    dlg = InstanceOcclusionDialog(parent)
    parent._instance_occlusion_dialog = dlg
    dlg.retranslate_ui()
    dlg.show()
    dlg.raise_()
    return dlg