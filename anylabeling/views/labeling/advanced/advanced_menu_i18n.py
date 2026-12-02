"""Refresh Advanced menu QAction text when the menu opens (picks up current locale)."""

from __future__ import annotations

from typing import Any, Optional

from PyQt6.QtCore import QCoreApplication


def bind_menu_action_i18n(
    widget: Any,
    action,
    title_source: str,
    tip_source: Optional[str] = None,
) -> None:
    """Keep action title/tooltip in sync with the active translator."""

    def refresh() -> None:
        tr = lambda s: QCoreApplication.translate("LabelingWidget", s)
        action.setText(tr(title_source))
        if tip_source:
            tip = tr(tip_source)
            action.setToolTip(tip)
            action.setStatusTip(tip)

    menu = getattr(getattr(widget, "menus", None), "advanced", None)
    if menu is not None:
        menu.aboutToShow.connect(refresh)
    refresh()