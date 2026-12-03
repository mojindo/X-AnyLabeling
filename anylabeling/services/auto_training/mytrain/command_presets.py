"""Reference command presets for custom training (prefill only, not used at runtime)."""

from __future__ import annotations

import copy
from typing import Any, Dict, List

DEFAULT_COMMAND_PRESETS: Dict[str, Any] = {
    "modes": [
        {
            "id": "ultralytics",
            "label": "Ultralytics YOLO",
            "templates": [
                {
                    "name": "Detect train (CLI)",
                    "command": (
                        "yolo detect train model={model} data={data} "
                        "project={project} name={name} device={device}"
                    ),
                },
            ],
        },
        {
            "id": "yolov5",
            "label": "YOLOv5",
            "templates": [
                {
                    "name": "train.py",
                    "command": (
                        "python train.py --weights {model} --data {data} "
                        "--project {project} --name {name} --device {device}"
                    ),
                },
            ],
        },
        {
            "id": "custom",
            "label": "Custom",
            "templates": [
                {
                    "name": "Placeholder example",
                    "command": (
                        "# Use {model} {data} {project} {name} {run_dir} {device}\n"
                        "python your_train_script.py"
                    ),
                },
            ],
        },
    ]
}


def normalize_presets(data: Any) -> Dict[str, Any]:
    """Merge user presets with defaults; guarantee at least default modes exist."""
    base = copy.deepcopy(DEFAULT_COMMAND_PRESETS)
    if not isinstance(data, dict):
        return base
    modes_in = data.get("modes")
    if not isinstance(modes_in, list) or not modes_in:
        return base
    by_id: Dict[str, Dict[str, Any]] = {
        str(m.get("id") or ""): m
        for m in base.get("modes") or []
        if isinstance(m, dict) and m.get("id")
    }
    for raw in modes_in:
        if not isinstance(raw, dict):
            continue
        mid = str(raw.get("id") or "").strip()
        if not mid:
            continue
        label = str(raw.get("label") or mid).strip() or mid
        templates: List[Dict[str, str]] = []
        for t in raw.get("templates") or []:
            if not isinstance(t, dict):
                continue
            name = str(t.get("name") or "").strip()
            cmd = str(t.get("command") or "").strip()
            if name and cmd:
                templates.append({"name": name, "command": cmd})
        if not templates and mid in by_id:
            templates = list(by_id[mid].get("templates") or [])
        by_id[mid] = {"id": mid, "label": label, "templates": templates}
    return {"modes": list(by_id.values())}