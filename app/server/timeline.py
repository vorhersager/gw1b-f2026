"""The recorded training timeline of a model version: the frames the 3D tower is coloured with.

The folder is the `data` folder that `python -m gw1b.viz.export --site` writes:

    index.json               {"index": {layout, frames: [one summary per checkpoint], total_steps, ...}, "metrics": {...}}
    step-000009536.png       one frame: every tensor of that checkpoint reduced to a tile of an image (the atlas)
    step-000009536.json      its header: value ranges and statistics per tensor, the recorded completions

The server passes these files on as they are; the page decodes them (app/web/src/scene/tower.js).
"""
from __future__ import annotations

import json
import os
from typing import Any


class Timeline:
    def __init__(self, folder: str):
        self.folder = folder
        with open(os.path.join(folder, "index.json"), encoding="utf-8") as f:
            top = json.load(f)
        index = top.get("index") if isinstance(top, dict) else None
        if not isinstance(index, dict) or "layout" not in index or "frames" not in index:
            raise ValueError(f"{folder}/index.json is not a timeline written by gw1b.viz.export --site")
        self.metrics: dict[str, Any] = top.get("metrics") or {}
        self.layout: dict[str, Any] = index["layout"]
        # only the frames whose two files are there: the page then never asks for one that is missing
        self.frames = [f for f in index["frames"] if all(os.path.isfile(p) for p in self._paths(int(f["step"])))]
        self.steps = [int(f["step"]) for f in self.frames]
        self.missing = [int(f["step"]) for f in index["frames"] if int(f["step"]) not in set(self.steps)]
        self.facts = {k: index[k] for k in ("run", "note", "total_steps", "tokens_per_step", "optim", "exported_at")
                      if index.get(k) is not None}

    def _paths(self, step: int) -> tuple[str, str]:
        base = os.path.join(self.folder, f"step-{step:09d}")
        return base + ".png", base + ".json"

    def frame(self, step: int) -> tuple[str, str]:
        """(image file, header file) of a recorded step; KeyError for a step the timeline does not hold."""
        if step not in self.steps:
            raise KeyError(step)
        return self._paths(step)

    def summary(self) -> dict[str, Any]:
        return {**self.facts, "steps": self.steps, "frames": self.frames, "metrics": self.metrics}


def load_timeline(model_folder: str) -> Timeline | None:
    """The timeline in <model folder>/timeline, or None when this model version was published without one."""
    folder = os.path.join(model_folder, "timeline")
    if not os.path.isfile(os.path.join(folder, "index.json")):
        return None
    return Timeline(folder)


def load_summary(model_folder: str) -> dict[str, Any]:
    """What the trainer wrote when the run ended (gw1b/summary.json): the step, the tokens seen, the validation loss."""
    path = os.path.join(model_folder, "gw1b", "summary.json")
    try:
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError):
        return {}
    keep = ("step", "tokens", "val_loss", "val_ppl", "finished", "gpu_hours", "n_devices", "gpu_kind")
    return {k: s[k] for k in keep if k in s}
