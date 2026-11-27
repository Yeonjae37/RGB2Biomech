# pipeline settings

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    # synchronization
    sync_tolerance_s: float = 0.005
    sync_max_shift: int = 3
    sync_strict: bool = False
    # detection
    device: str = "cuda"
    heatmap_min_confidence: float = 0.3
    multi_peak: str = "inflate"
    # triangulation
    max_condition: float = 1e4
    # kinematics
    marker_filter_hz: float = 6.0
    # ground reaction forces
    penetration_mm: float = 20.0
    opengrf_filter_hz: float = 6.0
    grf_margin_s: float = 0.1
    grf_window_s: list[float] | None = None
    # inverse dynamics
    id_filter_hz: float = 6.0

    @classmethod
    def load(cls, path: str | Path) -> Config:
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return asdict(self)
