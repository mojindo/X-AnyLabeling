"""Auxiliary check configuration for Batch Annotation Check."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class StatOutlierConfig:
    enabled: bool = True
    use_rel_area: bool = True
    use_rel_aspect: bool = True
    min_samples: int = 15
    min_cluster_size: int = 15
    grid_bins: int = 20
    within_island_percentile: float = 99.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Any) -> "StatOutlierConfig":
        if not isinstance(raw, dict):
            return cls()
        out = cls()
        for key in (
            "enabled",
            "use_rel_area",
            "use_rel_aspect",
            "min_samples",
            "min_cluster_size",
            "grid_bins",
            "within_island_percentile",
        ):
            if key in raw:
                setattr(out, key, raw[key])
        if "use_rel_area" not in raw and (
            raw.get("use_rel_long") or raw.get("use_rel_short")
        ):
            out.use_rel_area = bool(
                raw.get("use_rel_long") or raw.get("use_rel_short")
            )
        if "min_cluster_size" not in raw and "min_samples" in raw:
            try:
                out.min_cluster_size = int(raw["min_samples"])
            except (TypeError, ValueError):
                pass
        if "within_island_percentile" not in raw and "distance_percentile" in raw:
            try:
                out.within_island_percentile = float(raw["distance_percentile"])
            except (TypeError, ValueError):
                pass
        out.min_samples = max(3, min(500_000, int(out.min_samples)))
        out.min_cluster_size = max(1, min(500_000, int(out.min_cluster_size)))
        out.grid_bins = max(4, min(128, int(out.grid_bins)))
        out.within_island_percentile = max(
            50.0, min(99.9, float(out.within_island_percentile))
        )
        return out


@dataclass
class AuxCheckConfig:
    stat: StatOutlierConfig = field(default_factory=StatOutlierConfig)
    feature_check_enabled: bool = False
    vlm_check_enabled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stat": self.stat.to_dict(),
            "feature_check_enabled": bool(self.feature_check_enabled),
            "vlm_check_enabled": bool(self.vlm_check_enabled),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "AuxCheckConfig":
        if not isinstance(raw, dict):
            return cls()
        return cls(
            stat=StatOutlierConfig.from_dict(raw.get("stat")),
            feature_check_enabled=bool(raw.get("feature_check_enabled")),
            vlm_check_enabled=bool(raw.get("vlm_check_enabled")),
        )