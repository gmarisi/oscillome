"""Validated settings and the single source of truth for ROI routing."""

import math
import re
from dataclasses import dataclass, field
from typing import Literal

CellType = Literal["Neuronal", "Astrocytic"]
Channel = Literal["CH1", "CH2"]
ClipMode = Literal["none", "intensity", "percentile"]
BackgroundMode = Literal["median", "per_frame"]
Projection = Literal["frame", "mean", "max", "std"]
DrawingTool = Literal["polygon", "freehand", "circle"]
CHANNEL_COLORS: dict[Channel, str] = {"CH1": "#2ca02c", "CH2": "#d62728"}
BACKGROUND_COLOR = "#17becf"
TIF_SUMMARY_FILENAME = "tif_windowed_roi_summary.csv"

_NEURONAL_ROI = re.compile(r"[1-9][0-9]*A")
_ASTROCYTIC_ROI = re.compile(r"[1-9][0-9]*B")
_CUSTOM_ROI = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


CHANNEL_BACKGROUND_ROIS: dict[Channel, tuple[str, ...]] = {
    "CH1": ("BG1", "BG_CH1"),
    "CH2": ("BG2", "BG_CH2"),
}
STANDARD_BACKGROUND_ROIS: frozenset[str] = frozenset(
    {"BG", *CHANNEL_BACKGROUND_ROIS["CH1"], *CHANNEL_BACKGROUND_ROIS["CH2"]}
)


def is_background_roi(roi: str, config: "AnalysisConfig | None" = None) -> bool:
    label = str(roi).strip().upper()
    if label in STANDARD_BACKGROUND_ROIS:
        return True
    return (
        config is not None
        and config.background_roi is not None
        and label == config.background_roi
    )


def resolve_background_roi(
    channel: Channel,
    available_rois: "set[str] | frozenset[str] | list[str] | tuple[str, ...]",
    config: "AnalysisConfig | None" = None,
) -> str | None:
    """Resolve channel-specific (BG1/BG2) or shared (BG/custom) background ROI label."""
    available = {str(r).strip().upper() for r in available_rois}
    configured = config.background_roi if config is not None else None
    if configured is not None and configured not in STANDARD_BACKGROUND_ROIS:
        return configured if configured in available else None
    for candidate in CHANNEL_BACKGROUND_ROIS[channel]:
        if candidate in available:
            return candidate
    if configured is not None and configured in available:
        return configured
    if "BG" in available:
        return "BG"
    return None


def roi_assignment(
    roi: str, config: "AnalysisConfig | None" = None
) -> tuple[CellType, Channel]:
    label = str(roi).strip().upper()
    if config is not None and label in config.roi_channels:
        channel = config.roi_channels[label]
    elif _NEURONAL_ROI.fullmatch(label):
        channel = "CH2"
    elif _ASTROCYTIC_ROI.fullmatch(label):
        channel = "CH1"
    else:
        raise ValueError(
            f"Invalid ROI {roi!r}. Use a positive integer followed by A or B, "
            "or supply an explicit roi_channels mapping."
        )
    cell_types = (
        config.channel_cell_types
        if config is not None
        else {"CH1": "Astrocytic", "CH2": "Neuronal"}
    )
    return cell_types[channel], channel


def roi_sort_key(roi: str) -> tuple[int, str, str]:
    """Order validated labels naturally, including numeric ties across suffixes."""
    digits = roi[:-1]
    return len(digits), digits, roi[-1]


@dataclass(frozen=True)
class PixelClipping:
    mode: ClipMode = "none"
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        if self.mode == "none" and self.lower is None and self.upper is None:
            return
        if self.mode not in {"intensity", "percentile"}:
            raise ValueError(
                "Choose no clipping, intensity clipping, or percentile clipping."
            )
        if (
            self.lower is None
            or self.upper is None
            or not math.isfinite(self.lower)
            or not math.isfinite(self.upper)
            or self.lower >= self.upper
        ):
            raise ValueError(
                "Clipping limits must be finite, with lower less than upper."
            )
        if self.mode == "percentile" and not 0 <= self.lower < self.upper <= 100:
            raise ValueError("Clipping percentiles must be within 0–100.")


@dataclass(frozen=True)
class TimeWindow:
    name: str
    start: float
    end: float
    nmda_exposed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Every window needs a nonempty name.")
        if not isinstance(self.nmda_exposed, bool):
            raise TypeError("nmda_exposed must be a boolean.")
        if (
            not all(math.isfinite(v) for v in (self.start, self.end))
            or self.end <= self.start
        ):
            raise ValueError(f"{self.name}: end must be finite and greater than start.")


@dataclass(frozen=True)
class DetectionSettings:
    min_prominence: float
    min_distance_s: float
    smoothing_s: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.min_prominence == 0:
            raise ValueError("min_prominence must be positive.")


@dataclass(frozen=True)
class AnalysisConfig:
    channel_cell_types: dict[Channel, CellType] = field(
        default_factory=lambda: {"CH1": "Astrocytic", "CH2": "Neuronal"}
    )
    roi_channels: dict[str, Channel] = field(default_factory=dict)
    background_roi: str | None = None
    background_mode: BackgroundMode = "median"
    detector_ceiling: float | None = 1023.0
    post_nmda_exclusion: bool = True
    baseline_window_s: float = 120.0
    baseline_asymmetry: float = 0.01
    baseline_iterations: int = 8
    baseline_floor: float = 1e-8
    max_gap_factor: float = 3.0
    neuronal: DetectionSettings = field(
        default_factory=lambda: DetectionSettings(0.005, 0.5, 0.0)
    )
    astrocytic: DetectionSettings = field(
        default_factory=lambda: DetectionSettings(0.1, 2.0, 0.5)
    )
    neuronal_adaptive_threshold: bool = True
    neuronal_noise_multiplier: float = 5.0
    nmda_min_amplitude: float = 0.10
    nmda_min_duration_s: float = 60.0
    nmda_max_duration_s: float = 380.0
    nmda_lookback_s: float = 120.0
    nmda_recovery_fraction: float = 0.05
    nmda_recovery_hold_s: float = 5.0

    def __post_init__(self) -> None:
        if not isinstance(self.post_nmda_exclusion, bool):
            raise TypeError("post_nmda_exclusion must be a boolean.")
        if not isinstance(self.channel_cell_types, dict) or set(
            self.channel_cell_types
        ) != {"CH1", "CH2"}:
            raise ValueError("channel_cell_types must define CH1 and CH2.")
        if any(
            cell not in {"Neuronal", "Astrocytic"}
            for cell in self.channel_cell_types.values()
        ):
            raise ValueError("Channel cell types must be Neuronal or Astrocytic.")
        if not isinstance(self.roi_channels, dict):
            raise TypeError("roi_channels must map ROI names to channels.")
        normalized = {}
        for roi, channel in self.roi_channels.items():
            if (
                not isinstance(roi, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", roi.strip())
                or channel not in {"CH1", "CH2"}
            ):
                raise ValueError(
                    "roi_channels requires nonempty ROI names and CH1/CH2 values."
                )
            label = roi.strip().upper()
            if label in normalized:
                raise ValueError(f"Duplicate ROI routing name {label!r}.")
            normalized[label] = channel
        object.__setattr__(self, "roi_channels", normalized)
        object.__setattr__(self, "channel_cell_types", dict(self.channel_cell_types))
        if self.background_roi is not None:
            if not isinstance(self.background_roi, str):
                raise TypeError("background_roi must be a string or None.")
            bg_label = self.background_roi.strip().upper()
            if not bg_label:
                object.__setattr__(self, "background_roi", None)
            elif not _CUSTOM_ROI.fullmatch(bg_label):
                raise ValueError(
                    "background_roi must be a valid ROI label (letters, digits, _, ., -)."
                )
            else:
                object.__setattr__(self, "background_roi", bg_label)
        if self.background_mode not in {"median", "per_frame"}:
            raise ValueError("background_mode must be 'median' or 'per_frame'.")
        if self.detector_ceiling is not None:
            if (
                type(self.detector_ceiling) is bool
                or not isinstance(self.detector_ceiling, (int, float))
                or not math.isfinite(self.detector_ceiling)
                or self.detector_ceiling <= 0
            ):
                raise ValueError("detector_ceiling must be finite and positive, or None.")
            object.__setattr__(self, "detector_ceiling", float(self.detector_ceiling))
        for name in (
            "neuronal_noise_multiplier",
            "baseline_window_s",
            "baseline_floor",
            "nmda_min_amplitude",
            "nmda_min_duration_s",
            "nmda_max_duration_s",
            "nmda_lookback_s",
            "nmda_recovery_hold_s",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not isinstance(self.neuronal_adaptive_threshold, bool):
            raise TypeError("neuronal_adaptive_threshold must be a boolean.")
        if not math.isfinite(self.max_gap_factor) or self.max_gap_factor <= 1:
            raise ValueError("max_gap_factor must be greater than one.")
        if not 0 < self.baseline_asymmetry < 0.5:
            raise ValueError("baseline_asymmetry must lie between zero and 0.5.")
        if (
            not isinstance(self.baseline_iterations, int)
            or self.baseline_iterations < 1
        ):
            raise ValueError("baseline_iterations must be a positive integer.")

        if not 0 < self.nmda_recovery_fraction < 0.5:
            raise ValueError("nmda_recovery_fraction must be between 0 and 0.5.")
        if self.nmda_max_duration_s <= self.nmda_min_duration_s:
            raise ValueError("NMDA maximum duration must exceed minimum duration.")
