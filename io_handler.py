"""Read and validate calcium recordings and extract fluorescence from TIFF masks."""

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from io import BytesIO
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile, TemporaryFile
from typing import Literal, cast
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
import tifffile
from matplotlib.path import Path as PolygonPath
from numpy.typing import NDArray
from PIL import Image
from roifile import ROI_SUBTYPE, ROI_TYPE, ImagejRoi

from config import (
    AnalysisConfig,
    Channel,
    DrawingTool,
    PixelClipping,
    Projection,
    is_background_roi,
    resolve_background_roi,
    roi_assignment,
    roi_sort_key,
)

PageLayout = Literal["auto", "interleaved"]
ZProjection = Literal["max", "mean"]
Bounds = tuple[float | None, float | None]
NO_CLIPPING = PixelClipping()
TIFF_SUFFIXES: frozenset[str] = frozenset({".tif", ".tiff", ".btf"})


@dataclass(frozen=True)
class TiffSeriesInfo:
    index: int
    name: str
    axes: str
    shape: tuple[int, ...]
    dtype: str
    ome_metadata: "OmeMetadata | None" = None


@dataclass(frozen=True)
class OmeMetadata:
    frame_interval_s: float | None = None
    timing_source: str | None = None
    significant_bits: int | None = None
    detector_ceiling: float | None = None
    physical_size_x_um: float | None = None
    physical_size_y_um: float | None = None
    channel_names: tuple[str, ...] = ()
    irregular_timestamps: bool = False
    recorded_objective: str | None = None
    recorded_magnification: float | None = None
    recorded_na: float | None = None
    area_zoom: float | None = None
    detector_voltage_v: dict[str, float] = field(default_factory=dict)
    detector_gain: dict[str, float] = field(default_factory=dict)
    detector_offset: dict[str, float] = field(default_factory=dict)
    pinhole_size_um: dict[str, float] = field(default_factory=dict)
    laser_transmissivity_pct: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageStack:
    pixels: NDArray  # Time, channel, row, column
    source_axes: str
    page_layout: PageLayout = "auto"
    ome_metadata: OmeMetadata | None = None


_TIME_UNIT_TO_SECONDS: dict[str, float] = {
    "": 1.0,
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 1e-3,
    "msec": 1e-3,
    "millisecond": 1e-3,
    "milliseconds": 1e-3,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "usec": 1e-6,
    "microsecond": 1e-6,
    "microseconds": 1e-6,
    "ns": 1e-9,
    "nanosecond": 1e-9,
    "nanoseconds": 1e-9,
    "min": 60.0,
    "m": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}

_LENGTH_UNIT_TO_UM: dict[str, float] = {
    "": 1.0,
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "nm": 1e-3,
    "mm": 1e3,
    "m": 1e6,
}


def _xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_positive_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if np.isfinite(parsed) and parsed > 0 else None


def _convert_time_to_seconds(value: str | None, unit: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    if not np.isfinite(parsed):
        return None
    scale = _TIME_UNIT_TO_SECONDS.get((unit or "s").strip().lower())
    return parsed * scale if scale is not None else None


def _convert_length_to_um(value: str | None, unit: str | None) -> float | None:
    parsed = _parse_positive_float(value)
    if parsed is None:
        return None
    scale = _LENGTH_UNIT_TO_UM.get((unit or "µm").strip().lower())
    return parsed * scale if scale is not None else None


_OME_PIXEL_TYPE_BITS: dict[str, int] = {
    "uint8": 8,
    "uint16": 16,
}


def parse_ome_metadata(
    ome_xml: str | None, *, series_index: int = 0
) -> OmeMetadata | None:
    """Parse frame timing, bit depth, pixel spacing, and channel metadata from OME-XML."""
    if not ome_xml:
        return None
    try:
        root = ET.fromstring(ome_xml)
    except ET.ParseError:
        return None
    images: list[ET.Element] = []
    detectors_by_id: dict[str, dict[str, str]] = {}
    objectives_by_id: dict[str, dict[str, str]] = {}
    first_objective: dict[str, str] = {}
    original_meta: dict[str, str] = {}
    for elem in root.iter():
        local = _xml_local_name(elem.tag)
        if local == "Image":
            images.append(elem)
        elif local == "Detector" and "ID" in elem.attrib:
            detectors_by_id[elem.attrib["ID"]] = dict(elem.attrib)
        elif local == "Objective":
            if not first_objective:
                first_objective = dict(elem.attrib)
            if "ID" in elem.attrib:
                objectives_by_id[elem.attrib["ID"]] = dict(elem.attrib)
        elif local == "OriginalMetadata":
            k_el = next((c for c in elem if _xml_local_name(c.tag) == "Key"), None)
            v_el = next((c for c in elem if _xml_local_name(c.tag) == "Value"), None)
            if k_el is not None and v_el is not None and k_el.text:
                original_meta[k_el.text.strip()] = (v_el.text or "").strip()

    image_elem: ET.Element | None = None
    if images:
        image_elem = (
            images[series_index]
            if 0 <= series_index < len(images)
            else images[0]
        )

    pixels_elem = None
    objective_attrib = first_objective
    if image_elem is not None:
        for child in image_elem:
            clocal = _xml_local_name(child.tag)
            if clocal == "Pixels" and pixels_elem is None:
                pixels_elem = child
            elif clocal == "ObjectiveSettings" and "ID" in child.attrib:
                obj_ref = objectives_by_id.get(child.attrib["ID"])
                if obj_ref:
                    objective_attrib = obj_ref
    if pixels_elem is None:
        for elem in root.iter():
            if _xml_local_name(elem.tag) == "Pixels":
                pixels_elem = elem
                break
    if pixels_elem is None:
        return None

    significant_bits: int | None = None
    detector_ceiling: float | None = None
    bits_raw = pixels_elem.attrib.get("SignificantBits")
    if bits_raw is not None:
        try:
            bits = int(bits_raw)
        except ValueError:
            bits = 0
        if 1 <= bits <= 32:
            significant_bits = bits
            detector_ceiling = float((1 << bits) - 1)
    if significant_bits is None:
        pixel_type = (pixels_elem.attrib.get("Type") or "").strip().lower()
        inferred_bits = _OME_PIXEL_TYPE_BITS.get(pixel_type)
        if inferred_bits is not None:
            significant_bits = inferred_bits
            detector_ceiling = float((1 << inferred_bits) - 1)

    physical_size_x_um = _convert_length_to_um(
        pixels_elem.attrib.get("PhysicalSizeX"),
        pixels_elem.attrib.get("PhysicalSizeXUnit"),
    )
    physical_size_y_um = _convert_length_to_um(
        pixels_elem.attrib.get("PhysicalSizeY"),
        pixels_elem.attrib.get("PhysicalSizeYUnit"),
    )

    raw_channel_names: list[str] = []
    detector_voltage_v: dict[str, float] = {}
    detector_gain: dict[str, float] = {}
    detector_offset: dict[str, float] = {}
    pinhole_size_um: dict[str, float] = {}
    laser_transmissivity_pct: dict[str, float] = {}
    channel_elems = [
        child for child in pixels_elem if _xml_local_name(child.tag) == "Channel"
    ]
    for idx, ch_elem in enumerate(channel_elems):
        raw_name = (ch_elem.attrib.get("Name") or "").strip()
        raw_channel_names.append(raw_name)
        canonical = raw_name if raw_name in {"CH1", "CH2"} else f"CH{idx + 1}"
        pinhole = _convert_length_to_um(
            ch_elem.attrib.get("PinholeSize"),
            ch_elem.attrib.get("PinholeSizeUnit"),
        )
        if pinhole is not None:
            pinhole_size_um[canonical] = pinhole
        det_settings_attrib: dict[str, str] = {}
        det_id = ""
        for sub in ch_elem:
            sub_local = _xml_local_name(sub.tag)
            if sub_local == "DetectorSettings" and not det_settings_attrib:
                det_settings_attrib = dict(sub.attrib)
                det_id = sub.attrib.get("ID", "")
            elif sub_local == "LightSourceSettings":
                att_raw = sub.attrib.get("Attenuation")
                if att_raw is not None and canonical not in laser_transmissivity_pct:
                    try:
                        att = float(att_raw)
                    except ValueError:
                        att = float("nan")
                    if np.isfinite(att) and att >= 0:
                        laser_transmissivity_pct[canonical] = (
                            att * 100.0 if att <= 1.0 else att
                        )
        det = detectors_by_id.get(det_id, {})
        for attr, store in (
            ("Voltage", detector_voltage_v),
            ("Gain", detector_gain),
            ("Offset", detector_offset),
        ):
            raw_val = det_settings_attrib.get(attr)
            if raw_val is None:
                raw_val = det.get(attr)
            if raw_val is not None:
                try:
                    fval = float(raw_val)
                except ValueError:
                    continue
                if np.isfinite(fval):
                    store[canonical] = fval
    channel_names = (
        tuple(
            name or f"CH{idx + 1}" for idx, name in enumerate(raw_channel_names)
        )
        if any(raw_channel_names)
        else ()
    )

    def _find_orig_float(suffix: str) -> float | None:
        for k, v in original_meta.items():
            if k.endswith(suffix):
                try:
                    fval = float(v)
                except ValueError:
                    return None
                return fval if np.isfinite(fval) else None
        return None

    area_zoom = _find_orig_float("area zoom")
    if "CH1" not in laser_transmissivity_pct:
        t_488 = _find_orig_float("laser transmissivity #5")
        if t_488 is not None:
            laser_transmissivity_pct["CH1"] = t_488
    if "CH2" not in laser_transmissivity_pct:
        t_561 = _find_orig_float("laser transmissivity #3")
        if t_561 is not None:
            laser_transmissivity_pct["CH2"] = t_561

    recorded_objective = (objective_attrib.get("Model") or "").strip() or None
    recorded_magnification = _parse_positive_float(
        objective_attrib.get("NominalMagnification")
    )
    recorded_na = _parse_positive_float(objective_attrib.get("LensNA"))

    frame_interval_s: float | None = None
    timing_source: str | None = None
    irregular_timestamps = False

    time_inc_s = _convert_time_to_seconds(
        pixels_elem.attrib.get("TimeIncrement"),
        pixels_elem.attrib.get("TimeIncrementUnit"),
    )
    if time_inc_s is not None and time_inc_s > 0:
        frame_interval_s = time_inc_s
        timing_source = "TimeIncrement"
    else:
        planes_by_cz: dict[tuple[str, str], dict[int, float]] = {}
        for child in pixels_elem:
            if _xml_local_name(child.tag) != "Plane":
                continue
            the_t_raw = child.attrib.get("TheT")
            dt_s = _convert_time_to_seconds(
                child.attrib.get("DeltaT"),
                child.attrib.get("DeltaTUnit"),
            )
            if the_t_raw is None or dt_s is None:
                continue
            try:
                the_t = int(the_t_raw)
            except ValueError:
                continue
            cz = (child.attrib.get("TheC", "0"), child.attrib.get("TheZ", "0"))
            planes_by_cz.setdefault(cz, {})[the_t] = dt_s
        if planes_by_cz:
            selected_key = (
                ("0", "0") if ("0", "0") in planes_by_cz else sorted(planes_by_cz)[0]
            )
            ordered = sorted(planes_by_cz[selected_key].items())
            if len(ordered) >= 2:
                t_idx = np.array([item[0] for item in ordered], dtype=float)
                t_val = np.array([item[1] for item in ordered], dtype=float)
                step_idx = np.diff(t_idx)
                step_val = np.diff(t_val)
                valid = (step_idx > 0) & (step_val > 0) & np.isfinite(step_val)
                if valid.any():
                    per_frame = step_val[valid] / step_idx[valid]
                    median_dt = float(np.median(per_frame))
                    irregular_timestamps = bool(
                        np.any(
                            np.abs(per_frame - median_dt)
                            > max(1e-3, 0.05 * median_dt)
                        )
                    )
                    frame_interval_s = median_dt
                    timing_source = "Plane.DeltaT"

    return OmeMetadata(
        frame_interval_s=frame_interval_s,
        timing_source=timing_source,
        significant_bits=significant_bits,
        detector_ceiling=detector_ceiling,
        physical_size_x_um=physical_size_x_um,
        physical_size_y_um=physical_size_y_um,
        channel_names=channel_names,
        irregular_timestamps=irregular_timestamps,
        recorded_objective=recorded_objective,
        recorded_magnification=recorded_magnification,
        recorded_na=recorded_na,
        area_zoom=area_zoom,
        detector_voltage_v=detector_voltage_v,
        detector_gain=detector_gain,
        detector_offset=detector_offset,
        pinhole_size_um=pinhole_size_um,
        laser_transmissivity_pct=laser_transmissivity_pct,
    )


@dataclass(frozen=True)
class SpatialROI:
    mask: NDArray[np.bool_]
    source: str
    label_value: int | None = None


@dataclass(frozen=True)
class CanvasDrawing:
    tool: DrawingTool
    points: tuple[tuple[float, float], ...]


def save_canvas_drawings_json(
    drawings: Mapping[str, CanvasDrawing],
    path: Path,
    *,
    image_shape: tuple[int, int] | None = None,
    recording_name: str = "",
) -> Path:
    """Persist vector ROI drawings to a reloadable JSON sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "producer": "Oscillome",
        "recording_name": recording_name,
        "image_shape": list(image_shape) if image_shape is not None else None,
        "rois": {
            roi: {"tool": drawing.tool, "points": [list(pt) for pt in drawing.points]}
            for roi, drawing in sorted(drawings.items(), key=lambda kv: roi_sort_key(kv[0]))
        },
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_canvas_drawings_json(
    path: Path,
    shape: tuple[int, int],
    config: AnalysisConfig | None = None,
) -> dict[str, CanvasDrawing]:
    """Load and validate vector ROI drawings from a JSON sidecar."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("rois"), dict):
        raise ValueError(f"Invalid ROI sidecar JSON in {path.name}.")
    saved_shape = raw.get("image_shape")
    if (
        isinstance(saved_shape, list)
        and len(saved_shape) == 2
        and tuple(saved_shape) != shape
    ):
        raise ValueError(
            f"Saved ROI sidecar shape {tuple(saved_shape)} does not match image shape {shape}."
        )
    loaded: dict[str, CanvasDrawing] = {}
    for roi_label, entry in raw["rois"].items():
        if not isinstance(entry, dict):
            continue
        label, drawing = parse_canvas_drawing(
            {"roi": roi_label, "tool": entry.get("tool"), "points": entry.get("points")},
            shape,
            config,
        )
        rasterize_canvas_drawing(drawing, shape)
        loaded[label] = drawing
    return loaded


def parse_canvas_drawing(
    value: object, shape: tuple[int, int], config: AnalysisConfig | None = None
) -> tuple[str, CanvasDrawing]:
    """Validate a browser event in original (column, row) pixel coordinates."""
    if not isinstance(value, dict) or not isinstance(value.get("roi"), str):
        raise TypeError("Enter an ROI label before saving a drawing.")
    label = value["roi"].strip().upper()
    if not is_background_roi(label, config):
        roi_assignment(label, config)
    tool, vertices = value.get("tool"), value.get("points")
    if tool not in ("polygon", "freehand", "circle") or not isinstance(vertices, list):
        raise ValueError("Choose a polygon, freehand, or circle drawing.")
    if (tool == "circle" and len(vertices) != 2) or (
        tool != "circle" and not 3 <= len(vertices) <= 4096
    ):
        raise ValueError("Draw a circle or an area with 3–4096 vertices.")
    height, width = shape
    points: list[tuple[float, float]] = []
    for point in vertices:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(type(v) not in (int, float) for v in point)
            or not (0 <= point[0] <= width and 0 <= point[1] <= height)
        ):
            raise ValueError("ROI points must be finite coordinates within the image.")
        points.append((float(point[0]), float(point[1])))
    return label, CanvasDrawing(cast(DrawingTool, tool), tuple(points))


def rasterize_canvas_drawing(
    drawing: CanvasDrawing, shape: tuple[int, int]
) -> SpatialROI:
    """Include pixel centers inside the shape and reject empty drawings."""
    points = np.asarray(drawing.points)
    if drawing.tool == "circle":
        (cx, cy), (ex, ey) = points
        radius_sq = (cx - ex) ** 2 + (cy - ey) ** 2
        x = np.arange(shape[1])[None, :] + 0.5 - cx
        y = np.arange(shape[0])[:, None] + 0.5 - cy
        mask = (
            (x**2 + y**2 <= radius_sq) if radius_sq > 0 else np.zeros(shape, dtype=bool)
        )
    else:
        mask = np.zeros(shape, dtype=bool)
        if (
            len(set(drawing.points)) >= 3
            and np.linalg.matrix_rank(points - points[0]) >= 2
        ):
            _fill_polygon(mask, points)
    if not mask.any():
        raise ValueError("The drawing contains no pixel centers. Draw a larger area.")
    return SpatialROI(mask, f"Canvas {drawing.tool}")


@dataclass(frozen=True)
class MaskPreview:
    mask: NDArray[np.bool_]
    image: NDArray[np.float64] | None
    x0: int
    y0: int
    frame_index: int
    assigned_cell_type: str = ""
    analyzed_channels: str = ""


STRATA_QUANTILES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
N_STRATA = len(STRATA_QUANTILES) - 1


@dataclass(frozen=True)
class TiffRecording:
    traces: pd.DataFrame
    roi_metadata: pd.DataFrame
    previews: dict[str, MaskPreview]
    reference_images: dict[Channel, NDArray[np.float64]] = field(default_factory=dict)
    roi_masks: dict[str, NDArray[np.bool_]] = field(default_factory=dict)
    reference_frame_count: int = 0
    detector_ceiling: float | None = 1023.0
    ome_metadata: OmeMetadata | None = None
    effective_pixel_size_um: float | None = None
    strata_traces: dict[Channel, dict[str, NDArray[np.float64]]] = field(
        default_factory=dict
    )
    strata_pixel_counts: dict[Channel, dict[str, NDArray[np.int64]]] = field(
        default_factory=dict
    )
    strata_ref_medians: dict[Channel, dict[str, NDArray[np.float64]]] = field(
        default_factory=dict
    )
    per_frame_sat_counts: dict[Channel, dict[str, NDArray[np.int64]]] = field(
        default_factory=dict
    )
    ref_any_sat_fraction: dict[Channel, dict[str, float]] = field(default_factory=dict)


def validate_input(
    data: pd.DataFrame, config: AnalysisConfig | None = None
) -> pd.DataFrame:
    """Validate structural errors; preserve missing channel data for row status."""
    data = data.copy()
    for old, new in (("Time", "time_s"), ("ROI ID", "roi")):
        if old in data and new in data:
            raise ValueError(f"Use either {old} or {new}, not both.")
        if old in data:
            data = data.rename(columns={old: new})
    if not {"time_s", "roi"}.issubset(data.columns):
        raise ValueError("CSV must contain time_s and roi columns.")
    if data.empty:
        raise ValueError("The input table is empty.")
    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed.")
    data["roi"] = data["roi"].astype(str).str.strip().str.upper()
    for roi in data["roi"].unique():
        if is_background_roi(roi, config):
            continue
        cell, channel = roi_assignment(roi, config)
        for column, expected in (
            ("assigned_cell_type", cell),
            ("analyzed_channels", channel),
        ):
            if (
                column in data
                and not data.loc[data["roi"] == roi, column]
                .eq(expected)
                .fillna(False)
                .all()
            ):
                raise ValueError(f"{roi}: conflicting {column} metadata.")
    data["time_s"] = pd.to_numeric(data["time_s"], errors="raise")
    if not np.isfinite(data["time_s"].to_numpy(dtype=float)).all():
        raise ValueError("time_s must contain only finite seconds.")
    if data.duplicated(["roi", "time_s"]).any():
        raise ValueError("Duplicate timestamps within an ROI are ambiguous.")
    for channel in ("CH1", "CH2"):
        alias = f"Average:{channel}"
        if channel in data and alias in data:
            raise ValueError(f"Use either {channel} or {alias}, not both.")
        if alias in data:
            data = data.rename(columns={alias: channel})
        if channel in data:
            data[channel] = pd.to_numeric(data[channel], errors="raise")
    return data.sort_values(["roi", "time_s"]).reset_index(drop=True)


def read_csv_recording(
    payload: bytes, config: AnalysisConfig | None = None
) -> pd.DataFrame:
    return validate_input(pd.read_csv(BytesIO(payload)), config)


def _merge_imagej_metadata(
    ome_metadata: OmeMetadata | None,
    imagej_meta: Mapping[str, object] | None,
) -> OmeMetadata | None:
    """Fill missing frame timing from ImageJ TIFF metadata when present."""
    if not imagej_meta:
        return ome_metadata
    if ome_metadata is not None and ome_metadata.frame_interval_s is not None:
        return ome_metadata
    frame_interval_s: float | None = None
    timing_source: str | None = None
    finterval = imagej_meta.get("finterval")
    if isinstance(finterval, (int, float)) and np.isfinite(finterval) and finterval > 0:
        frame_interval_s = float(finterval)
        timing_source = "ImageJ.finterval"
    else:
        fps = imagej_meta.get("fps")
        if isinstance(fps, (int, float)) and np.isfinite(fps) and fps > 0:
            frame_interval_s = 1.0 / float(fps)
            timing_source = "ImageJ.fps"
    if frame_interval_s is None:
        return ome_metadata
    if ome_metadata is None:
        return OmeMetadata(
            frame_interval_s=frame_interval_s,
            timing_source=timing_source,
        )
    return replace(
        ome_metadata,
        frame_interval_s=frame_interval_s,
        timing_source=timing_source,
    )


def _ome_image_names(ome_xml: str | None) -> list[str]:
    if not ome_xml:
        return []
    try:
        root = ET.fromstring(ome_xml)
    except ET.ParseError:
        return []
    return [
        (elem.attrib.get("Name") or "").strip()
        for elem in root.iter()
        if _xml_local_name(elem.tag) == "Image"
    ]


def inspect_tiff_file(payload: bytes | Path) -> list[TiffSeriesInfo]:
    """Inspect series layout, shape, dtype, and OME/ImageJ metadata without decoding pixels."""
    source: BytesIO | Path = BytesIO(payload) if isinstance(payload, bytes) else payload
    try:
        with tifffile.TiffFile(source) as tif:
            if not tif.series:
                raise ValueError("TIFF contains no image series.")
            image_names = _ome_image_names(tif.ome_metadata)
            imagej_meta = tif.imagej_metadata
            infos: list[TiffSeriesInfo] = []
            for idx, series in enumerate(tif.series):
                ome = parse_ome_metadata(tif.ome_metadata, series_index=idx)
                ome = _merge_imagej_metadata(ome, imagej_meta)
                label = (
                    image_names[idx]
                    if idx < len(image_names) and image_names[idx]
                    else (series.name or f"Series {idx}")
                )
                infos.append(
                    TiffSeriesInfo(
                        index=idx,
                        name=label,
                        axes=series.axes,
                        shape=tuple(int(d) for d in series.shape),
                        dtype=str(series.dtype),
                        ome_metadata=ome,
                    )
                )
            return infos
    except Exception as error:
        raise ValueError(f"Could not read TIFF: {error}") from error


def _read_tiff(
    payload: bytes | Path, *, series_index: int = 0, _allow_external: bool | None = None
) -> tuple[NDArray, str, OmeMetadata | None]:
    """Map uncompressed pixels; decode compressed pages to temporary disk storage.

    Byte uploads are staged once. Temporary mappings keep their file descriptors
    alive after unlinking, and are released with the last NumPy view (POSIX).
    """
    if isinstance(payload, bytes):
        with NamedTemporaryFile(suffix=".tif") as staged:
            staged.write(payload)
            staged.flush()
            return _read_tiff(
                Path(staged.name), series_index=series_index, _allow_external=False
            )
    allow_external = True if _allow_external is None else _allow_external
    try:
        with tifffile.TiffFile(payload) as tif:
            if not tif.series:
                raise ValueError("TIFF contains no image series.")
            if not (0 <= series_index < len(tif.series)):
                raise ValueError(
                    f"TIFF series index {series_index} out of range (found {len(tif.series)} series)."
                )
            series = tif.series[series_index]
            ome_metadata = _merge_imagej_metadata(
                parse_ome_metadata(tif.ome_metadata, series_index=series_index),
                tif.imagej_metadata,
            )
            for page in series.pages:
                if page is None:
                    raise ValueError("The TIFF series has missing image pages.")
                page_tif = page.parent
                if page_tif is not tif and not allow_external:
                    raise ValueError(
                        "The TIFF series has missing or external image pages."
                    )
                page_size = page_tif.filehandle.size
                if page.offset is not None and isinstance(page, tifffile.TiffPage):
                    tag_count = Struct(page_tif.tiff.tagnoformat)
                    page_tif.filehandle.seek(page.offset)
                    (count,) = tag_count.unpack(
                        page_tif.filehandle.read(tag_count.size)
                    )
                    end = (
                        page.offset
                        + tag_count.size
                        + count * page_tif.tiff.tagsize
                        + page_tif.tiff.offsetsize
                    )
                    if end > page_size:
                        raise ValueError("Truncated TIFF image directory.")
                if any(
                    offset + length > page_size
                    for offset, length in zip(
                        page.dataoffsets, page.databytecounts, strict=True
                    )
                ):
                    raise ValueError("Truncated TIFF pixel data.")
            try:
                pixels = tifffile.memmap(payload, series=series_index, mode="r")
            except ValueError:
                pixels = series.asarray(out="memmap", maxworkers=1)
            return pixels, series.axes, ome_metadata
    except Exception as error:
        raise ValueError(f"Could not read TIFF: {error}") from error


def _remap_ome_channels(
    ome: OmeMetadata | None,
    channel_indices: tuple[int, ...],
) -> OmeMetadata | None:
    if ome is None:
        return None
    old_names = ome.channel_names
    new_names: list[str] = []
    new_voltage: dict[str, float] = {}
    new_gain: dict[str, float] = {}
    new_offset: dict[str, float] = {}
    new_pinhole: dict[str, float] = {}
    new_laser: dict[str, float] = {}
    for out_idx, src_idx in enumerate(channel_indices):
        dst_key = f"CH{out_idx + 1}"
        src_name = old_names[src_idx] if src_idx < len(old_names) else ""
        if src_name:
            new_names.append(src_name)
        src_key = src_name if src_name in {"CH1", "CH2"} else f"CH{src_idx + 1}"
        if src_key in ome.detector_voltage_v:
            new_voltage[dst_key] = ome.detector_voltage_v[src_key]
        if src_key in ome.detector_gain:
            new_gain[dst_key] = ome.detector_gain[src_key]
        if src_key in ome.detector_offset:
            new_offset[dst_key] = ome.detector_offset[src_key]
        if src_key in ome.pinhole_size_um:
            new_pinhole[dst_key] = ome.pinhole_size_um[src_key]
        if src_key in ome.laser_transmissivity_pct:
            new_laser[dst_key] = ome.laser_transmissivity_pct[src_key]
    return replace(
        ome,
        channel_names=tuple(new_names) if new_names else (),
        detector_voltage_v=new_voltage,
        detector_gain=new_gain,
        detector_offset=new_offset,
        pinhole_size_um=new_pinhole,
        laser_transmissivity_pct=new_laser,
    )


def _project_z_axis(
    pixels: NDArray, z_axis: int, mode: ZProjection
) -> NDArray:
    """Collapse a Z axis via max or mean projection into a disk-backed array."""
    out_shape = pixels.shape[:z_axis] + pixels.shape[z_axis + 1 :]
    out_dtype = np.float32 if mode == "mean" else pixels.dtype
    with NamedTemporaryFile(suffix=".dat") as backing:
        backing.truncate(int(np.prod(out_shape)) * np.dtype(out_dtype).itemsize)
        projected = np.memmap(backing.name, mode="r+", dtype=out_dtype, shape=out_shape)
        if z_axis == 0:
            if mode == "max":
                np.max(pixels, axis=0, out=projected)
            else:
                projected[...] = np.mean(pixels, axis=0, dtype=np.float64).astype(
                    out_dtype
                )
        else:
            for outer_idx in range(pixels.shape[0]):
                slab = pixels[outer_idx]
                if mode == "max":
                    projected[outer_idx] = np.max(slab, axis=z_axis - 1)
                else:
                    projected[outer_idx] = np.mean(
                        slab, axis=z_axis - 1, dtype=np.float64
                    ).astype(out_dtype)
        projected.flush()
        return projected


def read_tiff_stack(
    payload: bytes | Path,
    page_layout: PageLayout = "auto",
    *,
    series_index: int = 0,
    channel_indices: tuple[int, ...] | None = None,
    z_index: int | None = None,
    z_projection: ZProjection | None = None,
    treat_z_as_t: bool = False,
) -> ImageStack:
    """Normalize any OME-TIFF or TIFF stack to TCYX using TIFF/OME axes when available."""
    pixels, source_axes, ome_metadata = _read_tiff(payload, series_index=series_index)
    axes = source_axes
    if page_layout == "interleaved":
        if axes not in {"IYX", "QYX", "TYX"} or pixels.shape[0] % 2:
            raise ValueError(
                "Interleaved TIFFs need an even number of grayscale pages in IYX, QYX, or TYX order."
            )
        pixels = pixels.reshape(-1, 2, *pixels.shape[-2:])
        axes = "TCYX"
    elif page_layout == "auto":
        if axes in {"IYX", "QYX", "RYX"}:
            axes = "TYX"
        elif axes in {"IIYX", "IQYX", "QIYX", "QQYX"}:
            axes = "TCYX"
    else:
        raise ValueError(f"Unsupported TIFF page layout {page_layout!r}.")

    # Squeeze singleton non-spatial axes (e.g. Z=1, S=1, R=1, Q=1, I=1).
    for index in reversed(range(len(axes))):
        if axes[index] in "ZSRQI" and pixels.shape[index] == 1:
            pixels = np.squeeze(pixels, axis=index)
            axes = axes[:index] + axes[index + 1 :]

    # Handle multi-plane Z stacks when requested.
    if "Z" in axes:
        z_pos = axes.index("Z")
        z_size = pixels.shape[z_pos]
        if treat_z_as_t:
            if "T" in axes:
                t_pos = axes.index("T")
                if pixels.shape[t_pos] > 1:
                    raise ValueError(
                        "Cannot treat Z as T when the stack already has multiple T frames."
                    )
                pixels = np.squeeze(pixels, axis=t_pos)
                axes = axes[:t_pos] + axes[t_pos + 1 :]
            axes = axes.replace("Z", "T")
        elif z_index is not None and z_projection is not None:
            raise ValueError("Specify either z_index or z_projection, not both.")
        elif z_index is not None:
            if not (0 <= z_index < z_size):
                raise ValueError(
                    f"Z plane index {z_index} out of range for Z size {z_size}."
                )
            selector: list[slice | int] = [slice(None)] * pixels.ndim
            selector[z_pos] = z_index
            pixels = pixels[tuple(selector)]
            axes = axes[:z_pos] + axes[z_pos + 1 :]
        elif z_projection is not None:
            if z_projection not in {"max", "mean"}:
                raise ValueError("z_projection must be 'max' or 'mean'.")
            pixels = _project_z_axis(pixels, z_pos, z_projection)
            axes = axes[:z_pos] + axes[z_pos + 1 :]

    # Treat multi-sample axis S (e.g., RGB TYXS/YXS) as channels when C is absent.
    if "S" in axes and "C" not in axes:
        s_pos = axes.index("S")
        if pixels.shape[s_pos] == 2 or channel_indices is not None:
            axes = axes[:s_pos] + "C" + axes[s_pos + 1 :]

    if (
        len(axes) != len(set(axes))
        or not set("YX").issubset(axes)
        or not set(axes).issubset("TCYX")
    ):
        raise ValueError(
            f"Unsupported TIFF axes {source_axes} with shape {pixels.shape}. "
            "Supply a TYX/TCYX series, or specify z_index/z_projection/treat_z_as_t for Z stacks "
            "and channel_indices for multi-sample RGB stacks."
        )
    for axis in "TC":
        if axis not in axes:
            pixels = pixels[np.newaxis, ...]
            axes = axis + axes
    pixels = pixels.transpose(*(axes.index(axis) for axis in "TCYX"))

    if channel_indices is not None:
        if len(channel_indices) not in (1, 2) or len(set(channel_indices)) != len(
            channel_indices
        ):
            raise ValueError("channel_indices must contain 1 or 2 unique channel indices.")
        total_channels = pixels.shape[1]
        if any(idx < 0 or idx >= total_channels for idx in channel_indices):
            raise ValueError(
                f"channel_indices {channel_indices} out of range for {total_channels} channel(s)."
            )
        if len(channel_indices) == 1:
            idx0 = channel_indices[0]
            pixels = pixels[:, idx0 : idx0 + 1, :, :]
        elif channel_indices != (0, 1) or total_channels != 2:
            pixels = pixels[:, list(channel_indices), :, :]
        ome_metadata = _remap_ome_channels(ome_metadata, channel_indices)

    if any(size == 0 for size in pixels.shape) or pixels.shape[1] not in (1, 2):
        raise ValueError(
            f"The TIFF has {pixels.shape[1]} channel(s); select 1 or 2 channels using channel_indices."
        )
    if pixels.dtype.kind not in "buif":
        raise ValueError("TIFF pixels must be real-valued grayscale intensities.")
    pixels.setflags(write=False)
    return ImageStack(pixels, source_axes, page_layout, ome_metadata)


def parse_label_map(text: str, config: AnalysisConfig | None = None) -> dict[int, str]:
    """Parse a positive integer label map such as 1=1A, 2=1B."""
    mapping: dict[int, str] = {}
    for entry in text.replace("\n", ",").split(","):
        if not entry.strip():
            continue
        value, separator, roi = entry.partition("=")
        value, roi = value.strip(), roi.strip().upper()
        if (
            not separator
            or not value.isascii()
            or not value.isdecimal()
            or int(value) < 1
        ):
            raise ValueError("Enter positive pixel labels as 1=1A, 2=1B.")
        label = int(value)
        if label in mapping or roi in mapping.values():
            raise ValueError(
                "Each pixel label and ROI name must occur once in the label map."
            )
        if not is_background_roi(roi, config):
            roi_assignment(roi, config)
        mapping[label] = roi
    return mapping


def _raster_masks(
    array: NDArray,
    name: str,
    shape: tuple[int, int],
    label_map: Mapping[int, str] | None,
) -> Iterator[tuple[str, SpatialROI]]:
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.shape != shape or array.dtype.kind not in "buif":
        raise ValueError(
            f"{name}: expected a numeric 2D mask matching the stack shape {shape}."
        )
    values = np.unique(array)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name}: mask values must be finite and nonnegative.")
    foreground = values[values > 0]
    if not len(foreground):
        raise ValueError(f"{name}: the mask is empty.")
    roi = Path(name).stem.strip().upper()
    if len(foreground) == 1 and label_map is None:
        yield roi, SpatialROI(array != 0, name)
        return
    if label_map is None:
        raise ValueError(f"{name}: a numeric label image requires a label-to-ROI map.")
    if any(value != int(value) for value in foreground):
        raise ValueError(
            f"{name}: labeled mask pixels must be positive integers or zero background."
        )
    labels = {int(value) for value in foreground}
    if labels != set(label_map):
        raise ValueError(
            f"{name}: label map must match all foreground labels. "
            f"Missing mappings: {sorted(labels - set(label_map))}; "
            f"mapped labels absent from the image: {sorted(set(label_map) - labels)}."
        )
    for label in sorted(labels):
        yield label_map[label], SpatialROI(array == label, name, label)


def _fill_polygon(mask: NDArray[np.bool_], coords: NDArray) -> None:
    """Rasterize a closed path inside its bounding box using pixel centers."""
    left, top = np.maximum(np.floor(coords.min(axis=0)), 0).astype(int)
    right, bottom = np.minimum(np.ceil(coords.max(axis=0)), mask.shape[::-1]).astype(
        int
    )
    if right <= left or bottom <= top:
        return
    x, y = np.meshgrid(np.arange(left, right) + 0.5, np.arange(top, bottom) + 0.5)
    inside = PolygonPath(coords).contains_points(
        np.column_stack((x.ravel(), y.ravel()))
    )
    # XOR also preserves holes in composite ImageJ paths.
    mask[top:bottom, left:right] ^= inside.reshape(x.shape)


def _imagej_mask(roi: ImagejRoi, shape: tuple[int, int]) -> NDArray[np.bool_]:
    if roi.subtype != ROI_SUBTYPE.UNDEFINED:
        raise ValueError(f"Unsupported ImageJ ROI subtype {roi.subtype.name}.")
    if roi.roitype not in {
        ROI_TYPE.RECT,
        ROI_TYPE.OVAL,
        ROI_TYPE.POLYGON,
        ROI_TYPE.FREEHAND,
        ROI_TYPE.TRACED,
    }:
        raise ValueError(
            "ImageJ ROI must enclose an area (rectangle, oval, or polygon)."
        )

    mask = np.zeros(shape, dtype=bool)
    if roi.roitype in {ROI_TYPE.RECT, ROI_TYPE.OVAL} and not roi.composite:
        if roi.subpixelrect:
            left, top, width, height = roi.xd, roi.yd, roi.widthd, roi.heightd
        else:
            left, top = roi.left, roi.top
            width, height = roi.right - left, roi.bottom - top
        if (
            not np.isfinite([left, top, width, height]).all()
            or width <= 0
            or height <= 0
        ):
            raise ValueError("ImageJ ROI bounds must be finite and enclose an area.")
        x = np.arange(shape[1])[None, :] + 0.5 - left
        y = np.arange(shape[0])[:, None] + 0.5 - top
        if roi.roitype == ROI_TYPE.OVAL:
            return (2 * x / width - 1) ** 2 + (2 * y / height - 1) ** 2 <= 1
        radius = min(roi.rounded_rect_arc_size, width, height) / 2
        if radius > 0:
            return (x - np.clip(x, radius, width - radius)) ** 2 + (
                y - np.clip(y, radius, height - radius)
            ) ** 2 <= radius**2
        return (x >= 0) & (x < width) & (y >= 0) & (y < height)

    # Area coordinates are pixel corners. Test the centers in each path's crop.
    for coords in roi.coordinates(multi=True):
        if len(coords) < 3 or not np.isfinite(coords).all():
            raise ValueError("ImageJ ROI polygon needs at least three finite vertices.")
        _fill_polygon(mask, coords)
    return mask


def _imagej_masks(
    payload: bytes, name: str, shape: tuple[int, int]
) -> Iterator[tuple[str, SpatialROI]]:
    def decode(data: bytes, member: str, source: str) -> tuple[str, SpatialROI]:
        roi = ImagejRoi.frombytes(data)
        label = (roi.name or Path(member).stem).strip().upper()
        return label, SpatialROI(_imagej_mask(roi, shape), source)

    if Path(name).suffix.lower() == ".roi":
        yield decode(payload, name, name)
        return
    with ZipFile(BytesIO(payload)) as archive:
        entries = [
            entry
            for entry in archive.infolist()
            if not entry.is_dir()
            and Path(entry.filename).suffix.lower() == ".roi"
            and not Path(entry.filename).name.startswith("._")
        ]
        if not entries:
            raise ValueError("ImageJ ZIP contains no .roi files.")
        for entry in entries:
            yield decode(
                archive.read(entry), entry.filename, f"{name}/{entry.filename}"
            )


def read_roi_masks(
    files: Mapping[str, bytes],
    shape: tuple[int, int],
    label_map: Mapping[int, str] | None = None,
    config: AnalysisConfig | None = None,
) -> dict[str, SpatialROI]:
    """Read TIFF and ImageJ area masks in original stack coordinates."""
    if not files:
        raise ValueError("Supply at least one ROI mask for the TIFF recording.")
    rasters = [name for name in files if Path(name).suffix.lower() in TIFF_SUFFIXES]
    if label_map and len(rasters) != 1:
        raise ValueError("A label map applies to exactly one TIFF label image.")
    masks: dict[str, SpatialROI] = {}
    for name, payload in files.items():
        try:
            suffix = Path(name).suffix.lower()
            if suffix in {".roi", ".zip"}:
                entries = list(_imagej_masks(payload, name, shape))
            elif suffix in TIFF_SUFFIXES:
                entries = list(
                    _raster_masks(
                        _read_tiff(payload)[0], name, shape, label_map or None
                    )
                )
            else:
                raise ValueError(
                    "Use TIFF, ImageJ ROI, or ImageJ ZIP masks. NPY/NPZ masks are not supported."
                )
            for roi, spatial in entries:
                roi = roi.strip().upper()
                if not is_background_roi(roi, config):
                    roi_assignment(roi, config)
                if roi in masks:
                    raise ValueError(f"Duplicate ROI name {roi!r}.")
                if not spatial.mask.any():
                    raise ValueError(f"ROI {roi!r} is empty within the image.")
                masks[roi] = spatial
        except Exception as error:
            raise ValueError(f"Could not read ROI mask {name}: {error}") from error
    return masks


def _clip_bounds(channel: NDArray, clipping: PixelClipping) -> Bounds:
    if clipping.mode != "percentile":
        return clipping.lower, clipping.upper
    # Integer microscopy stacks use an exact bounded-size histogram.
    quantiles = np.array([clipping.lower, clipping.upper], dtype=float) / 100
    if channel.dtype.kind in "bui" and channel.dtype.itemsize <= 2:
        minimum = int(np.iinfo(channel.dtype).min) if channel.dtype.kind != "b" else 0
        maximum = int(np.iinfo(channel.dtype).max) if channel.dtype.kind != "b" else 1
        histogram = np.zeros(maximum - minimum + 1, dtype=np.int64)
        for image in channel:
            values = image.astype(np.int64).ravel() - minimum
            histogram += np.bincount(values, minlength=len(histogram))
        cumulative = histogram.cumsum()
        positions = quantiles * (int(cumulative[-1]) - 1)
        low = np.searchsorted(cumulative, np.floor(positions), side="right") + minimum
        high = np.searchsorted(cumulative, np.ceil(positions), side="right") + minimum
        result = low + (high - low) * (positions - np.floor(positions))
    else:
        # Exact linear percentiles for float/large-integer images. Compact finite
        # values frame by frame, then partition the disk-backed buffer in place.
        with TemporaryFile() as scratch:
            scratch.truncate(channel.size * 8)
            values = np.memmap(
                scratch, mode="r+", dtype=np.float64, shape=(channel.size,)
            )
            count = 0
            for image in channel:
                finite = image[np.isfinite(image)]
                values[count : count + finite.size] = finite
                count += finite.size
            if not count:
                return None, None
            positions = quantiles * (count - 1)
            low, high = np.floor(positions).astype(int), np.ceil(positions).astype(int)
            compact = values[:count]
            compact.partition(np.unique(np.concatenate([low, high])))
            result = compact[low] + (compact[high] - compact[low]) * (positions - low)
            del compact, values
    return float(result[0]), float(result[1])


def _clip_pixels(pixels: NDArray, bounds: Bounds) -> NDArray[np.float64]:
    values = pixels.astype(np.float64, copy=True)
    values[~np.isfinite(values)] = np.nan
    if bounds != (None, None):
        np.clip(values, *bounds, out=values)
    return values


def tiff_clipping_limits(
    stack: ImageStack, clipping: PixelClipping
) -> tuple[Bounds, ...]:
    return tuple(
        _clip_bounds(channel, clipping) for channel in stack.pixels.swapaxes(0, 1)
    )


def tiff_view_plane(
    stack: ImageStack,
    channel_index: int,
    mode: Projection,
    frame_index: int,
    bounds: Bounds,
) -> NDArray[np.float64]:
    """Return a clipped frame or temporal projection in original pixel coordinates."""
    channel = stack.pixels[:, channel_index]
    if mode == "frame":
        return _clip_pixels(channel[frame_index], bounds)
    if mode not in {"mean", "max", "std"}:
        raise ValueError(f"Unknown TIFF view mode {mode!r}.")

    shape = channel.shape[1:]
    if mode == "std":
        mean = np.zeros(shape, dtype=np.float64)
        m2 = np.zeros(shape, dtype=np.float64)
        count = np.zeros(shape, dtype=np.int64)
        for image in channel:
            values = _clip_pixels(image, bounds)
            valid = np.isfinite(values)
            if not valid.any():
                continue
            count[valid] += 1
            delta = values[valid] - mean[valid]
            mean[valid] += delta / count[valid]
            delta2 = values[valid] - mean[valid]
            m2[valid] += delta * delta2
        std = np.full(shape, np.nan, dtype=np.float64)
        multi = count > 1
        std[multi] = np.sqrt(np.maximum(m2[multi] / count[multi], 0.0))
        std[count == 1] = 0.0
        return std

    projected = np.full(shape, np.nan if mode == "max" else 0.0)
    count = np.zeros(shape, dtype=np.int64)
    for image in channel:
        values = _clip_pixels(image, bounds)
        if mode == "max":
            np.fmax(projected, values, out=projected)
        else:
            valid = np.isfinite(values)
            np.add(projected, values, where=valid, out=projected)
            count += valid
    if mode == "mean":
        np.divide(projected, count, where=count > 0, out=projected)
        projected[count == 0] = np.nan
    return projected


def encode_stack_movie(
    stack: ImageStack,
    channel_index: int,
    bounds: Bounds,
    *,
    max_dim: int = 384,
    quality: int = 68,
) -> bytes:
    """Encode all frames of one channel into a compact binary JPEG-frame container.

    Binary layout (little-endian):
      - 4 bytes magic: b"LSMV"
      - uint32 frame_count, uint32 width, uint32 height
      - frame_count * uint32 JPEG byte lengths
      - concatenated grayscale JPEG payloads
    """
    channel = stack.pixels[:, channel_index]
    frame_count, height, width = channel.shape
    lower, upper = bounds
    if lower is None or upper is None:
        stride = max(1, frame_count // 120)
        sample = channel[::stride].astype(np.float32, copy=False)
        finite = sample[np.isfinite(sample)]
        if finite.size:
            lower, upper = (
                float(np.percentile(finite, 1.0)),
                float(np.percentile(finite, 99.8)),
            )
            if upper <= lower:
                lower, upper = float(finite.min()), float(finite.max())
        else:
            lower, upper = 0.0, 1.0

    longest = max(height, width)
    if longest > max_dim:
        scale_xy = max_dim / longest
        out_w = max(1, int(round(width * scale_xy)))
        out_h = max(1, int(round(height * scale_xy)))
    else:
        out_w, out_h = width, height

    span = upper - lower
    frames_bytes: list[bytes] = []
    for index in range(frame_count):
        plane = _clip_pixels(channel[index], bounds)
        finite_mask = np.isfinite(plane)
        gray = np.zeros((height, width), dtype=np.uint8)
        if finite_mask.any():
            if span > 0:
                scaled = np.clip((plane[finite_mask] - lower) / span, 0.0, 1.0) * 255.0
                gray[finite_mask] = np.rint(scaled).astype(np.uint8)
            else:
                gray[finite_mask] = 128
        image = Image.fromarray(gray, mode="L")
        if (out_w, out_h) != (width, height):
            image = image.resize((out_w, out_h), Image.Resampling.BILINEAR)
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=quality)
        frames_bytes.append(buf.getvalue())

    header = Struct("<4sIII").pack(b"LSMV", frame_count, out_w, out_h)
    lengths = Struct(f"<{frame_count}I").pack(*(len(chunk) for chunk in frames_bytes))
    return b"".join([header, lengths, *frames_bytes])


def extract_tiff_recording(
    stack: ImageStack,
    masks: Mapping[str, SpatialROI],
    frame_interval_s: float | None = None,
    clipping: PixelClipping = NO_CLIPPING,
    *,
    single_channel: Channel = "CH1",
    resolved_limits: tuple[Bounds, ...] | None = None,
    config: AnalysisConfig | None = None,
    pixel_size_um: float | None = None,
) -> TiffRecording:
    """Clip per channel before averaging finite pixels within each ROI and frame."""
    ome = stack.ome_metadata
    if frame_interval_s is None:
        if ome is not None and ome.frame_interval_s is not None:
            frame_interval_s = ome.frame_interval_s
        else:
            raise ValueError(
                "TIFF frame interval is required when OME-TIFF timing metadata is absent."
            )
    if not np.isfinite(frame_interval_s) or frame_interval_s <= 0:
        raise ValueError("TIFF frame interval must be finite and positive (seconds).")
    if single_channel not in {"CH1", "CH2"}:
        raise ValueError("Name the single TIFF channel CH1 or CH2.")
    if not masks:
        raise ValueError("Supply at least one ROI mask for the TIFF recording.")

    pixels = stack.pixels
    frame_count, channel_count, height, width = pixels.shape
    times = np.arange(frame_count, dtype=float) * frame_interval_s
    if not np.isfinite(times).all():
        raise ValueError("TIFF frame timestamps exceed the supported range.")
    channels: tuple[Channel, ...] = (
        ("CH1", "CH2") if channel_count == 2 else (single_channel,)
    )
    channel_pixels = {
        channel: pixels[:, index] for index, channel in enumerate(channels)
    }
    limits = (
        tiff_clipping_limits(stack, clipping)
        if resolved_limits is None
        else resolved_limits
    )
    bounds = dict(zip(channels, limits, strict=True))
    tables: list[pd.DataFrame] = []
    metadata: list[dict[str, object]] = []
    previews: dict[str, MaskPreview] = {}
    frame_index = frame_count // 2
    ref_count = min(frame_count, 10)
    if config is not None:
        detector_ceiling = config.detector_ceiling
    elif ome is not None and ome.detector_ceiling is not None:
        detector_ceiling = ome.detector_ceiling
    elif pixels.dtype == np.uint8:
        detector_ceiling = 255.0
    elif pixels.dtype == np.uint16:
        detector_ceiling = 65535.0
    else:
        detector_ceiling = AnalysisConfig().detector_ceiling

    if pixel_size_um is not None:
        if not np.isfinite(pixel_size_um) or pixel_size_um <= 0:
            raise ValueError("pixel_size_um must be finite and positive.")
        effective_px_um: float | None = float(pixel_size_um)
    else:
        effective_px_um = ome.physical_size_x_um if ome is not None else None

    strata_traces: dict[Channel, dict[str, NDArray[np.float64]]] = {
        ch: {} for ch in channels
    }
    strata_pixel_counts: dict[Channel, dict[str, NDArray[np.int64]]] = {
        ch: {} for ch in channels
    }
    strata_ref_medians: dict[Channel, dict[str, NDArray[np.float64]]] = {
        ch: {} for ch in channels
    }
    per_frame_sat_counts: dict[Channel, dict[str, NDArray[np.int64]]] = {
        ch: {} for ch in channels
    }
    ref_any_sat_fraction: dict[Channel, dict[str, float]] = {
        ch: {} for ch in channels
    }
    normalized_masks: dict[str, SpatialROI] = {}
    for name, spatial in masks.items():
        label = name.strip().upper()
        if not is_background_roi(label, config):
            roi_assignment(label, config)
        if label in normalized_masks:
            raise ValueError(f"Duplicate ROI name {label!r}.")
        normalized_masks[label] = spatial
    for label in sorted(normalized_masks, key=roi_sort_key):
        spatial = normalized_masks[label]
        bg_roi = is_background_roi(label, config)
        if bg_roi:
            cell_type = "Background"
            assigned = ",".join(channels)
        else:
            cell_type, assigned = roi_assignment(label, config)
        if spatial.mask.shape != (height, width) or spatial.mask.dtype.kind != "b":
            raise ValueError(
                f"ROI {label}: supply a boolean mask matching the TIFF image."
            )
        yy, xx = np.nonzero(spatial.mask)
        if not len(yy):
            raise ValueError(f"ROI {label} is empty.")
        traces = pd.DataFrame(
            {
                "time_s": times,
                "roi": label,
                "assigned_cell_type": cell_type,
                "analyzed_channels": assigned,
            }
        )
        # Bound the temporary pixel buffer even for long recordings.
        block = max(1, 1_000_000 // len(yy))
        ceiling_by_channel: dict[Channel, NDArray[np.float64]] = {}
        eff_ceil = detector_ceiling if detector_ceiling is not None else 1023.0
        for channel, data in channel_pixels.items():
            mean = np.full(frame_count, np.nan)
            ceil_frac = (
                np.full(frame_count, np.nan) if detector_ceiling is not None else None
            )
            sat_counts = np.zeros(frame_count, dtype=np.int64)

            # Compute baseline reference (t=0..ref_count-1) per-pixel saturation & 5 unsaturated HDR strata
            ref_raw = data[:ref_count, yy, xx].astype(np.float64, copy=False)
            ref_finite = np.isfinite(ref_raw)
            ref_any_sat = np.any(ref_finite & (ref_raw >= eff_ceil), axis=0)
            ref_any_finite = np.any(ref_finite, axis=0)
            denom_px = int(np.count_nonzero(ref_any_finite))
            ref_any_sat_fraction[channel][label] = (
                float(np.count_nonzero(ref_any_sat) / denom_px) if denom_px > 0 else 0.0
            )
            with np.errstate(invalid="ignore"):
                ref_px_mean = np.nanmean(
                    np.where(ref_finite, ref_raw, np.nan), axis=0
                )
            unsat_mask = ref_any_finite & (~ref_any_sat) & np.isfinite(ref_px_mean)
            stratum_idx = np.full(len(yy), -1, dtype=np.int64)
            s_counts = np.zeros(N_STRATA, dtype=np.int64)
            s_medians = np.full(N_STRATA, np.nan, dtype=np.float64)
            if np.any(unsat_mask):
                unsat_vals = ref_px_mean[unsat_mask]
                edges = np.quantile(unsat_vals, STRATA_QUANTILES)
                # Assign each unsaturated pixel to one of 5 brightness strata [0..4]
                unsat_positions = np.flatnonzero(unsat_mask)
                bins = np.clip(
                    np.searchsorted(edges[1:-1], unsat_vals, side="right"),
                    0,
                    N_STRATA - 1,
                )
                stratum_idx[unsat_positions] = bins
                for q_i in range(N_STRATA):
                    in_q = bins == q_i
                    s_counts[q_i] = int(np.count_nonzero(in_q))
                    if s_counts[q_i] > 0:
                        s_medians[q_i] = float(np.median(unsat_vals[in_q]))
            s_traces = np.full((N_STRATA, frame_count), np.nan, dtype=np.float64)

            for start in range(0, frame_count, block):
                stop = min(start + block, frame_count)
                raw_block = data[start:stop, yy, xx]
                raw_f = raw_block.astype(np.float64, copy=False)
                raw_finite = np.isfinite(raw_f)
                at_eff_ceil = np.count_nonzero(
                    raw_finite & (raw_f >= eff_ceil), axis=1
                )
                sat_counts[start:stop] = at_eff_ceil
                if ceil_frac is not None and detector_ceiling is not None:
                    raw_count = np.count_nonzero(raw_finite, axis=1)
                    np.divide(
                        at_eff_ceil,
                        raw_count,
                        out=ceil_frac[start:stop],
                        where=raw_count > 0,
                    )
                for q_i in range(N_STRATA):
                    if s_counts[q_i] == 0:
                        continue
                    q_cols = stratum_idx == q_i
                    q_vals = raw_f[:, q_cols]
                    q_fin = raw_finite[:, q_cols]
                    q_cnt = np.count_nonzero(q_fin, axis=1)
                    np.divide(
                        np.where(q_fin, q_vals, 0.0).sum(axis=1),
                        q_cnt,
                        out=s_traces[q_i, start:stop],
                        where=q_cnt > 0,
                    )
                values = _clip_pixels(raw_block, bounds[channel])
                count = np.count_nonzero(np.isfinite(values), axis=1)
                np.divide(
                    np.nansum(values, axis=1),
                    count,
                    out=mean[start:stop],
                    where=count > 0,
                )
            traces[channel] = mean
            if ceil_frac is not None:
                traces[f"{channel}_ceiling_fraction"] = ceil_frac
                ceiling_by_channel[channel] = ceil_frac
            strata_traces[channel][label] = s_traces
            strata_pixel_counts[channel][label] = s_counts
            strata_ref_medians[channel][label] = s_medians
            per_frame_sat_counts[channel][label] = sat_counts
        tables.append(traces)

        x0, x1 = max(0, int(xx.min()) - 5), min(width, int(xx.max()) + 6)
        y0, y1 = max(0, int(yy.min()) - 5), min(height, int(yy.max()) + 6)
        preview_channel = channels[0] if bg_roi else assigned
        image = (
            _clip_pixels(
                channel_pixels[preview_channel][frame_index, y0:y1, x0:x1],
                bounds[preview_channel],
            )
            if preview_channel in channel_pixels
            else None
        )
        previews[label] = MaskPreview(
            spatial.mask[y0:y1, x0:x1].copy(),
            image,
            x0,
            y0,
            frame_index,
            cell_type,
            assigned,
        )
        applied_lower, applied_upper = (
            bounds.get(assigned, (None, None)) if not bg_roi else (None, None)
        )
        assigned_ceil = (
            ceiling_by_channel.get(cast(Channel, assigned))
            if not bg_roi and assigned in ceiling_by_channel
            else None
        )
        valid_ceil = (
            assigned_ceil[np.isfinite(assigned_ceil)]
            if assigned_ceil is not None
            else np.array([], dtype=float)
        )
        metadata.append(
            {
                "roi": label,
                "source_format": "TIFF",
                "tiff_axes": stack.source_axes,
                "tiff_page_layout": stack.page_layout,
                "frame_count": frame_count,
                "frame_interval_s": frame_interval_s,
                "ome_timing_source": ome.timing_source if ome is not None else None,
                "ome_significant_bits": (
                    ome.significant_bits if ome is not None else None
                ),
                "ome_physical_size_x_um": (
                    ome.physical_size_x_um if ome is not None else None
                ),
                "ome_physical_size_y_um": (
                    ome.physical_size_y_um if ome is not None else None
                ),
                "effective_pixel_size_um": effective_px_um,
                "roi_area_um2": (
                    float(len(yy) * (effective_px_um**2))
                    if effective_px_um is not None
                    else float("nan")
                ),
                "ome_recorded_objective": (
                    ome.recorded_objective if ome is not None else None
                ),
                "ome_area_zoom": ome.area_zoom if ome is not None else None,
                "ome_pmt_voltage_v": (
                    ome.detector_voltage_v.get(assigned)
                    if ome is not None and not bg_roi
                    else None
                ),
                "ome_pmt_gain": (
                    ome.detector_gain.get(assigned)
                    if ome is not None and not bg_roi
                    else None
                ),
                "ome_pmt_offset": (
                    ome.detector_offset.get(assigned)
                    if ome is not None and not bg_roi
                    else None
                ),
                "available_channels": ",".join(channels),
                "image_height_px": height,
                "image_width_px": width,
                "roi_mask_source": spatial.source,
                "roi_mask_label_value": spatial.label_value,
                "roi_pixel_count": len(yy),
                "roi_x_min_px": int(xx.min()),
                "roi_x_max_px": int(xx.max()),
                "roi_y_min_px": int(yy.min()),
                "roi_y_max_px": int(yy.max()),
                "detector_ceiling": detector_ceiling,
                "roi_ceiling_fraction_mean": (
                    float(valid_ceil.mean()) if valid_ceil.size else float("nan")
                ),
                "roi_ceiling_fraction_max": (
                    float(valid_ceil.max()) if valid_ceil.size else float("nan")
                ),
                "roi_ceiling_fraction_frame0": (
                    float(assigned_ceil[0])
                    if assigned_ceil is not None and len(assigned_ceil)
                    else float("nan")
                ),
                "roi_frames_with_ceiling": (
                    int(np.count_nonzero(valid_ceil > 0))
                    if valid_ceil.size
                    else 0
                ),
                "pixel_clipping_mode": clipping.mode,
                "pixel_clipping_lower": clipping.lower,
                "pixel_clipping_upper": clipping.upper,
                "applied_clip_lower": applied_lower,
                "applied_clip_upper": applied_upper,
                "ch1_clip_lower": bounds.get("CH1", (None, None))[0],
                "ch1_clip_upper": bounds.get("CH1", (None, None))[1],
                "ch2_clip_lower": bounds.get("CH2", (None, None))[0],
                "ch2_clip_upper": bounds.get("CH2", (None, None))[1],
            }
        )
    reference_images: dict[Channel, NDArray[np.float64]] = {}
    for ch, ch_data in channel_pixels.items():
        ref_slice = ch_data[:ref_count].astype(np.float64, copy=False)
        ref_slice = np.where(np.isfinite(ref_slice), ref_slice, np.nan)
        reference_images[ch] = np.nanmean(ref_slice, axis=0)
    return TiffRecording(
        pd.concat(tables, ignore_index=True),
        pd.DataFrame(metadata),
        previews,
        reference_images=reference_images,
        roi_masks={label: spatial.mask.copy() for label, spatial in normalized_masks.items()},
        reference_frame_count=ref_count,
        detector_ceiling=detector_ceiling,
        ome_metadata=ome,
        effective_pixel_size_um=effective_px_um,
        strata_traces=strata_traces,
        strata_pixel_counts=strata_pixel_counts,
        strata_ref_medians=strata_ref_medians,
        per_frame_sat_counts=per_frame_sat_counts,
        ref_any_sat_fraction=ref_any_sat_fraction,
    )


def export_calitrix_detector(
    recording: TiffRecording,
    *,
    channel: Channel = "CH2",
    config: AnalysisConfig | None = None,
    output_path: Path | None = None,
) -> bytes:
    """Export native raw baseline pixel template, boolean ROI masks, HDR strata, and hardware metadata for Calitrix."""
    if channel not in recording.reference_images:
        raise ValueError(
            f"Channel {channel} is not available in this TIFF recording "
            f"(available: {sorted(recording.reference_images)})."
        )
    if not recording.roi_masks:
        raise ValueError("TIFF recording does not contain spatial ROI masks.")

    reference_counts = np.asarray(recording.reference_images[channel], dtype=np.float64)
    detector_max = int(round(recording.detector_ceiling or 1023.0))

    bio_rois: list[str] = []
    for label in sorted(recording.roi_masks, key=roi_sort_key):
        if is_background_roi(label, config):
            continue
        _, assigned = roi_assignment(label, config)
        if assigned == channel:
            bio_rois.append(label)

    if not bio_rois:
        raise ValueError(f"No biological ROIs assigned to {channel} were found.")

    resolved_bg = resolve_background_roi(
        channel, set(recording.roi_masks.keys()), config
    )
    bg_name = resolved_bg or ""
    bg_mask = recording.roi_masks[resolved_bg] if resolved_bg is not None else None

    if bg_mask is not None:
        bg_vals = reference_counts[bg_mask]
        bg_finite = bg_vals[np.isfinite(bg_vals)]
        background_counts = float(np.median(bg_finite)) if bg_finite.size else 0.0
    else:
        background_counts = 0.0

    masks_stack = np.stack([recording.roi_masks[roi] for roi in bio_rois], axis=0)
    ch_ref_sat = recording.ref_any_sat_fraction.get(channel, {})
    censored_frac = np.array(
        [
            float(
                ch_ref_sat[roi]
                if roi in ch_ref_sat
                else np.mean(reference_counts[recording.roi_masks[roi]] >= detector_max)
            )
            for roi in bio_rois
        ],
        dtype=np.float64,
    )
    payload: dict[str, object] = {
        "reference_counts": reference_counts,
        "background_counts": np.array(background_counts, dtype=np.float64),
        "detector_max": np.array(detector_max, dtype=np.int64),
        "channel": np.array(channel),
        "roi_order": np.array(bio_rois),
        "masks": masks_stack,
        "censored_reference_fraction": censored_frac,
        "reference_frame_count": np.array(recording.reference_frame_count, dtype=np.int64),
        "background_roi": np.array(bg_name),
        "roi_total_pixels": np.array(
            [int(np.count_nonzero(recording.roi_masks[roi])) for roi in bio_rois],
            dtype=np.int64,
        ),
    }
    ch_strata = recording.strata_traces.get(channel, {})
    ch_scounts = recording.strata_pixel_counts.get(channel, {})
    ch_smeds = recording.strata_ref_medians.get(channel, {})
    ch_sat = recording.per_frame_sat_counts.get(channel, {})
    if all(roi in ch_strata for roi in bio_rois):
        payload["strata_quantiles"] = np.array(STRATA_QUANTILES, dtype=np.float64)
        payload["strata_traces"] = np.stack([ch_strata[roi] for roi in bio_rois], axis=0)
        payload["strata_pixel_counts"] = np.stack(
            [ch_scounts[roi] for roi in bio_rois], axis=0
        )
        payload["strata_ref_medians"] = np.stack(
            [ch_smeds[roi] for roi in bio_rois], axis=0
        )
    if all(roi in ch_sat for roi in bio_rois):
        payload["per_frame_sat_counts"] = np.stack(
            [ch_sat[roi] for roi in bio_rois], axis=0
        )
    ome = recording.ome_metadata
    if ome is not None:
        if channel in ome.detector_voltage_v:
            payload["pmt_voltage_v"] = np.array(
                ome.detector_voltage_v[channel], dtype=np.float64
            )
        if channel in ome.detector_gain:
            payload["pmt_gain"] = np.array(ome.detector_gain[channel], dtype=np.float64)
        if channel in ome.detector_offset:
            payload["pmt_offset"] = np.array(
                ome.detector_offset[channel], dtype=np.float64
            )
        if channel in ome.pinhole_size_um:
            payload["pinhole_um"] = np.array(
                ome.pinhole_size_um[channel], dtype=np.float64
            )
        if channel in ome.laser_transmissivity_pct:
            payload["laser_transmissivity_pct"] = np.array(
                ome.laser_transmissivity_pct[channel], dtype=np.float64
            )
        if recording.effective_pixel_size_um is not None:
            payload["pixel_size_um"] = np.array(
                recording.effective_pixel_size_um, dtype=np.float64
            )
        if ome.area_zoom is not None:
            payload["area_zoom"] = np.array(ome.area_zoom, dtype=np.float64)
        if ome.recorded_objective is not None:
            payload["recorded_objective"] = np.array(ome.recorded_objective)

    for roi in bio_rois:
        payload[roi] = recording.roi_masks[roi]
    if bg_mask is not None:
        payload["background_mask"] = bg_mask

    buf = BytesIO()
    np.savez_compressed(buf, **payload)  # type: ignore[arg-type]
    raw_bytes = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(raw_bytes)
    return raw_bytes


def write_calitrix_handoff(
    *,
    recording_id: str,
    summary: pd.DataFrame,
    raw_traces: pd.DataFrame,
    windows: list[object],
    config: AnalysisConfig,
    output_dir: Path,
    tiff_recording: TiffRecording | None = None,
    channel: Channel = "CH2",
) -> Path:
    """Write a dual-channel Calitrix handoff bundle (CH1 + CH2 detectors + hardware manifest)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rec_summary = summary[summary["recording_id"] == recording_id].copy()
    if rec_summary.empty:
        raise ValueError(f"Recording {recording_id!r} not found in summary table.")

    safe_stem = Path(recording_id).stem
    summary_path = output_dir / "windowed_roi_summary.csv"
    traces_path = output_dir / f"{safe_stem}_raw_traces.csv"
    settings_path = output_dir / "analysis_settings.json"

    rec_summary.to_csv(summary_path, index=False)
    raw_traces.to_csv(traces_path, index=False)
    settings_path.write_text(
        json.dumps(
            {
                "config": asdict(config),
                "windows": [asdict(w) for w in windows],  # type: ignore[call-overload]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    detectors_map: dict[str, str] = {}
    detectors_sha256: dict[str, str] = {}
    if tiff_recording is not None:
        for ch_candidate in ("CH2", "CH1"):
            if ch_candidate not in tiff_recording.reference_images:
                continue
            try:
                det_path = output_dir / f"detector_{ch_candidate}.npz"
                det_bytes = export_calitrix_detector(
                    tiff_recording,
                    channel=ch_candidate,
                    config=config,
                    output_path=det_path,
                )
                detectors_map[ch_candidate] = det_path.name
                detectors_sha256[ch_candidate] = hashlib.sha256(det_bytes).hexdigest()
            except ValueError:
                continue

    detector_name = detectors_map.get(channel)
    detector_sha256 = detectors_sha256.get(channel)

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    ome_hw: dict[str, object] | None = None
    if tiff_recording is not None and tiff_recording.ome_metadata is not None:
        ome = tiff_recording.ome_metadata
        ome_hw = {
            "frame_interval_s": ome.frame_interval_s,
            "timing_source": ome.timing_source,
            "significant_bits": ome.significant_bits,
            "recorded_objective": ome.recorded_objective,
            "recorded_magnification": ome.recorded_magnification,
            "recorded_na": ome.recorded_na,
            "area_zoom": ome.area_zoom,
            "recorded_physical_size_x_um": ome.physical_size_x_um,
            "effective_pixel_size_um": tiff_recording.effective_pixel_size_um,
            "detector_voltage_v": ome.detector_voltage_v,
            "detector_gain": ome.detector_gain,
            "detector_offset": ome.detector_offset,
            "pinhole_size_um": ome.pinhole_size_um,
            "laser_transmissivity_pct": ome.laser_transmissivity_pct,
        }

    manifest = {
        "schema_version": 2,
        "producer": "Oscillome",
        "recording_id": recording_id,
        "channel": channel,
        "detectors": detectors_map,
        "ome_hardware": ome_hw,
        "files": {
            "roi_summary": summary_path.name,
            "observed_traces": traces_path.name,
            "analysis_settings": settings_path.name,
            "detector_npz": detector_name,
        },
        "sha256": {
            "roi_summary": _sha256(summary_path),
            "observed_traces": _sha256(traces_path),
            "analysis_settings": _sha256(settings_path),
            "detector_npz": detector_sha256,
            "detectors": detectors_sha256,
        },
    }
    manifest_path = output_dir / "calitrix_handoff.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path
