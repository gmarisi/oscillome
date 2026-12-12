"""Oscillome's windowed Streamlit entry point: streamlit run oscillome.py."""

import hashlib
import json
import os
from base64 import b64encode
from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit.runtime.uploaded_file_manager import UploadedFile

from analysis import AnalysisResult, analyze_recordings
from calitrix_client import (
    DEFAULT_CALITRIX_URL,
    CalitrixClientError,
    check_health,
    get_fit_job,
    submit_fit_job,
)
from config import (
    TIF_SUMMARY_FILENAME,
    AnalysisConfig,
    BackgroundMode,
    CellType,
    Channel,
    ClipMode,
    DetectionSettings,
    PixelClipping,
    Projection,
    TimeWindow,
    is_background_roi,
    roi_assignment,
    roi_sort_key,
)
from io_handler import (
    Bounds,
    CanvasDrawing,
    ImageStack,
    OmeMetadata,
    PageLayout,
    TIFF_SUFFIXES,
    TiffRecording,
    TiffSeriesInfo,
    ZProjection,
    encode_stack_movie,
    export_calitrix_detector,
    extract_tiff_recording,
    inspect_tiff_file,
    load_canvas_drawings_json,
    parse_canvas_drawing,
    parse_label_map,
    rasterize_canvas_drawing,
    read_csv_recording,
    read_roi_masks,
    read_tiff_stack,
    save_canvas_drawings_json,
    tiff_clipping_limits,
    tiff_view_plane,
    write_calitrix_handoff,
)
from plotting import (
    build_results_zip,
    plot_comparison,
    plot_mask_overlay,
    plot_roi_windows,
    plot_trace_preview,
)
from roi_canvas import mount_roi_canvas, register_roi_canvas

ROI_CANVAS = register_roi_canvas()

MAX_UPLOAD_MB = 4096
TiffSource = bytes | Path


def _source_token(
    source: TiffSource, file_id: str | None = None
) -> str:
    """Return a lightweight cache/identity token without re-hashing multi-GB buffers."""
    if isinstance(source, Path):
        resolved = source.resolve()
        stat = resolved.stat()
        return f"path:{resolved}:{stat.st_size}:{stat.st_mtime_ns}"
    if file_id:
        return f"upload:{file_id}:{len(source)}"
    return hashlib.sha256(source).hexdigest()


def _parse_local_paths(text: str) -> list[Path]:
    """Parse newline-separated local CSV/TIFF file paths (supports Finder-quoted paths)."""
    paths: list[Path] = []
    for raw_line in text.splitlines():
        entry = raw_line.strip()
        if not entry:
            continue
        if len(entry) >= 2 and entry[0] == entry[-1] and entry[0] in {"'", '"'}:
            entry = entry[1:-1]
        candidate = Path(entry).expanduser()
        if not candidate.exists() and r"\ " in entry:
            unescaped = Path(entry.replace(r"\ ", " ")).expanduser()
            if unescaped.exists():
                candidate = unescaped
        if not candidate.exists():
            raise ValueError(f"Local file not found: {candidate}")
        if not candidate.is_file():
            raise ValueError(f"Local path is not a file: {candidate}")
        if candidate.suffix.lower() not in {".csv", *TIFF_SUFFIXES}:
            raise ValueError(
                f"Unsupported file type for {candidate.name} (expected .csv, .tif, .tiff, or .btf)."
            )
        paths.append(candidate)
    return paths


@dataclass(frozen=True)
class StackSelection:
    layout: PageLayout = "auto"
    series_index: int = 0
    channel_indices: tuple[int, ...] | None = None
    z_index: int | None = None
    z_projection: ZProjection | None = None
    treat_z_as_t: bool = False


@st.cache_data(max_entries=16, ttl=900, show_spinner=False)
def tiff_series_info(
    _source: TiffSource, source_token: str
) -> list[TiffSeriesInfo]:
    del source_token
    return inspect_tiff_file(_source)


@st.cache_resource(max_entries=1, ttl=900, show_spinner=False)
def decode_stack(
    _source: TiffSource, source_token: str, selection: StackSelection
) -> ImageStack:
    del source_token
    return read_tiff_stack(
        _source,
        selection.layout,
        series_index=selection.series_index,
        channel_indices=selection.channel_indices,
        z_index=selection.z_index,
        z_projection=selection.z_projection,
        treat_z_as_t=selection.treat_z_as_t,
    )


load_csv = st.cache_data(max_entries=16, show_spinner=False)(read_csv_recording)


@st.cache_data(max_entries=16, ttl=900, show_spinner=False)
def tiff_shape(
    _source: TiffSource, source_token: str, selection: StackSelection
) -> tuple[int, int, int, int]:
    frames, channels, height, width = decode_stack(
        _source, source_token, selection
    ).pixels.shape
    return frames, channels, height, width


@st.cache_data(max_entries=16, ttl=900, show_spinner=False)
def tiff_ome_metadata(
    _source: TiffSource, source_token: str, selection: StackSelection
) -> OmeMetadata | None:
    return decode_stack(_source, source_token, selection).ome_metadata


@st.cache_data(max_entries=16, ttl=900, show_spinner=False)
def clipping_limits(
    _source: TiffSource,
    source_token: str,
    selection: StackSelection,
    clipping: PixelClipping,
) -> tuple[Bounds, ...]:
    return tiff_clipping_limits(decode_stack(_source, source_token, selection), clipping)


@st.cache_data(max_entries=32, ttl=900, show_spinner=False)
def stack_view_png(
    _source: TiffSource,
    source_token: str,
    selection: StackSelection,
    channel: int,
    mode: Projection,
    frame: int,
    limits: Bounds,
) -> str:
    plane = tiff_view_plane(
        decode_stack(_source, source_token, selection), channel, mode, frame, limits
    )
    finite = np.isfinite(plane)
    gray = np.zeros(plane.shape, dtype=np.uint8)
    if finite.any():
        pixels = plane[finite]
        lower, upper = limits
        if lower is None or upper is None:
            lower, upper = float(pixels.min()), float(pixels.max())
        if lower < upper:
            gray[finite] = np.rint(
                np.clip((pixels - lower) / (upper - lower), 0, 1) * 255
            )
        else:
            gray[finite] = 128
    image = Image.fromarray(gray)
    image.thumbnail((880, 600))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


@st.cache_data(max_entries=4, ttl=900, show_spinner=False)
def stack_movie_bytes(
    _source: TiffSource,
    source_token: str,
    selection: StackSelection,
    channel: int,
    limits: Bounds,
) -> bytes:
    return encode_stack_movie(
        decode_stack(_source, source_token, selection), channel, limits
    )


def _register_movie_media(
    movie_bytes: bytes, coordinates: str
) -> tuple[str | None, str | None]:
    """Serve packed movie bytes through Streamlit's media manager (or small base64 fallback)."""
    try:
        from streamlit.runtime import Runtime

        if Runtime.exists():
            url = Runtime.instance().media_file_mgr.add(
                movie_bytes,
                "application/octet-stream",
                coordinates=coordinates,
            )
            return url, None
    except Exception:
        pass
    if len(movie_bytes) <= 2_000_000:
        return None, b64encode(movie_bytes).decode("ascii")
    return None, None


def _saved_rois_dir() -> Path:
    custom = os.environ.get("OSCILLOME_SAVED_ROIS_DIR")
    if custom:
        return Path(custom)
    return Path(__file__).resolve().parent / "output" / "saved_rois"


def _roi_sidecar_path(recording_name: str) -> Path:
    stem = recording_name
    for suffix in (".ome.tif", ".ome.tiff", ".ome.btf", ".tif", ".tiff", ".btf"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return _saved_rois_dir() / f"{stem}.rois.json"


@st.cache_data(max_entries=12, ttl=900, show_spinner=False)
def load_tiff(
    _source: TiffSource,
    source_token: str,
    mask_files: dict[str, bytes],
    label_map: dict[int, str],
    interval: float,
    clipping: PixelClipping,
    selection: StackSelection,
    channel: Channel,
    drawings: dict[str, CanvasDrawing],
    routing: AnalysisConfig | None = None,
    pixel_size_um: float | None = None,
) -> TiffRecording:
    stack = decode_stack(_source, source_token, selection)
    shape = stack.pixels.shape[-2:]
    masks = read_roi_masks(mask_files, shape, label_map, routing) if mask_files else {}
    if label_map and not mask_files:
        raise ValueError("Upload a numeric mask image to use a label map.")
    duplicates = sorted(masks.keys() & drawings.keys(), key=roi_sort_key)
    if duplicates:
        raise ValueError(
            f"Drawn and uploaded masks share these ROI labels: {', '.join(duplicates)}."
        )
    masks.update(
        {
            roi: rasterize_canvas_drawing(drawing, shape)
            for roi, drawing in drawings.items()
        }
    )
    return extract_tiff_recording(
        stack,
        masks,
        interval,
        clipping,
        single_channel=channel,
        config=routing,
        resolved_limits=clipping_limits(_source, source_token, selection, clipping),
        pixel_size_um=pixel_size_um,
    )


@dataclass
class DrawingSession:
    drawings: dict[str, CanvasDrawing] = field(default_factory=dict)
    revision: int = 0
    error: str | None = None


def render_stack_editor(
    source: TiffSource,
    source_token: str,
    selection: StackSelection,
    dimensions: tuple[int, int, int, int],
    channels: tuple[Channel, ...],
    limits: tuple[Bounds, ...],
    key: str,
    routing: AnalysisConfig | None = None,
    frame_interval_s: float | None = None,
    recording_name: str = "",
    ome_channel_names: tuple[str, ...] = (),
) -> dict[str, CanvasDrawing]:
    frames, _, height, width = dimensions
    shape = (height, width)
    sidecar_path = _roi_sidecar_path(recording_name) if recording_name else None
    session_key = f"drawings_{key}"
    if session_key not in st.session_state:
        initial_drawings: dict[str, CanvasDrawing] = {}
        if sidecar_path is not None and sidecar_path.is_file():
            try:
                initial_drawings = load_canvas_drawings_json(
                    sidecar_path, shape, routing
                )
            except (OSError, ValueError, TypeError):
                initial_drawings = {}
        st.session_state[session_key] = DrawingSession(drawings=initial_drawings)
    state: DrawingSession = st.session_state[session_key]
    canvas_key = f"canvas_{key}"

    def _persist_sidecar() -> None:
        if sidecar_path is None:
            return
        if state.drawings:
            save_canvas_drawings_json(
                state.drawings,
                sidecar_path,
                image_shape=shape,
                recording_name=recording_name,
            )
        elif sidecar_path.is_file():
            sidecar_path.unlink(missing_ok=True)

    def apply_edit() -> None:
        event = getattr(st.session_state.get(canvas_key), "edit", None)
        state.revision += 1
        state.error = None
        try:
            if not isinstance(event, dict):
                raise TypeError("Invalid canvas action.")
            if event.get("action") == "save":
                roi, drawing = parse_canvas_drawing(event, shape, routing)
                if roi in state.drawings:
                    raise ValueError(
                        f"ROI {roi} already exists. Remove its saved drawing to redraw it."
                    )
                rasterize_canvas_drawing(drawing, shape)
                state.drawings[roi] = drawing
                _persist_sidecar()
            elif event.get("action") == "remove":
                roi = event.get("roi")
                if isinstance(roi, str):
                    state.drawings.pop(roi, None)
                    _persist_sidecar()
        except (TypeError, ValueError, OSError) as error:
            state.error = str(error)

    view_modes: dict[str, str] = {
        "frame": "Frame",
        "play": "Movie playback (10 fps)",
        "mean": "Mean intensity projection",
        "max": "Max intensity projection",
        "std": "Activity map (SD projection)",
    }
    if frames <= 1:
        view_modes.pop("play", None)
    base_channel_names = {"CH1": "CH1 · Green", "CH2": "CH2 · Red"}
    channel_names: dict[Channel, str] = {}
    for ch_idx, ch in enumerate(channels):
        label = base_channel_names[ch]
        if ch_idx < len(ome_channel_names) and ome_channel_names[ch_idx] not in {
            "",
            ch,
        }:
            label = f"{label} ({ome_channel_names[ch_idx]})"
        channel_names[ch] = label
    with st.container(border=True):
        st.subheader("Stack viewer and ROI editor")
        view_col, channel_col = st.columns(2)
        mode = view_col.selectbox(
            "View",
            list(view_modes),
            format_func=view_modes.__getitem__,
            key=f"view_{key}",
        )
        viewed_channel = channel_col.selectbox(
            "View channel",
            channels,
            format_func=channel_names.__getitem__,
            key=f"view_channel_{key}_{channels}",
        )
        index = channels.index(viewed_channel)
        frame = 1
        if frames > 1 and mode != "play":
            frame = st.slider(
                "Frame", 1, frames, 1, disabled=mode != "frame", key=f"frame_{key}"
            )
        poster_mode: Projection = "frame" if mode == "play" else cast(Projection, mode)
        image = stack_view_png(
            source,
            source_token,
            selection,
            index,
            poster_mode,
            frame - 1 if mode == "frame" else 0,
            limits[index],
        )
        movie_url: str | None = None
        movie_b64: str | None = None
        movie_id: str | None = None
        if mode == "play":
            with st.spinner("Preparing 10 fps movie…"):
                movie_payload = stack_movie_bytes(
                    source, source_token, selection, index, limits[index]
                )
            movie_id = hashlib.sha256(
                f"{source_token}|{selection}|{index}|{limits[index]}".encode()
            ).hexdigest()
            movie_url, movie_b64 = _register_movie_media(
                movie_payload, coordinates=f"oscillome_movie_{key}"
            )
        if state.error:
            st.error(state.error)
        mount_roi_canvas(
            ROI_CANVAS,
            image,
            shape,
            state.drawings,
            key=canvas_key,
            revision=state.revision,
            edit_error=state.error is not None,
            on_edit=apply_edit,
            config=routing,
            movie_mode=mode == "play",
            movie_url=movie_url,
            movie_b64=movie_b64,
            movie_id=movie_id,
            frame_count=frames,
            frame_interval_s=frame_interval_s,
            default_fps=10,
        )
        if mode == "play":
            st.caption(
                "Space: play/pause · ←/→: step frame · Clicking the canvas pauses playback so you can draw an ROI directly on that frame. Use Gain to brighten dim astrocyte waves."
            )
        else:
            st.caption(
                "Saved ROIs stay in place as you change views (auto-saved to output/saved_rois/). Labels: 1A/2A… → CH2, 1B/2B… → CH1, BG/BG1/BG2 → Background."
            )
        rois_dir = _saved_rois_dir()
        other_sidecars = (
            sorted(
                p
                for p in rois_dir.glob("*.rois.json")
                if sidecar_path is None or p.resolve() != sidecar_path.resolve()
            )
            if rois_dir.is_dir()
            else []
        )
        if other_sidecars:
            copy_key = f"copy_sidecar_{key}"
            options = [""] + [p.name.removesuffix(".rois.json") for p in other_sidecars]
            by_stem = {p.name.removesuffix(".rois.json"): p for p in other_sidecars}

            def _apply_copied_rois() -> None:
                chosen_stem = st.session_state.get(copy_key, "")
                if not chosen_stem or chosen_stem not in by_stem:
                    return
                try:
                    copied = load_canvas_drawings_json(
                        by_stem[chosen_stem], shape, routing
                    )
                    state.drawings = copied
                    state.revision += 1
                    state.error = None
                    _persist_sidecar()
                except (OSError, ValueError, TypeError) as err:
                    state.error = str(err)
                st.session_state[copy_key] = ""

            st.selectbox(
                "Copy saved ROIs from another recording",
                options,
                index=0,
                format_func=lambda s: "Select a saved ROI set…" if not s else s,
                key=copy_key,
                on_change=_apply_copied_rois,
            )
    return state.drawings


def render_clipping_controls() -> PixelClipping | None:
    with st.sidebar:
        st.header("TIFF pixel clipping")
        mode = st.selectbox(
            "Clipping method", ["Off", "Intensity limits", "Percentiles"]
        )
        if mode == "Off":
            return PixelClipping()
        method: ClipMode
        if mode == "Percentiles":
            method = "percentile"
            lower, upper = st.slider(
                "Percentile range",
                0.0,
                100.0,
                (0.1, 99.9),
                step=0.1,
                key="clipping_percentiles",
                persist_state="page",
            )
            st.caption("Each channel's limits use finite pixels across all frames.")
        else:
            method = "intensity"
            lower = st.number_input(
                "Minimum intensity (a.u.)",
                value=None,
                step=1.0,
                key="clipping_min",
                persist_state="page",
            )
            upper = st.number_input(
                "Maximum intensity (a.u.)",
                value=None,
                step=1.0,
                key="clipping_max",
                persist_state="page",
            )
            if lower is None or upper is None:
                st.info("Enter both intensity limits to apply clipping.")
                return None
        try:
            return PixelClipping(method, lower, upper)
        except ValueError as error:
            st.error(str(error))
            return None


def render_tiff_input(
    name: str,
    source: TiffSource,
    source_token: str,
    clipping: PixelClipping,
    routing: AnalysisConfig | None = None,
) -> tuple[TiffRecording, dict[str, object]] | None:
    key = name
    with st.expander(f"TIFF input · {key}", expanded=True):
        series_list = tiff_series_info(source, source_token)
        series_index = 0
        if len(series_list) > 1:
            series_labels = {
                s.index: f"{s.index}: {s.name} ({s.axes} · {'×'.join(str(d) for d in s.shape)})"
                for s in series_list
            }
            series_index = st.selectbox(
                "OME-TIFF / TIFF series",
                [s.index for s in series_list],
                format_func=series_labels.__getitem__,
                key=f"series_{key}",
            )
        selected_series = series_list[series_index]
        raw_axes = selected_series.axes
        raw_shape = selected_series.shape
        raw_ome = selected_series.ome_metadata

        layout: PageLayout = (
            "interleaved"
            if st.checkbox(
                "Pages alternate CH1, CH2",
                key=f"interleaved_{key}",
                help="Use for a flattened grayscale TIFF with an alternating CH1/CH2 page sequence.",
            )
            else "auto"
        )

        z_index: int | None = None
        z_projection: ZProjection | None = None
        treat_z_as_t = False
        if layout == "auto" and "Z" in raw_axes:
            z_size = raw_shape[raw_axes.index("Z")]
            if z_size > 1:
                t_size = (
                    raw_shape[raw_axes.index("T")] if "T" in raw_axes else 1
                )
                z_modes = (
                    ["Treat Z as Time (T)", "Max Z projection", "Mean Z projection", "Single Z plane"]
                    if t_size <= 1
                    else ["Max Z projection", "Mean Z projection", "Single Z plane"]
                )
                z_choice = st.selectbox(
                    f"Z-stack handling ({z_size} Z planes)",
                    z_modes,
                    key=f"z_mode_{key}_{series_index}",
                )
                if z_choice == "Treat Z as Time (T)":
                    treat_z_as_t = True
                elif z_choice == "Max Z projection":
                    z_projection = "max"
                elif z_choice == "Mean Z projection":
                    z_projection = "mean"
                else:
                    z_index = (
                        st.slider(
                            "Z plane",
                            1,
                            z_size,
                            1,
                            key=f"z_plane_{key}_{series_index}",
                        )
                        - 1
                    )

        channel_indices: tuple[int, ...] | None = None
        if layout == "auto":
            ch_axis = (
                "C"
                if "C" in raw_axes
                else ("S" if "S" in raw_axes and raw_shape[raw_axes.index("S")] > 1 else None)
            )
            if ch_axis is not None:
                c_size = raw_shape[raw_axes.index(ch_axis)]
                if c_size > 2:
                    raw_ch_names = raw_ome.channel_names if raw_ome is not None else ()
                    rgb_fallback = ("Red", "Green", "Blue", "Alpha") if ch_axis == "S" else ()

                    def _ch_label(idx: int | None) -> str:
                        if idx is None:
                            return "None (single channel)"
                        if idx < len(raw_ch_names) and raw_ch_names[idx]:
                            return f"{idx}: {raw_ch_names[idx]}"
                        if idx < len(rgb_fallback):
                            return f"{idx}: {rgb_fallback[idx]}"
                        return f"{idx}: Channel {idx + 1}"

                    ch_col1, ch_col2 = st.columns(2)
                    c1 = ch_col1.selectbox(
                        f"Source channel → CH1 ({c_size} available)",
                        list(range(c_size)),
                        index=0,
                        format_func=_ch_label,
                        key=f"ch1_src_{key}_{series_index}",
                    )
                    c2_options: list[int | None] = [None] + [
                        i for i in range(c_size) if i != c1
                    ]
                    c2 = ch_col2.selectbox(
                        "Source channel → CH2",
                        c2_options,
                        index=1 if len(c2_options) > 1 else 0,
                        format_func=_ch_label,
                        key=f"ch2_src_{key}_{series_index}",
                    )
                    channel_indices = (c1,) if c2 is None else (c1, c2)

        selection = StackSelection(
            layout=layout,
            series_index=series_index,
            channel_indices=channel_indices,
            z_index=z_index,
            z_projection=z_projection,
            treat_z_as_t=treat_z_as_t,
        )
        with st.spinner("Reading TIFF stack…"):
            dimensions = tiff_shape(source, source_token, selection)
            ome = tiff_ome_metadata(source, source_token, selection)
            limits = clipping_limits(source, source_token, selection, clipping)
        frames, channels, height, width = dimensions
        st.caption(
            f"{frames:,} frames · {channels} channel(s) · {width:,} × {height:,} px"
        )
        if ome is not None:
            ome_parts: list[str] = []
            if ome.frame_interval_s is not None:
                timing_label = f"{ome.frame_interval_s:g} s/frame"
                if ome.timing_source:
                    timing_label += f" ({ome.timing_source})"
                if ome.irregular_timestamps:
                    timing_label += " · irregular"
                ome_parts.append(timing_label)
            if ome.significant_bits is not None and ome.detector_ceiling is not None:
                ome_parts.append(
                    f"{ome.significant_bits}-bit (ceiling {int(ome.detector_ceiling)})"
                )
            if (
                ome.physical_size_x_um is not None
                and ome.physical_size_y_um is not None
            ):
                ome_parts.append(
                    f"{ome.physical_size_x_um:.3g} × {ome.physical_size_y_um:.3g} µm/px"
                )
            if ome.recorded_objective:
                zoom_str = f" · zoom {ome.area_zoom:g}×" if ome.area_zoom else ""
                ome_parts.append(f"{ome.recorded_objective}{zoom_str}")
            for ch_name in ("CH1", "CH2"):
                if ch_name in ome.detector_voltage_v:
                    v = ome.detector_voltage_v[ch_name]
                    g = ome.detector_gain.get(ch_name, 1.0)
                    off = ome.detector_offset.get(ch_name, 0.0)
                    ome_parts.append(f"{ch_name} PMT {v:g}V (gain {g:g}, off {off:g})")
            if ome_parts:
                st.caption("OME-TIFF metadata · " + " · ".join(ome_parts))
        default_interval = (
            ome.frame_interval_s
            if ome is not None and ome.frame_interval_s is not None
            else 1.0
        )
        interval = st.number_input(
            "Seconds between frames",
            value=default_interval,
            min_value=0.000001,
            step=0.01,
            format="%.6f",
            key=f"interval_{key}",
        )
        effective_routing = routing
        if (
            ome is not None
            and ome.detector_ceiling is not None
            and routing is not None
            and routing.detector_ceiling != ome.detector_ceiling
        ):
            use_ome_ceiling = st.checkbox(
                f"Use OME-TIFF detector ceiling ({int(ome.detector_ceiling)} from {ome.significant_bits}-bit)",
                value=True,
                key=f"use_ome_ceiling_{key}",
                help="Overrides the sidebar detector ceiling with the bit-depth ceiling stored in the OME-TIFF header.",
            )
            if use_ome_ceiling:
                effective_routing = replace(
                    routing, detector_ceiling=ome.detector_ceiling
                )
        channel: Channel = "CH1"
        if channels == 1:
            channel = st.selectbox(
                "Recorded channel", ["CH1", "CH2"], key=f"channel_{key}"
            )
        channel_labels: tuple[Channel, ...] = (
            ("CH1", "CH2") if channels == 2 else (channel,)
        )
        if clipping.mode != "none":
            applied = [
                f"{name} {lower:g}–{upper:g}"
                if lower is not None and upper is not None
                else f"{name} has no finite pixels"
                for name, (lower, upper) in zip(channel_labels, limits, strict=True)
            ]
            st.caption("Applied intensity limits (a.u.) · " + " · ".join(applied))
        editor_key = f"{key}_{hashlib.sha256(f'{source_token}|{selection}'.encode()).hexdigest()}"
        drawings = render_stack_editor(
            source,
            source_token,
            selection,
            dimensions,
            channel_labels,
            limits,
            editor_key,
            routing,
            frame_interval_s=interval,
            recording_name=key,
            ome_channel_names=ome.channel_names if ome is not None else (),
        )
        masks = st.file_uploader(
            "Upload ROI masks",
            type=["tif", "tiff", "btf", "roi", "zip"],
            accept_multiple_files=True,
            key=f"masks_{key}",
            help="Name binary TIFF mask files with the ROI label. ImageJ uses the saved ROI name, or its filename if unnamed.",
        )
        label_text = st.text_input(
            "Numeric mask label map",
            placeholder="1=1A, 2=1B",
            key=f"label_map_{key}",
            help="For one integer label image, map each positive pixel value to a named ROI. Use zero for background.",
        )
        if interval is None or not (masks or drawings):
            st.info(
                "Enter the frame interval and draw or upload ROI masks to extract traces."
            )
            return None
        mask_files = {mask.name: mask.getvalue() for mask in masks}
        if len(mask_files) != len(masks):
            raise ValueError("ROI mask filenames must be unique within each recording.")
        label_map = parse_label_map(label_text, routing)
        with st.spinner("Extracting ROI fluorescence…"):
            recording = load_tiff(
                source,
                source_token,
                mask_files,
                label_map,
                interval,
                clipping,
                selection,
                channel,
                drawings,
                effective_routing,
            )
        signature = {
            "masks": {
                name: hashlib.sha256(data).hexdigest()
                for name, data in mask_files.items()
            },
            "labels": label_map,
            "interval": interval,
            "selection": asdict(selection),
            "channel": channel,
            "detector_ceiling": (
                effective_routing.detector_ceiling
                if effective_routing is not None
                else None
            ),
            "drawings": {roi: asdict(drawing) for roi, drawing in drawings.items()},
        }
        return recording, signature


def render_mask_preview(
    recordings: dict[str, TiffRecording], routing: AnalysisConfig | None = None
) -> None:
    if st.checkbox("Show cropped ROI masks and extracted fluorescence"):
        name = st.selectbox("TIFF recording", list(recordings))
        recording = recordings[name]
        roi = st.selectbox("Mask ROI", list(recording.previews))
        figure = plot_mask_overlay(recording.previews[roi], name, roi)
        try:
            st.pyplot(figure)
        finally:
            plt.close(figure)
        st.download_button(
            "Download extracted fluorescence CSV",
            recording.traces.to_csv(index=False),
            f"{Path(name).stem}_roi_fluorescence.csv",
            "text/csv",
        )
        for ch in ("CH2", "CH1"):
            if ch in recording.reference_images:
                try:
                    npz_bytes = export_calitrix_detector(
                        recording, channel=cast(Channel, ch), config=routing
                    )
                except ValueError:
                    continue
                st.download_button(
                    f"Download Calitrix detector NPZ ({ch})",
                    npz_bytes,
                    f"{Path(name).stem}_{ch}_calitrix_detector.npz",
                    "application/octet-stream",
                    key=f"calitrix_npz_{name}_{ch}",
                )


def render_trace_preview(
    recordings: dict[str, pd.DataFrame],
    windows_table: pd.DataFrame,
    routing: AnalysisConfig | None = None,
) -> None:
    """Display source traces immediately, independently of analysis state."""
    routing = routing or AnalysisConfig()
    with st.container(border=True):
        st.subheader("Trace preview")
        st.caption(
            "Fluorescence before baseline normalization. TIFF traces reflect the current "
            "pixel clipping limits. Drag to zoom, double-click to reset, "
            "and hover for ROI values. Click legend entries to hide/show traces. "
            "Gray bands follow the time windows above."
        )
        names = st.multiselect(
            "Preview recordings",
            list(recordings),
            default=list(recordings),
            key="trace_preview_recordings",
        )
        if not names:
            st.info("Select a recording to preview its traces.")
            return
        selected = {name: recordings[name] for name in names}
        rois = sorted(
            {roi for frame in selected.values() for roi in frame.roi.unique()},
            key=roi_sort_key,
        )
        windows: list[TimeWindow] = []
        invalid_windows = False
        for row in windows_table.to_dict("records"):
            try:
                windows.append(
                    TimeWindow(
                        row.get("name", ""),
                        float(row.get("start_s", float("nan"))),
                        float(row.get("end_s", float("nan"))),
                        row.get("nmda_exposed") is True,
                    )
                )
            except (TypeError, ValueError):
                invalid_windows = True
        if invalid_windows:
            st.caption(
                "Complete the window names and start/end times to show all phase bands."
            )
        for column, channel, label in zip(
            st.columns(2),
            ("CH2", "CH1"),
            (
                f"{routing.channel_cell_types['CH2']} ROIs · CH2",
                f"{routing.channel_cell_types['CH1']} ROIs · CH1",
            ),
        ):
            with column:
                assigned = [
                    roi
                    for roi in rois
                    if not is_background_roi(roi, routing)
                    and roi_assignment(roi, routing)[1] == channel
                ]
                widget_key = f"trace_preview_{channel}_rois"
                options_key = f"{widget_key}_available"
                previous = st.session_state.get(options_key)
                if (
                    previous is not None
                    and previous != assigned
                    and widget_key in st.session_state
                ):
                    selected_rois = set(st.session_state[widget_key])
                    st.session_state[widget_key] = [
                        roi
                        for roi in assigned
                        if roi in selected_rois or roi not in previous
                    ]
                st.session_state[options_key] = assigned
                chosen = st.multiselect(
                    label,
                    assigned,
                    default=assigned if widget_key not in st.session_state else None,
                    key=widget_key,
                )
                figure, warnings = plot_trace_preview(
                    selected, channel, chosen, windows, routing
                )
                st.plotly_chart(
                    figure,
                    width="stretch",
                    theme=None,
                    key=f"trace_preview_{channel}",
                    config={
                        "displaylogo": False,
                        "scrollZoom": False,
                        "toImageButtonOptions": {
                            "format": "svg",
                            "filename": f"oscillome_preview_{channel}",
                        },
                    },
                )
                for warning in warnings:
                    st.warning(warning)


def render_app() -> None:
    st.set_page_config(
        page_title="Oscillome · Windowed Calcium Analysis", layout="wide"
    )
    st.title("Oscillome · Windowed Calcium Analysis")
    with st.sidebar:
        st.header("Channel routing")
        ch1_cell = st.selectbox(
            "CH1 cell type", ["Astrocytic", "Neuronal"], key="ch1_cell_type"
        )
        ch2_cell = st.selectbox(
            "CH2 cell type", ["Neuronal", "Astrocytic"], key="ch2_cell_type"
        )
        roi_map_text = st.text_area(
            "ROI channel overrides (JSON)",
            value="{}",
            key="roi_channels",
            help='Optional explicit names, for example {"CELL-5": "CH2", "5A": "CH1"}. A labels default to CH2 and B labels to CH1.',
        )
        post_nmda = st.checkbox(
            "Exclude activity after the first NMDA response",
            value=True,
            key="post_nmda_exclusion",
            help="Turn off to inspect all quantified later events and window rates. Traces remain available with either setting.",
        )
        st.header("Background & detector ceiling")
        bg_roi_text = st.text_input(
            "Background ROI label (optional)",
            value="",
            key="background_roi",
            help="Cell-free ROI label (e.g. BG) subtracted per channel before baseline/dFF. Leave blank to disable.",
        )
        bg_mode = st.selectbox(
            "Background subtraction mode",
            ["median", "per_frame"],
            key="background_mode",
            disabled=not bg_roi_text.strip(),
            help="median subtracts the window median of the background ROI; per_frame subtracts frame by frame.",
        )
        detector_ceiling = st.number_input(
            "Detector saturation ceiling (0 = off)",
            min_value=0.0,
            value=1023.0,
            step=1.0,
            key="detector_ceiling",
            help="Native ADC ceiling for per-ROI TIFF saturation reporting (e.g. 255 for 8-bit, 1023 for 10-bit, 4095 for 12-bit, 65535 for 16-bit). Auto-detected from OME-TIFF when available.",
        )
    try:
        routing = AnalysisConfig(
            channel_cell_types={
                "CH1": cast(CellType, ch1_cell),
                "CH2": cast(CellType, ch2_cell),
            },
            roi_channels=json.loads(roi_map_text),
            background_roi=bg_roi_text.strip() or None,
            background_mode=cast(BackgroundMode, bg_mode),
            detector_ceiling=detector_ceiling if detector_ceiling > 0 else None,
            post_nmda_exclusion=post_nmda,
        )
    except (ValueError, TypeError) as error:
        st.error(f"Channel routing: {error}")
        return
    st.caption(
        f"A labels → CH2 · {ch2_cell} · Red | B labels → CH1 · {ch1_cell} · Green. Explicit ROI overrides take precedence."
    )
    uploads = st.file_uploader(
        "Upload recordings (CSV, OME-TIFF, or TIFF)",
        type=["csv", "tif", "tiff", "btf"],
        accept_multiple_files=True,
        max_upload_size=MAX_UPLOAD_MB,
    )
    local_paths_text = st.text_area(
        "Or load local CSV / OME-TIFF / TIFF paths (one per line, no size limit)",
        value="",
        height=68,
        placeholder="/path/to/recording.ome.tif",
        key="local_recording_paths",
        help="Opens TIFF and OME-TIFF stacks directly from disk via memory mapping (instant load, no upload size limit or extra RAM copy).",
    )
    st.caption(
        "CSV columns use ROI ID and Time (seconds), or roi and time_s, with CH1 / CH2 "
        "or Average:CH1 / Average:CH2. For TIFF, OME-TIFF metadata auto-populates frame timing and bit depth; draw or upload spatial masks."
    )
    try:
        local_paths = _parse_local_paths(local_paths_text)
    except ValueError as error:
        st.error(str(error))
        return
    input_sources: list[tuple[str, TiffSource, str]] = []
    for upload in uploads or []:
        payload = upload.getvalue()
        input_sources.append(
            (
                upload.name,
                payload,
                _source_token(payload, getattr(upload, "file_id", None)),
            )
        )
    for path in local_paths:
        input_sources.append((path.name, path, _source_token(path)))
    if not input_sources:
        st.info("Upload CSV or TIFF recordings, or enter local file paths, to choose windows and quantify events.")
        return
    recordings: dict[str, pd.DataFrame | TiffRecording] = {}
    tiff_inputs: dict[str, TiffRecording] = {}
    source_settings: dict[str, object] = {}
    incomplete = False
    if len({name for name, _, _ in input_sources}) != len(input_sources):
        st.error("Recording filenames must be unique.")
        return
    has_tiff = any(
        Path(name).suffix.lower() in TIFF_SUFFIXES
        for name, _, _ in input_sources
    )
    requested_clipping = render_clipping_controls() if has_tiff else PixelClipping()
    if requested_clipping is None:
        clipping = st.session_state.get("last_valid_clipping", PixelClipping())
    else:
        clipping = requested_clipping
        st.session_state["last_valid_clipping"] = clipping
    for name, source, source_token in input_sources:
        try:
            if Path(name).suffix.lower() == ".csv":
                csv_bytes = source.read_bytes() if isinstance(source, Path) else source
                recordings[name] = load_csv(csv_bytes, routing)
                continue
            loaded = render_tiff_input(name, source, source_token, clipping, routing)
            if loaded is None:
                incomplete = True
                continue
            recording, source_settings[name] = loaded
            recordings[name] = tiff_inputs[name] = recording
        except (ValueError, TypeError, OSError) as error:
            st.error(f"{name}: {error}")
            incomplete = True
    if incomplete:
        return
    trace_inputs = {
        name: source.traces if isinstance(source, TiffRecording) else source
        for name, source in recordings.items()
    }
    bounds = (
        min(f.time_s.min() for f in trace_inputs.values()),
        max(f.time_s.max() for f in trace_inputs.values()),
    )
    st.write("Default analysis schedule: 600 one-second time points (0–599 s)")
    st.caption(f"Uploaded data range: {bounds[0]:g}–{bounds[1]:g} s")
    windows_table = st.data_editor(
        pd.DataFrame(
            [
                {
                    "name": "Baseline",
                    "start_s": 0.0,
                    "end_s": 150.0,
                    "nmda_exposed": False,
                },
                {
                    "name": "NMDA",
                    "start_s": 150.0,
                    "end_s": 450.0,
                    "nmda_exposed": True,
                },
                {
                    "name": "Washout",
                    "start_s": 450.0,
                    "end_s": 600.0,
                    "nmda_exposed": False,
                },
            ]
        ),
        num_rows="dynamic",
        hide_index=True,
        key="windows",
    )
    st.caption(
        "Add or delete rows for one or more non-overlapping windows. Window starts are inclusive and ends are exclusive. Mark NMDA exposure only when experimentally known; uncheck the default NMDA row for recordings without that exposure. The sidebar controls whether the report excludes activity after a qualifying neuronal NMDA response."
    )
    render_trace_preview(trace_inputs, windows_table, routing)
    if tiff_inputs:
        render_mask_preview(tiff_inputs, routing)
    with st.sidebar:
        st.header("Quantification settings")
        baseline = st.number_input(
            "Asymmetric baseline window (s)", min_value=1.0, value=120.0
        )
        asymmetry = st.number_input(
            "Positive-residual weight",
            min_value=0.001,
            max_value=0.49,
            value=0.01,
            format="%.3f",
        )
        adaptive = st.checkbox(
            "Adapt neuronal threshold to each ROI's noise", value=True
        )
        noise_multiplier = st.number_input(
            "Neuronal noise multiplier",
            min_value=1.0,
            value=5.0,
            disabled=not adaptive,
            help="Each ROI/window uses the larger of its prominence floor and this multiple of its estimated noise.",
        )
        settings = []
        for label, prominence, distance, smoothing in [
            ("Neuronal", 0.005, 0.5, 0.0),
            ("Astrocytic", 0.1, 2.0, 0.5),
        ]:
            with st.expander(label, expanded=False):
                p = st.number_input(
                    f"{label} minimum prominence (dFF)",
                    min_value=0.001,
                    value=prominence,
                    format="%.3f",
                )
                d = st.number_input(
                    f"{label} minimum peak separation (s)",
                    min_value=0.0,
                    value=distance,
                )
                s = st.number_input(
                    f"{label} smoothing window (s)", min_value=0.0, value=smoothing
                )
                settings.append(DetectionSettings(p, d, s))
                if label == "Neuronal":
                    st.caption(
                        "The minimum prominence is a sensitivity floor. Adaptive mode estimates noise separately for each neuronal ROI."
                    )
        with st.expander("NMDA rules", expanded=True):
            amplitude = st.number_input(
                "Minimum NMDA fractional rise",
                min_value=0.001,
                value=0.10,
                format="%.3f",
            )
            duration = st.number_input(
                "Minimum sustained NMDA duration (s)", min_value=1.0, value=60.0
            )
            maximum = st.number_input(
                "Maximum NMDA integration duration (s)", min_value=2.0, value=380.0
            )
            st.caption(
                "NMDA detection uses raw fluorescence and a pre-rise valley. Responses are quantified in each window; the exclusion checkbox controls which activity is reported. Its full raw AUC preserves the original metric; normalized and baseline-subtracted AUCs are also exported."
            )
    try:
        windows = [
            TimeWindow(
                row["name"],
                float(row["start_s"]),
                float(row["end_s"]),
                row.get("nmda_exposed") is True,
            )
            for row in windows_table.to_dict("records")
        ]
        config = replace(
            routing,
            baseline_window_s=baseline,
            baseline_asymmetry=asymmetry,
            neuronal=settings[0],
            neuronal_adaptive_threshold=adaptive,
            neuronal_noise_multiplier=noise_multiplier,
            astrocytic=settings[1],
            nmda_min_amplitude=amplitude,
            nmda_min_duration_s=duration,
            nmda_max_duration_s=maximum,
        )
    except (ValueError, TypeError) as error:
        st.error(str(error))
        return
    if requested_clipping is None:
        st.info(
            "The preview uses the last valid clipping settings. Complete the limits to run analysis."
        )
        return
    signature = hashlib.sha256(
        json.dumps(
            {
                "config": asdict(config),
                "windows": [asdict(w) for w in windows],
                "clipping": asdict(clipping),
                "tiff_inputs": source_settings,
                "uploads": [
                    (name, source_token) for name, _, source_token in input_sources
                ],
            },
            sort_keys=True,
        ).encode()
    )
    run_key = signature.hexdigest()
    if st.button("Analyze selected windows", type="primary"):
        try:
            with st.spinner("Quantifying ROI events…"):
                result = analyze_recordings(recordings, windows, config)
            st.session_state["analysis_result"] = (run_key, result)
            st.session_state.pop("results_zip", None)
        except (ValueError, TypeError) as error:
            st.error(str(error))
    saved = st.session_state.get("analysis_result")
    if saved is None or saved[0] != run_key:
        st.info("Run analysis to see results for the current data and settings.")
        return
    result = saved[1]
    with st.expander(
        "Data quality and detection notes", expanded=bool(result.warnings)
    ):
        st.dataframe(
            result.summary[
                [
                    "recording_id",
                    "roi",
                    "time_window",
                    "status",
                    "observed_duration_s",
                    "background_counts",
                    "ceiling_fraction_max",
                    "frames_with_ceiling",
                    "nmda_status",
                ]
            ]
        )
        for warning in result.warnings:
            st.warning(warning)
        st.caption(
            "Rates use valid observed time. Window-edge peaks may be missed; truncated event kinetics are blank. AUC flagged as censored is only a partial integral. Thresholds require calibration to the acquisition protocol."
        )
    st.dataframe(result.summary, hide_index=True)
    for metric in ("frequency", "duration", "amplitude"):
        figure = plot_comparison(result, metric, windows)
        st.pyplot(figure)
        plt.close(figure)
    options = list(
        result.summary[["recording_id", "roi"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    recording, roi = st.selectbox(
        "ROI windowed traces",
        options,
        format_func=lambda value: f"{value[0]} · {value[1]}",
    )
    figure = plot_roi_windows(result, recording, roi, windows)
    st.pyplot(figure)
    plt.close(figure)
    st.download_button(
        "Download windowed ROI summary",
        result.summary.to_csv(index=False),
        "windowed_roi_summary.csv",
        "text/csv",
    )
    if result.tiff_recordings:
        st.download_button(
            "Download TIFF ROI summary",
            result.summary[
                result.summary.recording_id.isin(result.tiff_recordings)
            ].to_csv(index=False),
            TIF_SUMMARY_FILENAME,
            "text/csv",
        )
    if st.button("Prepare complete results ZIP"):
        with st.spinner("Rendering ROI and comparison figures…"):
            st.session_state["results_zip"] = (
                run_key,
                build_results_zip(result, windows, config),
            )
    bundle = st.session_state.get("results_zip")
    if bundle and bundle[0] == run_key:
        st.download_button(
            "Download complete results",
            bundle[1],
            f"{Path(input_sources[0][0]).stem}.zip"
            if len(input_sources) == 1
            else "oscillome_windowed_results.zip",
            "application/zip",
        )
    render_calitrix_panel(result, trace_inputs, windows, config)


def render_calitrix_panel(
    result: AnalysisResult,
    trace_inputs: dict[str, pd.DataFrame],
    windows: list[TimeWindow],
    config: AnalysisConfig,
) -> None:
    """Interactive handoff panel to submit a recording to the local Calitrix API."""
    with st.expander("Send to Calitrix (mechanistic calcium fit)", expanded=False):
        api_url = st.text_input(
            "Calitrix API URL",
            value=DEFAULT_CALITRIX_URL,
            key="calitrix_api_url",
            help="Start locally in Calitrix with: .venv/bin/python scripts/calitrix_api.py",
        )
        health = None
        try:
            health = check_health(api_url)
            models_info = health.get("models", {})
            ca1_info = models_info.get("ca1_pyramidal", {})
            dg_info = models_info.get("dg_granule", {})
            ca1_ok = ca1_info.get(
                "ready", health.get("base_build_ready") and health.get("ip3_build_ready")
            )
            ca1_cdi_ok = ca1_info.get(
                "cdi_ready", health.get("ca1_inactivation_build_ready", False)
            )
            dg_ok = dg_info.get("ready", False)
            st.success(
                f"Calitrix API connected · active jobs: {health['active_jobs']} · "
                f"CA1 ready: {ca1_ok} (CDI: {ca1_cdi_ok}) · DG ready: {dg_ok}"
            )
        except CalitrixClientError as error:
            st.info(
                f"Calitrix API not reachable ({error}). "
                "Start it in the Calitrix repo with `.venv/bin/python scripts/calitrix_api.py`."
            )

        rec_names = list(trace_inputs)
        chosen_rec = st.selectbox(
            "Recording to send", rec_names, key="calitrix_recording"
        )
        default_model_idx = 1 if "DG" in chosen_rec.upper() else 0
        model_options = ("ca1_pyramidal", "dg_granule")
        model_labels = {
            "ca1_pyramidal": "CA1 pyramidal neurons (1A apical · 2A soma · 3A basal)",
            "dg_granule": "DG granule neurons (1A proximal · 2A soma · 3A middle+distal)",
        }
        chosen_model = st.selectbox(
            "Calitrix region / model",
            model_options,
            index=default_model_idx,
            format_func=model_labels.__getitem__,
            key=f"calitrix_model_{chosen_rec}",
        )
        default_profiles = [
            "reference",
            "fast_local",
            "sustained_local",
            "strong_local",
            "delayed_strong",
        ]
        available_profiles = (
            health.get("models", {})
            .get(chosen_model, {})
            .get("nmda_profiles", default_profiles)
            if isinstance(health, dict)
            else default_profiles
        )
        chosen_profile = st.selectbox(
            "NMDAR CDI profile",
            available_profiles,
            index=0,
            key=f"calitrix_nmda_profile_{chosen_model}",
            help="Calcium-dependent NMDAR inactivation profile shared between CA1 and DG ('reference' = no CDI).",
        )
        gate_labels = {
            "native": "Native model gate (CA1: 7-state Markov · DG: 2-state)",
            "shared_markov": "Shared 7-state GluN2B Markov gate with D-serine (CA1 & DG parity)",
        }
        chosen_gate = st.selectbox(
            "Bath NMDA gate",
            ("native", "shared_markov"),
            index=0,
            format_func=gate_labels.__getitem__,
            key=f"calitrix_gate_model_{chosen_model}",
        )
        chosen_pool = "single"
        if chosen_model == "ca1_pyramidal":
            pool_labels = {
                "single": "Single cytosolic pool (canonical CA1)",
                "shell_bulk": "Two-pool shell + bulk (1 s soma / 10 s dendrites, DG parity)",
            }
            chosen_pool = st.selectbox(
                "CA1 Ca²⁺ pool structure",
                ("single", "shell_bulk"),
                index=0,
                format_func=pool_labels.__getitem__,
                key="calitrix_ca1_pool_model",
            )
        allow_censored = st.checkbox(
            "Allow censored reference pixels (if baseline hits 1023)",
            value=False,
            key="calitrix_allow_censored",
        )
        safe = Path(chosen_rec).stem
        handoff_dir = (
            Path(__file__).resolve().parent
            / "output"
            / "calitrix_handoffs"
            / f"{safe}_{hashlib.sha256(chosen_rec.encode()).hexdigest()[:6]}"
        )
        export_col, run_col = st.columns(2)
        if export_col.button(
            "Export dual-channel Calitrix handoff (disk)",
            key="calitrix_export_only_btn",
            help="Writes CH1 + CH2 detector NPZs (with 5 HDR pixel strata + PMT metadata), raw traces, and ROI summary to output/calitrix_handoffs/ without requiring the API server.",
        ):
            try:
                manifest_p = write_calitrix_handoff(
                    recording_id=chosen_rec,
                    summary=result.summary,
                    raw_traces=trace_inputs[chosen_rec],
                    windows=list(windows),
                    config=config,
                    output_dir=handoff_dir,
                    tiff_recording=result.tiff_recordings.get(chosen_rec),
                    channel="CH2",
                )
                st.success(f"Exported dual-channel handoff bundle → `{manifest_p.parent}`")
            except (ValueError, OSError) as error:
                st.error(str(error))

        if run_col.button(
            "Run in Calitrix API",
            disabled=health is None,
            key="calitrix_submit_btn",
        ):
            try:
                write_calitrix_handoff(
                    recording_id=chosen_rec,
                    summary=result.summary,
                    raw_traces=trace_inputs[chosen_rec],
                    windows=list(windows),
                    config=config,
                    output_dir=handoff_dir,
                    tiff_recording=result.tiff_recordings.get(chosen_rec),
                    channel="CH2",
                )
                job = submit_fit_job(
                    handoff_dir,
                    base_url=api_url,
                    model=chosen_model,
                    nmda_profile=chosen_profile,
                    ca1_pool_model=chosen_pool,
                    gate_model=chosen_gate,
                    allow_censored_reference=allow_censored,
                )
                st.session_state["calitrix_job_id"] = job["job_id"]
                st.success(
                    f"Submitted `{chosen_model}` (`{chosen_profile}`, gate=`{chosen_gate}`) job `{job['job_id']}` (status: {job['status']})."
                )
            except (ValueError, OSError, CalitrixClientError) as error:
                st.error(str(error))

        job_id = st.session_state.get("calitrix_job_id")
        if job_id:
            if st.button("Refresh Calitrix job status", key="calitrix_refresh_btn"):
                pass
            try:
                job = get_fit_job(job_id, base_url=api_url)
            except CalitrixClientError as error:
                st.error(str(error))
                return
            st.write(
                f"**Job `{job['job_id']}`** · status: `{job['status']}` · "
                f"recording: `{job['recording_id']}` · NMDA window: `{job['nmda_window_s']}`"
            )
            if job["status"] == "failed":
                st.error(job.get("error") or "Calitrix fit failed.")
            elif job["status"] == "done" and "result" in job:
                res = job["result"]
                st.success(
                    f"Primary fit: **{res['primary']}** · "
                    f"Normalized treatment RMSE: **{res['primary_training_score']:.4f}** "
                    f"(optical-only: {res['optical_only_training_score']:.4f})"
                )
                rows = [
                    {
                        "ROI": roi_name,
                        "Observed peak (s)": sc["observed_peak_s"],
                        "Predicted peak (s)": sc["predicted_peak_s"],
                        "Treatment RMSE (counts)": round(sc["rmse_counts"], 2),
                    }
                    for roi_name, sc in res["primary_scores"]["Treatment"].items()
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True)
                pred_rows = job.get("primary_prediction")
                if pred_rows:
                    pred_df = pd.DataFrame(pred_rows).astype(float)
                    roi_cols = [
                        col.removeprefix("observed_")
                        for col in pred_df.columns
                        if col.startswith("observed_")
                        and f"predicted_{col.removeprefix('observed_')}" in pred_df.columns
                    ]
                    if roi_cols:
                        fig, axes = plt.subplots(
                            1,
                            len(roi_cols),
                            figsize=(4 * len(roi_cols), 3.2),
                            sharey=False,
                        )
                        axes_seq = [axes] if len(roi_cols) == 1 else list(axes)
                        for ax, roi_name in zip(axes_seq, roi_cols):
                            ax.plot(
                                pred_df["time_s"],
                                pred_df[f"observed_{roi_name}"],
                                label="Observed",
                                color="#222222",
                                lw=1.3,
                            )
                            ax.plot(
                                pred_df["time_s"],
                                pred_df[f"predicted_{roi_name}"],
                                label="Calitrix",
                                color="#d62728",
                                lw=1.5,
                            )
                            ax.set_title(f"ROI {roi_name}")
                            ax.set_xlabel("Time (s)")
                            ax.set_ylabel("Counts (ADU)")
                            ax.legend(frameon=False, fontsize=8)
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)


if __name__ == "__main__":
    render_app()
