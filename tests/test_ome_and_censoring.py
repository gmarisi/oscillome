"""Tests for OME-TIFF metadata auto-parsing, contiguous windows, and censoring denominator."""

from io import BytesIO
import json
from pathlib import Path
from struct import Struct
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import tifffile
from streamlit.testing.v1 import AppTest

from analysis import analyze, analyze_recordings, apply_post_nmda_censoring, quantify_windows
from config import AnalysisConfig, TimeWindow
from io_handler import (
    SpatialROI,
    encode_stack_movie,
    extract_tiff_recording,
    inspect_tiff_file,
    load_canvas_drawings_json,
    parse_canvas_drawing,
    parse_ome_metadata,
    read_tiff_stack,
    save_canvas_drawings_json,
    tiff_view_plane,
    write_calitrix_handoff,
)
from plotting import build_results_zip


def _make_ome_tiff_bytes(
    pixels: np.ndarray,
    *,
    axes: str = "TCYX",
    significant_bits: int | None = 10,
    time_increment: float | None = None,
    time_increment_unit: str = "s",
    plane_delta_t_ms: list[float] | None = None,
    physical_size_xy: tuple[float, float] = (0.62148, 0.62148),
) -> bytes:
    """Write a synthetic OME-TIFF matching Bio-Formats or ImageJ OME-XML conventions."""
    metadata: dict[str, object] = {
        "axes": axes,
        "PhysicalSizeX": physical_size_xy[0],
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": physical_size_xy[1],
        "PhysicalSizeYUnit": "µm",
    }
    if significant_bits is not None:
        metadata["SignificantBits"] = significant_bits
    if time_increment is not None:
        metadata["TimeIncrement"] = time_increment
        metadata["TimeIncrementUnit"] = time_increment_unit
    if plane_delta_t_ms is not None:
        channels = pixels.shape[1] if "C" in axes else 1
        # tifffile iterates planes in axis order (T outer, C inner for TCYX)
        planes: dict[str, list[object]] = {
            "DeltaT": [],
            "DeltaTUnit": [],
        }
        for dt in plane_delta_t_ms:
            for _ in range(channels):
                planes["DeltaT"].append(dt)
                planes["DeltaTUnit"].append("ms")
        metadata["Plane"] = planes
    buf = BytesIO()
    tifffile.imwrite(
        buf,
        pixels,
        photometric="minisblack",
        ome=True,
        metadata=metadata,
    )
    return buf.getvalue()


def test_parse_ome_metadata_plane_delta_t_and_time_increment() -> None:
    bioformats_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0" Name="slice01.oir">
        <Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint16"
                SignificantBits="10" SizeX="512" SizeY="512" SizeZ="1" SizeC="2" SizeT="4"
                PhysicalSizeX="0.62148" PhysicalSizeXUnit="µm"
                PhysicalSizeY="0.62148" PhysicalSizeYUnit="µm">
          <Channel ID="Channel:0:0" Name="CH1" SamplesPerPixel="1"/>
          <Channel ID="Channel:0:1" Name="CH2" SamplesPerPixel="1"/>
          <Plane DeltaT="0.0" DeltaTUnit="ms" TheC="0" TheT="0" TheZ="0"/>
          <Plane DeltaT="1000.0" DeltaTUnit="ms" TheC="0" TheT="1" TheZ="0"/>
          <Plane DeltaT="2000.0" DeltaTUnit="ms" TheC="0" TheT="2" TheZ="0"/>
          <Plane DeltaT="3000.0" DeltaTUnit="ms" TheC="0" TheT="3" TheZ="0"/>
          <Plane DeltaT="0.0" DeltaTUnit="ms" TheC="1" TheT="0" TheZ="0"/>
          <Plane DeltaT="1000.0" DeltaTUnit="ms" TheC="1" TheT="1" TheZ="0"/>
        </Pixels>
      </Image>
    </OME>
    """
    meta = parse_ome_metadata(bioformats_xml)
    assert meta is not None
    assert meta.frame_interval_s == pytest.approx(1.0)
    assert meta.timing_source == "Plane.DeltaT"
    assert meta.significant_bits == 10
    assert meta.detector_ceiling == pytest.approx(1023.0)
    assert meta.physical_size_x_um == pytest.approx(0.62148)
    assert meta.physical_size_y_um == pytest.approx(0.62148)
    assert meta.channel_names == ("CH1", "CH2")
    assert not meta.irregular_timestamps

    time_inc_xml = """<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0"><Pixels ID="Pixels:0" SignificantBits="12"
        TimeIncrement="500" TimeIncrementUnit="ms"
        PhysicalSizeX="250" PhysicalSizeXUnit="nm"
        PhysicalSizeY="250" PhysicalSizeYUnit="nm"/>
      </Image></OME>"""
    meta2 = parse_ome_metadata(time_inc_xml)
    assert meta2 is not None
    assert meta2.frame_interval_s == pytest.approx(0.5)
    assert meta2.timing_source == "TimeIncrement"
    assert meta2.significant_bits == 12
    assert meta2.detector_ceiling == pytest.approx(4095.0)
    assert meta2.physical_size_x_um == pytest.approx(0.25)

    irregular_xml = """<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0"><Pixels ID="Pixels:0">
        <Plane DeltaT="0.0" DeltaTUnit="s" TheC="0" TheT="0" TheZ="0"/>
        <Plane DeltaT="1.0" DeltaTUnit="s" TheC="0" TheT="1" TheZ="0"/>
        <Plane DeltaT="3.5" DeltaTUnit="s" TheC="0" TheT="2" TheZ="0"/>
      </Pixels></Image></OME>"""
    meta3 = parse_ome_metadata(irregular_xml)
    assert meta3 is not None
    assert meta3.irregular_timestamps is True

    assert parse_ome_metadata(None) is None
    assert parse_ome_metadata("<not valid xml") is None


def test_read_and_extract_ome_tiff_defaults_and_overrides() -> None:
    pixels = np.full((6, 2, 8, 8), 200, dtype=np.uint16)
    pixels[3, 1, 2:4, 2:4] = 4095  # Saturated at 12-bit ceiling
    payload = _make_ome_tiff_bytes(
        pixels,
        significant_bits=12,
        plane_delta_t_ms=[0.0, 500.0, 1000.0, 1500.0, 2000.0, 2500.0],
    )
    stack = read_tiff_stack(payload)
    assert stack.ome_metadata is not None
    assert stack.ome_metadata.frame_interval_s == pytest.approx(0.5)
    assert stack.ome_metadata.timing_source == "Plane.DeltaT"
    assert stack.ome_metadata.significant_bits == 12
    assert stack.ome_metadata.detector_ceiling == pytest.approx(4095.0)

    mask = np.zeros((8, 8), dtype=bool)
    mask[2:4, 2:4] = True
    rec = extract_tiff_recording(stack, {"1A": SpatialROI(mask, "test")})
    np.testing.assert_allclose(rec.traces["time_s"], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    assert rec.detector_ceiling == pytest.approx(4095.0)
    assert rec.roi_metadata.iloc[0]["ome_timing_source"] == "Plane.DeltaT"
    assert rec.roi_metadata.iloc[0]["ome_significant_bits"] == 12
    assert rec.roi_metadata.iloc[0]["roi_frames_with_ceiling"] == 1

    # Explicit overrides take precedence
    override = extract_tiff_recording(
        stack,
        {"1A": SpatialROI(mask, "test")},
        frame_interval_s=2.0,
        config=AnalysisConfig(detector_ceiling=1023.0),
    )
    np.testing.assert_allclose(override.traces["time_s"], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    assert override.detector_ceiling == pytest.approx(1023.0)

    # Plain non-OME TIFF without frame_interval_s raises clearly
    plain_buf = BytesIO()
    tifffile.imwrite(plain_buf, pixels, photometric="minisblack", metadata={"axes": "TCYX"})
    plain_stack = read_tiff_stack(plain_buf.getvalue())
    assert plain_stack.ome_metadata is None
    with pytest.raises(ValueError, match="frame interval is required"):
        extract_tiff_recording(plain_stack, {"1A": SpatialROI(mask, "test")})


def test_cli_auto_reads_ome_frame_interval_and_ceiling(tmp_path: Path) -> None:
    pixels = np.full((20, 2, 6, 6), 100, dtype=np.uint16)
    pixels[5, 1, 1:3, 1:3] = 4095
    ome_path = tmp_path / "sample.ome.tif"
    ome_path.write_bytes(
        _make_ome_tiff_bytes(
            pixels,
            significant_bits=12,
            plane_delta_t_ms=[float(i * 500) for i in range(20)],
        )
    )
    mask = np.zeros((6, 6), dtype=np.uint8)
    mask[1:3, 1:3] = 255
    mask_path = tmp_path / "1A.tif"
    tifffile.imwrite(mask_path, mask, photometric="minisblack")

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "config": {},
                "windows": [{"name": "Full", "start": 0, "end": 10, "nmda_exposed": False}],
            }
        )
    )
    out_dir = tmp_path / "out"
    repo = Path(__file__).parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo / "main.py"),
            "--input",
            str(ome_path),
            "--masks",
            str(mask_path),
            "--config",
            str(cfg_path),
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = pd.read_csv(out_dir / "windowed_roi_summary.csv")
    row = summary.iloc[0]
    assert row["frame_interval_s"] == pytest.approx(0.5)
    assert row["detector_ceiling"] == pytest.approx(4095.0)
    assert row["frames_with_ceiling"] == 1


def test_streamlit_auto_populates_ome_interval_and_ceiling() -> None:
    pixels = np.full((12, 2, 8, 8), 100, dtype=np.uint16)
    pixels[4, 1, 1:3, 1:3] = 4095
    ome_bytes = _make_ome_tiff_bytes(
        pixels,
        significant_bits=12,
        time_increment=0.5,
        time_increment_unit="s",
    )
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[1:3, 1:3] = 255
    mask_buf = BytesIO()
    tifffile.imwrite(mask_buf, mask, photometric="minisblack")

    rec_upload = BytesIO(ome_bytes)
    rec_upload.name = "ome12.ome.tif"
    mask_upload = BytesIO(mask_buf.getvalue())
    mask_upload.name = "1A.tif"

    def uploader(label, **_kwargs):
        return [mask_upload] if label == "Upload ROI masks" else [rec_upload]

    with patch("streamlit.file_uploader", side_effect=uploader):
        app = AppTest.from_file(str(Path(__file__).parents[1] / "oscillome.py")).run(
            timeout=30
        )
        assert not app.exception
        assert app.number_input(key="interval_ome12.ome.tif").value == pytest.approx(0.5)
        assert any("OME-TIFF metadata" in c.value for c in app.caption)
        assert app.checkbox(key="use_ome_ceiling_ome12.ome.tif").value is True
        app.button[0].click().run(timeout=30)
        assert not app.exception
        result = app.session_state["analysis_result"][1]
        assert result.tiff_recordings["ome12.ome.tif"].detector_ceiling == pytest.approx(
            4095.0
        )


def test_default_config_windows_are_contiguous() -> None:
    repo = Path(__file__).parents[1]
    data = json.loads((repo / "examples/config.json").read_text())
    windows = data["windows"]
    assert [(w["name"], w["start"], w["end"]) for w in windows] == [
        ("Baseline", 0, 150),
        ("NMDA", 150, 450),
        ("Washout", 450, 600),
    ]
    # Every 1-second frame 0..599 falls in exactly one half-open [start, end) window
    t = np.arange(600)
    covered = sum(((t >= w["start"]) & (t < w["end"])).astype(int) for w in windows)
    assert np.all(covered == 1)


def test_post_nmda_censoring_uses_left_valley_exposure_denominator() -> None:
    t = np.arange(500.0)
    peak = lambda center, width: np.maximum(1 - np.abs(t - center) / width, 0)
    # Two clean neuronal bursts BEFORE NMDA onset (at t=30 and t=60),
    # then a 200-second NMDA response from t=120 to t=320, plus one post-NMDA burst at t=400.
    y = 100.0 * (
        1.0
        + 0.08 * peak(30, 3)
        + 0.08 * peak(60, 3)
        + 0.40 * peak(220, 100)
        + 0.08 * peak(400, 3)
    )
    frame = pd.DataFrame({"roi": "1A", "time_s": t, "CH2": y})
    windows = [TimeWindow("NMDA", 0.0, 500.0, nmda_exposed=True)]
    cfg = AnalysisConfig(baseline_window_s=240.0, post_nmda_exclusion=True)

    raw = quantify_windows(frame, windows, cfg)
    censored = apply_post_nmda_censoring(raw)

    nmda_ev = censored.events[censored.events.nmda_triggered.astype(bool)].iloc[0]
    row = censored.summary.iloc[0]
    assert row.burst_event_count == 2
    assert row.observed_duration_s == pytest.approx(nmda_ev.left_valley_s - 0.0)
    assert row.observed_duration_s < nmda_ev.right_valley_s - 100.0
    assert row.burst_frequency_per_min == pytest.approx(
        2.0 * 60.0 / row.observed_duration_s
    )

    # Exported metric_definitions.txt matches left valley (onset)
    zip_bytes = build_results_zip(censored, windows, cfg)
    with ZipFile(BytesIO(zip_bytes)) as archive:
        defs = archive.read("metric_definitions.txt").decode("utf-8")
    assert "left valley (onset)" in defs
    assert "right valley" not in defs


def test_post_nmda_censoring_zero_pre_onset_exposure_yields_nan_rate() -> None:
    t = np.arange(300.0)
    # NMDA rises immediately from t=0 (left_valley_s == 0.0) and lasts 160 s
    y = 100.0 * (1.0 + 0.50 * np.maximum(1 - np.abs(t - 80.0) / 80.0, 0))
    frame = pd.DataFrame({"roi": "1A", "time_s": t, "CH2": y})
    windows = [TimeWindow("NMDA", 0.0, 300.0, nmda_exposed=True)]
    res = analyze(frame, windows, AnalysisConfig(post_nmda_exclusion=True))
    row = res.summary.iloc[0]
    assert row.nmda_status == "detected"
    assert row.observed_duration_s == pytest.approx(0.0)
    assert row.burst_event_count == 0
    assert pd.isna(row.burst_frequency_per_min)


def test_streamlit_upload_limit_and_local_path_loading(tmp_path: Path) -> None:
    repo = Path(__file__).parents[1]
    toml_text = (repo / ".streamlit" / "config.toml").read_text()
    assert "maxUploadSize = 4096" in toml_text

    pixels = np.full((10, 2, 8, 8), 100, dtype=np.uint16)
    ome_path = tmp_path / "large recording.ome.tif"
    ome_path.write_bytes(
        _make_ome_tiff_bytes(
            pixels,
            significant_bits=10,
            plane_delta_t_ms=[float(i * 1000) for i in range(10)],
        )
    )
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:4, 2:4] = 255
    mask_buf = BytesIO()
    tifffile.imwrite(mask_buf, mask, photometric="minisblack")
    mask_upload = BytesIO(mask_buf.getvalue())
    mask_upload.name = "1A.tif"

    def uploader(label, **_kwargs):
        return [mask_upload] if label == "Upload ROI masks" else []

    with patch("streamlit.file_uploader", side_effect=uploader):
        app = AppTest.from_file(str(repo / "oscillome.py")).run(timeout=30)
        assert not app.exception
        # Quoted path with spaces (as pasted from Finder / terminal)
        app.text_area(key="local_recording_paths").set_value(f"'{ome_path}'")
        app.run(timeout=30)
        assert not app.exception
        assert not app.error
        assert app.number_input(key="interval_large recording.ome.tif").value == pytest.approx(1.0)
        assert any("OME-TIFF metadata" in c.value for c in app.caption)
        app.button[0].click().run(timeout=30)
        assert not app.exception
        result = app.session_state["analysis_result"][1]
        assert "large recording.ome.tif" in result.tiff_recordings


def test_encode_stack_movie_and_sd_activity_projection() -> None:
    from PIL import Image

    # 8 frames, 1 channel, 16x16: static bright debris at (2, 2) vs flashing astrocyte at (10, 10)
    pixels = np.full((8, 1, 16, 16), 20, dtype=np.uint16)
    pixels[:, 0, 2:4, 2:4] = 900  # static bright artifact -> std = 0
    pixels[3:6, 0, 10:12, 10:12] = 220  # transient astrocyte wave -> high std

    buf = BytesIO()
    tifffile.imwrite(buf, pixels, photometric="minisblack", metadata={"axes": "TCYX"})
    stack = read_tiff_stack(buf.getvalue())

    std_map = tiff_view_plane(stack, 0, "std", 0, (None, None))
    assert std_map[2, 2] == pytest.approx(0.0)
    assert std_map[10, 10] > 80.0

    movie = encode_stack_movie(stack, 0, (None, None), max_dim=12, quality=75)
    magic, frame_count, out_w, out_h = Struct("<4sIII").unpack_from(movie, 0)
    assert magic == b"LSMV"
    assert frame_count == 8
    assert (out_w, out_h) == (12, 12)
    lengths = Struct(f"<{frame_count}I").unpack_from(movie, 16)
    offset = 16 + 4 * frame_count
    assert offset + sum(lengths) == len(movie)
    # Every frame is a valid grayscale JPEG of shape (12, 12)
    for length in lengths:
        frame_bytes = movie[offset : offset + length]
        offset += length
        with Image.open(BytesIO(frame_bytes)) as im:
            assert im.format == "JPEG"
            assert im.size == (12, 12)


def test_streamlit_movie_playback_and_activity_map_views(tmp_path: Path) -> None:
    repo = Path(__file__).parents[1]
    pixels = np.full((12, 2, 10, 10), 40, dtype=np.uint16)
    pixels[4:7, 0, 3:6, 3:6] = 250
    ome_path = tmp_path / "astro.ome.tif"
    ome_path.write_bytes(
        _make_ome_tiff_bytes(
            pixels,
            significant_bits=10,
            plane_delta_t_ms=[float(i * 1000) for i in range(12)],
        )
    )
    with patch("streamlit.file_uploader", return_value=[]):
        app = AppTest.from_file(str(repo / "oscillome.py")).run(timeout=30)
        app.text_area(key="local_recording_paths").set_value(str(ome_path))
        app.run(timeout=30)
        assert not app.exception
        view_box = next(w for w in app.selectbox if w.label == "View")
        assert "Movie playback (10 fps)" in view_box.options
        assert "Activity map (SD projection)" in view_box.options
        view_box.set_value("play")
        app.run(timeout=30)
        assert not app.exception
        assert any("play/pause" in c.value for c in app.caption)
        view_box = next(w for w in app.selectbox if w.label == "View")
        view_box.set_value("std")
        app.run(timeout=30)
        assert not app.exception


def test_dual_channel_hdr_handoff_bg1_bg2_and_sidecar_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shape = (12, 12)
    # Verify BG, BG1, BG2 can all be parsed directly as canvas drawings without custom roi_channels
    _, d_1a = parse_canvas_drawing(
        {"roi": "1A", "tool": "polygon", "points": [[0, 0], [5, 0], [5, 5], [0, 5]]},
        shape,
    )
    _, d_1b = parse_canvas_drawing(
        {"roi": "1B", "tool": "polygon", "points": [[6, 0], [10, 0], [10, 4], [6, 4]]},
        shape,
    )
    _, d_bg1 = parse_canvas_drawing(
        {"roi": "bg1", "tool": "circle", "points": [[2.0, 9.0], [3.5, 9.0]]},
        shape,
    )
    _, d_bg2 = parse_canvas_drawing(
        {"roi": "bg2", "tool": "circle", "points": [[9.0, 9.0], [10.5, 9.0]]},
        shape,
    )
    sidecar = tmp_path / "saved_rois" / "dual.rois.json"
    save_canvas_drawings_json(
        {"1A": d_1a, "1B": d_1b, "BG1": d_bg1, "BG2": d_bg2},
        sidecar,
        image_shape=shape,
        recording_name="dual.ome.tif",
    )
    reloaded = load_canvas_drawings_json(sidecar, shape)
    assert set(reloaded) == {"1A", "1B", "BG1", "BG2"}

    # Build 10-frame dual-channel stack where 1 pixel in 1A saturates at 1023 on frame 2 ONLY
    # (old mean(t=0..9) >= 1023 check missed single-frame baseline saturation!)
    pixels = np.zeros((10, 2, 12, 12), dtype=np.uint16)
    pixels[:, 0] = 15  # CH1 BG1 pedestal = 15
    pixels[:, 1] = 40  # CH2 BG2 pedestal = 40
    # 1A (5x5 = 25 px) on CH2: gradient 140..620 across pixels + 1 pixel saturating on frame 2
    grad = np.linspace(140, 620, 25, dtype=np.uint16).reshape(5, 5)
    pixels[:, 1, 0:5, 0:5] = grad[None, :, :]
    pixels[2, 1, 0, 0] = 1023
    # 1B (4x4 = 16 px) on CH1: wave on frames 4..6
    pixels[:, 0, 0:4, 6:10] = 115
    pixels[4:7, 0, 0:4, 6:10] = 315

    ome_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Instrument ID="Instrument:0">
        <Detector ID="Detector:0:1" Voltage="750.0" Gain="2.5" Offset="8.0"/>
        <Detector ID="Detector:0:2" Voltage="625.0" Gain="1.25" Offset="11.0"/>
        <Objective ID="Objective:0:0" Model="UMPLFLN10X" NominalMagnification="10.0" LensNA="0.3"/>
      </Instrument>
      <Image ID="Image:0">
        <Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint16"
                SignificantBits="10" SizeX="12" SizeY="12" SizeZ="1" SizeC="2" SizeT="10"
                PhysicalSizeX="1.242961" PhysicalSizeXUnit="µm"
                PhysicalSizeY="1.242961" PhysicalSizeYUnit="µm">
          <Channel ID="Channel:0:0" Name="CH1" PinholeSize="600.0" PinholeSizeUnit="µm">
            <DetectorSettings ID="Detector:0:1"/>
          </Channel>
          <Channel ID="Channel:0:1" Name="CH2" PinholeSize="600.0" PinholeSizeUnit="µm">
            <DetectorSettings ID="Detector:0:2"/>
          </Channel>
          <Plane DeltaT="0.0" DeltaTUnit="ms" TheC="0" TheT="0" TheZ="0"/>
          <Plane DeltaT="1000.0" DeltaTUnit="ms" TheC="0" TheT="1" TheZ="0"/>
        </Pixels>
      </Image>
      <StructuredAnnotations>
        <XMLAnnotation ID="Annotation:1">
          <Value><OriginalMetadata><Key>dual.oir area zoom</Key><Value>2.0</Value></OriginalMetadata></Value>
        </XMLAnnotation>
      </StructuredAnnotations>
    </OME>"""
    from io_handler import ImageStack, rasterize_canvas_drawing

    stack = ImageStack(pixels, "TCYX", "auto", parse_ome_metadata(ome_xml))
    masks = {
        roi: rasterize_canvas_drawing(drw, shape) for roi, drw in reloaded.items()
    }
    rec = extract_tiff_recording(stack, masks, pixel_size_um=0.31074)
    assert rec.effective_pixel_size_um == pytest.approx(0.31074)

    windows = [TimeWindow("Full", 0.0, 10.0, nmda_exposed=False)]
    cfg = AnalysisConfig()
    res = analyze_recordings({"dual.ome.tif": rec}, windows, cfg)
    by_roi = res.summary.set_index("roi")
    assert by_roi.loc["1B", "background_roi"] == "BG1"
    assert by_roi.loc["1B", "background_counts"] == pytest.approx(15.0)
    assert by_roi.loc["1A", "background_roi"] == "BG2"
    assert by_roi.loc["1A", "background_counts"] == pytest.approx(40.0)

    handoff_dir = tmp_path / "handoff"
    manifest_p = write_calitrix_handoff(
        recording_id="dual.ome.tif",
        summary=res.summary,
        raw_traces=rec.traces,
        windows=windows,
        config=cfg,
        output_dir=handoff_dir,
        tiff_recording=rec,
    )
    manifest = json.loads(manifest_p.read_text())
    assert manifest["schema_version"] == 2
    assert manifest["detectors"] == {
        "CH2": "detector_CH2.npz",
        "CH1": "detector_CH1.npz",
    }
    assert manifest["ome_hardware"]["detector_voltage_v"] == {
        "CH1": 750.0,
        "CH2": 625.0,
    }
    with np.load(handoff_dir / "detector_CH2.npz", allow_pickle=False) as z2:
        assert str(z2["background_roi"]) == "BG2"
        assert float(z2["background_counts"]) == pytest.approx(40.0)
        # 1 of 25 pixels hit 1023 on frame 2 -> exact 0.04 censored fraction (not 0.0!)
        assert float(z2["censored_reference_fraction"][0]) == pytest.approx(1.0 / 25.0)
        assert z2["strata_traces"].shape == (1, 5, 10)
        assert int(z2["strata_pixel_counts"].sum()) == 24  # 24 unsaturated pixels partitioned across 5 strata
        assert float(z2["pmt_voltage_v"]) == pytest.approx(625.0)
    with np.load(handoff_dir / "detector_CH1.npz", allow_pickle=False) as z1:
        assert str(z1["background_roi"]) == "BG1"
        assert float(z1["background_counts"]) == pytest.approx(15.0)
        assert float(z1["pmt_voltage_v"]) == pytest.approx(750.0)

    # Also verify Streamlit auto-loads the saved .rois.json sidecar on startup!
    monkeypatch.setenv("OSCILLOME_SAVED_ROIS_DIR", str(tmp_path / "saved_rois"))
    ome_file = tmp_path / "dual.ome.tif"
    ome_file.write_bytes(
        _make_ome_tiff_bytes(
            pixels,
            significant_bits=10,
            plane_delta_t_ms=[float(i * 1000) for i in range(10)],
        )
    )
    repo = Path(__file__).parents[1]
    with patch("streamlit.file_uploader", return_value=[]):
        app = AppTest.from_file(str(repo / "oscillome.py")).run(timeout=30)
        app.text_area(key="local_recording_paths").set_value(str(ome_file))
        app.run(timeout=30)
        assert not app.exception
        # Auto-loaded sidecar enables Analyze button immediately without uploading masks!
        app.button[0].click().run(timeout=30)
        assert not app.exception
        loaded_res = app.session_state["analysis_result"][1]
        assert set(loaded_res.summary["roi"]) == {"1A", "1B"}


def test_general_ome_tiff_multiseries_multichannel_zstack_and_rgb(tmp_path: Path) -> None:
    # 1. Multi-series OME-TIFF with per-series TimeIncrement and Pixels.Type fallback (no SignificantBits)
    s0 = np.full((4, 2, 6, 6), 50, dtype=np.uint8)
    s1 = np.full((6, 1, 6, 6), 500, dtype=np.uint16)
    multi_buf = BytesIO()
    with tifffile.TiffWriter(multi_buf, ome=True) as tw:
        tw.write(
            s0,
            photometric="minisblack",
            metadata={"axes": "TCYX", "Name": "FOV_1", "TimeIncrement": 0.25, "TimeIncrementUnit": "s"},
        )
        tw.write(
            s1,
            photometric="minisblack",
            metadata={"axes": "TCYX", "Name": "FOV_2", "TimeIncrement": 2.0, "TimeIncrementUnit": "s"},
        )
    multi_bytes = multi_buf.getvalue()
    series_info = inspect_tiff_file(multi_bytes)
    assert len(series_info) == 2
    assert series_info[0].name == "FOV_1"
    assert series_info[1].name == "FOV_2"

    st0 = read_tiff_stack(multi_bytes, series_index=0)
    assert st0.pixels.shape == (4, 2, 6, 6)
    assert st0.ome_metadata is not None
    assert st0.ome_metadata.frame_interval_s == pytest.approx(0.25)
    assert st0.ome_metadata.significant_bits == 8
    assert st0.ome_metadata.detector_ceiling == pytest.approx(255.0)

    st1 = read_tiff_stack(multi_bytes, series_index=1)
    assert st1.pixels.shape == (6, 1, 6, 6)
    assert st1.ome_metadata is not None
    assert st1.ome_metadata.frame_interval_s == pytest.approx(2.0)
    assert st1.ome_metadata.significant_bits == 16
    assert st1.ome_metadata.detector_ceiling == pytest.approx(65535.0)

    # 2. 3-channel TZCYX OME-TIFF with Z-plane selection, max/mean Z-projection, and channel mapping
    tzc = np.zeros((5, 3, 3, 6, 6), dtype=np.uint16)
    tzc[:, 0, 1, :, :] = 100  # z=0, ch=1 (GCaMP)
    tzc[:, 2, 1, :, :] = 400  # z=2, ch=1 (GCaMP)
    tzc[:, 1, 2, :, :] = 700  # z=1, ch=2 (jRGECO)
    tzc_buf = BytesIO()
    tifffile.imwrite(
        tzc_buf,
        tzc,
        photometric="minisblack",
        ome=True,
        metadata={
            "axes": "TZCYX",
            "TimeIncrement": 0.5,
            "TimeIncrementUnit": "s",
            "Channel": {"Name": ["DAPI", "GCaMP6f", "jRGECO1a"]},
        },
    )
    tzc_bytes = tzc_buf.getvalue()

    st_z2 = read_tiff_stack(tzc_bytes, z_index=2, channel_indices=(1, 2))
    assert st_z2.pixels.shape == (5, 2, 6, 6)
    assert st_z2.pixels[0, 0, 0, 0] == 400
    assert st_z2.pixels[0, 1, 0, 0] == 0
    assert st_z2.ome_metadata is not None
    assert st_z2.ome_metadata.channel_names == ("GCaMP6f", "jRGECO1a")

    st_zmax = read_tiff_stack(tzc_bytes, z_projection="max", channel_indices=(1, 2))
    assert st_zmax.pixels[0, 0, 0, 0] == 400
    assert st_zmax.pixels[0, 1, 0, 0] == 700

    st_zmean = read_tiff_stack(tzc_bytes, z_projection="mean", channel_indices=(1,))
    assert st_zmean.pixels.shape == (5, 1, 6, 6)
    assert st_zmean.pixels[0, 0, 0, 0] == pytest.approx((100.0 + 400.0) / 3.0)

    # 3. ImageJ Z-as-T stack with finterval timing metadata
    ij_buf = BytesIO()
    tifffile.imwrite(
        ij_buf,
        np.arange(5 * 6 * 6, dtype=np.uint16).reshape(5, 6, 6),
        imagej=True,
        metadata={"axes": "ZYX", "finterval": 0.2},
    )
    st_ij = read_tiff_stack(ij_buf.getvalue(), treat_z_as_t=True)
    assert st_ij.pixels.shape == (5, 1, 6, 6)
    assert st_ij.ome_metadata is not None
    assert st_ij.ome_metadata.frame_interval_s == pytest.approx(0.2)
    assert st_ij.ome_metadata.timing_source == "ImageJ.finterval"

    # 4. Multi-sample RGB stack (TYXS) selecting R and G as CH1/CH2
    rgb = np.zeros((4, 6, 6, 3), dtype=np.uint8)
    rgb[:, :, :, 0] = 30
    rgb[:, :, :, 1] = 90
    rgb_buf = BytesIO()
    tifffile.imwrite(rgb_buf, rgb, photometric="rgb", metadata={"axes": "TYXS"})
    st_rgb = read_tiff_stack(rgb_buf.getvalue(), channel_indices=(0, 1))
    assert st_rgb.pixels.shape == (4, 2, 6, 6)
    assert st_rgb.pixels[0, 0, 0, 0] == 30
    assert st_rgb.pixels[0, 1, 0, 0] == 90

    # 5. CLI support for --channels, --z-projection, --pixel-size-um on .btf BigTIFF
    btf_path = tmp_path / "stack.btf"
    tifffile.imwrite(
        btf_path,
        tzc,
        bigtiff=True,
        ome=True,
        photometric="minisblack",
        metadata={"axes": "TZCYX", "TimeIncrement": 1.0, "TimeIncrementUnit": "s"},
    )
    mask = np.zeros((6, 6), dtype=np.uint8)
    mask[1:3, 1:3] = 255
    mask_path = tmp_path / "1A.tif"
    tifffile.imwrite(mask_path, mask, photometric="minisblack")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "config": {},
                "windows": [{"name": "Full", "start": 0, "end": 5, "nmda_exposed": False}],
            }
        )
    )
    out_dir = tmp_path / "cli_out"
    repo = Path(__file__).parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo / "main.py"),
            "--input",
            str(btf_path),
            "--masks",
            str(mask_path),
            "--config",
            str(cfg_path),
            "--output",
            str(out_dir),
            "--channels",
            "1,2",
            "--z-projection",
            "max",
            "--pixel-size-um",
            "0.5",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = pd.read_csv(out_dir / "windowed_roi_summary.csv")
    assert summary.iloc[0]["effective_pixel_size_um"] == pytest.approx(0.5)
    assert summary.iloc[0]["roi_area_um2"] == pytest.approx(4 * 0.25)


def test_streamlit_multichannel_zstack_ome_and_local_zip_download(tmp_path: Path) -> None:
    repo = Path(__file__).parents[1]
    tzc = np.full((8, 2, 3, 8, 8), 120, dtype=np.uint16)
    tzc[:, 1, 2, 2:4, 2:4] = 350
    ome_path = tmp_path / "multi_ch_z.ome.tif"
    tifffile.imwrite(
        ome_path,
        tzc,
        photometric="minisblack",
        ome=True,
        metadata={
            "axes": "TZCYX",
            "TimeIncrement": 1.0,
            "TimeIncrementUnit": "s",
            "Channel": {"Name": ["DAPI", "GCaMP", "jRGECO"]},
        },
    )
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:4, 2:4] = 255
    mask_buf = BytesIO()
    tifffile.imwrite(mask_buf, mask, photometric="minisblack")
    mask_upload = BytesIO(mask_buf.getvalue())
    mask_upload.name = "1A.tif"

    def uploader(label, **_kwargs):
        return [mask_upload] if label == "Upload ROI masks" else []

    with patch("streamlit.file_uploader", side_effect=uploader):
        app = AppTest.from_file(str(repo / "oscillome.py")).run(timeout=30)
        app.text_area(key="local_recording_paths").set_value(str(ome_path))
        app.run(timeout=30)
        assert not app.exception
        assert not app.error
        # Analyze and prepare complete results ZIP from local path (uploads is empty!)
        app.button[0].click().run(timeout=30)
        assert not app.exception
        app.button[1].click().run(timeout=60)
        assert not app.exception
        assert app.session_state["results_zip"][1].startswith(b"PK")

