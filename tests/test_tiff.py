from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from roifile import ROI_TYPE, ImagejRoi
from streamlit.testing.v1 import AppTest

from analysis import analyze_recordings
from config import (
    CHANNEL_COLORS,
    TIF_SUMMARY_FILENAME,
    AnalysisConfig,
    PixelClipping,
    TimeWindow,
)
from io_handler import (
    extract_tiff_recording,
    parse_canvas_drawing,
    parse_label_map,
    rasterize_canvas_drawing,
    read_roi_masks,
    read_tiff_stack,
    tiff_clipping_limits,
    tiff_view_plane,
)
from plotting import build_results_zip, plot_mask_overlay


def tiff_bytes(pixels, axes=None, **kwargs):
    buffer = BytesIO()
    tifffile.imwrite(
        buffer,
        pixels,
        photometric="minisblack",
        metadata={"axes": axes} if axes else None,
        **kwargs,
    )
    return buffer.getvalue()


def upload(name, payload):
    stream = BytesIO(payload)
    stream.name = name
    return stream


def test_compressed_tiff_axis_order_clipping_before_roi_mean():
    values = np.empty((4, 2, 9, 10), dtype=np.float32)
    values[:, 0] = 10
    values[:, 1] = 100
    values[1, 0, 2, 3:5] = [100, -10]
    values[2, 1, 2, 3:5] = [np.inf, 200]
    values[3, 1, 2, 3:5] = [np.nan, -np.inf]
    stack = read_tiff_stack(
        tiff_bytes(values.transpose(1, 0, 2, 3), "CTYX", compression="lzw")
    )
    np.testing.assert_array_equal(stack.pixels, values)
    binary = np.zeros((9, 10), dtype=np.uint8)
    binary[2, 3:5] = 255
    masks = read_roi_masks({"4A.tif": tiff_bytes(binary, "YX")}, (9, 10))
    recording = extract_tiff_recording(
        stack, masks, 0.5, PixelClipping("intensity", 5, 120)
    )
    # Force different CH1 and CH2 limits in a second extraction to test global percentiles.
    percentile = extract_tiff_recording(
        stack, masks, 0.5, PixelClipping("percentile", 0, 99)
    )
    assert percentile.roi_metadata.iloc[0].ch1_clip_upper == 10
    assert percentile.roi_metadata.iloc[0].ch2_clip_upper == 100
    np.testing.assert_allclose(recording.traces.time_s, [0, 0.5, 1, 1.5])
    np.testing.assert_allclose(recording.traces.CH1, [10, 52.5, 10, 10])
    np.testing.assert_allclose(
        recording.traces.CH2, [100, 100, 120, np.nan], equal_nan=True
    )
    assert recording.traces.analyzed_channels.eq("CH2").all()
    assert recording.roi_metadata.iloc[0].roi_pixel_count == 2
    assert recording.roi_metadata.iloc[0].tiff_axes == "CTYX"
    assert not stack.pixels.flags.writeable


def test_stack_views_project_clipped_finite_pixels_in_the_selected_channel():
    pixels = np.array(
        [[[[1, 8, 25]], [[10, np.nan, 500]]], [[[3, 2, 8]], [[90, np.inf, 20]]]],
        dtype=np.float32,
    )
    stack = read_tiff_stack(tiff_bytes(pixels, "TCYX"))
    limits = tiff_clipping_limits(stack, PixelClipping("intensity", 5, 60))
    np.testing.assert_allclose(
        tiff_view_plane(stack, 1, "frame", 0, limits[1]), [[10, np.nan, 60]]
    )
    np.testing.assert_allclose(
        tiff_view_plane(stack, 1, "mean", 0, limits[1]), [[35, np.nan, 40]]
    )
    np.testing.assert_allclose(
        tiff_view_plane(stack, 1, "max", 0, limits[1]), [[60, np.nan, 60]]
    )
    np.testing.assert_allclose(
        tiff_view_plane(stack, 0, "max", 0, limits[0]), [[5, 8, 25]]
    )


@pytest.mark.parametrize(
    ("tool", "points", "expected"),
    [
        ("polygon", [[2, 1], [4, 1], [4, 2], [2, 2]], {(1, 2), (1, 3)}),
        ("freehand", [[2, 1], [3, 1], [4, 1], [4, 2], [2, 2]], {(1, 2), (1, 3)}),
        ("circle", [[3, 1.5], [3.75, 1.5]], {(1, 2), (1, 3)}),
    ],
)
def test_canvas_masks_use_original_pixel_centers(tool, points, expected):
    shape = (7, 9)
    roi, drawing = parse_canvas_drawing(
        {"roi": " 4a ", "tool": tool, "points": points}, shape
    )
    assert roi == "4A"
    mask = rasterize_canvas_drawing(drawing, shape)
    assert mask.source == f"Canvas {tool}"
    assert mask.mask.shape == shape
    assert set(zip(*np.nonzero(mask.mask), strict=True)) == expected


def test_canvas_validation_rejects_out_of_image_and_empty_regions():
    shape = (7, 9)
    with pytest.raises(ValueError, match="Invalid ROI"):
        parse_canvas_drawing(
            {"roi": "0A", "tool": "circle", "points": [[1, 2], [2, 2]]}, shape
        )
    with pytest.raises(ValueError, match="finite coordinates"):
        parse_canvas_drawing(
            {"roi": "1B", "tool": "circle", "points": [[1, 2], [10, 2]]}, shape
        )
    with pytest.raises(ValueError, match="3–4096"):
        parse_canvas_drawing({"roi": "1B", "tool": "freehand", "points": []}, shape)
    _, drawing = parse_canvas_drawing(
        {"roi": "1B", "tool": "circle", "points": [[1, 1], [1.1, 1]]}, shape
    )
    with pytest.raises(ValueError, match="no pixel centers"):
        rasterize_canvas_drawing(drawing, shape)


def test_interleaved_and_single_channel_without_cross_channel_fallback():
    pages = np.stack(
        [
            np.full((6, 7), value, dtype=np.uint16)
            for value in (11, 21, 12, 22, 13, 23, 14, 24)
        ]
    )
    payload = tiff_bytes(pages)
    dual = read_tiff_stack(payload, "interleaved")
    assert dual.pixels[:, 1, 0, 0].tolist() == [21, 22, 23, 24]
    assert dual.page_layout == "interleaved"
    single = read_tiff_stack(payload)
    assert single.pixels.shape == (8, 1, 6, 7)
    mask = np.ones((6, 7), dtype=bool)
    masks = read_roi_masks(
        {"1A.tif": tiff_bytes(mask), "10B.tif": tiff_bytes(mask)}, mask.shape
    )
    recording = extract_tiff_recording(single, masks, 1, single_channel="CH2")
    result = analyze_recordings({"single.tif": recording}, [TimeWindow("Full", 0, 7)])
    assert result.summary.set_index("roi").status.to_dict() == {
        "1A": "ok",
        "10B": "missing_channel",
    }
    assert result.traces.roi.unique().tolist() == ["1A"]
    assert recording.previews["10B"].image is None


def test_label_image_and_imagej_polygon_rectangle_rasterization():
    labels = np.zeros((12, 13), dtype=np.uint16)
    labels[1:3, 1:4] = 12
    labels[6:9, 8:10] = 259
    masks = read_roi_masks(
        {"labels.tif": tiff_bytes(labels)},
        labels.shape,
        parse_label_map("12=4a,\n259=1B"),
    )
    assert masks["4A"].mask.sum() == 6
    assert masks["1B"].label_value == 259
    polygon = ImagejRoi.frompoints([[3, 3], [6, 3], [6, 6], [3, 6]], name="2A")
    rect = ImagejRoi(roitype=ROI_TYPE.RECT, left=1, right=4, top=1, bottom=3)
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("nested/polygon.roi", polygon.tobytes())
        archive.writestr("3B.roi", rect.tobytes())
    decoded = read_roi_masks({"rois.zip": buffer.getvalue()}, labels.shape)
    expected = np.zeros(labels.shape, dtype=bool)
    expected[3:6, 3:6] = True
    np.testing.assert_array_equal(decoded["2A"].mask, expected)
    np.testing.assert_array_equal(decoded["3B"].mask, labels == 12)


def test_rejects_corrupt_tiff_and_invalid_masks():
    with pytest.raises(ValueError, match="Could not read TIFF"):
        read_tiff_stack(b"not a TIFF")
    truncated = tiff_bytes(np.zeros((3, 2, 8, 9), dtype=np.uint8), "TCYX")[:-20]
    with pytest.raises(ValueError, match="Could not read TIFF"):
        read_tiff_stack(truncated)
    with pytest.raises(ValueError, match="even number"):
        read_tiff_stack(tiff_bytes(np.zeros((3, 8, 9), dtype=np.uint8)), "interleaved")
    with pytest.raises(ValueError, match="Unsupported TIFF axes"):
        read_tiff_stack(tiff_bytes(np.zeros((3, 2, 8, 9), dtype=np.uint8), "TZYX"))
    with pytest.raises(ValueError, match="at least one ROI mask"):
        read_roi_masks({}, (8, 9))
    with pytest.raises(ValueError, match="matching the stack shape"):
        read_roi_masks({"bad.tif": tiff_bytes(np.ones((4, 4), dtype=np.uint8))}, (8, 9))
    with pytest.raises(ValueError, match="empty"):
        read_roi_masks({"1A.tif": tiff_bytes(np.zeros((8, 9), dtype=np.uint8))}, (8, 9))
    labels = np.array([[0, 1, 2]], dtype=np.uint8)
    with pytest.raises(ValueError, match="Missing mappings"):
        read_roi_masks({"labels.tif": tiff_bytes(labels)}, labels.shape, {1: "1A"})


def demo_tiff():
    t = np.arange(501)
    peak = lambda center, width: np.maximum(1 - abs(t - center) / width, 0)
    stack = np.full((len(t), 2, 20, 22), 100.0, dtype=np.float32)
    stack[:, 1, 2, 3:5] = (100 + 18 * peak(20, 3) + 40 * peak(220, 100))[:, None]
    stack[:, 0, 12, 14:16] = (100 + 30 * peak(35, 12))[:, None]
    stack[10, 1, 2, 3] = 500
    labels = np.zeros(stack.shape[-2:], dtype=np.uint8)
    labels[2, 3:5], labels[12, 14:16] = 1, 2
    return tiff_bytes(stack, "TCYX"), tiff_bytes(labels, "YX")


def test_tiff_metrics_overlays_and_archive():
    payload, label_payload = demo_tiff()
    stack = read_tiff_stack(payload)
    masks = read_roi_masks(
        {"labels.tif": label_payload}, stack.pixels.shape[-2:], {1: "4A", 2: "1B"}
    )
    tiff = extract_tiff_recording(stack, masks, 1, PixelClipping("intensity", 0, 150))
    windows = [TimeWindow("Baseline", 0, 100), TimeWindow("Treatment", 100, 500, True)]
    # Keep the rolling baseline constant across the synthetic baseline window.
    cfg = AnalysisConfig(baseline_window_s=240)
    csv = pd.DataFrame({"roi": "2A", "time_s": np.arange(501), "CH2": 100})
    result = analyze_recordings({"demo.tif": tiff, "source.csv": csv}, windows, cfg)
    summary = result.summary.set_index(["recording_id", "roi", "time_window"])
    astro = summary.loc["demo.tif", "1B", "Baseline"]
    assert astro.analyzed_channels == "CH1"
    assert astro.transient_frequency_per_min == pytest.approx(0.6)
    assert np.isfinite(
        astro[["amplitude", "rise_time_10_90", "duration", "half_decay_time"]].astype(
            float
        )
    ).all()
    red = summary.loc["demo.tif", "4A", "Treatment"]
    assert red.analyzed_channels == "CH2"
    assert red.nmda_exposed
    assert red.nmda_auc_above_baseline == pytest.approx(4000, rel=0.01)
    assert red.burst_frequency_per_min == 0
    assert pd.isna(red.burst_peak_amplitude_dff)
    assert pd.isna(red.amplitude)
    assert pd.isna(red.duration)
    assert red.applied_clip_upper == 150
    assert red.window_start_s == 100
    assert tiff.previews["1B"].mask.shape[0] < stack.pixels.shape[-2]
    fig = plot_mask_overlay(tiff.previews["1B"], "demo.tif", "1B")
    try:
        assert fig.axes[0].title.get_color() == CHANNEL_COLORS["CH1"]
        edges = fig.axes[0].collections[0].get_segments()
        assert len(edges) == 6
        assert all(np.abs(segment[1] - segment[0]).sum() == 1 for segment in edges)
    finally:
        plt.close(fig)
    with ZipFile(BytesIO(build_results_zip(result, windows, cfg))) as archive:
        primary = pd.read_csv(archive.open("windowed_roi_summary.csv"))
        assert primary.roi_id.equals(primary.roi)
        exported = pd.read_csv(archive.open(TIF_SUMMARY_FILENAME))
        assert set(exported.recording_id) == {"demo.tif"}
        assert len(exported) == 4
        (raw,) = [name for name in archive.namelist() if name.startswith("raw_traces/")]
        raw_traces = pd.read_csv(archive.open(raw))
        assert set(raw_traces.columns) >= {"CH1", "CH2"}
        assert (
            raw_traces.loc[
                raw_traces.roi.eq("4A") & raw_traces.time_s.eq(10), "CH2"
            ].item()
            == 125
        )
        assert (
            len(
                [
                    name
                    for name in archive.namelist()
                    if name.startswith("mask_overlays/")
                ]
            )
            == 2
        )
        assert "figures/windowed_nmda_auc.pdf" in archive.namelist()
        (green_coordinates,) = [
            name
            for name in archive.namelist()
            if name.startswith("mask_coordinates/") and name.endswith("_1B.csv")
        ]
        coordinates = pd.read_csv(archive.open(green_coordinates))
        assert set(zip(coordinates.row_px, coordinates.column_px, strict=True)) == {
            (12, 14),
            (12, 15),
        }


def test_streamlit_tiff_clipping_recomputes_preview_and_invalidates_analysis():
    payload, label_payload = demo_tiff()
    recording = upload("demo.tif", payload)
    masks = upload("labels.tif", label_payload)

    def uploader(label, **_kwargs):
        return [masks] if label == "Upload ROI masks" else [recording]

    with patch("streamlit.file_uploader", side_effect=uploader):
        app = AppTest.from_file(str(Path(__file__).parents[1] / "oscillome.py")).run()
        assert not app.exception
        assert app.number_input(key="interval_demo.tif").value == 1.0
        app.text_input(key="label_map_demo.tif").set_value("1=4A, 2=1B")
        app.run(timeout=30)
        assert not app.error
        app.button[0].click().run(timeout=30)
        initial = (
            app.session_state["analysis_result"][1].tiff_recordings["demo.tif"].traces
        )
        assert (
            initial.loc[initial.roi.eq("4A") & initial.time_s.eq(10), "CH2"].item()
            == 300
        )
        next(w for w in app.selectbox if w.label == "Clipping method").set_value(
            "Percentiles"
        )
        app.run(timeout=30)
        assert not app.error
        assert any("Run analysis" in item.value for item in app.info)
        app.button[0].click().run(timeout=30)
        assert not app.exception
        result = app.session_state["analysis_result"][1]
        assert result.summary.pixel_clipping_mode.eq("percentile").all()
        new = result.tiff_recordings["demo.tif"].traces
        assert new.loc[new.roi.eq("4A") & new.time_s.eq(10), "CH2"].item() < 125
        next(w for w in app.selectbox if w.label == "Clipping method").set_value(
            "Intensity limits"
        )
        app.run(timeout=30)
        assert app.number_input(key="interval_demo.tif").value == 1.0
        assert app.text_input(key="label_map_demo.tif").value == "1=4A, 2=1B"
        assert not app.button
        app.number_input(key="clipping_min").set_value(0.0)
        app.run(timeout=30)
        assert not app.button
        app.number_input(key="clipping_max").set_value(150.0)
        app.run(timeout=30)
        app.button[0].click().run(timeout=30)
        absolute = (
            app.session_state["analysis_result"][1].tiff_recordings["demo.tif"].traces
        )
        assert (
            absolute.loc[absolute.roi.eq("4A") & absolute.time_s.eq(10), "CH2"].item()
            == 125
        )
