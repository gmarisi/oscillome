"""Regression coverage for window independence, post-NMDA censoring, channel routing, and disk-backed TIFFs."""

from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from streamlit.testing.v1 import AppTest

from analysis import analyze, apply_post_nmda_censoring, quantify_windows
from config import (
    AnalysisConfig,
    DetectionSettings,
    PixelClipping,
    TimeWindow,
    roi_assignment,
)
from io_handler import (
    extract_tiff_recording,
    parse_label_map,
    read_roi_masks,
    read_tiff_stack,
    tiff_clipping_limits,
    validate_input,
)
from plotting import plot_comparison, plot_roi_windows, plot_trace_preview


def treatment_trace():
    t = np.arange(701.0)

    def triangle(center, width, height):
        return height * np.maximum(1 - np.abs(t - center) / width, 0)

    y = 100 * (
        1
        + triangle(40, 3, 0.2)
        + triangle(220, 100, 0.4)
        + triangle(400, 5, 0.25)
        + triangle(600, 4, 0.3)
    )
    return pd.DataFrame({"roi": "25A", "time_s": t, "CH2": y})


def test_uncensored_windows_are_independent_and_censoring_is_an_immutable_report_step():
    data = treatment_trace()
    windows = [TimeWindow("Treatment", 0, 500, True), TimeWindow("Washout", 500, 700)]
    raw = quantify_windows(data, windows)
    later = quantify_windows(data, [windows[1]])
    for name in ("summary", "events", "traces"):
        whole = getattr(raw, name)
        pd.testing.assert_frame_equal(
            whole[whole.time_window.eq("Washout")].reset_index(drop=True),
            getattr(later, name).reset_index(drop=True),
            check_dtype=False,
        )
    snapshots = {
        name: getattr(raw, name).copy(deep=True)
        for name in ("summary", "events", "traces")
    }
    censored = apply_post_nmda_censoring(raw)
    assert censored.summary.iloc[1].status == "excluded_post_nmda"
    assert censored.events.peak_time_s.max() < 300
    assert raw.events.peak_time_s.max() == 600
    assert raw.summary.iloc[0].burst_event_count == 2
    assert censored.summary.iloc[0].burst_event_count == 1
    assert (
        censored.summary.iloc[0].observed_duration_s
        < raw.summary.iloc[0].observed_duration_s
    )
    for name, snapshot in snapshots.items():
        pd.testing.assert_frame_equal(getattr(raw, name), snapshot)
    pd.testing.assert_frame_equal(raw.traces, censored.traces)
    uncensored = analyze(data, windows, AnalysisConfig(post_nmda_exclusion=False))
    pd.testing.assert_frame_equal(raw.summary, uncensored.summary)
    reordered = analyze(data, windows[::-1])
    pd.testing.assert_frame_equal(censored.summary, reordered.summary)
    pd.testing.assert_frame_equal(censored.events, reordered.events)


def test_gap_and_sampling_statistics_are_local_to_each_window():
    data = treatment_trace()
    window = TimeWindow("Local", 500, 700)
    dense = pd.DataFrame({"roi": "25A", "time_s": np.arange(0, 400, 0.01), "CH2": 100})
    changed = pd.concat([data[data.time_s.ge(500)], dense])
    a, b = quantify_windows(data, [window]), quantify_windows(changed, [window])
    pd.testing.assert_frame_equal(a.summary, b.summary)
    pd.testing.assert_frame_equal(a.events, b.events)


def test_explicit_routing_reaches_csv_tiff_and_every_plot():
    config = AnalysisConfig(
        channel_cell_types={"CH1": "Neuronal", "CH2": "Astrocytic"},
        roi_channels={"cell-x": "CH1"},
    )
    assert roi_assignment("CELL-X", config) == ("Neuronal", "CH1")
    data = treatment_trace().rename(columns={"CH2": "CH1"}).assign(roi="CELL-X")
    data["CH2"] = 999
    windows = [TimeWindow("Treatment", 0, 700, True)]
    result = analyze(validate_input(data, config), windows, config)
    assert result.summary.iloc[0].nmda_status == "detected"
    assert result.traces.fluorescence.max() < 999
    figure, warnings = plot_trace_preview({"demo": data}, "CH1", ["CELL-X"], [], config)
    assert not warnings and len(figure.data) == 1
    assert figure.layout.title.text == "Neuronal · CH1"
    for figure in (
        plot_roi_windows(result, "recording", "CELL-X", windows),
        plot_comparison(result, "frequency", windows),
    ):
        assert (
            "Neuronal · CH1" in " ".join(ax.get_title() for ax in figure.axes)
            or "CH1" in figure._suptitle.get_text()
        )
        plt.close(figure)
    buffer = BytesIO()
    tifffile.imwrite(
        buffer,
        np.ones((5, 4, 6), dtype=np.uint16) * 100,
        metadata={"axes": "TYX"},
        photometric="minisblack",
    )
    mask_buffer = BytesIO()
    tifffile.imwrite(mask_buffer, np.ones((4, 6), dtype=np.uint8))
    masks = read_roi_masks(
        {"labels.tif": mask_buffer.getvalue()},
        (4, 6),
        parse_label_map("1=CELL-X", config),
        config,
    )
    recording = extract_tiff_recording(
        read_tiff_stack(buffer.getvalue()), masks, 1, config=config
    )
    assert recording.traces.assigned_cell_type.eq("Neuronal").all()
    assert recording.previews["CELL-X"].analyzed_channels == "CH1"
    with pytest.raises(ValueError, match="conflicting"):
        validate_input(data.assign(assigned_cell_type="Astrocytic"), config)
    serialized = asdict(config)
    for name in ("neuronal", "astrocytic"):
        serialized[name] = DetectionSettings(**serialized[name])
    assert AnalysisConfig(**serialized) == config


@pytest.mark.parametrize(
    "values",
    [
        {"post_nmda_exclusion": "false"},
        {"channel_cell_types": {"CH1": "Neuronal"}},
        {"channel_cell_types": {"CH1": "other", "CH2": "Neuronal"}},
        {"roi_channels": {"X": "CH3"}},
        {"roi_channels": {"x": "CH1", "X": "CH2"}},
        {"roi_channels": {"../x": "CH1"}},
    ],
)
def test_invalid_routing_settings_are_rejected(values):
    with pytest.raises((ValueError, TypeError)):
        AnalysisConfig(**values)


@pytest.mark.parametrize("suffix", ["npy", "npz"])
def test_numpy_mask_containers_are_rejected_before_deserialization(suffix):
    with (
        patch("numpy.load", side_effect=AssertionError("Must not deserialize")),
        pytest.raises(ValueError, match="NPY/NPZ masks are not supported"),
    ):
        read_roi_masks({f"1A.{suffix}": b"untrusted"}, (4, 5))


@pytest.mark.parametrize("compression", [None, "deflate"])
def test_tiff_pixels_are_disk_backed_for_uploads_and_paths(tmp_path, compression):
    pixels = np.arange(5 * 2 * 8 * 9, dtype=np.uint16).reshape(5, 2, 8, 9)
    path = tmp_path / "stack.tif"
    tifffile.imwrite(
        path,
        pixels,
        metadata={"axes": "TCYX"},
        photometric="minisblack",
        compression=compression,
    )
    for source in (path, path.read_bytes()):
        stack = read_tiff_stack(source)
        assert isinstance(stack.pixels, np.memmap)
        assert not stack.pixels.flags.writeable
        np.testing.assert_array_equal(stack.pixels, pixels)


@pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float32, np.uint32])
def test_streamed_percentiles_match_exact_numpy_percentiles(dtype):
    pixels = np.arange(4 * 2 * 7 * 9).reshape(4, 2, 7, 9).astype(dtype)
    if dtype == np.float32:
        pixels[0, 0, 0, :3] = [np.nan, np.inf, -np.inf]
    buffer = BytesIO()
    tifffile.imwrite(
        buffer, pixels, metadata={"axes": "TCYX"}, photometric="minisblack"
    )
    limits = tiff_clipping_limits(
        read_tiff_stack(buffer.getvalue()), PixelClipping("percentile", 0.1, 99.9)
    )
    for channel in range(2):
        values = pixels[:, channel]
        np.testing.assert_allclose(
            limits[channel], np.percentile(values[np.isfinite(values)], [0.1, 99.9])
        )


def test_ui_routing_and_censoring_override_invalidate_results():
    data = treatment_trace().assign(roi="CELL-X")
    upload = BytesIO(data.to_csv(index=False).encode())
    upload.name = "custom.csv"
    windows = pd.DataFrame(
        [
            {"name": "Treatment", "start_s": 0.0, "end_s": 500.0, "nmda_exposed": True},
            {
                "name": "Washout",
                "start_s": 500.0,
                "end_s": 700.0,
                "nmda_exposed": False,
            },
        ]
    )
    with (
        patch("streamlit.file_uploader", return_value=[upload]),
        patch("streamlit.data_editor", return_value=windows),
    ):
        app = AppTest.from_file(str(Path(__file__).parents[1] / "oscillome.py")).run(
            timeout=30
        )
        app.text_area(key="roi_channels").set_value('{"CELL-X":"CH2"}').run()
        assert not app.exception
        app.button[0].click().run(timeout=30)
        assert (
            app.session_state["analysis_result"][1].summary.iloc[1].status
            == "excluded_post_nmda"
        )
        app.checkbox(key="post_nmda_exclusion").set_value(False).run()
        assert any("Run analysis" in item.value for item in app.info)
        app.button[0].click().run(timeout=30)
        assert not app.exception
        assert (
            app.session_state["analysis_result"][1].summary.iloc[1].burst_event_count
            == 1
        )
