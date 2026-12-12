import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from config import CHANNEL_COLORS, TimeWindow
from plotting import plot_trace_preview


def preview_frame():
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "time_s": [0.0, 1.0, 2.0, 10.0],
                    "roi": roi,
                    "CH2": np.array([10.0, 12.0, 11.0, 15.0]) + offset,
                    "CH1": np.array([100.0, 120.0, 110.0, 150.0]) + offset,
                }
            )
            for roi, offset in [
                ("1A", 1),
                ("2A", 2),
                ("3A", 3),
                ("4A", 4),
                ("1B", 5),
                ("5B", 6),
            ]
        ],
        ignore_index=True,
    )


def test_preview_enforces_channel_routing_and_retains_gaps():
    frame = preview_frame()
    original = frame.copy(deep=True)
    windows = [TimeWindow("Baseline", 0, 2), TimeWindow("Treatment", 2, 30, True)]
    for channel, expected in [("CH2", ["1A", "2A", "3A", "4A"]), ("CH1", ["1B", "5B"])]:
        figure, warnings = plot_trace_preview(
            {"source.csv": frame},
            channel,
            ["1A", "2A", "3A", "4A", "1B", "5B"],
            windows,
        )
        assert not warnings
        assert [trace.meta[1] for trace in figure.data] == expected
        for trace in figure.data:
            assert trace.line.color == CHANNEL_COLORS[channel]
            assert trace.meta[2] == channel
            assert trace.connectgaps is False
            assert list(trace.x) == [0.0, 1.0, 2.0, None, 10.0]
            wanted = frame[frame.roi.eq(trace.meta[1])][channel].tolist()
            assert list(trace.y) == wanted[:3] + [None] + wanted[3:]
        assert figure.layout.xaxis.range == (0.0, 10.0)
        assert [(s.x0, s.x1) for s in figure.layout.shapes] == [(0.0, 2.0), (2.0, 10.0)]
    pd.testing.assert_frame_equal(frame, original)


def test_preview_missing_channel_and_nan_never_fall_back():
    frame = preview_frame().drop(columns="CH2")
    figure, warnings = plot_trace_preview({"missing.csv": frame}, "CH2", ["1A"], [])
    assert len(figure.data) == 0
    assert "missing assigned CH2" in warnings[0]
    frame = preview_frame()
    frame.loc[frame.roi.eq("1A"), "CH2"] = np.nan
    figure, warnings = plot_trace_preview({"nan.csv": frame}, "CH2", ["1A"], [])
    assert not figure.data
    assert "no finite CH2 data" in warnings[0]


def test_panel_is_available_before_analysis_and_filters_only_the_preview():
    upload = BytesIO(preview_frame().to_csv(index=False).encode())
    upload.name = "preview.csv"
    with patch("streamlit.file_uploader", return_value=[upload]):
        app = AppTest.from_file(str(Path(__file__).parents[1] / "oscillome.py")).run(
            timeout=30
        )
        assert not app.exception
        assert "analysis_result" not in app.session_state
        charts = app.get("plotly_chart")
        assert len(charts) == 2
        assert [t["meta"][1] for t in json.loads(charts[0].proto.spec)["data"]] == [
            "1A",
            "2A",
            "3A",
            "4A",
        ]
        app.multiselect(key="trace_preview_CH2_rois").set_value(["3A"]).run(timeout=30)
        assert not app.exception
        assert [
            t["meta"][1]
            for t in json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        ] == ["3A"]
        app.button[0].click().run(timeout=30)
        assert not app.exception
        result = app.session_state["analysis_result"][1]
        assert set(result.summary.roi) == {"1A", "2A", "3A", "4A", "1B", "5B"}
        old_summary = result.summary.copy(deep=True)
        app.multiselect(key="trace_preview_recordings").set_value([]).run(timeout=30)
        assert not app.exception
        pd.testing.assert_frame_equal(
            app.session_state["analysis_result"][1].summary, old_summary
        )


def test_editing_window_bands_updates_preview_without_running_analysis():
    upload = BytesIO(preview_frame().to_csv(index=False).encode())
    upload.name = "preview.csv"
    windows = pd.DataFrame(
        [
            {"name": "Baseline", "start_s": 0, "end_s": 2, "nmda_exposed": False},
            {"name": "Treatment", "start_s": 2, "end_s": 10, "nmda_exposed": True},
        ]
    )
    with (
        patch("streamlit.file_uploader", return_value=[upload]),
        patch("streamlit.data_editor", return_value=windows),
    ):
        app = AppTest.from_file(str(Path(__file__).parents[1] / "oscillome.py")).run(
            timeout=30
        )
        assert not app.exception
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        assert [(s["x0"], s["x1"]) for s in spec["layout"]["shapes"]] == [
            (0, 2),
            (2, 10),
        ]
        windows.loc[0, "end_s"] = 4
        windows.loc[1, "start_s"] = 4
        app.run(timeout=30)
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        assert [(s["x0"], s["x1"]) for s in spec["layout"]["shapes"]] == [
            (0, 4),
            (4, 10),
        ]
        assert "analysis_result" not in app.session_state
        windows.loc[1, "end_s"] = np.nan
        app.run(timeout=30)
        assert not app.exception
        assert len(app.get("plotly_chart")) == 2
