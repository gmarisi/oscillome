from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest


def test_app_startup_and_end_to_end_upload():
    app_path = Path(__file__).parents[1] / "oscillome.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not app.exception
    t = np.arange(901.0)
    data = pd.DataFrame(
        {
            "Time": t,
            "ROI ID": "1A",
            "CH2": 100 + 30 * np.maximum(1 - abs(t - 100) / 10, 0),
        }
    )
    upload = BytesIO(data.to_csv(index=False).encode())
    upload.name = "demo.csv"
    with patch("streamlit.file_uploader", return_value=[upload]):
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        assert not app.exception
        pd.testing.assert_frame_equal(
            app.dataframe[0].value,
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
        )
        app.button[0].click().run(timeout=30)
        assert not app.exception
        assert len(app.dataframe) >= 2
        assert app.session_state["analysis_result"][1].summary.iloc[0].event_count == 1
        app.button[1].click().run(timeout=60)
        assert not app.exception
        assert app.session_state["results_zip"][1].startswith(b"PK")
        app.number_input[0].set_value(150.0).run(timeout=30)
        assert not app.exception
        assert any("Run analysis" in item.value for item in app.info)


def test_checked_treatment_applies_nmda_to_each_neuronal_roi():
    app_path = Path(__file__).parents[1] / "oscillome.py"
    t = np.arange(601.0)
    rows = []
    for roi, amplitude in [("1A", 0.25), ("2A", 0.8), ("3A", 0.18)]:
        y = 100 * (
            1
            + 0.025 * np.maximum(1 - abs(t - 40) / 3, 0)
            + amplitude * np.maximum(1 - abs(t - 230) / 80, 0)
        )
        rows.append(pd.DataFrame({"Time": t, "ROI ID": roi, "CH2": y}))
    upload = BytesIO(pd.concat(rows).to_csv(index=False).encode())
    upload.name = "three_neurons.csv"
    windows = pd.DataFrame(
        [
            {"name": "Baseline", "start_s": 0.0, "end_s": 130.0, "nmda_exposed": False},
            {
                "name": "Treatment",
                "start_s": 130.0,
                "end_s": 500.0,
                "nmda_exposed": True,
            },
        ]
    )
    with (
        patch("streamlit.file_uploader", return_value=[upload]),
        patch("streamlit.data_editor", return_value=windows),
    ):
        app = AppTest.from_file(str(app_path)).run(timeout=30)
        app.button[0].click().run(timeout=30)
        assert not app.exception
        summary = app.session_state["analysis_result"][1].summary
        assert (
            summary[summary.time_window.eq("Treatment")].nmda_status.tolist()
            == ["detected"] * 3
        )
        assert (
            summary[summary.time_window.eq("Baseline")].burst_event_count.tolist()
            == [1] * 3
        )
