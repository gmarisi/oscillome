"""Tests for background-ROI subtraction and per-ROI detector ceiling reporting."""

import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from analysis import analyze, analyze_recordings
from config import AnalysisConfig, TimeWindow
from io_handler import (
    ImageStack,
    SpatialROI,
    export_calitrix_detector,
    extract_tiff_recording,
    write_calitrix_handoff,
)
from plotting import build_results_zip


def test_background_roi_median_uncompresses_dff() -> None:
    t = np.arange(0.0, 60.0, 1.0)
    true_signal = np.full_like(t, 100.0)
    true_signal[29:32] = [150.0, 200.0, 150.0]  # True dFF peak = 1.0
    pedestal = 50.0

    data = pd.DataFrame(
        {
            "time_s": np.concatenate([t, t]),
            "roi": ["1A"] * len(t) + ["BG"] * len(t),
            "CH2": np.concatenate([true_signal + pedestal, np.full_like(t, pedestal)]),
        }
    )
    windows = [TimeWindow("Baseline", 0.0, 59.0, nmda_exposed=False)]

    # Without background subtraction, pedestal compresses peak dFF from 1.0 to 100/150 = 0.667
    res_no_bg = analyze(
        data[data["roi"] == "1A"],
        windows,
        AnalysisConfig(neuronal_adaptive_threshold=False),
    )
    assert res_no_bg.traces["dff"].max() == pytest.approx(100.0 / 150.0, rel=1e-2)

    # With BG subtraction, peak dFF recovers ~1.0 and BG is excluded from cell summaries
    cfg = AnalysisConfig(
        background_roi="bg",
        background_mode="median",
        neuronal_adaptive_threshold=False,
    )
    res_bg = analyze(data, windows, cfg)
    assert list(res_bg.summary["roi"]) == ["1A"]
    assert res_bg.summary.loc[0, "background_roi"] == "BG"
    assert res_bg.summary.loc[0, "background_counts"] == pytest.approx(pedestal)
    assert res_bg.traces["dff"].max() == pytest.approx(1.0, rel=1e-2)
    assert res_bg.traces["raw_fluorescence"].max() == pytest.approx(250.0)
    assert res_bg.traces["fluorescence"].max() == pytest.approx(200.0)


def test_background_roi_per_frame_removes_drift() -> None:
    t = np.arange(0.0, 40.0, 1.0)
    drift = 20.0 + 0.5 * t
    signal = np.full_like(t, 100.0) + drift
    data = pd.DataFrame(
        {
            "time_s": np.concatenate([t, t]),
            "roi": ["1A"] * len(t) + ["BG"] * len(t),
            "CH2": np.concatenate([signal, drift]),
        }
    )
    windows = [TimeWindow("W", 0.0, 39.0, nmda_exposed=False)]
    cfg = AnalysisConfig(background_roi="BG", background_mode="per_frame")
    res = analyze(data, windows, cfg)
    assert np.allclose(res.traces["fluorescence"].to_numpy(), 100.0, atol=1e-9)
    assert np.allclose(res.traces["dff"].to_numpy(), 0.0, atol=1e-6)


def test_missing_background_roi_raises() -> None:
    t = np.arange(0.0, 10.0, 1.0)
    data = pd.DataFrame({"time_s": t, "roi": "1A", "CH2": 100.0})
    with pytest.raises(ValueError, match="Background ROI 'BG' was not found"):
        analyze(data, [TimeWindow("W", 0.0, 9.0)], AnalysisConfig(background_roi="BG"))


def test_tiff_ceiling_fraction_and_background_roi_integration() -> None:
    # 10 frames, 1 channel (CH2), 4x4 image
    pixels = np.full((10, 1, 4, 4), 20, dtype=np.uint16)
    # 1A occupies top-left 2x2 (4 pixels): baseline 220 counts (200 above BG=20)
    pixels[:, 0, 0:2, 0:2] = 220
    # Saturate 1 of the 4 pixels (25%) at 1023 on frames 4 and 5
    pixels[4:6, 0, 0, 0] = 1023

    mask_1a = np.zeros((4, 4), dtype=bool)
    mask_1a[0:2, 0:2] = True
    mask_bg = np.zeros((4, 4), dtype=bool)
    mask_bg[2:4, 2:4] = True

    stack = ImageStack(pixels, "TCYX")
    cfg = AnalysisConfig(
        background_roi="BG",
        background_mode="median",
        detector_ceiling=1023.0,
    )
    rec = extract_tiff_recording(
        stack,
        {"1A": SpatialROI(mask_1a, "test"), "BG": SpatialROI(mask_bg, "test")},
        frame_interval_s=1.0,
        single_channel="CH2",
        config=cfg,
    )
    # Raw traces remain unsubtracted (for Calitrix compatibility) and carry ceiling fraction
    tr_1a = rec.traces[rec.traces["roi"] == "1A"].reset_index(drop=True)
    assert tr_1a.loc[0, "CH2"] == pytest.approx(220.0)
    assert tr_1a.loc[0, "CH2_ceiling_fraction"] == pytest.approx(0.0)
    assert tr_1a.loc[4, "CH2_ceiling_fraction"] == pytest.approx(0.25)

    meta_1a = rec.roi_metadata[rec.roi_metadata["roi"] == "1A"].iloc[0]
    assert meta_1a["detector_ceiling"] == pytest.approx(1023.0)
    assert meta_1a["roi_ceiling_fraction_max"] == pytest.approx(0.25)
    assert meta_1a["roi_frames_with_ceiling"] == 2

    windows = [TimeWindow("Full", 0.0, 9.0, nmda_exposed=False)]
    res = analyze_recordings({"rec.tif": rec}, windows, cfg)
    assert len(res.summary) == 1
    row = res.summary.iloc[0]
    assert row["roi"] == "1A"
    assert row["background_counts"] == pytest.approx(20.0)
    assert row["ceiling_fraction_max"] == pytest.approx(0.25)
    assert row["ceiling_fraction_mean"] == pytest.approx(0.05)
    assert row["frames_with_ceiling"] == 2
    assert any("detector ceiling (1023)" in w for w in res.warnings)


def test_export_calitrix_detector_npz(tmp_path) -> None:
    pixels = np.full((12, 1, 6, 6), 30, dtype=np.uint16)
    pixels[:, 0, 0:2, 0:2] = 200  # 1A
    pixels[:, 0, 2:4, 0:2] = 400  # 2A
    pixels[:, 0, 4:6, 0:2] = 600  # 3A
    pixels[:, 0, 0:2, 4:6] = 30   # BG

    masks = {}
    for name, sl in [
        ("1A", (slice(0, 2), slice(0, 2))),
        ("2A", (slice(2, 4), slice(0, 2))),
        ("3A", (slice(4, 6), slice(0, 2))),
        ("BG", (slice(0, 2), slice(4, 6))),
    ]:
        m = np.zeros((6, 6), dtype=bool)
        m[sl] = True
        masks[name] = SpatialROI(m, "test")

    cfg = AnalysisConfig(background_roi="BG", detector_ceiling=1023.0)
    rec = extract_tiff_recording(
        ImageStack(pixels, "TCYX"),
        masks,
        frame_interval_s=1.0,
        single_channel="CH2",
        config=cfg,
    )
    out = tmp_path / "detector.npz"
    raw = export_calitrix_detector(rec, channel="CH2", config=cfg, output_path=out)
    assert out.exists() and len(raw) > 0
    with np.load(out, allow_pickle=False) as z:
        assert list(z["roi_order"]) == ["1A", "2A", "3A"]
        assert float(z["background_counts"]) == pytest.approx(30.0)
        assert int(z["detector_max"]) == 1023
        assert z["masks"].shape == (3, 6, 6)
        assert z["masks"].dtype == np.bool_
        assert np.allclose(z["censored_reference_fraction"], 0.0)

    # Also verify write_calitrix_handoff and build_results_zip bundle inclusion
    windows = [TimeWindow("Baseline", 0.0, 11.0, nmda_exposed=False)]
    res = analyze_recordings({"rec.tif": rec}, windows, cfg)
    handoff_dir = tmp_path / "handoff"
    manifest_path = write_calitrix_handoff(
        recording_id="rec.tif",
        summary=res.summary,
        raw_traces=rec.traces,
        windows=windows,
        config=cfg,
        output_dir=handoff_dir,
        tiff_recording=rec,
        channel="CH2",
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["files"]["detector_npz"] == "detector_CH2.npz"
    assert (handoff_dir / "detector_CH2.npz").is_file()
    assert (handoff_dir / manifest["files"]["observed_traces"]).is_file()
    assert (handoff_dir / "windowed_roi_summary.csv").is_file()

    zip_bytes = build_results_zip(res, windows, cfg)
    from io import BytesIO

    with ZipFile(BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert "calitrix_handoff.json" in names
        assert any(n.startswith("calitrix_detectors/") and n.endswith("_CH2_detector.npz") for n in names)
