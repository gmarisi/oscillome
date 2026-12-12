import json
from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from analysis import (
    _measure,
    analyze,
    analyze_recordings,
    detect_events,
    detect_nmda,
    validate_input,
)
from config import (
    CHANNEL_COLORS,
    AnalysisConfig,
    DetectionSettings,
    TimeWindow,
    roi_assignment,
)
from plotting import build_results_zip, plot_comparison, plot_roi_windows


def triangle(t, center, width, height=0.4):
    return height * np.maximum(1 - abs(t - center) / width, 0)


def frame(roi="1A", end=120):
    t = np.arange(0.0, end + 0.1, 0.25)
    return pd.DataFrame(
        {
            "Time": t,
            "ROI ID": roi,
            "Average:CH2": 100 * (1 + triangle(t, 20, 2) + triangle(t, 80, 3)),
            "Average:CH1": 100 * (1 + triangle(t, 35, 8)),
        }
    )


@pytest.mark.parametrize(
    "roi,expected",
    [
        ("1A", ("Neuronal", "CH2")),
        ("3A", ("Neuronal", "CH2")),
        ("4A", ("Neuronal", "CH2")),
        ("5A", ("Neuronal", "CH2")),
        ("125A", ("Neuronal", "CH2")),
        ("1B", ("Astrocytic", "CH1")),
        ("99B", ("Astrocytic", "CH1")),
    ],
)
def test_routing(roi, expected):
    assert roi_assignment(roi) == expected


@pytest.mark.parametrize("label", ["0A", "01A", "0B", "01B", "1", "1C"])
def test_unassigned_rois_are_rejected(label):
    with pytest.raises(ValueError, match="Invalid ROI"):
        roi_assignment(label)


def test_independent_windows_and_exclusive_channels():
    data = pd.concat([frame(), frame("1B")])
    windows = [TimeWindow("before", 0, 60), TimeWindow("after", 60, 120)]
    result = analyze(data, windows)
    neuron = result.summary[result.summary.roi == "1A"]
    astro = result.summary[result.summary.roi == "1B"]
    assert neuron.event_count.tolist() == [1, 1]
    assert astro.event_count.tolist() == [1, 0]
    assert neuron.burst_frequency_per_min.tolist() == [1, 1]
    assert astro.transient_frequency_per_min.tolist() == [1, 0]
    assert neuron.transient_frequency_per_min.isna().all()
    assert astro.burst_frequency_per_min.isna().all()
    assert np.isfinite(astro.iloc[0].rise_time_10_90)
    assert pd.isna(astro.iloc[1].amplitude)
    changed = data.copy()
    changed.loc[changed["ROI ID"] == "1A", "Average:CH1"] *= 1000
    pd.testing.assert_frame_equal(result.summary, analyze(changed, windows).summary)


def test_missing_channel_and_empty_window_not_zero_events():
    data = frame().drop(columns="Average:CH2")
    row = analyze(data, [TimeWindow("x", 0, 100)]).summary.iloc[0]
    assert row.status == "missing_channel"
    assert pd.isna(row.burst_frequency_per_min)
    row = analyze(frame(), [TimeWindow("x", 200, 300)]).summary.iloc[0]
    assert row.status == "empty_window"
    assert pd.isna(row.event_count)


def test_no_event_and_bad_baseline():
    data = frame()
    data["Average:CH2"] = 100.0
    row = analyze(data, [TimeWindow("x", 0, 120)]).summary.iloc[0]
    assert row.burst_frequency_per_min == 0
    assert pd.isna(row.amplitude)
    data["Average:CH2"] = 0.0
    result = analyze(data, [TimeWindow("x", 0, 120)])
    assert result.summary.iloc[0].status == "insufficient_or_invalid_data"
    assert result.warnings


def test_nan_and_timestamp_gaps_are_not_interpolated():
    data = frame()
    data.loc[(data.Time > 40) & (data.Time < 60), "Average:CH2"] = np.nan
    data = data[~((data.Time > 90) & (data.Time < 100))]
    result = analyze(data, [TimeWindow("all", 0, 120)])
    row = result.summary.iloc[0]
    assert row.status == "partial_data"
    assert row.observed_duration_s == 90
    assert result.traces.segment.nunique() == 3
    assert row.burst_frequency_per_min == pytest.approx(2 * 60 / 90)


def test_kinetics_against_analytic_triangle():
    t = np.arange(11.0)
    y = triangle(t, 5, 4, 1)
    e = _measure(t, y, 5, 1, 9, AnalysisConfig())
    assert e["amplitude"] == 1
    assert e["duration"] == 8
    assert e["rise_time_10_90"] == pytest.approx(3.2)
    assert e["half_decay_time"] == 2


def nmda_trace():
    t = np.arange(0.0, 701.0)
    y = 100 * (
        1
        + triangle(t, 40, 3, 0.2)
        + triangle(t, 220, 100, 0.4)
        + triangle(t, 400, 5, 0.25)
        + triangle(t, 600, 4, 0.3)
    )
    return t, y


def test_nmda_selects_large_event_not_last_peak_and_integrates_valleys():
    t, y = nmda_trace()
    event = detect_nmda(t, y, AnalysisConfig())
    assert event is not None
    assert 219 <= event["peak_time_s"] <= 221
    assert event["left_valley_s"] <= 121
    assert event["right_valley_s"] <= 321
    assert not event["nmda_auc_censored"]
    assert event["nmda_auc_above_baseline"] == pytest.approx(4000, rel=0.01)
    assert event["nmda_auc_dff_s"] == pytest.approx(40, rel=0.01)
    assert event["nmda_provoked_auc"] == pytest.approx(24000, rel=0.01)


def test_nmda_suppresses_later_spikes_and_later_windows_per_roi_only():
    t, y = nmda_trace()
    data = pd.concat(
        [
            pd.DataFrame({"Time": t, "ROI ID": "1A", "CH2": y}),
            pd.DataFrame(
                {"Time": t, "ROI ID": "2A", "CH2": 100 * (1 + triangle(t, 600, 4, 0.3))}
            ),
            pd.DataFrame({"Time": t, "ROI ID": "1B", "CH1": y}),
        ]
    )
    windows = [TimeWindow("Washout", 500, 700), TimeWindow("NMDA", 0, 500, True)]
    result = analyze(data, windows)
    events = result.events[result.events.roi == "1A"]
    assert len(events) == 2
    assert events.nmda_triggered.sum() == 1
    assert events.peak_time_s.max() < 300
    row = result.summary[
        (result.summary.roi == "1A") & (result.summary.time_window == "Washout")
    ].iloc[0]
    assert row.status == "excluded_post_nmda"
    assert pd.isna(row.burst_frequency_per_min)
    assert (
        len(
            result.events[
                (result.events.roi == "2A") & (result.events.time_window == "Washout")
            ]
        )
        == 1
    )
    assert not result.events[result.events.roi == "1B"].nmda_triggered.any()
    active = result.summary[
        (result.summary.roi == "1A") & (result.summary.time_window == "NMDA")
    ].iloc[0]
    assert active.burst_event_count == 1


def test_nmda_requires_experimental_exposure_and_duration():
    t, y = nmda_trace()
    result = analyze(
        pd.DataFrame({"time_s": t, "roi": "1A", "CH2": y}), [TimeWindow("all", 0, 700)]
    )
    assert not result.events.nmda_triggered.any()
    assert result.events.peak_time_s.max() > 500
    assert detect_nmda(t, 100 * (1 + triangle(t, 220, 5, 2)), AnalysisConfig()) is None


def test_nmda_censored_tail_is_flagged_and_subsequent_peaks_suppressed():
    t, y = nmda_trace()
    event = detect_nmda(t[:270], y[:270], AnalysisConfig())
    assert event is not None
    assert event["nmda_auc_censored"]
    assert np.isnan(event["duration"])
    assert event["nmda_provoked_auc"] > 0


def test_astrocytic_edge_warning_does_not_claim_partial_nmda_auc():
    data = frame("1B")
    result = analyze(data, [TimeWindow("Recording", 30, 40)])
    assert result.summary.iloc[0].event_count == 1
    assert pd.isna(result.events.iloc[0].duration)
    assert result.events.iloc[0].boundary_censored
    assert result.summary.iloc[0].nmda_status == "not_applicable"
    assert len(result.warnings) == 1
    assert "1 transient has" in result.warnings[0]
    assert f"peak times: {result.events.iloc[0].peak_time_s:g} s" in result.warnings[0]
    assert "NMDA" not in result.warnings[0]


def test_censored_burst_does_not_mark_complete_nmda_auc_as_partial():
    t, y = nmda_trace()
    y += 100 * triangle(t, 2, 4, 0.3)
    result = analyze(
        pd.DataFrame({"roi": "1A", "time_s": t, "CH2": y}),
        [TimeWindow("Treatment", 0, 500, True)],
    )
    response = result.events[result.events.nmda_triggered].iloc[0]
    assert not response.nmda_auc_censored
    assert any("1 burst has" in warning for warning in result.warnings)
    assert not any("partial AUC" in warning for warning in result.warnings)


def test_partial_nmda_auc_warning_identifies_the_observed_interval():
    t, y = nmda_trace()
    result = analyze(
        pd.DataFrame({"roi": "1A", "time_s": t, "CH2": y}),
        [TimeWindow("Treatment", 0, 270, True)],
    )
    response = result.events[result.events.nmda_triggered].iloc[0]
    assert response.nmda_auc_censored
    warning = next(w for w in result.warnings if "partial AUC" in w)
    assert "nmda_auc_censored=true" in warning
    assert f"{response.left_valley_s:g}–{response.right_valley_s:g} s" in warning


def test_irregular_sampling_distance_uses_seconds():
    t = np.array([0.0, 1.0, 2.0, 2.1, 2.2, 2.3, 2.4, 8.0, 9.0, 10.0])
    y = np.array([0, 0, 1, 0, 0.8, 0, 0, 0, 1, 0])
    config = replace(AnalysisConfig(), neuronal=DetectionSettings(0.1, 1, 0))
    events = detect_events(t, y, "Neuronal", TimeWindow("all", 0, 11), config)
    assert [e["peak_time_s"] for e in events] == [2, 9]


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda d: pd.concat([d, d.iloc[[0]]]), "Duplicate timestamps"),
        (lambda d: d.assign(**{"ROI ID": "junk"}), "Invalid ROI"),
        (lambda d: d.assign(Time=np.nan), "finite"),
        (lambda d: d.assign(assigned_cell_type="Astrocytic"), "conflicting"),
        (lambda d: d.assign(CH2=2.0), "not both"),
    ],
)
def test_input_validation(mutator, match):
    with pytest.raises(ValueError, match=match):
        validate_input(mutator(frame()))


def test_windows_validation():
    with pytest.raises(ValueError):
        TimeWindow("bad", 2, 1)
    with pytest.raises(ValueError):
        analyze(frame(), [])
    with pytest.raises(ValueError):
        analyze(frame(), [TimeWindow("a", 0, 20), TimeWindow("a", 20, 40)])
    with pytest.raises(ValueError, match="overlap"):
        analyze(frame(), [TimeWindow("a", 0, 30), TimeWindow("b", 20, 40)])


def test_recordings_are_independent():
    result = analyze_recordings(
        {"one": frame(), "two": frame()}, [TimeWindow("all", 0, 120)]
    )
    assert len(result.summary) == 2
    assert result.summary.recording_id.tolist() == ["one", "two"]


def test_plots_colors_and_zip_contents(tmp_path):
    windows = [TimeWindow("A", 0, 60), TimeWindow("B", 60, 120)]
    result = analyze_recordings(
        {"test.csv": pd.concat([frame(), frame("1B")])}, windows
    )
    for metric in ("frequency", "duration", "amplitude"):
        fig = plot_comparison(result, metric, windows)
        for ax, channel in zip(fig.axes, ("CH2", "CH1")):
            assert all(line.get_color() == CHANNEL_COLORS[channel] for line in ax.lines)
        plt.close(fig)
    fig = plot_roi_windows(result, "test.csv", "1B", windows)
    assert all(
        line.get_color() == CHANNEL_COLORS["CH1"]
        for ax in fig.axes
        for line in ax.lines
    )
    fig.savefig(tmp_path / "preview.png")
    plt.close(fig)
    bundle = build_results_zip(result, windows, AnalysisConfig())
    with ZipFile(BytesIO(bundle)) as z:
        assert "windowed_roi_summary.csv" in z.namelist()
        assert all(
            f"figures/windowed_{metric}.{ext}" in z.namelist()
            for metric in ("frequency", "duration", "amplitude")
            for ext in ("png", "pdf")
        )
        assert len([n for n in z.namelist() if n.startswith("figures/roi_")]) == 4
        assert len(pd.read_csv(z.open("windowed_roi_summary.csv"))) == 4
        assert json.loads(z.read("analysis_settings.json"))["windows"][0]["name"] == "A"
    assert not plt.get_fignums()


def test_nmda_normalization_preserves_sustained_shape():
    t, y = nmda_trace()
    result = analyze(
        pd.DataFrame({"time_s": t, "roi": "1A", "CH2": y}),
        [TimeWindow("NMDA", 0, 500, True)],
    )
    event = result.events[result.events.nmda_triggered].iloc[0]
    trace = result.traces
    assert trace.loc[trace.time_s == 220, "dff"].iloc[0] == pytest.approx(0.4)
    assert trace.loc[trace.time_s == 180, "dff"].iloc[0] == pytest.approx(0.24)
    assert event.peak_height_dff == pytest.approx(0.398, abs=0.005)


def test_small_baseline_bursts_and_nmda_are_quantified_for_all_three_neurons():
    t = np.arange(0.0, 601.0, 0.5)
    rng = np.random.default_rng(23)
    parts = []
    for roi, base, height, response in [
        ("1A", 700.0, 0.018, 0.25),
        ("2A", 200.0, 0.20, 0.8),
        ("3A", 950.0, 0.025, 0.18),
    ]:
        noise = rng.normal(0, 0.0006, len(t))
        y = 1 + triangle(t, 30, 2, height) + triangle(t, 85, 3, height) + noise
        y += triangle(t, 230, 80, response)
        y += triangle(t, 400, 4, 0.2) + triangle(t, 560, 3, 0.2)
        parts.append(
            pd.DataFrame({"Time": t, "ROI ID": roi, "CH2": base * y, "CH1": base * 100})
        )
    windows = [
        TimeWindow("Baseline", 0, 130),
        TimeWindow("Treatment", 130, 500, True),
        TimeWindow("Washout", 500, 600),
    ]
    result = analyze(pd.concat(parts), windows)
    baseline = result.summary[result.summary.time_window.eq("Baseline")].set_index(
        "roi"
    )
    assert baseline.burst_event_count.to_dict() == {"1A": 2, "2A": 2, "3A": 2}
    treatment = result.summary[result.summary.time_window.eq("Treatment")].set_index(
        "roi"
    )
    assert treatment.nmda_status.to_dict() == dict.fromkeys(
        ["1A", "2A", "3A"], "detected"
    )
    assert treatment.nmda_provoked_auc.gt(0).all()
    assert (
        result.summary[result.summary.time_window.eq("Washout")]
        .status.eq("excluded_post_nmda")
        .all()
    )
    assert (
        result.events[result.events.time_window.eq("Treatment")]
        .peak_time_s.lt(300)
        .all()
    )
    assert result.traces.analyzed_channels.eq("CH2").all()


def test_adaptive_detection_rejects_noise_and_is_independent_of_other_rois():
    t = np.arange(0.0, 130.0, 0.1)
    rng = np.random.default_rng(45)
    noise = rng.normal(0, 0.002, len(t))
    data = pd.DataFrame({"time_s": t, "roi": "1A", "CH2": 100 * (1 + noise)})
    single = analyze(data, [TimeWindow("Baseline", 0, 130)])
    assert single.summary.event_count.iloc[0] == 0
    other = data.assign(roi="2A", CH2=100 * (1 + triangle(t, 50, 3, 5)))
    together = analyze(pd.concat([data, other]), [TimeWindow("Baseline", 0, 130)])
    pd.testing.assert_frame_equal(
        single.summary,
        together.summary[together.summary.roi.eq("1A")].reset_index(drop=True),
    )
    assert single.traces.detection_prominence_dff.iloc[0] > 0.005


def test_nmda_sustained_unrecovered_plateau_does_not_require_peak_prominence():
    t = np.arange(301.0)
    # Large rise, only a tiny subsequent fall: prominence < 10% raw intensity.
    y = 100 + np.interp(t, [0, 20, 40, 70, 300], [0, 0, 30, 29, 29])
    event = detect_nmda(t, y, AnalysisConfig())
    assert event is not None
    assert event["nmda_auc_censored"]
    assert event["nmda_provoked_auc"] > 0
    assert event["left_valley_s"] <= 21
    assert event["right_valley_s"] == 300


def test_nmda_plateau_without_any_downward_edge_is_integrated_as_partial():
    t = np.arange(301.0)
    y = 100 + np.interp(t, [0, 20, 40, 300], [0, 0, 30, 30])
    event = detect_nmda(t, y, AnalysisConfig())
    assert event is not None
    assert event["nmda_auc_censored"]
    assert event["peak_time_s"] < 50


def test_checked_nmda_reports_unqualified_response_instead_of_silently_skipping():
    data = frame()
    data["Average:CH2"] = 100.0
    result = analyze(data, [TimeWindow("Treatment", 0, 120, True)])
    assert result.summary.nmda_status.iloc[0] == "not_detected"
    assert np.isnan(result.summary.nmda_provoked_auc.iloc[0])
    assert any(
        "1A/Treatment: NMDA calculation was evaluated on CH2" in w
        for w in result.warnings
    )
