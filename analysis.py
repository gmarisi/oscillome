"""Independent ROI/window quantification. No Streamlit or plotting dependencies.

Input is long-form: time_s, roi, CH1/CH2 (Average:CH1/CH2 aliases accepted).
Windows are [start, end); a recording's final sample is retained as context.
Missing samples and large gaps split the signal; no event bridges a gap.
"""

import itertools
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import find_peaks
from scipy.stats import median_abs_deviation

from config import (
    AnalysisConfig,
    CellType,
    TimeWindow,
    is_background_roi,
    resolve_background_roi,
    roi_assignment,
    roi_sort_key,
)
from io_handler import TiffRecording, validate_input

SUMMARY_COLUMNS = [
    "roi_id",
    "roi",
    "assigned_cell_type",
    "analyzed_channels",
    "time_window",
    "window_start_s",
    "window_end_s",
    "nmda_exposed",
    "observed_duration_s",
    "status",
    "event_count",
    "complete_event_count",
    "burst_event_count",
    "burst_frequency_per_min",
    "burst_peak_amplitude_dff",
    "burst_duration_s",
    "transient_frequency_per_min",
    "amplitude",
    "rise_time_10_90",
    "duration",
    "half_decay_time",
    "nmda_status",
    "nmda_provoked_auc",
    "nmda_auc_dff_s",
    "nmda_auc_above_baseline",
    "nmda_auc_censored",
    "background_roi",
    "background_counts",
    "ceiling_fraction_mean",
    "ceiling_fraction_max",
    "frames_with_ceiling",
]
EVENT_COLUMNS = [
    "roi",
    "assigned_cell_type",
    "analyzed_channels",
    "time_window",
    "peak_time_s",
    "peak_height_dff",
    "amplitude",
    "rise_time_10_90",
    "duration",
    "half_decay_time",
    "left_valley_s",
    "right_valley_s",
    "boundary_censored",
    "nmda_triggered",
    "nmda_provoked_auc",
    "nmda_auc_dff_s",
    "nmda_auc_above_baseline",
    "nmda_auc_censored",
]
TRACE_COLUMNS = [
    "roi",
    "assigned_cell_type",
    "analyzed_channels",
    "time_window",
    "segment",
    "time_s",
    "raw_fluorescence",
    "background_counts",
    "fluorescence",
    "baseline",
    "dff",
    "detection_signal",
    "detection_prominence_dff",
    "noise_sigma_dff",
    "ceiling_fraction",
]


@dataclass
class AnalysisResult:
    summary: pd.DataFrame
    events: pd.DataFrame
    traces: pd.DataFrame
    warnings: list[str]
    tiff_recordings: dict[str, TiffRecording] = field(default_factory=dict)


def asymmetric_rolling_baseline(
    t: np.ndarray, f: np.ndarray, config: AnalysisConfig
) -> np.ndarray:
    """Iteratively reweighted centered rolling baseline in actual time units.

    p is config.baseline_asymmetry (default 0.01). Positive residuals receive
    weight p; negative residuals receive weight 1-p.
    F0 remains in fluorescence units; dFF is (F-F0)/F0, not subtraction alone.
    """
    index = pd.to_timedelta(t - t[0], unit="s")
    window = timedelta(seconds=config.baseline_window_s)
    signal = pd.Series(f, index=index)
    baseline = (
        signal.rolling(window, center=True, min_periods=1).quantile(0.1).to_numpy()
    )
    for _ in range(config.baseline_iterations):
        weights = np.where(
            f > baseline, config.baseline_asymmetry, 1 - config.baseline_asymmetry
        )
        numerator = (
            pd.Series(f * weights, index=index)
            .rolling(window, center=True, min_periods=1)
            .sum()
        )
        denominator = (
            pd.Series(weights, index=index)
            .rolling(window, center=True, min_periods=1)
            .sum()
        )
        baseline = (numerator / denominator).to_numpy(copy=True)
    if not np.isfinite(baseline).all() or np.any(baseline <= config.baseline_floor):
        raise ValueError("Baseline is nonpositive or too small to normalize reliably.")
    return baseline


def _crossing(t: np.ndarray, y: np.ndarray, level: float, rising: bool) -> float:
    pairs = np.flatnonzero(
        (y[:-1] <= level) & (y[1:] >= level)
        if rising
        else (y[:-1] >= level) & (y[1:] <= level)
    )
    if not len(pairs):
        return float("nan")
    i = int(pairs[-1] if rising else pairs[0])
    if y[i + 1] == y[i]:
        return float(t[i])
    return float(t[i] + (level - y[i]) * (t[i + 1] - t[i]) / (y[i + 1] - y[i]))


def _measure(
    t: np.ndarray,
    y: np.ndarray,
    peak: int,
    left: int,
    right: int,
    config: AnalysisConfig,
) -> dict:
    # Amplitude is excursion above the higher bounding valley. Raw dFF height
    # is also exported, so tonic offsets and transient excursions are distinguishable.
    base = max(y[left], y[right])
    amplitude = float(y[peak] - base)
    rise10 = _crossing(
        t[left : peak + 1], y[left : peak + 1], base + amplitude * 0.1, True
    )
    rise90 = _crossing(
        t[left : peak + 1], y[left : peak + 1], base + amplitude * 0.9, True
    )
    half = _crossing(
        t[peak : right + 1], y[peak : right + 1], base + amplitude * 0.5, False
    )
    censored = left == 0 or right == len(t) - 1
    duration = float(t[right] - t[left]) if not censored else float("nan")
    return {
        "peak_time_s": float(t[peak]),
        "peak_height_dff": float(y[peak]),
        "amplitude": amplitude,
        "rise_time_10_90": float(rise90 - rise10) if left > 0 else float("nan"),
        "duration": duration,
        "half_decay_time": float(half - t[peak])
        if right < len(t) - 1
        else float("nan"),
        "left_valley_s": float(t[left]),
        "right_valley_s": float(t[right]),
        "boundary_censored": censored,
        "nmda_triggered": False,
        "nmda_provoked_auc": float("nan"),
        "nmda_auc_dff_s": float("nan"),
        "nmda_auc_above_baseline": float("nan"),
        "nmda_auc_censored": False,
    }


def neuronal_detection_threshold(
    y: np.ndarray, config: AnalysisConfig
) -> tuple[float, float]:
    """Return per-segment prominence and a robust estimate of sample noise.

    First differences remove slow drift; scaled MAD / sqrt(2) estimates the
    original sample noise for independent Gaussian noise. This is a heuristic,
    not a p-value; correlated noise and dense events require threshold review.
    """
    noise = (
        float(median_abs_deviation(np.diff(y), scale="normal") / np.sqrt(2))
        if len(y) >= 20
        else 0.0
    )
    floor = config.neuronal.min_prominence
    threshold = (
        max(floor, config.neuronal_noise_multiplier * noise)
        if config.neuronal_adaptive_threshold
        else floor
    )
    return threshold, noise


def detect_events(
    t: np.ndarray,
    y: np.ndarray,
    cell_type: CellType,
    window: TimeWindow,
    config: AnalysisConfig,
) -> list[dict]:
    """Detect ordinary peaks within one segment, with refractory periods in seconds."""
    settings = config.neuronal if cell_type == "Neuronal" else config.astrocytic
    prominence = settings.min_prominence
    height = None
    if cell_type == "Neuronal":
        prominence, noise = neuronal_detection_threshold(y, config)
        if config.neuronal_adaptive_threshold:
            # Reference the quieter lower quartile, so broad real bursts do not
            # elevate a whole-window median and mask smaller earlier bursts.
            height = float(
                np.quantile(y, 0.25) + config.neuronal_noise_multiplier * noise
            )
    peaks, props = find_peaks(y, prominence=prominence, height=height)
    # scipy's distance is in samples; use actual timestamps for irregular data.
    retained: list[int] = []
    for i in sorted(
        range(len(peaks)), key=lambda i: props["prominences"][i], reverse=True
    ):
        if all(
            abs(t[peaks[i]] - t[peaks[j]]) >= settings.min_distance_s for j in retained
        ):
            retained.append(i)
    retained.sort(key=lambda i: peaks[i])
    events: list[dict] = []
    for pos, i in enumerate(retained):
        peak = int(peaks[i])
        left, right = int(props["left_bases"][i]), int(props["right_bases"][i])
        if pos:
            previous = int(peaks[retained[pos - 1]])
            left = max(left, previous + int(np.argmin(y[previous : peak + 1])))
        if pos + 1 < len(retained):
            following = int(peaks[retained[pos + 1]])
            right = min(right, peak + int(np.argmin(y[peak : following + 1])))
        events.append(_measure(t, y, peak, left, right, config))
    return sorted(
        [e for e in events if window.start <= e["peak_time_s"] < window.end],
        key=lambda e: e["peak_time_s"],
    )


def detect_nmda(t: np.ndarray, f: np.ndarray, config: AnalysisConfig) -> dict | None:
    """First large sustained influx; later local maxima never become new events.

    Classification uses raw fluorescence relative to a pre-rise valley, preserving
    long responses that a rolling normalization can attenuate. Full raw AUC is
    retained as Oscillome's primary NMDA metric (fluorescence × seconds).
    """
    y = (
        pd.Series(f, index=pd.to_timedelta(t - t[0], unit="s"))
        .rolling(timedelta(seconds=2), center=True, min_periods=1)
        .median()
        .to_numpy()
    )
    # Prominence requires BOTH a rise and a fall. Do not impose it here: a
    # sustained treatment response can remain elevated at the recording end.
    peaks, _ = find_peaks(y, plateau_size=(None, None))
    # Include an ongoing terminal rise/plateau as a censored candidate.
    if len(y) > 2 and y[-1] >= y[-2] and y[-1] > np.min(y):
        changes = np.flatnonzero(np.diff(y) != 0)
        terminal_peak = int(changes[-1] + 1) if len(changes) else len(y) - 1
        peaks = np.unique(np.append(peaks, terminal_peak))
    for peak in peaks:
        search_start = int(np.searchsorted(t, t[peak] - config.nmda_lookback_s))
        if search_start >= peak:
            continue
        before = y[search_start:peak]
        # Latest tied minimum avoids integrating a long flat pre-event interval.
        left = search_start + int(np.flatnonzero(before == np.min(before))[-1])
        if left >= peak or min(y[left], f[left]) <= config.baseline_floor:
            continue
        height = y[peak] - y[left]
        if height / y[left] < config.nmda_min_amplitude:
            continue
        limit = min(
            len(t) - 1,
            int(
                np.searchsorted(t, t[left] + config.nmda_max_duration_s, side="right")
                - 1
            ),
        )
        if limit < peak:
            continue
        recovery_level = y[left] + config.nmda_recovery_fraction * height
        right, recovered = limit, False
        for j in range(int(peak) + 1, limit + 1):
            if y[j] > recovery_level:
                continue
            hold_end = int(np.searchsorted(t, t[j] + config.nmda_recovery_hold_s))
            if hold_end <= limit and np.all(y[j : hold_end + 1] <= recovery_level):
                right = j + int(np.argmin(y[j : hold_end + 1]))
                recovered = True
                break
        # A plateau ripple can be the first local maximum. Represent the whole
        # sustained response by its highest point before recovery/integration cap.
        peak = int(peak) + int(np.argmax(y[peak : right + 1]))
        height = y[peak] - y[left]
        onset = _crossing(
            t[left : peak + 1], y[left : peak + 1], y[left] + 0.1 * height, True
        )
        above = y[peak : right + 1] >= y[left] + 0.1 * height
        first_below = np.flatnonzero(~above)
        sustained_end = int(peak) + int(first_below[0]) if len(first_below) else right
        if (
            not np.isfinite(onset)
            or t[sustained_end] - onset < config.nmda_min_duration_s
        ):
            continue
        if f[right] <= config.baseline_floor:
            continue
        normalized = (y - y[left]) / y[left]
        event = _measure(t, normalized, int(peak), left, right, config)
        local_t, raw = t[left : right + 1], f[left : right + 1]
        # Preserve the existing flat-left baseline when the right valley is higher.
        baseline = (
            np.full_like(raw, f[left])
            if f[right] > f[left]
            else np.interp(local_t, [t[left], t[right]], [f[left], f[right]])
        )
        residual = np.maximum(raw - baseline, 0)
        event.update(
            nmda_triggered=True,
            nmda_provoked_auc=float(trapezoid(raw, x=local_t)),
            nmda_auc_above_baseline=float(trapezoid(residual, x=local_t)),
            nmda_auc_dff_s=float(trapezoid(residual / f[left], x=local_t)),
            nmda_auc_censored=not recovered or left == 0,
            boundary_censored=not recovered or left == 0,
            duration=float(t[right] - t[left])
            if recovered and left > 0
            else float("nan"),
        )
        return event
    return None


def quantify_windows(
    data: pd.DataFrame, windows: list[TimeWindow], config: AnalysisConfig | None = None
) -> AnalysisResult:
    config = config or AnalysisConfig()
    if not windows or len({w.name for w in windows}) != len(windows):
        raise ValueError("Supply at least one window, with unique names.")
    ordered_windows = sorted(windows, key=lambda w: w.start)
    if any(b.start < a.end for a, b in itertools.pairwise(ordered_windows)):
        raise ValueError(
            "Time windows must not overlap; adjacent endpoints are allowed."
        )
    data = validate_input(data, config)
    summaries, events, traces, warnings = [], [], [], []
    all_rois = sorted(data["roi"].unique(), key=roi_sort_key)
    all_rois_set = set(all_rois)
    if config.background_roi is not None and config.background_roi not in all_rois_set:
        has_channel_bg = config.background_roi == "BG" and any(
            bg in all_rois_set for bg in ("BG1", "BG_CH1", "BG2", "BG_CH2")
        )
        if not has_channel_bg:
            raise ValueError(
                f"Background ROI {config.background_roi!r} was not found in the recording."
            )
    ordered_rois = [roi for roi in all_rois if not is_background_roi(roi, config)]
    if not ordered_rois:
        raise ValueError("At least one non-background ROI is required for quantification.")
    for roi in ordered_rois:
        frame = data[data["roi"] == roi]
        cell_type, channel = roi_assignment(roi, config)
        active_bg_label = resolve_background_roi(channel, all_rois_set, config)
        bg_frame = (
            data[data["roi"] == active_bg_label]
            if active_bg_label is not None
            else None
        )
        t_all = frame["time_s"].to_numpy(dtype=float)
        ceil_col = f"{channel}_ceiling_fraction"
        has_ceiling = ceil_col in frame
        for window in ordered_windows:
            metadata = {
                "roi": roi,
                "assigned_cell_type": cell_type,
                "analyzed_channels": channel,
                "time_window": window.name,
            }
            row: dict[str, Any] = dict.fromkeys(SUMMARY_COLUMNS, float("nan"))
            row.update(
                metadata,
                roi_id=roi,
                window_start_s=window.start,
                window_end_s=window.end,
                nmda_exposed=window.nmda_exposed,
                observed_duration_s=0.0,
                status="ok",
                nmda_status=(
                    "not_evaluated"
                    if window.nmda_exposed and cell_type == "Neuronal"
                    else "not_requested"
                    if cell_type == "Neuronal"
                    else "not_applicable"
                ),
                background_roi=active_bg_label or "",
                background_counts=0.0,
            )
            summaries.append(row)
            if (
                channel not in frame
                or not np.isfinite(frame[channel].to_numpy(dtype=float)).any()
            ):
                row["status"] = "missing_channel"
                warnings.append(
                    f"{roi}/{window.name}: assigned {channel} has no finite data; no channel fallback."
                )
                continue
            # Retain endpoint samples only as context; detected peaks use [start,end).
            mask = (t_all >= window.start) & (t_all <= window.end)
            t = t_all[mask]
            f_raw = frame[channel].to_numpy(dtype=float)[mask]
            ceil_w = (
                frame[ceil_col].to_numpy(dtype=float)[mask]
                if has_ceiling
                else np.full(len(t), np.nan)
            )
            if not len(t):
                row["status"] = "empty_window"
                continue
            if has_ceiling:
                valid_ceil = ceil_w[np.isfinite(ceil_w)]
                if valid_ceil.size:
                    row["ceiling_fraction_mean"] = float(valid_ceil.mean())
                    row["ceiling_fraction_max"] = float(valid_ceil.max())
                    n_sat = int(np.count_nonzero(valid_ceil > 0))
                    row["frames_with_ceiling"] = n_sat
                    if n_sat > 0:
                        ceil_label = (
                            f"{config.detector_ceiling:g}"
                            if config.detector_ceiling is not None
                            else "ceiling"
                        )
                        warnings.append(
                            f"{roi}/{window.name}: {n_sat}/{valid_ceil.size} frames contain "
                            f"pixels at/above detector ceiling ({ceil_label}); "
                            f"mean={valid_ceil.mean():.2%}, max={valid_ceil.max():.2%}. "
                            "Saturated pixels compress fluorescence peaks and cannot be recovered."
                        )
            f_bg = np.zeros_like(f_raw)
            if bg_frame is not None:
                if (
                    channel not in bg_frame
                    or not np.isfinite(bg_frame[channel].to_numpy(dtype=float)).any()
                ):
                    raise ValueError(
                        f"Background ROI {active_bg_label!r} has no finite data in {channel}."
                    )
                bg_t = bg_frame["time_s"].to_numpy(dtype=float)
                bg_vals = bg_frame[channel].to_numpy(dtype=float)
                if config.background_mode == "median":
                    bg_win = bg_vals[(bg_t >= window.start) & (bg_t <= window.end)]
                    bg_finite = bg_win[np.isfinite(bg_win)]
                    if not bg_finite.size:
                        bg_finite = bg_vals[np.isfinite(bg_vals)]
                    bg_scalar = float(np.median(bg_finite))
                    f_bg = np.full_like(f_raw, bg_scalar)
                    row["background_counts"] = bg_scalar
                else:
                    aligned = pd.Series(bg_vals, index=bg_t).reindex(t).to_numpy(dtype=float)
                    f_bg = aligned
                    finite_bg = aligned[np.isfinite(aligned)]
                    row["background_counts"] = (
                        float(np.median(finite_bg)) if finite_bg.size else float("nan")
                    )
            f = f_raw - f_bg
            dt = float(np.median(np.diff(t))) if len(t) > 1 else float("nan")
            valid = np.isfinite(f)
            indices = np.flatnonzero(valid)
            if not len(indices):
                row["status"] = "missing_data"
                continue
            cuts = (
                np.flatnonzero(
                    (np.diff(indices) > 1)
                    | (np.diff(t[indices]) > config.max_gap_factor * dt)
                )
                + 1
            )
            segments = np.split(indices, cuts)
            window_events: list[dict] = []
            failures, usable = 0, 0
            exposure_intervals: list[tuple[float, float]] = []
            for segment_id, idx in enumerate(segments):
                if len(idx) < 3:
                    failures += 1
                    continue
                ts, fs = t[idx], f[idx]
                fs_raw, fs_bg, ceils = f_raw[idx], f_bg[idx], ceil_w[idx]
                try:
                    baseline = asymmetric_rolling_baseline(ts, fs, config)
                except ValueError as error:
                    warnings.append(f"{roi}/{window.name}: {error}")
                    failures += 1
                    continue
                nmda = None
                if cell_type == "Neuronal" and window.nmda_exposed:
                    nmda = detect_nmda(ts, fs, config)
                    if nmda is not None and nmda["peak_time_s"] > window.end:
                        nmda = None
                if nmda is not None:
                    left = int(np.searchsorted(ts, nmda["left_valley_s"]))
                    right = int(np.searchsorted(ts, nmda["right_valley_s"]))
                    # Do not let the rolling estimator follow the sustained influx.
                    baseline[left : right + 1] = (
                        fs[left]
                        if fs[right] > fs[left]
                        else np.interp(
                            ts[left : right + 1],
                            [ts[left], ts[right]],
                            [fs[left], fs[right]],
                        )
                    )
                usable += 1
                exposure_intervals.append((float(ts[0]), float(ts[-1])))
                dff = (fs - baseline) / baseline
                settings = (
                    config.neuronal if cell_type == "Neuronal" else config.astrocytic
                )
                ys = dff
                if settings.smoothing_s > 0:
                    ys = (
                        pd.Series(dff, index=pd.to_timedelta(ts - ts[0], unit="s"))
                        .rolling(
                            timedelta(seconds=settings.smoothing_s),
                            center=True,
                            min_periods=1,
                        )
                        .mean()
                        .to_numpy()
                    )
                prominence, noise = (
                    neuronal_detection_threshold(ys, config)
                    if cell_type == "Neuronal"
                    else (settings.min_prominence, float("nan"))
                )
                for j in range(len(ts)):
                    traces.append(
                        dict(
                            metadata,
                            segment=segment_id,
                            time_s=ts[j],
                            raw_fluorescence=fs_raw[j],
                            background_counts=fs_bg[j],
                            fluorescence=fs[j],
                            baseline=baseline[j],
                            dff=dff[j],
                            detection_signal=ys[j],
                            detection_prominence_dff=prominence,
                            noise_sigma_dff=noise,
                            ceiling_fraction=ceils[j],
                        )
                    )
                detected = detect_events(ts, ys, cell_type, window, config)
                if nmda is not None:
                    # Classify the sustained interval as one NMDA response. Ordinary
                    # activity after recovery remains available for reporting.
                    detected = [
                        e
                        for e in detected
                        if not (
                            nmda["left_valley_s"]
                            <= e["peak_time_s"]
                            <= nmda["right_valley_s"]
                        )
                    ]
                    nmda["peak_height_dff"] = float(
                        np.interp(nmda["peak_time_s"], ts, ys)
                    )
                    detected.append(nmda)
                window_events.extend(dict(metadata, **e) for e in detected)
            if not usable:
                row["status"] = "insufficient_or_invalid_data"
                continue
            nmda_events = [e for e in window_events if e["nmda_triggered"]]
            if cell_type == "Neuronal" and window.nmda_exposed:
                row["nmda_status"] = "detected" if nmda_events else "not_detected"
                if not nmda_events:
                    warnings.append(
                        f"{roi}/{window.name}: NMDA calculation was evaluated on {channel}; "
                        "no response met the configured fractional-rise and sustained-duration criteria. "
                        "Check the treatment start, NMDA rise threshold, and minimum duration."
                    )
            row["observed_duration_s"] = sum(b - a for a, b in exposure_intervals)
            partial = (
                failures > 0
                or not valid.all()
                or len(segments) > 1
                or window.start < t_all[0]
                or window.end > t_all[-1]
            )
            row["status"] = "partial_data" if partial else "ok"
            row["event_count"] = len(window_events)
            row["complete_event_count"] = sum(
                not e["boundary_censored"] for e in window_events
            )
            frequency_column = (
                "burst_frequency_per_min"
                if cell_type == "Neuronal"
                else "transient_frequency_per_min"
            )
            ordinary_events = [e for e in window_events if not e["nmda_triggered"]]
            count = len(ordinary_events)
            row["burst_event_count"] = (
                count if cell_type == "Neuronal" else float("nan")
            )
            row[frequency_column] = count * 60 / row["observed_duration_s"]
            for metric in (
                "amplitude",
                "duration",
                "rise_time_10_90",
                "half_decay_time",
            ):
                if cell_type == "Neuronal" and metric in (
                    "rise_time_10_90",
                    "half_decay_time",
                ):
                    continue
                values = [e[metric] for e in ordinary_events if np.isfinite(e[metric])]
                row[metric] = float(np.mean(values)) if values else float("nan")
            if cell_type == "Neuronal":
                row["burst_peak_amplitude_dff"] = row["amplitude"]
                row["burst_duration_s"] = row["duration"]
            for metric in (
                "nmda_provoked_auc",
                "nmda_auc_dff_s",
                "nmda_auc_above_baseline",
            ):
                values = [e[metric] for e in nmda_events]
                row[metric] = float(sum(values)) if values else float("nan")
            row["nmda_auc_censored"] = (
                any(e["nmda_auc_censored"] for e in nmda_events)
                if nmda_events
                else float("nan")
            )
            edge_events = [e for e in ordinary_events if e["boundary_censored"]]
            if edge_events:
                peak_times = ", ".join(f"{e['peak_time_s']:g}" for e in edge_events[:5])
                if len(edge_events) > 5:
                    peak_times += ", …"
                event_type = "burst" if cell_type == "Neuronal" else "transient"
                plural = "s" if len(edge_events) > 1 else ""
                verb = "have" if len(edge_events) > 1 else "has"
                warnings.append(
                    f"{roi}/{window.name}: {len(edge_events)} {event_type}{plural} "
                    f"{verb} a bounding valley at a window or valid-data segment edge "
                    f"(peak times: {peak_times} s). Events remain counted in the rate; "
                    "duration and kinetics that require data beyond that edge are blank. "
                    "Inspect the trace and widen the window when additional data are available."
                )
            for event in nmda_events:
                if event["nmda_auc_censored"]:
                    warnings.append(
                        f"{roi}/{window.name}: NMDA response at {event['peak_time_s']:g} s "
                        f"has a partial AUC over {event['left_valley_s']:g}–"
                        f"{event['right_valley_s']:g} s (nmda_auc_censored=true). "
                        "The onset touches a segment edge, or recovery was not observed "
                        "before a data/window boundary or the integration-duration limit."
                    )
            if cell_type == "Neuronal":
                for e in window_events:
                    e["rise_time_10_90"] = e["half_decay_time"] = float("nan")
            events.extend(window_events)
    result = AnalysisResult(
        pd.DataFrame(summaries, columns=SUMMARY_COLUMNS),
        pd.DataFrame(events, columns=EVENT_COLUMNS),
        pd.DataFrame(traces, columns=TRACE_COLUMNS),
        warnings,
    )
    for table in (result.summary, result.events, result.traces):
        table.insert(0, "recording_id", "recording")
    return result


def apply_post_nmda_censoring(result: AnalysisResult) -> AnalysisResult:
    """Return a censored report after all independent windows have been quantified.

    The input tables and every normalized trace remain unchanged. Call
    quantify_windows directly, or disable post_nmda_exclusion, to inspect all
    later events and rates. Censoring is scoped to one recording and ROI.
    """
    summary, events = result.summary.copy(deep=True), result.events.copy(deep=True)
    for key, rows in summary.groupby(["recording_id", "roi"], sort=False):
        recording, roi = cast(tuple[str, str], key)
        roi_events = events[events.recording_id.eq(recording) & events.roi.eq(roi)]
        responses = roi_events[roi_events.nmda_triggered.astype(bool)].sort_values(
            "peak_time_s"
        )
        if responses.empty:
            continue
        first = responses.iloc[0]
        trigger = first.time_window
        for index, row in rows.iterrows():
            in_window = (
                events.recording_id.eq(recording)
                & events.roi.eq(roi)
                & events.time_window.eq(row.time_window)
            )
            if row.time_window == trigger:
                keep = in_window & (
                    events.peak_time_s.lt(first.left_valley_s)
                    | (events.index == first.name)
                )
                events = events.loc[~in_window | keep].copy()
                selected = events.loc[keep.reindex(events.index, fill_value=False)]
                ordinary = selected.loc[~selected.nmda_triggered.astype(bool)]
                traces = result.traces.loc[
                    result.traces.recording_id.eq(recording)
                    & result.traces.roi.eq(roi)
                    & result.traces.time_window.eq(trigger)
                ]
                exposure = sum(
                    max(
                        0.0,
                        min(float(segment.time_s.max()), first.left_valley_s)
                        - float(segment.time_s.min()),
                    )
                    for _, segment in traces.groupby("segment")
                )
                summary.loc[index, "observed_duration_s"] = exposure
                summary.loc[index, "event_count"] = len(selected)
                summary.loc[index, "complete_event_count"] = (
                    ~selected.boundary_censored.astype(bool)
                ).sum()
                summary.loc[index, "burst_event_count"] = len(ordinary)
                summary.loc[index, "burst_frequency_per_min"] = (
                    len(ordinary) * 60 / exposure if exposure > 0 else np.nan
                )
                for metric, alias in (
                    ("amplitude", "burst_peak_amplitude_dff"),
                    ("duration", "burst_duration_s"),
                ):
                    value = ordinary[metric].mean()
                    summary.loc[index, [metric, alias]] = value
                for metric in (
                    "nmda_provoked_auc",
                    "nmda_auc_dff_s",
                    "nmda_auc_above_baseline",
                    "nmda_auc_censored",
                ):
                    summary.loc[index, metric] = first[metric]
            elif row.window_start_s >= first.peak_time_s:
                # Preserve identifying metadata; blank all quantification fields.
                summary.loc[index, SUMMARY_COLUMNS[8:]] = np.nan
                summary.loc[index, "observed_duration_s"] = 0.0
                summary.loc[index, "status"] = "excluded_post_nmda"
                summary.loc[index, "nmda_status"] = "excluded_post_nmda"
                events = events.loc[~in_window].copy()
    return AnalysisResult(
        summary,
        events,
        result.traces.copy(deep=True),
        list(result.warnings),
        dict(result.tiff_recordings),
    )


def analyze(
    data: pd.DataFrame, windows: list[TimeWindow], config: AnalysisConfig | None = None
) -> AnalysisResult:
    """Quantify every window independently, then optionally censor the report."""
    config = config or AnalysisConfig()
    result = quantify_windows(data, windows, config)
    return apply_post_nmda_censoring(result) if config.post_nmda_exclusion else result


def analyze_recordings(
    recordings: dict[str, pd.DataFrame | TiffRecording],
    windows: list[TimeWindow],
    config: AnalysisConfig | None = None,
) -> AnalysisResult:
    """Isolate recordings so identical ROI IDs never share events or cutoffs."""
    if not recordings:
        raise ValueError("Supply at least one recording.")
    results: list[AnalysisResult] = []
    tiff_recordings: dict[str, TiffRecording] = {}
    for name, source in recordings.items():
        tiff = source if isinstance(source, TiffRecording) else None
        try:
            result = analyze(
                source.traces if isinstance(source, TiffRecording) else source,
                windows,
                config,
            )
            if tiff is not None:
                result.summary = result.summary.merge(
                    tiff.roi_metadata, on="roi", how="left", validate="many_to_one"
                )
                tiff_recordings[name] = tiff
        except (ValueError, TypeError) as error:
            raise ValueError(f"{name}: {error}") from error
        for table in (result.summary, result.events, result.traces):
            table["recording_id"] = name
        result.warnings = [f"{name}: {warning}" for warning in result.warnings]
        results.append(result)
    return AnalysisResult(
        *(
            pd.concat([getattr(r, name) for r in results], ignore_index=True)
            for name in ("summary", "events", "traces")
        ),
        [warning for r in results for warning in r.warnings],
        tiff_recordings,
    )
