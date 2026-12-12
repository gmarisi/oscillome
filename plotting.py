"""Publication figures and reproducible ZIP exports with fixed channel colors."""

import json
import re
from dataclasses import asdict
from io import BytesIO, TextIOWrapper
from typing import Any, cast
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from analysis import AnalysisResult
from config import (
    CHANNEL_COLORS,
    TIF_SUMMARY_FILENAME,
    AnalysisConfig,
    Channel,
    TimeWindow,
    roi_assignment,
)
from io_handler import MaskPreview, export_calitrix_detector

STYLE: Any = {
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
}

COMPARISON_METRICS = {
    "frequency": (
        "Burst / transient frequency",
        "Event rate (events/min)",
        "burst_frequency_per_min",
        "transient_frequency_per_min",
    ),
    "duration": (
        "Event duration distribution",
        "Valley-to-valley duration (s)",
        "duration",
        "duration",
    ),
    "amplitude": (
        "Event peak height distribution",
        r"Peak height ($\Delta F/F_0$)",
        "peak_height_dff",
        "peak_height_dff",
    ),
    "rise_time": (
        "Astrocytic rise time",
        "Mean 10–90% rise time (s)",
        None,
        "rise_time_10_90",
    ),
    "half_decay": (
        "Astrocytic half-decay",
        "Mean half-decay time (s)",
        None,
        "half_decay_time",
    ),
    "nmda_auc": (
        "Neuronal NMDA response",
        "Raw valley-to-valley AUC (a.u. × s)",
        "nmda_provoked_auc",
        None,
    ),
}


def _plot_metric_groups(
    ax: Axes, rows: pd.DataFrame, names: list[str], column: str, metric: str, color: str
) -> bool:
    """Plot distributions of individual events or rates summarized across ROIs."""
    groups = []
    for index, name in enumerate(names):
        values = rows.loc[rows.time_window.eq(name), column].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values):
            groups.append((index, values))
    if not groups:
        return False
    positions, values = zip(*groups)
    if metric == "frequency":
        ax.bar(positions, [v.mean() for v in values], color=color, width=0.62)
        for position, group in groups:
            jitter = (
                np.linspace(-0.18, 0.18, len(group)) if len(group) > 1 else np.zeros(1)
            )
            ax.scatter(
                position + jitter,
                group,
                s=16,
                color=color,
                linewidths=0.6,
                edgecolors="white",
                clip_on=False,
                zorder=3,
            )
        return True

    line = {"color": color, "linewidth": 1.1}
    ax.boxplot(
        values,
        positions=positions,
        widths=0.55,
        manage_ticks=False,
        patch_artist=True,
        boxprops={
            "facecolor": matplotlib.colors.to_rgba(color, 0.25),
            "edgecolor": color,
        },
        medianprops=line,
        whiskerprops=line,
        capprops=line,
        flierprops={
            "color": color,
            "marker": "o",
            "markersize": 3,
            "markeredgecolor": color,
            "markerfacecolor": color,
        },
    )
    return True


def plot_trace_preview(
    recordings: dict[str, pd.DataFrame],
    channel: Channel,
    rois: list[str],
    windows: list[TimeWindow],
    config: AnalysisConfig | None = None,
) -> tuple[go.Figure, list[str]]:
    """Preview validated inputs without quantification or changing input data.

    Routing is enforced here as well as in the UI. Missing samples and gaps
    larger than three median sampling intervals break the displayed trace.
    """
    if channel not in CHANNEL_COLORS:
        raise ValueError("Preview channel must be CH1 or CH2.")
    figure = go.Figure()
    warnings: list[str] = []
    limits: list[float] = []
    for name, frame in recordings.items():
        for roi in rois:
            if roi_assignment(roi, config)[1] != channel:
                continue
            selected = frame.loc[frame.roi.eq(roi)].sort_values("time_s")
            if selected.empty:
                continue
            if channel not in selected:
                warnings.append(f"{name} · {roi}: missing assigned {channel}.")
                continue
            t = selected.time_s.to_numpy(dtype=float)
            y = selected[channel].to_numpy(dtype=float)
            if not np.isfinite(y).any():
                warnings.append(f"{name} · {roi}: no finite {channel} data.")
                continue
            limits.extend([float(t[0]), float(t[-1])])
            median_step = float(np.median(np.diff(t))) if len(t) > 1 else np.inf
            x_values: list[float | None] = []
            y_values: list[float | None] = []
            for index, value in enumerate(y):
                if index and t[index] - t[index - 1] > 3 * median_step:
                    x_values.append(None)
                    y_values.append(None)
                x_values.append(float(t[index]))
                y_values.append(float(value) if np.isfinite(value) else None)
            figure.add_trace(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    mode="lines" if len(t) > 1 else "markers",
                    name=f"{name} · {roi}" if len(recordings) > 1 else roi,
                    legendgroup=f"{name}:{roi}",
                    line={"color": CHANNEL_COLORS[channel], "width": 1.5},
                    marker={"color": CHANNEL_COLORS[channel]},
                    connectgaps=False,
                    meta=[name, roi, channel],
                    hovertemplate="%{meta[0]} · %{meta[1]} · %{meta[2]}<br>"
                    "Time: %{x:.3f} s<br>Fluorescence: %{y:.4g}<extra></extra>",
                )
            )
    if limits:
        start, end = min(limits), max(limits)
        for index, window in enumerate(windows):
            left, right = max(start, window.start), min(end, window.end)
            if right <= left:
                continue
            figure.add_vrect(
                x0=left,
                x1=right,
                fillcolor="#808080",
                opacity=0.08 if index % 2 == 0 else 0.17,
                line_width=1,
                line_color="#808080",
                layer="below",
                annotation_text=window.name
                + (" · NMDA" if window.nmda_exposed else ""),
                annotation_position="top left",
            )
        figure.update_xaxes(range=[start, end] if start < end else [start - 1, end + 1])
    else:
        figure.add_annotation(
            text="No selected ROIs with valid assigned-channel data",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
    figure.update_layout(
        template="plotly_white",
        height=430,
        title=f"{(config or AnalysisConfig()).channel_cell_types[channel]} · {channel}",
        xaxis_title="Time (s)",
        yaxis_title="Raw fluorescence (a.u.)",
        margin={"l": 55, "r": 15, "t": 65, "b": 55},
        legend={"orientation": "h", "y": -0.2, "x": 0},
        dragmode="zoom",
        hovermode="closest",
        uirevision=repr((list(recordings), channel, rois)),
    )
    return figure, warnings


def plot_comparison(
    result: AnalysisResult, metric: str, windows: list[TimeWindow]
) -> Figure:
    """Compare named windows in panels separated by assigned cell type."""
    if metric not in COMPARISON_METRICS:
        raise ValueError(f"Unsupported comparison metric: {metric}")
    title, ylabel, neuronal, astrocytic = COMPARISON_METRICS[metric]
    panels = [
        (cell, channel, column)
        for cell, default_channel, column in (
            ("Neuronal", "CH2", neuronal),
            ("Astrocytic", "CH1", astrocytic),
        )
        for channel in (
            result.summary.loc[
                result.summary.assigned_cell_type.eq(cell), "analyzed_channels"
            ]
            .unique()
            .tolist()
            or [default_channel]
        )
        if column is not None
    ]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1,
            len(panels),
            squeeze=False,
            figsize=(max(5 * len(panels), len(windows) * 1.3 * len(panels)), 4.5),
            layout="constrained",
        )
        names = [w.name for w in windows]
        rows = result.summary
        if metric in {"duration", "amplitude"}:
            rows = result.events.loc[~result.events.nmda_triggered.astype(bool)]
        for ax, (cell, channel, column) in zip(axes[0], panels):
            subset = rows[
                rows.assigned_cell_type.eq(cell) & rows.analyzed_channels.eq(channel)
            ]
            color = CHANNEL_COLORS[cast(Channel, channel)]
            has_data = _plot_metric_groups(ax, subset, names, column, metric, color)
            ax.set(
                xticks=np.arange(len(names)),
                xticklabels=names,
                xlim=(-0.6, len(names) - 0.4),
                ylabel=ylabel,
                title=f"{cell} · {channel}",
            )
            ax.yaxis.label.set_color(color)
            ax.title.set_color(color)
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", color="0.9", linewidth=0.6)
            if metric != "amplitude":
                ax.set_ylim(bottom=0)
            if not has_data:
                ax.text(
                    0.5,
                    0.5,
                    "No quantifiable data",
                    transform=ax.transAxes,
                    ha="center",
                )
        fig.suptitle(title)
        if metric == "frequency":
            fig.supxlabel(
                "Bars show mean ROI rates. Points show individual ROI rates.",
                fontsize=9,
            )
        return fig


def plot_roi_windows(
    result: AnalysisResult, recording: str, roi: str, windows: list[TimeWindow]
) -> Figure:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(windows),
            1,
            figsize=(10, 2.8 * len(windows)),
            squeeze=False,
            layout="constrained",
        )
        rows = result.summary[
            (result.summary.recording_id == recording) & (result.summary.roi == roi)
        ]
        cell_type, channel = rows.iloc[0][["assigned_cell_type", "analyzed_channels"]]
        color = CHANNEL_COLORS[cast(Channel, channel)]
        for ax, window in zip(axes[:, 0], windows):
            traces = result.traces[
                (result.traces.recording_id == recording)
                & (result.traces.roi == roi)
                & (result.traces.time_window == window.name)
            ]
            events = result.events[
                (result.events.recording_id == recording)
                & (result.events.roi == roi)
                & (result.events.time_window == window.name)
            ]
            for _, segment in traces.groupby("segment"):
                ax.plot(
                    segment.time_s, segment.dff, color=color, alpha=0.35, linewidth=0.7
                )
                ax.plot(
                    segment.time_s, segment.detection_signal, color=color, linewidth=1.1
                )
            if not events.empty:
                ax.scatter(
                    events.peak_time_s,
                    events.peak_height_dff,
                    color=color,
                    marker="v",
                    s=25,
                    zorder=3,
                )
                for event in events.itertuples(index=False):
                    ax.axvspan(
                        event.left_valley_s,
                        event.right_valley_s,
                        color=color,
                        alpha=0.12 if event.nmda_triggered else 0.07,
                    )
                    if not event.nmda_triggered:
                        continue
                    ax.axvline(
                        event.peak_time_s, color=color, linestyle="--", linewidth=0.8
                    )
                    ax.text(
                        0.99,
                        0.95,
                        "NMDA: subsequent peaks excluded",
                        transform=ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=8,
                        color=color,
                    )
            status = rows.loc[rows.time_window == window.name, "status"].iloc[0]
            ax.set(
                title=f"{window.name} [{window.start:g}, {window.end:g}) s · {status}",
                xlim=(window.start, window.end),
                xlabel="Time (s)",
                ylabel=r"$\Delta F/F_0$",
            )
            if max(map(abs, ax.get_ylim())) < 1e-12:
                # Avoid magnifying floating-point residuals on a flat trace.
                ax.set_ylim(-0.01, 0.01)
            if traces.empty:
                ax.text(
                    0.5,
                    0.5,
                    status.replace("_", " "),
                    transform=ax.transAxes,
                    ha="center",
                )
        fig.suptitle(f"{recording} · ROI {roi} · {cell_type} ({channel})", color=color)
        return fig


def plot_mask_overlay(preview: MaskPreview, recording: str, roi: str) -> Figure:
    """Show the assigned-channel crop and an outline in original pixel coordinates."""
    cell_type, channel = (
        (preview.assigned_cell_type, preview.analyzed_channels)
        if preview.analyzed_channels
        else roi_assignment(roi)
    )
    color = CHANNEL_COLORS[cast(Channel, channel)]
    height, width = preview.mask.shape
    x0, y0 = preview.x0, preview.y0
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
        extent = (x0, x0 + width, y0 + height, y0)
        if preview.image is not None and np.isfinite(preview.image).any():
            image = ax.imshow(
                preview.image, cmap="gray", interpolation="nearest", extent=extent
            )
            fig.colorbar(image, ax=ax, label="Fluorescence (a.u.)", shrink=0.75)
        else:
            ax.set_facecolor("#eeeeee")
            ax.text(
                0.5,
                0.05,
                f"No finite {channel} image data",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
            )
        vertical = np.argwhere(np.diff(np.pad(preview.mask, ((0, 0), (1, 1))), axis=1))
        horizontal = np.argwhere(
            np.diff(np.pad(preview.mask, ((1, 1), (0, 0))), axis=0)
        )
        x_edges = vertical[:, ::-1] + [x0, y0]
        y_edges = horizontal[:, ::-1] + [x0, y0]
        segments = np.concatenate(
            (
                np.stack((x_edges, x_edges + [0, 1]), axis=1),
                np.stack((y_edges, y_edges + [1, 0]), axis=1),
            )
        )
        ax.add_collection(
            LineCollection(
                list(segments), colors=[color], linewidths=1.25, capstyle="projecting"
            )
        )
        ax.set(
            xlim=extent[:2],
            ylim=extent[2:],
            aspect="equal",
            xlabel="Column (px)",
            ylabel="Row (px)",
        )
        ax.set_title(
            f"{recording} · ROI {roi}\n{cell_type} · {channel} · frame {preview.frame_index + 1}",
            color=color,
        )
        return fig


def figure_to_bytes(fig: Figure, format: str = "png") -> bytes:
    if format not in {"png", "pdf", "svg"}:
        raise ValueError("Use PNG, PDF, or SVG.")
    buffer = BytesIO()
    with plt.rc_context(STYLE):
        fig.savefig(buffer, format=format, bbox_inches="tight")
    return buffer.getvalue()


def build_results_zip(
    result: AnalysisResult, windows: list[TimeWindow], config: AnalysisConfig
) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name, frame in [
            ("windowed_roi_summary", result.summary),
            ("windowed_events", result.events),
            ("windowed_traces", result.traces),
        ]:
            archive.writestr(f"{name}.csv", frame.to_csv(index=False))
        if result.tiff_recordings:
            tiff_summary = result.summary[
                result.summary.recording_id.isin(result.tiff_recordings)
            ]
            archive.writestr(TIF_SUMMARY_FILENAME, tiff_summary.to_csv(index=False))
            handoff_entries = []
            for index, (recording, tiff) in enumerate(result.tiff_recordings.items()):
                safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", recording)[:80]
                raw_rel = f"raw_traces/{index:04d}_{safe_name}.csv"
                archive.writestr(raw_rel, tiff.traces.to_csv(index=False))
                detectors: dict[str, str] = {}
                for ch in ("CH2", "CH1"):
                    if ch in tiff.reference_images:
                        try:
                            det_bytes = export_calitrix_detector(
                                tiff, channel=ch, config=config
                            )
                        except ValueError:
                            continue
                        det_rel = f"calitrix_detectors/{index:04d}_{safe_name}_{ch}_detector.npz"
                        archive.writestr(det_rel, det_bytes)
                        detectors[ch] = det_rel
                handoff_entries.append(
                    {
                        "recording_id": recording,
                        "roi_summary": TIF_SUMMARY_FILENAME,
                        "observed_traces": raw_rel,
                        "detectors": detectors,
                    }
                )
            archive.writestr(
                "calitrix_handoff.json",
                json.dumps(
                    {
                        "schema_version": 1,
                        "producer": "Oscillome",
                        "recordings": handoff_entries,
                    },
                    indent=2,
                ),
            )
        archive.writestr(
            "analysis_settings.json",
            json.dumps(
                {"config": asdict(config), "windows": [asdict(w) for w in windows]},
                indent=2,
            ),
        )
        archive.writestr("warnings.txt", "\n".join(result.warnings))
        archive.writestr(
            "metric_definitions.txt",
            "Rates use valid observed seconds. When post-NMDA censoring is applied, "
            "the triggering window’s exposure ends at the NMDA response’s left valley (onset).\n"
            "Neuronal burst rates exclude the separately classified NMDA influx.\n"
            "Neuronal burst peak amplitude and duration also exclude NMDA events.\n"
            "TIFF fluorescence is the per-frame mean of finite ROI pixels after clipping, if enabled.\n"
            "Amplitude: mean event excursion above local valley baseline in dFF units.\n"
            "Peak height chart: event-level dFF at the detected peak. Duration and peak height charts exclude NMDA.\n"
            "Duration: mean complete valley-to-valley event duration (seconds).\n"
            "Mask coordinate CSVs list foreground pixels as zero-based rows and columns in the original TIFF.\n"
            "Rise: 10–90%; half-decay: peak to first 50% downward crossing.\n"
            "nmda_provoked_auc: full raw fluorescence integral (fluorescence units × s).\n"
            "nmda_auc_above_baseline: full positive local-baseline-subtracted raw integral.\n"
            "nmda_auc_dff_s: same positive integral divided by pre-event raw fluorescence.\n"
            "nmda_auc_censored: incomplete AUC at data/window boundary or maximum duration cap.\n"
            "Missing/no-event kinetics are blank; valid no-event rates are zero.\n"
            "Post-NMDA excluded windows are blank, not zero-activity observations.\n",
        )
        metrics = (
            COMPARISON_METRICS
            if result.tiff_recordings
            else ("frequency", "duration", "amplitude")
        )
        for metric in metrics:
            fig = plot_comparison(result, metric, windows)
            try:
                for extension in ("png", "pdf"):
                    archive.writestr(
                        f"figures/windowed_{metric}.{extension}",
                        figure_to_bytes(fig, extension),
                    )
            finally:
                plt.close(fig)
        for index, (recording, roi) in enumerate(
            result.summary[["recording_id", "roi"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        ):
            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", recording)[:80]
            fig = plot_roi_windows(result, recording, roi, windows)
            try:
                for extension in ("png", "pdf"):
                    archive.writestr(
                        f"figures/roi_{index:04d}_{safe_name}_{roi}.{extension}",
                        figure_to_bytes(fig, extension),
                    )
            finally:
                plt.close(fig)
            if recording in result.tiff_recordings:
                fig = plot_mask_overlay(
                    result.tiff_recordings[recording].previews[roi], recording, roi
                )
                try:
                    archive.writestr(
                        f"mask_overlays/{index:04d}_{safe_name}_{roi}.png",
                        figure_to_bytes(fig),
                    )
                finally:
                    plt.close(fig)
                preview = result.tiff_recordings[recording].previews[roi]
                y, x = np.nonzero(preview.mask)
                coordinates = pd.DataFrame(
                    {
                        "recording_id": recording,
                        "roi_id": roi,
                        "row_px": y + preview.y0,
                        "column_px": x + preview.x0,
                    }
                )
                with (
                    archive.open(
                        f"mask_coordinates/{index:04d}_{safe_name}_{roi}.csv", "w"
                    ) as raw,
                    TextIOWrapper(raw, encoding="utf-8", newline="") as stream,
                ):
                    coordinates.to_csv(stream, index=False, chunksize=50_000)
    return buffer.getvalue()
