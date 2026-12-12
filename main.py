"""Small batch entry point for the same engine used by Streamlit."""

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import analyze_recordings
from config import (
    TIF_SUMMARY_FILENAME,
    AnalysisConfig,
    DetectionSettings,
    PixelClipping,
    TimeWindow,
)
from io_handler import (
    TIFF_SUFFIXES,
    TiffRecording,
    export_calitrix_detector,
    extract_tiff_recording,
    parse_label_map,
    read_csv_recording,
    read_roi_masks,
    read_tiff_stack,
)
from plotting import build_results_zip


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Oscillome windowed calcium quantification"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV file, directory of CSV files, or one TIFF stack",
    )
    parser.add_argument("--output", type=Path, required=True, help="Results directory")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="JSON with config and windows entries",
    )
    parser.add_argument(
        "--masks", type=Path, nargs="+", help="ROI mask files for TIFF input"
    )
    parser.add_argument(
        "--frame-interval",
        type=float,
        help="Seconds between TIFF time points (auto-read from OME-TIFF metadata if omitted)",
    )
    parser.add_argument("--single-channel", choices=("CH1", "CH2"), default="CH1")
    parser.add_argument(
        "--interleaved", action="store_true", help="Flat TIFF pages alternate CH1, CH2"
    )
    parser.add_argument(
        "--series",
        type=int,
        default=0,
        help="0-based image series index for multi-series OME-TIFFs (default: 0)",
    )
    parser.add_argument(
        "--channels",
        default="",
        help="Optional comma-separated 0-based channel indices to select (e.g. '0,1' or '2') for multi-channel/RGB TIFFs",
    )
    z_options = parser.add_mutually_exclusive_group()
    z_options.add_argument(
        "--z-index",
        type=int,
        default=None,
        help="0-based Z plane to extract from a multi-plane Z stack",
    )
    z_options.add_argument(
        "--z-projection",
        choices=("max", "mean"),
        default=None,
        help="Collapse a multi-plane Z stack via max or mean projection",
    )
    z_options.add_argument(
        "--z-as-t",
        action="store_true",
        help="Treat the Z axis as Time (T) for stacks saved as Z-slices",
    )
    parser.add_argument(
        "--pixel-size-um",
        type=float,
        default=None,
        help="Optional pixel size override in µm/px (overrides OME-TIFF PhysicalSizeX)",
    )
    parser.add_argument(
        "--label-map", default="", help="Positive mask labels, e.g. 1=1A,2=1B"
    )
    clipping_options = parser.add_mutually_exclusive_group()
    clipping_options.add_argument(
        "--clip-intensity", nargs=2, type=float, metavar=("MIN", "MAX")
    )
    clipping_options.add_argument(
        "--clip-percentile", nargs=2, type=float, metavar=("LOWER", "UPPER")
    )
    parser.add_argument(
        "--background-roi",
        default=None,
        help="Optional cell-free background ROI name to subtract per channel (e.g. BG).",
    )
    parser.add_argument(
        "--background-mode",
        choices=("median", "per_frame"),
        default=None,
        help="How to subtract the background ROI: window median (default) or per_frame.",
    )
    parser.add_argument(
        "--detector-ceiling",
        type=float,
        default=None,
        help="Native detector ceiling code for per-ROI saturation reporting (auto-read from OME-TIFF SignificantBits if omitted, else 1023; 0 disables).",
    )
    parser.add_argument(
        "--export-calitrix-detector",
        type=Path,
        default=None,
        help="Optional output path to export a Calitrix-compatible detector .npz (masks + raw reference + background_counts).",
    )
    parser.add_argument(
        "--calitrix-channel",
        choices=("CH1", "CH2"),
        default="CH2",
        help="Channel to export in --export-calitrix-detector (default CH2).",
    )
    args = parser.parse_args()
    try:
        settings = json.loads(args.config.read_text())
        if not isinstance(settings, dict) or set(settings) - {"config", "windows"}:
            raise ValueError(
                "Settings must be an object containing only config and windows."
            )
        if not isinstance(settings.get("config", {}), dict) or not isinstance(
            settings.get("windows"), list
        ):
            raise TypeError("config must be an object and windows must be an array.")
        values = dict(settings.get("config", {}))
        unknown = set(values) - {f.name for f in fields(AnalysisConfig)}
        if unknown:
            raise ValueError(f"Unsupported configuration keys: {sorted(unknown)}")
        for name in ("neuronal", "astrocytic"):
            if name in values:
                values[name] = DetectionSettings(**values[name])
        if args.background_roi is not None:
            values["background_roi"] = args.background_roi
        if args.background_mode is not None:
            values["background_mode"] = args.background_mode
        explicit_detector_ceiling = (
            args.detector_ceiling is not None or "detector_ceiling" in values
        )
        if args.detector_ceiling is not None:
            values["detector_ceiling"] = (
                None if args.detector_ceiling == 0 else args.detector_ceiling
            )
        config = AnalysisConfig(**values)
        windows = [TimeWindow(**value) for value in settings["windows"]]
        recordings: dict[str, pd.DataFrame | TiffRecording] = {}
        if not args.input.is_dir() and args.input.suffix.lower() in TIFF_SUFFIXES:
            if not args.masks:
                raise ValueError("TIFF input requires --masks.")
            mask_files = {path.name: path.read_bytes() for path in args.masks}
            if len(mask_files) != len(args.masks):
                raise ValueError("ROI mask filenames must be unique.")
            clipping = PixelClipping()
            if args.clip_intensity is not None:
                clipping = PixelClipping("intensity", *args.clip_intensity)
            elif args.clip_percentile is not None:
                clipping = PixelClipping("percentile", *args.clip_percentile)
            channel_indices: tuple[int, ...] | None = None
            if args.channels.strip():
                try:
                    channel_indices = tuple(
                        int(part.strip())
                        for part in args.channels.split(",")
                        if part.strip()
                    )
                except ValueError as err:
                    raise ValueError(
                        "--channels must be 1 or 2 comma-separated non-negative integers (e.g. '0,1')."
                    ) from err
            layout = "interleaved" if args.interleaved else "auto"
            stack = read_tiff_stack(
                args.input,
                layout,
                series_index=args.series,
                channel_indices=channel_indices,
                z_index=args.z_index,
                z_projection=args.z_projection,
                treat_z_as_t=args.z_as_t,
            )
            frame_interval = args.frame_interval
            if frame_interval is None:
                if (
                    stack.ome_metadata is not None
                    and stack.ome_metadata.frame_interval_s is not None
                ):
                    frame_interval = stack.ome_metadata.frame_interval_s
                else:
                    raise ValueError(
                        "TIFF input requires --frame-interval when OME-TIFF/ImageJ timing metadata is absent."
                    )
            if not explicit_detector_ceiling:
                if (
                    stack.ome_metadata is not None
                    and stack.ome_metadata.detector_ceiling is not None
                ):
                    config = replace(
                        config, detector_ceiling=stack.ome_metadata.detector_ceiling
                    )
                elif stack.pixels.dtype == np.uint8:
                    config = replace(config, detector_ceiling=255.0)
                elif stack.pixels.dtype == np.uint16:
                    config = replace(config, detector_ceiling=65535.0)
            masks = read_roi_masks(
                mask_files,
                stack.pixels.shape[-2:],
                parse_label_map(args.label_map, config),
                config,
            )
            tiff_rec = extract_tiff_recording(
                stack,
                masks,
                frame_interval,
                clipping,
                single_channel=args.single_channel,
                config=config,
                pixel_size_um=args.pixel_size_um,
            )
            recordings[args.input.name] = tiff_rec
            if args.export_calitrix_detector is not None:
                export_calitrix_detector(
                    tiff_rec,
                    channel=args.calitrix_channel,
                    config=config,
                    output_path=args.export_calitrix_detector,
                )
        else:
            if any(
                (
                    args.masks,
                    args.frame_interval is not None,
                    args.single_channel != "CH1",
                    args.interleaved,
                    args.series != 0,
                    bool(args.channels.strip()),
                    args.z_index is not None,
                    args.z_projection is not None,
                    args.z_as_t,
                    args.pixel_size_um is not None,
                    args.label_map,
                    args.clip_intensity,
                    args.clip_percentile,
                )
            ):
                raise ValueError(
                    "TIFF mask, timing, layout, and clipping options require a TIFF input file."
                )
            paths = (
                sorted(args.input.glob("*.csv"))
                if args.input.is_dir()
                else [args.input]
            )
            for path in paths:
                recordings[path.name] = read_csv_recording(path.read_bytes(), config)
        result = analyze_recordings(recordings, windows, config)
        bundle = build_results_zip(result, windows, config)
        args.output.mkdir(parents=True, exist_ok=True)
        result.summary.to_csv(args.output / "windowed_roi_summary.csv", index=False)
        if result.tiff_recordings:
            result.summary.to_csv(args.output / TIF_SUMMARY_FILENAME, index=False)
        (args.output / "oscillome_windowed_results.zip").write_bytes(bundle)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"Oscillome: {error}\n")
    print(f"Wrote {len(result.summary)} ROI/window rows to {args.output}")


if __name__ == "__main__":
    main()
