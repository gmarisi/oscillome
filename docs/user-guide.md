# Oscillome user guide

## TIFF recordings and spatial masks

1. Upload or enter local paths for `.ome.tif`, `.ome.tiff`, `.tif`, `.tiff`, or
   `.btf` stacks (or `.csv` trace tables). Oscillome reads OME-TIFF and standard
   TIFF stacks with arbitrary axis orders (`YX`, `TYX`, `TCYX`, `CTYX`, `TZCYX`,
   `TCZYX`, `ZYX`, `TYXS`). For multi-series OME-TIFFs, select the desired
   series (`--series` in batch mode). For multi-plane Z-stacks, choose a single
   Z plane, max/mean Z projection, or treat Z as Time (`--z-index`,
   `--z-projection`, or `--z-as-t`). For 3+ channel or RGB stacks, select up to
   two source channels to map to `CH1` and `CH2` (`--channels`). For a flat page
   sequence that alternates CH1 and CH2, enable **Pages alternate CH1, CH2**
   (`--interleaved` in batch mode). For a single channel, select the recorded
   channel (`--single-channel CH2` for red in batch mode).
2. Set the time between frames in seconds (auto-populated from OME-TIFF or ImageJ
   metadata when present; otherwise default 1 second). Frame times start at zero.
   CSV and TIFF uploads start with Baseline 0–150 s, NMDA 150–450 s, and
   Washout 450–600 s. The NMDA row starts with exposure checked; uncheck it for
   recordings without known NMDA exposure. Edit or split these windows as needed.
   The uploaded data range is shown separately from this default schedule.
   Window ends remain exclusive under the quantification engine's `[start, end)` convention.
3. In **Stack viewer and ROI editor**, select a channel and use the frame slider,
   mean intensity projection, or max intensity projection. To draw a polygon,
   click its vertices. For freehand, drag around the region. For a circle, drag
   from the center to the edge. Enter a valid ROI label and select **Save ROI**.
   Saved ROIs stay in place as you change views. To redraw a saved ROI, remove it
   first. Routing uses the configured assignment regardless of the viewing channel.
4. You can also upload masks in the recording's pixel coordinates. For a binary TIFF
   mask, use the ROI label as the filename stem, such as `4A.tif`. For an integer label image,
   use zero as background and map every positive label, for example
   `1=4A, 2=1B`. ImageJ ROI files and ZIP sets use the stored ROI name or the
   filename stem. Supported area shapes include rectangles, ovals, polygons,
   freehand areas, and traced areas. Drawn and imported masks can share a recording
   when their labels are unique. Rasterization uses pixel centers.
5. Choose **Off**, **Intensity limits**, or **Percentiles** in the sidebar. Percentile
   limits are calculated separately from finite pixels across each channel's
   entire stack using frame-wise processing with disk-backed scratch storage when needed. Values outside the limits are clamped before projections and
   per-frame ROI means are calculated. Both available channels are exported as
   fluorescence traces. Quantification uses only the assigned channel.

## Trace preview

An interactive panel directly below the time-window editor displays fluorescence
before baseline normalization, including current TIFF pixel clipping. Select recordings and ROIs, drag to zoom,
hover for values, or click a legend entry to hide a trace. The panels use configured channel routing; CH2 is red and CH1 is green. Missing assigned channels
are reported without substituting the other channel. Missing values and large
sampling gaps break the lines.

Gray bands update as the Baseline/NMDA/Washout boundaries are edited. An
incomplete window row does not prevent previewing the available signals. These
preview filters only control what is displayed; all saved and uploaded ROIs remain included
in analysis. The chart toolbar can export the current preview as SVG.
Enable **Show cropped ROI masks and extracted fluorescence** to inspect the mask
outline on the assigned channel's middle frame and download the extracted CSV.

## Routing and NMDA review

In the sidebar, choose a cell type for each channel. A labels default to CH2 and
B labels to CH1, without an upper numeric limit. Use **ROI channel overrides
(JSON)** for explicit assignments, for example `{"CELL-5": "CH2", "5A": "CH1"}`.
Explicit names are case-insensitive and may use letters, digits, underscores,
periods, and hyphens, starting with a letter or digit.

Mark NMDA exposure in the window table only for known treatment windows.
**Exclude activity after the first NMDA response** is enabled by default.
Turn it off and rerun analysis to inspect later events and uncensored rates.
The Data quality table identifies detected responses and excluded windows.
All window traces remain available with either setting. Settings changes
invalidate the displayed results until analysis runs again.

Canvas backgrounds are resized to at most 880 × 600 pixels before transmission.
Drawing coordinates are transformed to the original image coordinates; exported
masks and pixel-coordinate tables retain full image resolution.

## Batch and Python use

See [configuration](configuration.md) for the JSON structure, the complete
schema, and a full default configuration. Batch input accepts a CSV file,
a directory of CSV files, or one TIFF recording with masks and frame timing.
NumPy NPY/NPZ masks are no longer accepted; export a TIFF mask or ImageJ ROI set.

## Downloads

The summary CSV contains one row per recording, ROI, and window. The ZIP adds
event details, all window traces, settings, warnings, metric definitions, and
300 dpi PNG/vector PDF figures. TIFF exports also include extraction metadata,
fluorescence CSVs, cropped mask overlays, and foreground pixel coordinates.
