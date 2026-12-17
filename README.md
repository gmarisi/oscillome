# Oscillome: Image Analysis

<p align="center">
  <img src="docs/images/oscillome-logo.png" alt="Oscillome logo with a neuron and calcium-signal wave" width="720">
</p>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.64898/2026.12.10.773034v1"><img src="https://img.shields.io/badge/bioRxiv-10.64898%2F2026.12.10.773034-b31b1b.svg" alt="bioRxiv Preprint"></a>
</p>

**Oscillome** is a Python suite and Streamlit web application for analyzing
fluorescence dynamics in microscopy recordings. It combines interactive Region
of Interest (ROI) drawing, batch processing, and numerical quantification of
neuronal bursts, astrocytic transients, and treatment-associated NMDA responses
across defined time windows.

The design, algorithms, and validation of Oscillome are described in the
accompanying bioRxiv preprint:
[*Oscillome: A Unified Python Suite for Epoch-Isolated Quantification of Neuronal and Astrocytic Calcium Dynamics During Pharmacological Challenges*](https://www.biorxiv.org/content/10.64898/2026.12.10.773034v1).

The web UI, command-line interface (CLI), and Python API use the same analysis
engine, so channel assignments, detection settings, and metric definitions remain
consistent across workflows.

## Key Capabilities

- **Window-Specific Quantification**: Measures each ROI and time window
  independently. Baseline estimation, peak detection, and event integration stay
  within window boundaries and valid-data segments.
- **Flexible Data Inputs**: Accepts OME-TIFF images (single- or multi-series,
  multi-channel, Z-stacks, BigTIFF), standard TIFF stacks (`TYX`/`TCYX`,
  single-channel, alternating-channel pages, ImageJ stacks, or multi-sample RGB),
  and long-form CSV trace tables.
- **Interactive ROI Tools**: Draws polygons, freehand areas, and circles on stack
  frames or projections. Imports TIFF masks and ImageJ ROI/ZIP sets, preserving
  original-image coordinates.
- **Configurable Channel Routing**: Uses A → CH2/neuronal and B → CH1/astrocytic
  defaults without a numeric ROI cap. Supports custom ROI-to-channel assignments
  and channel-to-cell-type mappings.
- **Reproducible Workflows**: Shares one engine across Streamlit, batch CLI, and
  Python use, with settings and data-quality notes included in exported results.
- **Optional Post-NMDA Censoring**: Applies exclusions after independent window
  quantification. An override exposes later events and rates for inspection.
- **Detailed Results and Figures**: Exports per-window summaries, event kinetics,
  NMDA integrals, traces, and PNG/PDF figures in a downloadable ZIP.
- **Disk-Backed TIFF Processing**: Uses memory maps and frame/block processing
  for stack access, projections, clipping, and trace extraction.

## Installation & Quick Start

### Prerequisites

- **Python 3.11 or higher**, as specified in [pyproject.toml](pyproject.toml).
- A local virtual environment is recommended.
- Sufficient temporary disk space for decoded TIFFs and percentile calculations.
  TIFF temporary-file mapping has been verified on macOS/POSIX.

### Setup

Navigate to the repository and create a virtual environment:

```bash
cd oscillome
python -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

For Windows PowerShell, use:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies and start the web application:

```bash
python -m pip install -r requirements.txt
python -m streamlit run oscillome.py
```

Open the local URL printed by Streamlit. To run the test suite:

```bash
python -m pytest
```

### First Analysis

1. Upload a CSV trace table or TIFF recording.
2. For TIFF input, set **Seconds between frames** (default: **1 second**) and
   draw or import ROI masks. Select the recorded channel for single-channel data.
3. Review channel routing and edit the time-window table for the experiment.
4. Confirm which windows have known NMDA exposure and whether post-NMDA
   exclusion should apply.
5. Select **Analyze selected windows**, inspect the traces and data-quality
   notes, and download the summary or prepare the complete results ZIP.

CSV and TIFF uploads start with these editable window values:

| Window | Start (s) | End (s) | NMDA Exposure Checked |
| --- | ---: | ---: | --- |
| Baseline | 0 | 150 | No |
| NMDA | 150 | 450 | Yes |
| Washout | 450 | 600 | No |

The uploaded data range is shown separately from this default schedule. CSV
inputs retain their supplied timestamps; TIFF timestamps use the frame interval.
Window starts are inclusive and ends are exclusive (`[start, end)`). Uncheck
NMDA exposure for recordings without known exposure, and adjust the boundaries
when the experiment or recording length differs.

### Batch Processing

Analyze a CSV file or a directory of CSV recordings:

```bash
python main.py --input recordings --output results --config examples/config.json
```

Analyze a TIFF stack with a labeled mask image:

```bash
python main.py --input recording.tif --masks labels.tif --label-map '1=5A,2=1B' \
  --frame-interval 1 --clip-percentile 0.1 99.9 --output results \
  --config examples/config.json
```

The [example configuration](examples/config.json) lists every analysis setting
and uses the same default windows as the web UI. Its NMDA window is marked as
exposed; edit the file for the experiment. Batch mode reads windows from the JSON
file rather than the active UI settings. See [batch configuration](docs/configuration.md)
for the JSON structure and TIFF-specific flags.

### Python API

```python
from pathlib import Path

from analysis import analyze_recordings
from config import AnalysisConfig, TimeWindow
from io_handler import read_csv_recording

config = AnalysisConfig()
windows = [
    TimeWindow("Baseline", 0, 150),
    TimeWindow("NMDA", 150, 450, nmda_exposed=True),
    TimeWindow("Washout", 450, 600),
]
data = read_csv_recording(Path("recording.csv").read_bytes(), config)
result = analyze_recordings({"recording.csv": data}, windows, config)
result.summary.to_csv("windowed_roi_summary.csv", index=False)
```

Set `AnalysisConfig(post_nmda_exclusion=False)` to report later activity without
post-NMDA censoring. `analysis.quantify_windows` always returns uncensored window
measurements; `analysis.apply_post_nmda_censoring` creates a separate censored
report while preserving all traces.

## Problem Statement

Drug-application experiments compare activity before, during, and after treatment.
Whole-recording population correlation does not provide per-cell event rates or
kinetics for these intervals. Oscillome measures each ROI within explicit windows,
with channel assignments and missing-data exposure recorded alongside the results.

## Goals & Non-Goals

Oscillome aims to provide independent ROI/window measurements, configurable
biological routing, and reproducible results across CSV and TIFF workflows.
Post-NMDA censoring is a configurable reporting step after quantification.

Automatic segmentation, motion correction, neural-network inference, population
coupling, and inference of experimental exposure from fluorescence are outside scope.

## Inputs & Results

### Supported Inputs

| Input | Requirements |
| --- | --- |
| CSV traces | `ROI ID`, `Time` in seconds, and `CH1`/`CH2` or `Average:CH1`/`Average:CH2`. Canonical `roi` and `time_s` names are also accepted. |
| OME-TIFF & TIFF stacks | Any OME-TIFF or standard TIFF/BigTIFF (`.ome.tif`, `.ome.tiff`, `.tif`, `.tiff`, `.btf`), including multi-series OME-TIFFs, 3+ channel or RGB stacks (with channel selection), multi-plane Z-stacks (single plane, max/mean Z projection, or Z-as-T), single-channel stacks, and alternating-channel page sequences. Timing and bit depth are read from OME-XML or ImageJ metadata when present. |
| Spatial masks | Binary TIFFs named by ROI, labeled TIFFs with a label map, ImageJ ROI/ZIP sets, or areas drawn in the viewer. |

Each ROI uses its assigned channel; missing data never cause a fallback to the
other channel. Conflicting metadata, invalid labels, ambiguous aliases, and
duplicate timestamps are rejected. Nonfinite fluorescence remains missing data.
Channel-specific pixel clipping occurs before TIFF projection and extraction.
The canvas uses a resized background and retains full-resolution ROI coordinates.

### Exported Results

`windowed_roi_summary.csv` contains one row per recording, ROI, and window, with
routing, observed exposure, event rates, amplitudes, kinetics, NMDA integrals,
and data/exclusion status. A valid event-free window has a zero rate; missing or
excluded observations have blank metrics.

The complete results ZIP adds event details, all window traces, settings,
warnings, metric definitions, and 300 dpi PNG/vector PDF figures. TIFF results
also include `tif_windowed_roi_summary.csv`, acquisition and mask metadata,
extracted fluorescence, cropped overlays, and foreground pixel coordinates.

Events whose bounds touch a window or valid-data segment edge remain counted,
but incomplete kinetics are blank. NMDA integrals are marked partial only when
`nmda_auc_censored` is true. See [quantification methods](docs/algorithms.md) for
metric definitions, endpoint handling, and detection rules.

## Architecture

```text
CSV tables ──────────────────┐
TIFF + timing + area masks ──┴─> io_handler: validated/extracted ROI traces
                                      │
                    config: routing, detection settings, named windows
                                      │
                         analysis.quantify_windows
                      independent ROI/window measurements
                                      │
                   optional apply_post_nmda_censoring
                                      │
                       AnalysisResult → plotting → CSV/ZIP/figures
```

| Module | Responsibility |
| --- | --- |
| `config.py` | Validated dataclasses and declarative channel/cell-type routing. |
| `io_handler.py` | Table validation, TIFF mapping, microscopy mask import, clipping, and per-frame ROI means. |
| `analysis.py` | Independent window quantification and optional post-quantification censoring. |
| `plotting.py` | Channel-aware figures and CSV/ZIP serialization using result metadata. |
| `oscillome.py` | Streamlit controls, trace previews, and result-state invalidation. |
| `roi_canvas.py` | Browser drawing and callbacks, with server-side validation of saved ROIs. |
| `main.py` | Batch CLI for the shared analysis engine. |

TIFF paths are mapped directly when possible. Uploads are staged to temporary
storage; compressed stacks decode into temporary memory maps with one decoder
worker. Projections and ROI extraction process frames/blocks. Exact percentile
clipping uses a small histogram for 8/16-bit integers and a disk-backed finite-value
buffer for other types. The UI resource cache retains one decoded recording.

## Alternatives Considered

| Alternative | Trade-off for This Suite |
| --- | --- |
| Whole-recording population correlation | Measures population relationships rather than the required ROI/window event metrics. |
| [AQuA2](https://github.com/yu-lab-vt/AQuA2) | Spatiotemporal event and functional-unit analysis has a different emphasis from Oscillome's predefined ROI/window measurements. |
| [STARDUST](https://github.com/papouinlab/STARDUST) | Closely related astrocyte regional calcium analysis, including baseline/drug comparisons; a comparison on representative cell recordings is planned. |
| CaImAn or Suite2p as the required processing pipeline | Broader imaging workflows introduce additional dependencies and processing stages. Oscillome accepts externally defined ROIs and extracted traces; these packages remain possible upstream tools. |
| airPLS-style global baseline fitting | Introduces a different baseline model and calibration. Oscillome retains its elapsed-time rolling estimator and a separate raw-fluorescence path for sustained NMDA responses. |
| Background worker service | Adds job storage and deployment infrastructure. Execution remains in-process with disk-backed TIFF storage; long analyses occupy the requesting session. |

These choices reflect scope and compatibility requirements; comparative
performance has not been benchmarked.

## Citation

If you use Oscillome in your research, please cite the accompanying bioRxiv preprint:

> Arisi, G. (2026). *Oscillome: A Unified Python Suite for Epoch-Isolated Quantification of Neuronal and Astrocytic Calcium Dynamics During Pharmacological Challenges*. bioRxiv. https://doi.org/10.64898/2026.12.10.773034

```bibtex
@article{arisi2026oscillome,
  author  = {Arisi, Gabriel},
  title   = {Oscillome: A Unified Python Suite for Epoch-Isolated Quantification of Neuronal and Astrocytic Calcium Dynamics During Pharmacological Challenges},
  year    = {2026},
  journal = {bioRxiv},
  doi     = {10.64898/2026.12.10.773034},
  url     = {https://www.biorxiv.org/content/10.64898/2026.12.10.773034v1}
}
```

## Related Work and Citations

AQuA was previously used for astrocyte analysis in the recordings motivating
Oscillome. The questions about those cells called for explicit per-cell
measurements within experimental time windows, which define Oscillome's scope.
AQuA2 and STARDUST provide related approaches to fluorescence analysis:

- **AQuA2:** Mi, X., et al. (2025). [*Fast, accurate, and versatile data analysis
  platform for the quantification of molecular spatiotemporal signals*](https://doi.org/10.1016/j.cell.2025.03.012).
  *Cell*, 188(10), 2794–2809.e21. [Source code](https://github.com/yu-lab-vt/AQuA2).
  AQuA2 detects and quantifies spatiotemporal fluorescence events and consensus
  functional units across cell types, including neurons and astrocytes.
- **STARDUST:** Wu, Y., Dai, Y., Lefton, K. B., Holy, T. E., & Papouin, T. (2024).
  [*STARDUST: A pipeline for the unbiased analysis of astrocyte regional calcium
  dynamics*](https://doi.org/10.1016/j.xpro.2024.103305).
  *STAR Protocols*, 5(3), 103305. [Source code](https://github.com/papouinlab/STARDUST).
  STARDUST extracts regional astrocyte calcium signals and their features,
  including comparisons between baseline and drug epochs.

A comparison of Oscillome with STARDUST on representative cell recordings is
planned; no comparative benchmark has yet been completed.

## Risks & Mitigations

| Risk or Limit | Mitigation |
| --- | --- |
| Large TIFFs exhaust memory or temporary disk | Pixels remain mapped, with frame/block processing for numeric buffers. Compressed decoding requires disk space proportional to decoded pixels; float percentile scratch needs up to 8 bytes per pixel for one channel. |
| Uploads, extracted traces, masks, and figure archives consume memory | The server limits individual uploads to 1 GB and caches one decoded stack. The upload limit is not a total process-memory cap; batch processing avoids browser upload copies. |
| Baseline drift or artifacts trigger false NMDA classification | Confirm known exposure, inspect flagged intervals, adjust settings, or disable post-NMDA exclusion and rerun. |
| Gaps and window edges limit complete event measurements | Split valid segments, report observed exposure, leave incomplete kinetics blank, and flag censored AUC. Choose windows containing the response when complete kinetics are needed. |
| Malformed files or conflicting biological routing | Validate dimensions, TIFF offsets, labels, masks, timestamps, and supplied metadata. Mask import uses TIFF/ImageJ formats without NumPy container deserialization. |
| Temporary-file mapping portability | Uploaded-file mappings use POSIX unlink semantics and are verified on macOS. |

## Documentation

| Resource | Contents |
| --- | --- |
| [User Guide](docs/user-guide.md) | TIFF viewer, ROI drawing, trace previews, routing, and downloads. |
| [Quantification Methods](docs/algorithms.md) | Baseline estimation, event detection, kinetics, NMDA integration, and censoring. |
| [Batch Configuration](docs/configuration.md) | JSON structure, units, validation, and acquisition flags. |
| [Configuration Schema](docs/config.schema.json) | Machine-readable types, defaults, and field constraints. |
| [Complete Configuration Example](examples/config.json) | All analysis settings and example batch windows. |

### Provenance

Oscillome originated from dual-channel calcium imaging workflows on an Olympus FV3000 laser scanning fluorescence microscope and has
been generalized to support standard OME-TIFF images, general TIFF stacks, and
CSV trace tables from any microscope or upstream pipeline.

### Implementation References

- [SciPy peak prominence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_prominences.html)
- [Streamlit data editor](https://docs.streamlit.io/develop/api-reference/data/st.data_editor)
- [Streamlit downloads](https://docs.streamlit.io/develop/api-reference/widgets/st.download_button)
- [tifffile](https://www.cgohlke.com/docs/tifffile/)
- [roifile](https://github.com/cgohlke/roifile)

### Compatibility Notes

The former population-correlation, matched-dual-channel, and coupling APIs are
absent from the windowed engine. Legacy astrocytic A labels require B labels or
an explicit channel override with consistent metadata. NPY/NPZ mask ingestion
has been removed; use TIFF masks or ImageJ ROI/ZIP sets.
