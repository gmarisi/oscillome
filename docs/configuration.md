# Batch configuration

Settings serialize directly with `dataclasses.asdict(AnalysisConfig())` and
`dataclasses.asdict(TimeWindow(...))`. The root object has optional `config`
(defaults apply when omitted) and required `windows`. Unknown keys are rejected.

A [complete default example](../examples/config.json) lists every setting.
The [JSON Schema](config.schema.json) describes types, defaults, and individual
field bounds. Runtime validation additionally requires unique window names,
nonoverlapping intervals, `end > start`, and
`nmda_max_duration_s > nmda_min_duration_s`. All numeric values must be finite.
`roi_channels` keys normalize to uppercase; normalized duplicates are rejected.

```json
{
  "config": {
    "channel_cell_types": {"CH1": "Astrocytic", "CH2": "Neuronal"},
    "roi_channels": {"CELL-5": "CH2"},
    "post_nmda_exclusion": false,
    "baseline_window_s": 120.0,
    "baseline_asymmetry": 0.01,
    "neuronal": {"min_prominence": 0.005, "min_distance_s": 0.5, "smoothing_s": 0.0}
  },
  "windows": [
    {"name": "Baseline", "start": 0, "end": 150, "nmda_exposed": false},
    {"name": "NMDA", "start": 150, "end": 450, "nmda_exposed": true},
    {"name": "Washout", "start": 450, "end": 600, "nmda_exposed": false}
  ]
}
```

`channel_cell_types` maps physical channels to biological detection settings;
`roi_channels` assigns explicit ROI identifiers to channels. Unlisted A/B labels
retain CH2/CH1 routing. Missing assigned data never fall back to another channel.
Nested detection objects require all three fields when supplied; other config
fields can be omitted. Time values and detection distances are in seconds;
prominence and fractional-rise thresholds are dimensionless.

The root `config` object does not contain TIFF acquisition settings. Supply those
using `--frame-interval`, `--single-channel`, `--interleaved`, `--series`,
`--channels`, `--z-index` / `--z-projection` / `--z-as-t`, `--pixel-size-um`,
`--masks`, `--label-map`, and the mutually exclusive clipping flags. Clipping
occurs before trace extraction; the extracted fluorescence uses the same routing
as CSV input.
