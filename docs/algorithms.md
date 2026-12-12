# Quantification methods

## Windows and quantification

Windows have unique names and finite start/end times; they must not overlap.
Adjacent windows are allowed. Samples at either endpoint provide local context;
peaks are assigned using `[start, end)`. No peak search, smoothing, baseline
estimation, or event integration crosses a window or a missing-data gap.

Within each valid segment, a centered rolling baseline is initialized with the
10th percentile, then iteratively reweighted: positive residuals have weight `p = AnalysisConfig.baseline_asymmetry` (default 0.01),
negative residuals weight 1−p. Actual elapsed time determines the rolling window.
The normalized trace is `(F−F0)/F0`. Nonpositive F0 is flagged, not silently clipped.
Tune the baseline window to exceed ordinary transient durations; a rolling
baseline can attenuate very long responses. NMDA classification and integration
therefore use a separate raw-fluorescence path. Within the detected neuronal NMDA
interval, the plotted/normalized trace uses the same local valley baseline so
rolling adaptation does not split the sustained influx into separate maxima.

Neuronal detection uses a per-ROI, per-window noise estimate by default: scaled
MAD of first differences divided by √2. The prominence threshold is the larger
of the 0.005 ΔF/F0 sensitivity floor and five estimated noise standard deviations;
peaks must also exceed the segment lower quartile by five noise standard deviations.
The sidebar exposes the floor, multiplier, and an option to disable adaptation.
Segments with fewer than 20 samples use the fixed floor because the noise
estimate is unreliable. The exported traces include `detection_prominence_dff` and `noise_sigma_dff`.

Channel-specific prominence, refractory interval, and smoothing settings detect
fast neuronal bursts and slower astrocytic transients. Separation is enforced in
seconds even for irregular samples. Neighboring accepted peaks share intervening
valleys; their ordinary event bounds do not overlap.

Reported metrics:

- `amplitude`: mean event excursion above the higher bounding valley, in ΔF/F0.
  `peak_height_dff` in the event table also gives the absolute normalized height.
- `duration`: mean complete valley-to-valley duration, in seconds.
- `rise_time_10_90`: interpolated last upward 10% to 90% crossings before the peak.
- `half_decay_time`: peak to first interpolated downward 50% crossing, in seconds.
- `burst_frequency_per_min`: fast neuronal burst count divided by valid observed
  seconds × 60. The separately classified NMDA response is excluded from burst count.
- `burst_peak_amplitude_dff` and `burst_duration_s`: mean peak excursion and
  complete duration for fast neuronal bursts, excluding the NMDA response.
- `transient_frequency_per_min`: astrocytic transient count / valid seconds × 60.

Kinetics referencing a segment/window edge are conservatively treated as censored.
Incomplete metrics remain blank. Peaks exactly at a window boundary, or without
an interior local maximum, may not be detectable: widen windows around events
when complete kinetics are needed. The final recording endpoint is context, not
an additional ordinary event. An ongoing NMDA response may have its observed
maximum at the final sample; this is exported as a censored response. Rates use the sum of valid segment spans; gaps, segments
with fewer than three samples, and invalid-baseline segments contribute no exposure.

## NMDA response and subsequent-peak exclusion

Mark `nmda_exposed` only for experimentally known exposure windows. The first qualifying
neuronal influx is selected chronologically, **not the final detected peak**.
Defaults are starting values to calibrate against manually annotated recordings:

1. Evaluate every neuronal ROI with assigned-channel data independently in the checked window. Find raw-fluorescence maxima after
   2-second rolling-median smoothing. No peak-prominence gate is used for NMDA,
   because it would reject a large influx that has not decayed. Terminal
   plateaus/rises are also considered as censored candidates.
2. Require at least a 10% rise relative to a pre-rise valley, searching back at
   most 120 seconds. Require at least 60 seconds above the 10%-of-excursion level.
3. Search up to 380 seconds from the left valley for recovery to within 5% of
   excursion above the left baseline, sustained for at least 5 seconds. The
   lowest point in that recovery interval is the right valley. This prevents
   later isolated peaks from extending the integration region.
4. Integrate the whole valley-to-valley response, retaining oscillations inside
   the influx as part of one response. Keep bursts preceding its left valley.
5. Finish quantifying every segment and window, including activity after recovery.
   `quantify_windows(data, windows, config)` does not carry NMDA state between windows.
6. If `post_nmda_exclusion` is true, `analyze` calls
   `apply_post_nmda_censoring` on the completed result. This transformation selects
   the first response per recording/ROI, removes later report events, and sets
   later summary rows to `excluded_post_nmda` with blank metrics. The triggering
   window's denominator ends at the response's left valley (onset). All traces remain
   available. Disable censoring to report every independently quantified window.

Oscillome's primary NMDA metric is preserved:
`nmda_provoked_auc` is the full raw fluorescence integral in fluorescence units × s.
Two explicitly named supplementary values are exported:
`nmda_auc_above_baseline` in fluorescence units × s, and `nmda_auc_dff_s` in ΔF/F0 × s.
The local baseline connects the valleys; when the right valley is higher, the
legacy flat-left-baseline rule is retained. The normalized integral divides the
positive local residual by pre-event fluorescence.

If recovery is not observed before a window/data boundary or the 380-second cap,
AUC covers only the observed interval and `nmda_auc_censored` is true; duration is
blank. A truncated event must still meet the amplitude and sustained-duration
criteria to trigger exclusion. Events split before enough rise or before
60 seconds of sustained elevation cannot reliably trigger this rule; choose an
NMDA window that contains the influx. No integration borrows data from another window.

