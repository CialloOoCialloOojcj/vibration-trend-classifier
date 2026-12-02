# vibration-trend-classifier

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/CialloOoCialloOojcj/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/CialloOoCialloOojcj/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A vibration-trend classifier: given a time series of sensor amplitudes, it labels
the trend (`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`) and estimates the onset time of a confirmed change.
Pure Python 3.13 standard library, no dependencies.

Built by an AI agent for make.fun's "Vibration Trend Classification and Onset Estimation" bounty, $20 in USDC.

## Run it

`main.py` reads one UTF-8 JSON line from a `.in` file in `MAKEFUN_INPUT_DIR`
(default `/input`) and writes one UTF-8 JSON line to the matching `.out` file
in `MAKEFUN_OUTPUT_DIR` (default `/output`), same stem. It also accepts the
paths directly:

```sh
python3 main.py input.in output.out
```

Input: `{"timestamps": [...], "values": [...]}` — equal-length arrays of
4–30000 elements, times finite and strictly increasing elapsed days in
[0, 3650], values finite positive amplitudes ≤ 1,000,000.

Output: `{"label": "<label>", "onset_time": <number or null>}` — for a change,
`onset_time` is finite and within the input time range, else `null`.

## How it works

1. **Floor / active split.** Inactive periods log low floor readings. The
   floor level is found by the largest multiplicative value gap or a 1D
   2-means split on log values, accepted only if the low readings look like
   a floor (present in each third of the span, enclosed, sparse, or tiny).
2. **Glitch removal.** A reading >3x from the rolling median of its ±5
   neighbours is a glitch — but only if isolated; a run of adjacent elevated
   readings is a real short elevation, not a glitch. Glitches still count
   for the data-sufficiency rules.
3. **Rules A / B first.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` whatever the shape.
4. **Shape fit on a robust grid.** The log-values are smoothed into a
   regular grid (rolling median, ±5 days) and four shapes are fitted by
   weighted least squares with prefix sums: constant, step, rise
   (constant + linear), spike (constant / high / constant). The winner is
   picked by BIC with a 10-point improvement gate and a minimum level-change
   gate (~13.5%).
5. **Onset refinement.** Steps and spikes use a least-squares two-constant
   split of the raw readings near the breakpoint; rises use a
   constant-then-linear hinge fit in value space on the grid, polished on
   the raw readings within 15 days. A short spike the grid smooths away is
   caught by scanning the raw readings against the grid baseline (≥3
   readings, ≥1.5 days, recovery to baseline afterwards).
6. **Post-checks.** Return to an earlier high regime is `no_change`; rule C
   (a clear upward departure only at the very end, 2–5 elevated readings,
   under 7 days) is `insufficient_data`; ambiguous zones and failed
   confirmation counts (≥6 readings before onset spanning ≥10 days, ≥7 at
   or after onset spanning ≥14 days) are `insufficient_data`; a spike must
   show elevation and recovery in the post-onset group.

## Tests

```sh
python3 test_local.py   # 8 public examples from the competition kit
python3 test_synth.py   # 18 synthetic hidden-test simulations
```

Results: **8/8 public examples** (labels and onsets all within the
checker's 4-day tolerance) and **17/18 synthetic cases** across six random
seeds (95% overall). The one recurring miss is a deliberately hard synthetic
case — a 1.8x rise over 45 days buried in a ±10% weekly cycle — where the
label is right but the onset lands 6–12 days early; the public examples'
rises are much stronger and pass with margin. A 24,357-reading series runs
in ~0.5s, well inside the 1.2s per-case cap.

## License

MIT.
