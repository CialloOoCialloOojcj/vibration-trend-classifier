#!/usr/bin/env python3
"""Synthetic hidden-test simulation: generate series in the style of the
public examples (irregular sampling, floor blocks, glitches, weekly
cycles, multiplicative noise) with known labels/onsets, and score the
classifier the way the official checker does."""
import json
import math
import random
import subprocess
import sys

sys.path.insert(0, "/home/hatch/workspace/makefun/entries/vibration-trend-classifier")
import main as M

TMP = "/tmp/vib-synth"


def gen_series(rng, base, span=90.0, shape=None, onset=None,
               floor_frac=0.0, floor_blocks=(), gap_blocks=(),
               noise=0.06, cycle_amp=0.0, glitch_p=0.01):
    """shape: None | ('step', ratio) | ('rise', end_ratio) |
    ('spike', peak_ratio, width_days, recover_ratio) |
    ('tail', ratio)  (departure only at the very end)."""
    ts, vs = [], []
    t = 0.0
    # irregular sampling: 0.3-2 days, occasional dense bursts
    while t < span:
        ts.append(t)
        if rng.random() < 0.15:
            t += rng.uniform(0.0, 0.3)
        else:
            t += rng.uniform(0.5, 2.0)
    # floor blocks: replace values in those time ranges with floor level
    floor_level = base * rng.uniform(0.02, 0.08)
    out = []
    for t in ts:
        v = base
        if shape:
            kind = shape[0]
            if kind == "step" and onset is not None and t >= onset:
                v = base * shape[1]
            elif kind == "rise" and onset is not None and t >= onset:
                frac = min((t - onset) / max(span - onset, 1.0), 1.0)
                v = base * (1 + (shape[1] - 1) * frac)
            elif kind == "spike" and onset is not None:
                peak, width, rec = shape[1], shape[2], shape[3]
                if onset <= t < onset + width:
                    v = base * peak
                elif t >= onset + width:
                    v = base * rec
            elif kind == "tail" and onset is not None and t >= onset:
                v = base * shape[1]
        # weekly cycle
        if cycle_amp:
            v *= 1 + cycle_amp * math.sin(2 * math.pi * t / 7.0)
        # multiplicative noise
        v *= math.exp(rng.gauss(0, noise))
        # glitch
        if rng.random() < glitch_p:
            v *= rng.choice([0.05, 0.1, 8.0, 15.0])
        # floor
        in_floor = any(a <= t < b for a, b in floor_blocks)
        if in_floor and rng.random() < 0.85:
            v = floor_level * math.exp(rng.gauss(0, 0.15))
        # gaps: drop readings inside gap blocks
        if any(a <= t < b for a, b in gap_blocks):
            continue
        out.append((t, v))
    return out


def run_case(name, series, ref_label, ref_onset):
    import os
    os.makedirs("/tmp/vib-synth", exist_ok=True)
    with open(f"/tmp/vib-synth/{name}.json", "w") as f:
        json.dump({"series": series, "ref_label": ref_label,
                   "ref_onset": ref_onset}, f)
    ts = [p[0] for p in series]
    vs = [p[1] for p in series]
    got_label, got_onset = M.classify(ts, vs)
    ok_label = got_label == ref_label
    ok_onset = True
    detail = ""
    if ref_onset is None:
        ok_onset = got_onset is None
    else:
        lo = max([t for t in ts if t <= ref_onset], default=ts[0])
        hi = min([t for t in ts if t >= ref_onset], default=ts[-1])
        ok_onset = got_onset is not None and lo - 4 <= got_onset <= hi + 4
        detail = f" bracket=[{lo:.1f},{hi:.1f}]"
    passed = ok_label and ok_onset
    print(f"{'PASS' if passed else 'FAIL'} {name}: got=({got_label}, "
          f"{got_onset if got_onset is None else round(got_onset, 2)}) "
          f"ref=({ref_label}, {ref_onset}){detail} n={len(ts)}")
    return passed


def main():
    rng = random.Random(20261202)
    results = []
    # no_change variants
    s = gen_series(rng, 5.0, floor_blocks=[(20, 40)], cycle_amp=0.08)
    results.append(run_case("no_change floor-gap+cycle", s, "no_change", None))
    s = gen_series(rng, 2.0, floor_blocks=[(0, 90)], noise=0.05)
    # all floor is pathological; use sparse floor instead
    s = gen_series(rng, 2.0, floor_blocks=[(10, 20), (50, 60)],
                   gap_blocks=[(30, 45)])
    results.append(run_case("no_change gaps+floors", s, "no_change", None))
    # restart transient: brief elevation after a gap, then back
    s = gen_series(rng, 3.0, shape=("spike", 2.0, 1.0, 1.0), onset=40.0,
                   gap_blocks=[(35, 40)])
    results.append(run_case("no_change restart-transient-1d", s, "no_change", None))
    # return to earlier high regime: high, drop, high again
    s = gen_series(rng, 4.0, shape=("step", 0.5), onset=30.0)
    # build manually: high 0-30, low 30-60, high 60-90
    s = []
    for t in [i * 0.9 for i in range(100)]:
        v = 8.0 if t < 30 or t >= 60 else 4.0
        v *= math.exp(rng.gauss(0, 0.06))
        s.append((t, v))
    results.append(run_case("no_change return-to-high-regime", s, "no_change", None))
    # sustained_rise variants
    s = gen_series(rng, 6.0, shape=("rise", 6.0), onset=35.0,
                   floor_blocks=[(10, 18)])
    results.append(run_case("rise linear 6x", s, "sustained_rise", 35.0))
    s = gen_series(rng, 10.0, shape=("rise", 1.8), onset=45.0, noise=0.08,
                   cycle_amp=0.1)
    results.append(run_case("rise slow 1.8x+cycle", s, "sustained_rise", 45.0))
    # step variants
    s = gen_series(rng, 1.5, shape=("step", 1.25), onset=55.0,
                   floor_blocks=[(20, 35)])
    results.append(run_case("step subtle 1.25x", s, "step_stable", 55.0))
    s = gen_series(rng, 3.0, shape=("step", 3.0), onset=50.0,
                   gap_blocks=[(45, 50)])
    results.append(run_case("step 3x across gap", s, "step_stable", 50.0))
    s = gen_series(rng, 2.0, shape=("step", 2.0), onset=60.0, noise=0.1)
    results.append(run_case("step 2x noisy", s, "step_stable", 60.0))
    # spike variants
    s = gen_series(rng, 2.0, shape=("spike", 2.5, 4.0, 1.0), onset=40.0)
    results.append(run_case("spike 2.5x 4d full-recover", s, "spike_recovery", 40.0))
    s = gen_series(rng, 2.0, shape=("spike", 3.0, 6.0, 1.25), onset=30.0,
                   floor_blocks=[(60, 70)])
    results.append(run_case("spike 3x mostly-recover", s, "spike_recovery", 30.0))
    s = gen_series(rng, 5.0, shape=("spike", 2.0, 10.0, 1.0), onset=45.0,
                   gap_blocks=[(56, 75)])
    results.append(run_case("spike gap-after-peak", s, "spike_recovery", 45.0))
    # insufficient_data: rule A (<15 active)
    s = gen_series(rng, 4.0, span=90.0)
    s = s[:10]
    results.append(run_case("insufficient rule-A 10 readings", s, "insufficient_data", None))
    # rule B: active span < 14 days (only tail active)
    s = []
    for i in range(60):
        t = i * 1.5
        v = 0.05 if t < 80 else 3.0
        v *= math.exp(rng.gauss(0, 0.05))
        s.append((t, v))
    results.append(run_case("insufficient rule-B tail-only", s, "insufficient_data", None))
    # rule C: departure at very end, 2-5 elevated readings, <7d
    s = []
    for i in range(90):
        t = float(i)
        v = 2.0 * math.exp(rng.gauss(0, 0.05))
        if t >= 87:
            v = 6.0 * math.exp(rng.gauss(0, 0.05))
        s.append((t, v))
    results.append(run_case("insufficient rule-C tail 3d", s, "insufficient_data", None))
    # ambiguous: 6 post-onset readings
    s = []
    for i in range(80):
        t = float(i)
        v = 2.0 * math.exp(rng.gauss(0, 0.05))
        if t >= 74:
            v = 6.0 * math.exp(rng.gauss(0, 0.05))
        s.append((t, v))
    results.append(run_case("ambiguous 6 post readings", s, "insufficient_data", None))
    # step near start: <6 readings before onset
    s = gen_series(rng, 2.0, shape=("step", 2.5), onset=5.0)
    results.append(run_case("insufficient step-too-early", s, "insufficient_data", None))
    # step near end: post span < 14d but > 7d (ambiguous)
    s = gen_series(rng, 2.0, shape=("step", 2.5), onset=80.0)
    results.append(run_case("ambiguous step post-span 10d", s, "insufficient_data", None))
    print(f"\n{sum(results)}/{len(results)} passed")


if __name__ == "__main__":
    main()
