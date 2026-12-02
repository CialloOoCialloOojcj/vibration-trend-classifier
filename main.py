#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun bounty).

Reads one UTF-8 JSON line {"timestamps": [...], "values": [...]} from the
.in file in MAKEFUN_INPUT_DIR (default /input) and writes one UTF-8 JSON
line {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13 standard library only.

Method
------
1. Floor/active split. Inactive periods log very low floor readings while
   the machine is off. The values are split at the largest multiplicative
   gap (ratio > 2.5x); the low side counts as floor only when it is
   interspersed with the operating level over time, is sparse relative to
   it, or is tiny (a couple of glitch readings). This keeps a genuine
   abrupt step (dense low block, then dense high block, no return) from
   being mistaken for floor.
2. Glitches. A reading far (3x) from the rolling median of its neighbours
   is a glitch: dropped from level estimation but kept for the
   data-sufficiency counts and timestamps (rules A/B/C say so).
3. Rules A/B. Fewer than 15 active readings, or an active span under
   14 days, means insufficient_data, regardless of shape.
4. Shape fit. Active log-values are binned in time (median per bin,
   lightly smoothed) and four shapes are fitted by weighted least
   squares: constant, step (two constants), constant-then-rising
   (constant + linear), spike (constant, high, constant). The best is
   picked by BIC and must clear a level-change gate.
5. Onset refinement. The binned breakpoint is refined on the raw active
   readings around it (best split by median difference for steps/spikes;
   best constant+linear split for rises).
6. Rules C / confirmation. A departure only at the very end with 2-5
   elevated readings inside 7 days, an ambiguous post-onset group
   (6 readings, or a 7-14 day span), or a change that fails the
   confirmed-change counts (6+ before onset spanning 10+ days, 7+ at or
   after onset spanning 14+ days) is insufficient_data. A spike must
   show elevation and recovery in the post-onset group. A brief
   restart transient and a return to an earlier high regime do not
   count as changes.
"""

import json
import math
import os
import sys

LOG10 = math.log10
# A level change must clear this (log10 units): ~13.5%.
MIN_CHANGE = 0.055
# Recovery: end level within this of the start level (log10): ~35%.
# A spike "recovers fully or mostly"; the generator's post-spike
# baseline can sit ~25-30% above the pre-spike one.
RECOVERY_TOL = 0.13
# A reading 3x away from its neighbours' median is a glitch.
GLITCH_LOG = LOG10(3.0)
# Floor split needs a value gap of at least this ratio.
FLOOR_GAP = LOG10(2.5)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _accept_floor(ts, low_pos, high_pos):
    """Decide whether a low value cluster is really inactive floor.

    Guards against mistaking a genuine abrupt step (dense low block,
    then dense high block, no return) or a spike's baseline for floor.
    Accept when any of these holds:
    (a) both levels appear in each third of the time span (alternating
        operating levels, e.g. floor readings interleaved with active
        ones all along);
    (b) the low readings form an enclosed gap (active readings on both
        sides of them);
    (c) the low readings are sparse in time next to the high ones
        (machine off at the start, then on);
    (d) the low cluster is tiny (a couple of glitch readings).
    """
    n = len(ts)
    t_first, t_last = ts[0], ts[-1]
    span = max(t_last - t_first, 1e-9)
    third = span / 3.0
    low_set = set(low_pos)
    # (a) both levels in each third.
    ok_a = True
    for s in range(3):
        lo_t = t_first + s * third
        hi_t = t_first + (s + 1) * third
        n_low = sum(1 for i in low_pos if lo_t <= ts[i] < hi_t or
                    (s == 2 and ts[i] == t_last))
        n_high = sum(1 for i in high_pos if lo_t <= ts[i] < hi_t or
                     (s == 2 and ts[i] == t_last))
        if n_low < 2 or n_high < 2:
            ok_a = False
            break
    if ok_a:
        return True
    # (b) enclosed gap.
    if low_pos and high_pos:
        first_low = min(ts[i] for i in low_pos)
        last_low = max(ts[i] for i in low_pos)
        before = sum(1 for i in high_pos if ts[i] < first_low)
        after = sum(1 for i in high_pos if ts[i] > last_low)
        if before >= 3 and after >= 3:
            return True
    # (c) sparse low block.
    if low_pos and high_pos:
        low_span = max(ts[i] for i in low_pos) - min(ts[i] for i in low_pos)
        high_span = max(ts[i] for i in high_pos) - min(ts[i] for i in high_pos)
        low_den = len(low_pos) / max(low_span, 1e-9)
        high_den = len(high_pos) / max(high_span, 1e-9)
        if low_den < 0.5 * high_den:
            return True
    # (d) tiny.
    if len(low_pos) <= max(2, int(0.05 * n)):
        return True
    return False


def _two_means_split(values):
    """1D 2-means on log10 values. Returns (low_idx, high_idx) or None."""
    ys = [LOG10(v) if v > 0 else LOG10(1e-12) for v in values]
    lo, hi = min(ys), max(ys)
    if hi - lo < 1e-12:
        return None
    c0, c1 = lo, hi
    for _ in range(60):
        g0 = [i for i, y in enumerate(ys) if abs(y - c0) <= abs(y - c1)]
        g1 = [i for i, y in enumerate(ys) if abs(y - c0) > abs(y - c1)]
        if not g0 or not g1:
            return None
        n0 = sum(ys[i] for i in g0) / len(g0)
        n1 = sum(ys[i] for i in g1) / len(g1)
        if abs(n0 - c0) < 1e-12 and abs(n1 - c1) < 1e-12:
            c0, c1 = n0, n1
            break
        c0, c1 = n0, n1
    if c0 > c1:
        c0, c1, g0, g1 = c1, c0, g1, g0
    # The low cluster must be tight and well separated from the high one.
    low_vals = [values[i] for i in g0]
    spread = max(low_vals) / min(low_vals) if min(low_vals) > 0 else 1e9
    ratio = 10.0 ** (c1 - c0)
    if spread > 3.0 or ratio < 3.0:
        return None
    if len(g0) < 2 or len(g1) < max(3, int(0.15 * len(values))):
        return None
    return g0, g1


def decide_floor(ts, values):
    """Return a boolean floor mask for the readings."""
    n = len(values)
    floor = [False] * n
    if n < 4:
        return floor
    # Candidate 1: the largest multiplicative gap in sorted values.
    order = sorted(range(n), key=lambda i: values[i])
    sv = [values[i] for i in order]
    best = None
    for k in range(1, n):
        if sv[k - 1] <= 0 or sv[k] <= 0:
            continue
        gap = LOG10(sv[k]) - LOG10(sv[k - 1])
        if gap < FLOOR_GAP:
            continue
        lo_n, hi_n = k, n - k
        if lo_n < 2 or hi_n < max(3, int(0.15 * n)):
            continue
        if lo_n > int(0.60 * n):
            continue
        if best is None or gap > best[0]:
            best = (gap, k)
    if best is not None:
        cut = best[1]
        low_pos, high_pos = order[:cut], order[cut:]
        if _accept_floor(ts, low_pos, high_pos):
            for i in low_pos:
                floor[i] = True
            return floor
    # Candidate 2: 2-means on log values (catches fuzzy floor splits
    # where no single large gap exists, e.g. floor ~0.07 vs level ~0.28).
    split = _two_means_split(values)
    if split is not None:
        low_pos, high_pos = split
        if _accept_floor(ts, low_pos, high_pos):
            for i in low_pos:
                floor[i] = True
    return floor


def glitch_mask(ts, ys):
    """True where a reading is an isolated glitch (log scale).

    A glitch must be isolated: if an immediately adjacent reading
    deviates in the same direction by more than 0.3 log from the
    same neighbourhood median, the readings form a run (a real
    short elevation, e.g. a 3-reading tail), not a glitch.
    """
    n = len(ys)
    glitch = [False] * n
    if n < 7:
        return glitch
    for i in range(n):
        lo = max(0, i - 5)
        hi = min(n, i + 6)
        neigh = [ys[j] for j in range(lo, hi) if j != i]
        med = median(neigh)
        d = ys[i] - med
        if abs(d) > GLITCH_LOG:
            run = False
            for j in (i - 1, i + 1):
                if 0 <= j < n and (ys[j] - med) * d > 0 and \
                        abs(ys[j] - med) > 0.3:
                    run = True
                    break
            if not run:
                glitch[i] = True
    return glitch


def grid_series(ts, ys, spacing):
    """Robust level series: median of log-values in a +-3.5 day window,
    evaluated on a regular time grid.

    The rolling median kills brief restart transients, isolated
    glitches that survived, and daily/weekly cycles, so the shape fit
    sees the baseline, not the noise.
    """
    import bisect
    n = len(ts)
    if n == 0:
        return [], []
    t0, t1 = ts[0], ts[-1]
    half = 5.0
    grid_t, grid_y = [], []
    t = t0
    while t <= t1 + 1e-9:
        lo = bisect.bisect_left(ts, t - half)
        hi = bisect.bisect_right(ts, t + half)
        if hi - lo < 5:
            # Too few readings in the window: take the 5 nearest.
            c = bisect.bisect_left(ts, t)
            lo = max(0, c - 2)
            hi = min(n, c + 3)
        grid_t.append(t)
        grid_y.append(median(ys[lo:hi]))
        t += spacing
    return grid_t, grid_y


class Prefix:
    """Prefix sums for weighted constant/linear least squares."""

    def __init__(self, t, y, w):
        self.n = len(t)
        self.sw = [0.0]
        self.st = [0.0]
        self.stt = [0.0]
        self.sy = [0.0]
        self.sty = [0.0]
        self.syy = [0.0]
        for ti, yi, wi in zip(t, y, w):
            self.sw.append(self.sw[-1] + wi)
            self.st.append(self.st[-1] + wi * ti)
            self.stt.append(self.stt[-1] + wi * ti * ti)
            self.sy.append(self.sy[-1] + wi * yi)
            self.sty.append(self.sty[-1] + wi * ti * yi)
            self.syy.append(self.syy[-1] + wi * yi * yi)

    def _s(self, arr, a, b):
        return arr[b] - arr[a]

    def const_sse(self, a, b):
        w = self._s(self.sw, a, b)
        if w <= 0:
            return 0.0
        y = self._s(self.sy, a, b)
        y2 = self._s(self.syy, a, b)
        sse = y2 - y * y / w
        return sse if sse > 0 else 0.0

    def const_mean(self, a, b):
        w = self._s(self.sw, a, b)
        if w <= 0:
            return 0.0
        return self._s(self.sy, a, b) / w

    def lin_sse(self, a, b):
        w = self._s(self.sw, a, b)
        if w <= 0:
            return 0.0
        st = self._s(self.st, a, b)
        stt = self._s(self.stt, a, b)
        sy = self._s(self.sy, a, b)
        sty = self._s(self.sty, a, b)
        syy = self._s(self.syy, a, b)
        den = w * stt - st * st
        if abs(den) < 1e-12:
            return self.const_sse(a, b), 0.0, sy / w
        slope = (w * sty - st * sy) / den
        intercept = (sy - slope * st) / w
        sse = syy - intercept * sy - slope * sty
        return (sse if sse > 0 else 0.0), slope, intercept


def bic(sse, m, p):
    if m <= 0:
        return float("inf")
    sse = max(sse, 1e-12)
    return m * math.log(sse / m) + p * math.log(m)


def fit_models(tb, sb, wb):
    """Fit constant / step / rise / spike on binned log-values.

    Returns a dict with the winning model and its parameters.
    """
    m = len(tb)
    pre = Prefix(tb, sb, wb)
    total_sse = pre.const_sse(0, m)
    best = {"model": "constant", "bic": bic(total_sse, m, 1),
            "sse": total_sse, "level": pre.const_mean(0, m)}
    if m < 6:
        return best
    # Step: two constants. (Kept separately: the spike fallback below
    # reuses the best plain step fit, which is more reliable than the
    # spike fit's breakpoints when the middle segment is not elevated.)
    step_fit = None
    for k in range(3, m - 2):
        sse = pre.const_sse(0, k) + pre.const_sse(k, m)
        b = bic(sse, m, 3)
        if step_fit is None or b < step_fit["bic"]:
            step_fit = {"bic": b, "sse": sse, "k": k,
                        "before": pre.const_mean(0, k),
                        "after": pre.const_mean(k, m)}
        if b < best["bic"]:
            best = {"model": "step", "bic": b, "sse": sse, "k": k,
                    "before": pre.const_mean(0, k),
                    "after": pre.const_mean(k, m)}
    best["step_fit"] = step_fit
    # Rise: constant, then linear.
    for k in range(3, m - 2):
        sse1 = pre.const_sse(0, k)
        sse2, slope, _ = pre.lin_sse(k, m)
        sse = sse1 + sse2
        b = bic(sse, m, 4)
        if b < best["bic"]:
            best = {"model": "rise", "bic": b, "sse": sse, "k": k,
                    "before": pre.const_mean(0, k),
                    "slope": slope,
                    "post_start": tb[k], "post_end": tb[-1],
                    "step_fit": best.get("step_fit")}
    # Spike: constant, high constant, constant.
    for k1 in range(2, m - 3):
        for k2 in range(k1 + 2, m - 1):
            sse = (pre.const_sse(0, k1) + pre.const_sse(k1, k2)
                   + pre.const_sse(k2, m))
            b = bic(sse, m, 5)
            if b < best["bic"]:
                best = {"model": "spike", "bic": b, "sse": sse,
                        "k1": k1, "k2": k2,
                        "before": pre.const_mean(0, k1),
                        "mid": pre.const_mean(k1, k2),
                        "after": pre.const_mean(k2, m),
                        "step_fit": best.get("step_fit")}
    return best


def refine_step(ts, ys, tau, window):
    """Best two-constant least-squares split of raw readings near tau.

    For a subtle step (e.g. +20%) the median-difference split can
    wander inside a slow pre-step creep; the least-squares split
    lands where the level actually shifts.
    """
    idx = [i for i, t in enumerate(ts) if tau - window <= t <= tau + window]
    if len(idx) < 6:
        return tau
    tt = [ts[i] for i in idx]
    yy = [ys[i] for i in idx]
    pre = Prefix(tt, yy, [1.0] * len(idx))
    best = None
    for s in range(3, len(idx) - 2):
        sse = pre.const_sse(0, s) + pre.const_sse(s, len(idx))
        if best is None or sse < best[0]:
            best = (sse, s)
    if best is None:
        return tau
    s = best[1]
    return 0.5 * (tt[s - 1] + tt[s])


def refine_rise(ts, ys, tb, sb, tau, window, base_log=None):
    """Onset of a rise: the kink of a constant-then-linear (hinge)
    fit in value space.

    In value space (not log space) a steady climb has a steady
    slope, so the flat baseline and the climb meet at the true
    onset; in log space a long rise looks almost straight and the
    kink slides early. Search the kink on the grid series (whose
    rolling median averages out cycles and noise), then polish it
    on the raw readings within 15 days: the grid's rolling median
    smears the kink by a couple of days, and the raw readings
    pin it back.
    """
    vals = [10.0 ** y for y in sb]
    m = len(tb)
    if m < 16:
        return tau
    pre = Prefix(tb, vals, [1.0] * m)
    best = None
    for j in range(8, m - 7):
        sse = pre.const_sse(0, j) + pre.lin_sse(j, m)[0]
        if best is None or sse < best[0]:
            best = (sse, j)
    if best is None:
        return tau
    onset0 = tb[best[1]]
    raw_vals = [10.0 ** y for y in ys]
    idx = [i for i, t in enumerate(ts) if onset0 - 15.0 <= t <= onset0 + 15.0]
    if len(idx) >= 10:
        tt = [ts[i] for i in idx]
        vv = [raw_vals[i] for i in idx]
        pre2 = Prefix(tt, vv, [1.0] * len(idx))
        best2 = None
        for s in range(4, len(idx) - 3):
            sse = pre2.const_sse(0, s) + pre2.lin_sse(s, len(idx))[0]
            if best2 is None or sse < best2[0]:
                best2 = (sse, s)
        if best2 is not None:
            s = best2[1]
            return 0.5 * (tt[s - 1] + tt[s])
    return onset0


def find_short_spike(clean_t, clean_y, tb, sb):
    """A short spike the grid's rolling median smooths away.

    A 3-4 day elevation is a minority inside the grid's +/-5 day
    window, so the median never shows it and the model fit calls
    the series flat (or a step). Scan the raw clean readings
    against the grid baseline instead: >=3 consecutive readings
    each >= 0.11 log above the grid at their times, spanning
    >= 1.5 days (a 4-day spike with ~daily sampling only leaves
    3 readings about 1.5-2 days apart), median elevation
    >= 0.15 log, and the level returning near the pre-run
    baseline within 14 days after the run (so steps and rises,
    which never come back, cannot trigger it). Returns the first
    reading's time, or None.
    """
    import bisect
    m = len(tb)
    n = len(clean_t)
    if m < 10 or n < 10:
        return None
    elev = []
    for t, y in zip(clean_t, clean_y):
        j = bisect.bisect_left(tb, t)
        if j <= 0:
            g = sb[0]
        elif j >= m:
            g = sb[-1]
        else:
            g = sb[j] if abs(tb[j] - t) <= abs(tb[j - 1] - t) \
                else sb[j - 1]
        elev.append(y - g)
    i = 0
    while i < n:
        if elev[i] >= 0.11:
            j = i
            while j + 1 < n and elev[j + 1] >= 0.11:
                j += 1
            if j - i + 1 >= 3 and clean_t[j] - clean_t[i] >= 1.5:
                run = list(range(i, j + 1))
                if median([elev[k] for k in run]) >= 0.15:
                    before = [clean_y[k] for k in range(i)
                              if clean_t[k] >= clean_t[i] - 14.0]
                    after = [clean_y[k] for k in range(j + 1, n)
                             if clean_t[k] <= clean_t[j] + 14.0]
                    if len(before) >= 2 and len(after) >= 2:
                        base = median(before)
                        if abs(median(after) - base) <= RECOVERY_TOL:
                            return clean_t[i]
            i = j + 1
        else:
            i += 1
    return None


def rule_c_tail(act_t, act_y, gl):
    """Rule C hiding behind a no-change fit: a clear upward
    departure only at the very end, with 2-5 elevated readings,
    means the series is too short after the departure to judge.
    The model fit misses it (3 of 90 readings cannot move the
    BIC), so check the tail directly: the last 2-5 non-glitch
    readings all elevated >= MIN_CHANGE above the level before
    them, and last active time minus the midpoint of (last
    pre-departure reading, first elevated tail reading) < 7 days.
    """
    idx = [i for i in range(len(act_t)) if not gl[i]]
    if len(idx) < 7:
        return False
    # Baseline from the readings before the last 10.
    pre = [act_y[i] for i in idx[:-10]] if len(idx) > 10 else \
        [act_y[i] for i in idx[:len(idx) // 2]]
    if len(pre) < 3:
        return False
    base = median(pre)
    # Longest suffix of elevated non-glitch readings.
    k = 0
    for i in reversed(idx):
        if act_y[i] > base + MIN_CHANGE:
            k += 1
        else:
            break
    if not 2 <= k <= 5:
        return False
    first_elev = idx[-k]
    first_elev_t = act_t[first_elev]
    pre_before = [t for t in act_t if t < first_elev_t]
    last_pre_t = pre_before[-1] if pre_before else first_elev_t
    mid = 0.5 * (last_pre_t + first_elev_t)
    return act_t[-1] - mid < 7.0


def classify(ts, vs):
    """Return (label, onset_time or None)."""
    n = len(ts)
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    if n < 4:
        return "insufficient_data", None
    floor = decide_floor(ts, vs)
    act_t = [t for t, f in zip(ts, floor) if not f]
    act_v = [v for v, f in zip(vs, floor) if not f]
    # Rules A and B use active readings (glitches during active periods
    # count, so glitches are not removed here).
    if len(act_t) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None
    act_y = [LOG10(v) if v > 0 else LOG10(1e-12) for v in act_v]
    gl = glitch_mask(act_t, act_y)
    clean_t = [t for t, g in zip(act_t, gl) if not g]
    clean_y = [y for y, g in zip(act_y, gl) if not g]
    if len(clean_t) < 15:
        return "insufficient_data", None
    span = clean_t[-1] - clean_t[0]
    spacing = max(0.75, span / 160.0)
    tb, sb = grid_series(clean_t, clean_y, spacing)
    if len(tb) < 6:
        return "no_change", None
    wb = [1.0] * len(tb)
    fit = fit_models(tb, sb, wb)
    base_bic = bic(fit["sse"] if fit["model"] == "constant" else
                   Prefix(tb, sb, wb).const_sse(0, len(tb)),
                   len(tb), 1)
    window = max(7.0, 0.10 * span)
    label = None
    onset = None
    # A short spike the grid smooths away is checked first: it can
    # hide behind a flat fit or masquerade as a step. The scan
    # requires recovery to baseline, so steps and rises cannot
    # trigger it.
    sp = find_short_spike(clean_t, clean_y, tb, sb)
    if sp is not None:
        label, onset = "spike_recovery", sp
    elif fit["model"] == "constant" or fit["bic"] > base_bic - 10:
        if rule_c_tail(act_t, act_y, gl):
            return "insufficient_data", None
        return "no_change", None
    elif fit["model"] == "step":
        change = fit["after"] - fit["before"]
        if change < MIN_CHANGE:
            return "no_change", None
        # Return to an earlier high regime is not a new change: the
        # early level was already as high as the post level.
        early = median(clean_y[:max(3, len(clean_y) // 5)])
        if early - fit["before"] > MIN_CHANGE and \
                abs(early - fit["after"]) < 0.05:
            return "no_change", None
        onset = refine_step(clean_t, clean_y, tb[fit["k"]], window)
        label = "step_stable"
    elif fit["model"] == "rise":
        post_span = fit["post_end"] - fit["post_start"]
        rise_total = fit["slope"] * post_span
        if rise_total < MIN_CHANGE:
            # A flat post segment is a step, not a rise -- but only
            # if the plain step fit really shows a change; a tiny
            # wiggle the grid's smoothness inflated must stay
            # no_change. Except at the very tail: if there are too
            # few readings after the suspected kink to tell, the
            # tail is unjudgeable (rule C territory).
            sf = fit.get("step_fit")
            if sf is not None and \
                    sf["after"] - sf["before"] >= MIN_CHANGE:
                onset = refine_step(clean_t, clean_y, tb[sf["k"]],
                                    window)
                label = "step_stable"
            else:
                # The suspected kink is the rise fit's k, not the
                # step fit's (which can sit at the tail when it is
                # only fitting a wiggle).
                onset = refine_step(clean_t, clean_y, tb[fit["k"]],
                                    window)
                n_post = sum(1 for t in act_t if t >= onset)
                span_post = act_t[-1] - onset
                if n_post < 7 or span_post < 14.0:
                    return "insufficient_data", None
                return "no_change", None
        else:
            onset = refine_rise(clean_t, clean_y, tb, sb,
                                tb[fit["k"]], window,
                                base_log=fit["before"])
            label = "sustained_rise"
    elif fit["model"] == "spike":
        elev = fit["mid"] - max(fit["before"], fit["after"])
        if elev < MIN_CHANGE:
            # The middle segment is not above both ends, so this is no
            # spike. It can still be a step: use the best plain step
            # fit, which is more reliable than the spike fit's
            # breakpoints when the middle segment is just pre-step
            # creep (the real jump is then at the step fit's k, not
            # at the spike fit's k1).
            sf = fit.get("step_fit")
            if sf is not None and sf["after"] - sf["before"] >= MIN_CHANGE:
                onset = refine_step(clean_t, clean_y, tb[sf["k"]], window)
                label = "step_stable"
            elif fit["after"] - fit["mid"] >= MIN_CHANGE:
                onset = refine_step(clean_t, clean_y, tb[fit["k2"]],
                                    window)
                label = "step_stable"
            else:
                return "no_change", None
        elif abs(fit["after"] - fit["before"]) > RECOVERY_TOL:
            # No recovery: treat as a step at the start of the elevation.
            onset = refine_step(clean_t, clean_y, tb[fit["k1"]], window)
            label = "step_stable"
        else:
            onset = refine_step(clean_t, clean_y, tb[fit["k1"]], window)
            label = "spike_recovery"
    if label is None:
        if rule_c_tail(act_t, act_y, gl):
            return "insufficient_data", None
        return "no_change", None
    onset = min(max(onset, ts[0]), ts[-1])
    # A return to an earlier high regime is not a new change: if the
    # early level was already as high as the post-step level while the
    # level just before onset was clearly lower, the series merely
    # went back to where it was (applies to any step path, including
    # the spike fallback above). Only when onset is well into the
    # series, so the early window is cleanly pre-step.
    if label == "step_stable" and onset > ts[0] + 0.3 * span:
        pre_level = median([y for t, y in zip(clean_t, clean_y)
                            if onset - 25.0 <= t < onset])
        post_level = median([y for t, y in zip(clean_t, clean_y)
                             if onset <= t < onset + 25.0])
        early_level = median([y for t, y in zip(clean_t, clean_y)
                              if t < ts[0] + 0.2 * span])
        if early_level - pre_level > MIN_CHANGE and \
                abs(early_level - post_level) < 0.05:
            return "no_change", None
    # --- Rule C / confirmation, on active readings (glitches count). ---
    base_level = median([y for t, y in zip(act_t, act_y) if t < onset])
    if base_level == 0.0 and act_y:
        base_level = median(act_y[: max(3, len(act_y) // 5)])
    post_idx = [i for i, t in enumerate(act_t) if t >= onset]
    pre_idx = [i for i, t in enumerate(act_t) if t < onset]
    n_post = len(post_idx)
    n_pre = len(pre_idx)
    span_post = act_t[-1] - onset if post_idx else 0.0
    span_pre = (act_t[pre_idx[-1]] - act_t[0]) if pre_idx else 0.0
    # Elevated tail readings (non-glitch) for rule C.
    elev_idx = [i for i in post_idx
                if not gl[i] and act_y[i] > base_level + MIN_CHANGE]
    if 2 <= len(elev_idx) <= 5:
        first_elev_t = act_t[elev_idx[0]]
        pre_before = [t for t in act_t if t < first_elev_t]
        last_pre_t = pre_before[-1] if pre_before else first_elev_t
        mid = 0.5 * (last_pre_t + first_elev_t)
        if act_t[-1] - mid < 7.0:
            return "insufficient_data", None
    # Ambiguous zone between C and confirmation.
    if n_post == 6 or (7.0 <= span_post < 14.0):
        return "insufficient_data", None
    # Confirmed-change counts.
    if n_pre < 6 or span_pre < 10.0 or n_post < 7 or span_post < 14.0:
        return "insufficient_data", None
    if label == "spike_recovery":
        # Elevation and recovery must both show in the post-onset group.
        peak_t = act_t[elev_idx[len(elev_idx) // 2]] if elev_idx else None
        rec = [i for i in post_idx
               if not gl[i] and act_y[i] < base_level + RECOVERY_TOL]
        if len(elev_idx) < 2 or len(rec) < 2:
            return "insufficient_data", None
        # A brief restart transient (under 1.5 days of elevation) is
        # not a spike.
        if elev_idx:
            elev_span = act_t[elev_idx[-1]] - act_t[elev_idx[0]]
            if elev_span < 1.5:
                return "no_change", None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            return
        in_path = os.path.join(in_dir, names[0])
        stem = names[0][:-3]
        out_path = os.path.join(out_dir, stem + ".out")
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    ts = [float(t) for t in data["timestamps"]]
    vs = [float(v) for v in data["values"]]
    label, onset = classify(ts, vs)
    out = {"label": label,
           "onset_time": (None if onset is None else round(float(onset), 4))}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
