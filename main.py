"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input) with
keys "timestamps" and "values", and writes one JSON line per matching .out
file in MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and
"onset_time".

Method (standard library only, deterministic):
  1. Peel low "floor" readings (inactive periods) with an iterative
     log-space gap split, guarded so a genuine step/rise boundary or a
     spike's upper cluster is never peeled as floor.
  2. Apply rules A/B (fewer than 15 active readings, or active span
     under 14 days) -> insufficient_data.
  3. Drop isolated sensor glitches (a reading that deviates strongly from
     both sides while neither neighbour deviates the same way) for the
     shape analysis only; counts and spans keep them.
  4. Scan for the first sustained upward departure (three consecutive
     readings above a robust local pre-level by more than a noise-adaptive
     margin), then validate it against the confirmed-change requirements
     and classify it as sustained_rise / step_stable / spike_recovery,
     or apply rule C for a tail-only departure, or skip it when it is a
     restart transient / cycle peak.
  5. No qualifying departure -> no_change.
"""

import json
import math
import os
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

MIN_ACTIVE = 15
MIN_ACTIVE_SPAN = 14.0
MIN_PRE_COUNT = 6
MIN_PRE_SPAN = 10.0
MIN_POST_COUNT = 7
MIN_POST_SPAN = 14.0
GAP_FLOOR = math.log(1.5)      # smallest log gap treated as a floor split
GLITCH_FACTOR = 3.0            # deviation factor that marks a glitch


def _med(xs):
    return median(xs)


def _is_flat(ts, vs):
    """True when a cluster shows no strong upward trend: the median of its
    last quarter is at most 1.5x the median of its first quarter."""
    n = len(vs)
    if n < 8:
        return True
    q = max(2, n // 4)
    first = _med(vs[:q])
    last = _med(vs[-q:])
    return first > 0 and last <= 1.5 * first


def _has_sustained_return(s_t, s_v, k, base, margin):
    """True when the level returns to the pre-departure baseline for a
    sustained stretch after the departure: a run of at least 4 readings
    spanning at least 3 days, all within the margin of the baseline.
    A lasting step or rise never does this; a recurring operating level
    does (even a short return before a later real change counts: the
    first departure is the recurring level, not the change).
    (Floor readings sit far below the baseline, so an unpeeled
    floor stretch does not count as a return.)
    """
    lo = base / math.exp(margin)
    hi = base * math.exp(margin)
    n = len(s_v)
    i = k
    while i < n:
        if not (lo <= s_v[i] <= hi):
            i += 1
            continue
        j = i
        while j < n and lo <= s_v[j] <= hi:
            j += 1
        if j - i >= 4 and s_t[j - 1] - s_t[i] >= 3.0:
            return True
        i = j
    return False


# ---------------------------------------------------------------- floor peel

def peel_floor(t, v):
    """Indices of readings that are not low inactive ("floor") readings.

    Repeatedly split the values at their largest log-space gap.  A split is
    a floor split when the low cluster is substantially interleaved in time
    with the high cluster; when the high cluster spans under 14 days and
    the gap is floor-like (at least 4x); or when the split is clean in time
    but the gap is very large (at least 6x) and the high cluster is flat
    (a long floor stretch before the active level, not a step or a rise).
    A clean temporal split with a smaller gap is a step/rise boundary, not
    a floor, so the next largest gap is tried instead.  A small upper
    cluster that is a short burst strictly inside the lower cluster's time
    range is an elevation (a spike), not a floor boundary.
    """
    idx = list(range(len(t)))
    for _ in range(8):
        if len(idx) < 4:
            break
        vals = sorted(v[i] for i in idx)
        cands = []
        for k in range(len(vals) - 1):
            a, b = vals[k], vals[k + 1]
            if b <= a:
                continue
            if k + 1 >= 2 and len(vals) - k - 1 >= 2:
                cands.append((math.log(b / a), a, b))
        cands.sort(key=lambda c: -c[0])
        peeled = False
        for gap, a, b in cands:
            if gap < GAP_FLOOR:
                break
            low = [i for i in idx if v[i] <= a]
            high = [i for i in idx if v[i] >= b]
            if len(low) < 2 or len(high) < 2:
                continue
            # a tiny high cluster separated by a modest gap is outliers
            # (a few isolated glitches), not a level: peeling it would
            # remove the baseline itself
            if (len(high) < max(3, int(0.1 * len(idx)))
                    and gap < math.log(5.0)):
                continue
            # the low cluster is the baseline itself (not a floor) when it
            # is the clear majority and only modestly below the high
            # cluster (under 3x): a recurring high regime bracketing the
            # baseline must not be peeled, but a genuine floor (whose gap
            # to the active level is wider) must be
            if len(low) > 0.6 * len(idx) and gap < math.log(3.0):
                continue
            t_low = [t[i] for i in low]
            t_high = [t[i] for i in high]
            # substantial interleaving: many of one cluster inside the
            # other's time range, in either direction (a single stray
            # reading does not count).  A floor stretch early in the series
            # has few active readings before it, so either direction alone
            # is enough; a clean temporal split has neither.  The range
            # edges use the third-smallest / third-largest time, so one or
            # two isolated glitch readings cannot fake an interleaving.
            t_high_s = sorted(t_high)
            t_low_s = sorted(t_low)
            first_high = t_high_s[min(2, len(t_high_s) - 1)]
            last_low = t_low_s[-min(3, len(t_low_s))]
            n_low_after = sum(1 for x in t_low if x > first_high)
            n_high_before = sum(1 for x in t_high if x < last_low)
            interleaved = (n_low_after >= max(2, int(0.1 * len(low)))
                           or n_high_before >= max(2, int(0.1 * len(high))))
            high_span = max(t_high) - min(t_high)
            low_span = max(t_low) - min(t_low)
            high_inside = min(t_low) < min(t_high) and max(t_high) < max(t_low)
            small_minority = len(high) <= max(5, int(0.3 * len(idx)))
            # a short burst strictly inside the lower cluster's range is an
            # elevation (a spike), not a floor boundary
            concentrated = high_span < 0.25 * low_span if low_span > 0 else False
            if high_inside and small_minority and concentrated:
                continue  # an elevation, not a floor boundary
            if interleaved:
                idx = high
                peeled = True
                break
            if high_span < MIN_ACTIVE_SPAN and gap >= math.log(4.0):
                idx = high
                peeled = True
                break
            if gap >= math.log(6.0) and _is_flat(
                    [t[i] for i in high], [v[i] for i in high]):
                idx = high
                peeled = True
                break
            # clean temporal split: a step/rise boundary, try the next gap
        if not peeled:
            break
    return idx


# ---------------------------------------------------------------- glitches

def remove_glitches(v):
    """Indices to keep for shape analysis (isolated glitches dropped).

    A reading is a glitch when it deviates from its local baseline by more
    than GLITCH_FACTOR in either direction while neither adjacent reading
    deviates the same way, so multi-reading events (steps, ramps, spikes,
    transients) are never removed.
    """
    n = len(v)
    keep = []
    for i in range(n):
        neigh = []
        if i - 2 >= 0:
            neigh.extend(v[i - 2:i])
        elif i - 1 >= 0:
            neigh.append(v[i - 1])
        if i + 2 < n:
            neigh.extend(v[i + 1:i + 3])
        elif i + 1 < n:
            neigh.append(v[i + 1])
        if len(neigh) < 2:
            keep.append(i)
            continue
        base = _med(neigh)
        if base <= 0:
            keep.append(i)
            continue
        up = v[i] > GLITCH_FACTOR * base
        down = v[i] < base / GLITCH_FACTOR
        if not (up or down):
            keep.append(i)
            continue
        # same-direction deviation in an adjacent reading?
        same = False
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                if up and v[j] > GLITCH_FACTOR * base:
                    same = True
                if down and v[j] < base / GLITCH_FACTOR:
                    same = True
        if not same:
            continue  # isolated glitch
        keep.append(i)
    return keep


# ---------------------------------------------------------------- noise scale

def residual_sigma(v):
    """Robust log-scale noise (1.4826 * MAD of residuals to a rolling median)."""
    n = len(v)
    if n < 7:
        return 0.05
    lv = [math.log(x) for x in v]
    res = []
    for i in range(n):
        lo = i - 3 if i - 3 > 0 else 0
        hi = i + 4 if i + 4 < n else n
        res.append(abs(lv[i] - _med(lv[lo:hi])))
    return 1.4826 * _med(res)


# ---------------------------------------------------------------- classifier

def _run_end(s_v, k, half_level, thr):
    """First index at/after k where the level has returned to baseline.

    The run ends at the first reading at/below the half threshold that is
    followed by another reading at/below the full threshold (a genuine
    return), or at the last reading of the series.  A single noisy dip
    followed by another elevated reading does not end the run, but a dip
    followed by a baseline reading does -- even when a new elevation
    starts soon after (a recurring level ending, then a step).
    """
    n = len(s_v)
    m = k
    while m < n:
        if s_v[m] <= half_level:
            if m + 1 >= n or s_v[m + 1] <= thr:
                break
        m += 1
    return m


def _rolling_median_peak(s_v, k, w=5):
    """Largest centred rolling-median level at/after index k."""
    n = len(s_v)
    peak = 0.0
    half = w // 2
    for i in range(k, n):
        lo = i - half if i - half > 0 else 0
        hi = i + half + 1 if i + half + 1 < n else n
        m = _med(s_v[lo:hi])
        if m > peak:
            peak = m
    return peak


def _earlier_high_return(s_t, s_v, upto, tail_level, base, margin):
    """True when a sustained earlier high run matches the tail level."""
    n = upto
    if n < 7:
        return False
    thr = base * math.exp(margin)
    i = 0
    while i < n:
        if s_v[i] <= thr:
            i += 1
            continue
        j = i
        while j < n and s_v[j] > thr:
            j += 1
        if j - i >= 4 and s_t[j - 1] - s_t[i] >= 3.0:
            level = _med(s_v[i:j])
            if abs(math.log(level / tail_level)) < margin:
                return True
        i = j
    return False


def _tail_rule_c(s_t, s_v, margin):
    """True when the last 2-5 readings are a clear upward departure at the
    very end of the series (Rule C).  The departure scan needs three
    consecutive elevated readings, so a two-reading tail is invisible to
    it; this check catches it directly.  The elevation must be clear
    (at least 1.5x the median of all readings before the tail, so a cycle
    peak does not count), the time from the midpoint before the tail to
    the last reading must be under 7 days, and the tail must not be a
    return to an earlier high regime or a decaying transient.
    """
    n = len(s_t)
    if n < 15:
        return False
    for k in range(5, 1, -1):
        if k >= n:
            continue
        # the baseline is the median of all readings before the tail (a
        # short pre-tail window can sit in a high operating run and push
        # the threshold above a genuine 2x tail)
        pre = s_v[:n - k]
        if len(pre) < 6:
            continue
        base = _med(pre)
        if base <= 0:
            continue
        thr = base * math.exp(max(margin, 0.4))
        if not all(x > thr for x in s_v[n - k:]):
            continue
        t_first = s_t[n - k]
        t_pre = s_t[n - k - 1]
        t_last = s_t[-1]
        if t_last - (t_pre + t_first) / 2.0 >= 7.0:
            continue
        tail_level = _med(s_v[n - k:])
        if _earlier_high_return(s_t, s_v, n - k, tail_level, base, margin):
            return False
        if math.log(s_v[-1] / base) < 0.5 * math.log(tail_level / base):
            continue  # a decaying transient, not a departure
        return True
    return False


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    order = sorted(range(n), key=lambda i: t[i])
    t = [t[i] for i in order]
    v = [v[i] for i in order]

    act = peel_floor(t, v)
    ta = [t[i] for i in act]
    va = [v[i] for i in act]
    if len(ta) < MIN_ACTIVE:
        return "insufficient_data", None
    if ta[-1] - ta[0] < MIN_ACTIVE_SPAN:
        return "insufficient_data", None

    keep = remove_glitches(va)
    s_t = [ta[i] for i in keep]
    s_v = [va[i] for i in keep]
    if len(s_t) < 7:
        s_t, s_v = ta, va
    sn = len(s_v)

    sigma = residual_sigma(s_v)
    margin = min(0.35, max(0.15, 2.5 * sigma))
    exp_m = math.exp(margin)

    j = MIN_PRE_COUNT
    while j <= sn - 3:
        pre = s_v[j - 20:j] if j - 20 > 0 else s_v[:j]
        if len(pre) < MIN_PRE_COUNT:
            j += 1
            continue
        base = _med(pre)
        thr = base * exp_m
        if s_v[j] > thr and s_v[j + 1] > thr and s_v[j + 2] > thr:
            # walk back over readings still above the half threshold: a
            # rise whose initial jump only just reaches the full threshold
            # is detected a few readings late, and the jump readings sit
            # above the half threshold; a single low reading stops the walk
            k = j
            half_thr = base * math.exp(margin / 2.0)
            while k - 1 >= MIN_PRE_COUNT and s_v[k - 1] > half_thr:
                k -= 1
            onset = 0.5 * (s_t[k - 1] + s_t[k])
            base_k = _med(s_v[k - 20:k] if k - 20 > 0 else s_v[:k])
            if base_k <= 0:
                base_k = base
            decision, resume = _evaluate(
                t, v, ta, va, s_t, s_v, k, onset, base_k,
                margin, sigma)
            if decision is not None:
                return decision
            j = resume if resume is not None and resume > j else j + 1
            continue
        j += 1
    if _tail_rule_c(s_t, s_v, margin):
        return "insufficient_data", None
    return "no_change", None


def _similar_run_elsewhere(s_t, s_v, k, run_end, base, spike_max, margin):
    """True when another similar elevation exists elsewhere in the series.

    A spike is a single event; a recurring elevation of similar size is a
    cycle or a recurring operating level, not a spike.  A run only counts
    when it spans at least a day (a dense cluster at one timestamp is not
    an elevation) and reaches at least 70% of the spike's own peak.
    """
    thr = base * math.exp(margin)
    n = len(s_v)
    i = 0
    while i < n:
        if s_v[i] <= thr or k <= i < run_end:
            i += 1
            continue
        j = i
        while j < n and s_v[j] > thr and not (k <= j < run_end):
            j += 1
        if j - i >= 3 and s_t[j - 1] - s_t[i] >= 1.0:
            run_peak = max(s_v[i:j])
            if run_peak >= 0.7 * spike_max:
                return True
        i = j
    return False


def _evaluate(t, v, ta, va, s_t, s_v, k, onset, base, margin, sigma):
    """Evaluate one candidate departure.

    Returns (decision, resume_index): decision is (label, onset) or None to
    keep scanning, resume_index is where the scan should continue.
    """
    sn = len(s_v)
    exp_m = math.exp(margin)
    exp_half = math.exp(margin / 2.0)
    thr = base * exp_m
    half_level = base * exp_half

    # active readings (glitches included) strictly before / at-or-after onset
    pre_a = [i for i in range(len(ta)) if ta[i] < onset]
    post_a = [i for i in range(len(ta)) if ta[i] >= onset]
    pre_count = len(pre_a)
    post_count = len(post_a)
    pre_span = (ta[pre_a[-1]] - ta[pre_a[0]]) if pre_count >= 2 else 0.0
    post_span = (ta[post_a[-1]] - ta[post_a[0]]) if post_count >= 2 else 0.0

    run_end = _run_end(s_v, k, half_level, thr)
    elevated = [i for i in range(k, run_end) if s_v[i] > thr]
    elev_count = len(elevated)
    run_span = (s_t[run_end - 1] - s_t[k]) if run_end > k else 0.0
    peak = _rolling_median_peak(s_v, k)
    if peak > 0 and elev_count:
        peak = max(peak, _med([s_v[i] for i in elevated]))

    confirmed = (pre_count >= MIN_PRE_COUNT and pre_span >= MIN_PRE_SPAN
                 and post_count >= MIN_POST_COUNT and post_span >= MIN_POST_SPAN)

    if confirmed:
        # a short elevation that returns to baseline is a recurring level
        # or a transient, not a lasting change (the spike test below needs
        # >=6 elevated readings; a shorter elevation is not a spike)
        if elev_count < 6 and run_end < sn:
            return None, max(run_end, k + 1)
        # late level: median of the last quarter of readings
        tail_n = max(7, sn // 4)
        late = _med(s_v[-tail_n:])
        # a spike has recovered at least halfway (in log) from its peak
        if (peak > base * exp_m and elev_count >= 6 and run_span >= 1.0
                and late > 0 and base > 0
                and math.log(late / base) <= 0.5 * math.log(peak / base)):
            spike_max = max(s_v[k:run_end]) if run_end > k else peak
            if _similar_run_elsewhere(s_t, s_v, k, run_end, base, spike_max,
                                      margin):
                return None, max(run_end, k + 1)  # a recurring level, not a spike
            return ("spike_recovery", onset), None
        # a lasting change never returns to the pre-departure baseline for
        # a sustained stretch; a recurring operating level does
        if _has_sustained_return(s_t, s_v, k, base, margin):
            return None, max(run_end, k + 1)
        # still rising through the end?  Compare the level in the first
        # half of the post-onset readings with the late level: a step sits
        # at its plateau in both, a rise climbs from one to the other.
        # (An OLS slope over the last quarter alone is too weak for a slow
        # rise whose final multiplier is small.)
        post_n = sn - k
        half_n = max(1, post_n // 2)
        early_post = _med(s_v[k:k + half_n])
        if (early_post > 0 and late > 0
                and math.log(late / early_post) > max(0.15, 2.5 * sigma)):
            return ("sustained_rise", onset), None
        return ("step_stable", onset), None

    # ---- not a confirmed change -------------------------------------------
    # an elevation that returns to baseline is a temporary effect (a restart
    # transient, a cycle peak, a recurring level): skip it and keep looking
    recovered = run_end < sn
    last_elev = s_v[elevated[-1]] if elevated else base
    decayed = (elev_count >= 2 and peak > base * exp_m
               and math.log(last_elev / base) < 0.5 * math.log(peak / base))
    if recovered or (decayed and elev_count <= 6):
        return None, max(run_end, k + 1)

    # ---- rule C: a clear upward departure only at the very end -----------
    tail_elev = [i for i in range(sn)
                 if s_t[i] >= onset and s_v[i] > thr]
    cnt = len(tail_elev)
    if 2 <= cnt <= 5:
        t_first = s_t[tail_elev[0]]
        before = [x for x in ta if x < t_first]
        if before:
            t_pre = before[-1]
            t_last = ta[-1]
            if t_last - (t_pre + t_first) / 2.0 < 7.0:
                tail_level = _med([s_v[i] for i in tail_elev])
                if _earlier_high_return(s_t, s_v, k, tail_level, base, margin):
                    return None, sn  # a return to an earlier high regime
                return ("insufficient_data", None), None
    if cnt < 2:
        return None, max(run_end, k + 1)
    # an unconfirmed change that is neither a transient nor rule C
    return ("insufficient_data", None), None


# ---------------------------------------------------------------- entry point

def _read_case(path):
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    try:
        return json.loads(text)
    except ValueError:
        for line in text.splitlines():
            line = line.strip()
            if line:
                return json.loads(line)
        raise


def _classify_case(data):
    ts = data["timestamps"]
    vs = data["values"]
    pairs = [(float(a), float(b)) for a, b in zip(ts, vs)
             if math.isfinite(a) and math.isfinite(b) and b > 0]
    if len(pairs) < 4:
        return "insufficient_data", None
    tt = [p[0] for p in pairs]
    vv = [p[1] for p in pairs]
    try:
        label, onset = classify(tt, vv)
    except Exception:
        label, onset = "no_change", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = tt[len(tt) // 2]
        onset = min(max(onset, tt[0]), tt[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            data = _read_case(os.path.join(in_dir, name))
            label, onset = _classify_case(data)
        except Exception:
            label, onset = "no_change", None
        out = json.dumps({"label": label, "onset_time": onset},
                         separators=(",", ":")) + "\n"
        with open(os.path.join(out_dir, stem + ".out"),
                  "w", encoding="utf-8") as fh:
            fh.write(out)


if __name__ == "__main__":
    main()
