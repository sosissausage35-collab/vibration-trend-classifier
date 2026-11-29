# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
"Vibration Trend Classification and Onset Estimation"
(`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`).

`main.py` (Python 3.13, standard library only) reads one JSON line per `.in`
file in `MAKEFUN_INPUT_DIR` (default `/input`) with keys `timestamps` and
`values`, and writes one JSON line per matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`) with keys `label` and `onset_time`.

## How it works

1. **Floor peel.** Low "floor" readings from inactive periods are removed
   with an iterative log-space gap split. Guards keep a genuine step/rise
   boundary, a spike's upper cluster, a recurring high regime, and a few
   isolated glitches from being peeled as floor.
2. **Rules A/B.** Fewer than 15 active readings, or an active span under 14
   days, is `insufficient_data`.
3. **Glitch removal.** Isolated sensor glitches (a reading deviating
   strongly from both sides while neither neighbour deviates the same way)
   are dropped for shape analysis only; counts and spans keep them.
4. **Departure scan.** The first sustained upward departure — three
   consecutive readings above a robust local pre-level by more than a
   noise-adaptive margin (2.5x the MAD-based log-noise, clamped to
   0.15–0.35) — is located, walking back over readings above the half
   threshold so a rise whose initial jump only just reaches the full
   threshold is not dated late. The candidate is validated against the
   confirmed-change requirements (≥6 readings spanning ≥10 days before
   onset, ≥7 spanning ≥14 days after) and classified:
   - `spike_recovery` — a multi-reading, multi-day elevation that recovers
     at least halfway (in log) toward the baseline, with no similar
     elevation elsewhere in the series;
   - `sustained_rise` — the level in the first half of the post-onset
     readings is still well below the late level;
   - `step_stable` — otherwise, a lasting plateau.
   A short elevation that returns to baseline, a recurring operating level,
   or a restart transient is skipped and scanning resumes after it.
5. **Rule C.** A clear upward departure with only 2–5 elevated readings at
   the very end (and under 7 days from the pre-departure midpoint) is
   `insufficient_data`, unless it is a return to an earlier high regime or
   a decaying transient. A dedicated tail check also catches two-reading
   tails the three-consecutive scan cannot see.
6. **No qualifying departure** is `no_change`.

The program is deterministic (no randomness, no dict-order or hash-seed
dependence) and runs in ~0.05 s per case.

## Test locally

```sh
# run the 8 public examples through the program
mkdir -p /tmp/vib-in /tmp/vib-out
cp <kit>/examples/input/*.in /tmp/vib-in/
MAKEFUN_INPUT_DIR=/tmp/vib-in MAKEFUN_OUTPUT_DIR=/tmp/vib-out python3 main.py
# compare each /tmp/vib-out/dev-N.out with <kit>/examples/reference/dev-N.out
# (label must match; for a change, onset_time must be within 4 days of the
# reference onset)
```

Public examples: 8/8 pass (labels and onsets within tolerance).
