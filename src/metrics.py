"""
metrics.py -- the "scoring rules" for tempo and beat tracking.

Two quick music concepts you need:

* TEMPO is how fast a song is, in BEATS PER MINUTE (BPM).  A "beat" is the
  pulse you would tap your foot to.  120 BPM = 2 foot-taps every second.

* OCTAVE ERROR: an algorithm may lock onto a pulse that is exactly twice as
  fast (e.g. tapping on every half-beat) or half as fast (tapping every other
  beat).  Both feel "musically related" to the real tempo, but a plain
  accuracy check calls them wrong.  Music researchers call this an
  "octave error" because doubling/halving a frequency is an octave in pitch.

Tempo scores (Gouyon et al., 2006):
    Accuracy 1 -> estimate is within 4 % of the true BPM.
    Accuracy 2 -> same, but ALSO accepts 2x, 0.5x, 3x and 1/3x of the true BPM.

Beat score:
    F-measure with a 70 ms window.  Think of it as a search-engine style score:
      precision = of the beats I predicted, how many hit a real beat?
      recall    = of the real beats, how many did I find?
      F-measure = a single number that balances both (1.0 = perfect).
"""
import numpy as np
import mir_eval

from config import TEMPO_TOLERANCE, BEAT_TOLERANCE_S

# The multiples of the true tempo that Accuracy 2 forgives.
# 1 = exactly right, 2 = double speed, 0.5 = half speed, 3 = triple, 1/3 = a third.
OCTAVE_FACTORS = (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0)


def _within_tolerance(estimate_bpm, target_bpm, tol=TEMPO_TOLERANCE):
    """True if `estimate_bpm` is within `tol` (a fraction, 0.04 = 4 %) of `target_bpm`.

    We measure the gap relative to the target, so being 4 BPM off matters
    much more at 60 BPM than at 180 BPM.
    """
    return abs(estimate_bpm - target_bpm) <= tol * target_bpm


def accuracy1(estimate_bpm, true_bpm, tol=TEMPO_TOLERANCE):
    """Accuracy 1: is the estimate within 4 % of the true tempo?

    Inputs : estimate_bpm, true_bpm -- single numbers in BPM.
    Output : True / False.
    """
    if not (np.isfinite(estimate_bpm) and np.isfinite(true_bpm)) or true_bpm <= 0:
        return False  # an algorithm that returned nothing (NaN) is simply "wrong"
    return _within_tolerance(estimate_bpm, true_bpm, tol)


def accuracy2(estimate_bpm, true_bpm, tol=TEMPO_TOLERANCE):
    """Accuracy 2: like Accuracy 1, but 2x, 0.5x, 3x and 1/3x also count as correct.

    Why? Humans disagree about which pulse is "the" beat, so a 2x or 0.5x answer
    is often a perfectly reasonable musical reading of the same song.
    """
    if not (np.isfinite(estimate_bpm) and np.isfinite(true_bpm)) or true_bpm <= 0:
        return False
    return any(_within_tolerance(estimate_bpm, true_bpm * f, tol) for f in OCTAVE_FACTORS)


def classify_tempo_error(estimate_bpm, true_bpm, tol=TEMPO_TOLERANCE):
    """Put an estimate into exactly ONE bucket, used for the octave-error analysis.

    Buckets (checked in this order):
        'correct' : within 4 % of the true tempo        (Accuracy 1 passes)
        'double'  : within 4 % of 2x  the true tempo
        'half'    : within 4 % of 0.5x the true tempo
        'triple'  : within 4 % of 3x  the true tempo
        'third'   : within 4 % of 1/3 the true tempo
        'other'   : none of the above (a "real" miss)
        'invalid' : no usable estimate (NaN, zero, ...)

    Note: 'correct' + 'double' + 'half' + 'triple' + 'third' = Accuracy 2.
    """
    if not (np.isfinite(estimate_bpm) and np.isfinite(true_bpm)) or true_bpm <= 0 or estimate_bpm <= 0:
        return "invalid"
    named_factors = (("correct", 1.0), ("double", 2.0), ("half", 0.5),
                     ("triple", 3.0), ("third", 1.0 / 3.0))
    for name, factor in named_factors:
        if _within_tolerance(estimate_bpm, true_bpm * factor, tol):
            return name
    return "other"


def beat_f_measure(reference_beats, estimated_beats, tolerance_s=BEAT_TOLERANCE_S,
                   skip_first_seconds=0.0):
    """F-measure for beat tracking using a +/- `tolerance_s` (default 70 ms) window.

    Inputs
        reference_beats  : 1-D array of TRUE beat times in seconds (from the labels).
        estimated_beats  : 1-D array of PREDICTED beat times in seconds.
        tolerance_s      : how close (in seconds) counts as a hit.
        skip_first_seconds: optionally ignore beats before this time. MIREX-style
            evaluations skip the first 5 s; the design spec doesn't mention this, so
            the default is 0 (use everything).   TODO: confirm with instructor.
    Output
        a float between 0 (nothing matched) and 1 (perfect).
    """
    ref = np.sort(np.asarray(reference_beats, dtype=float).ravel())
    est = np.sort(np.asarray(estimated_beats, dtype=float).ravel())

    # Optionally throw away the very start of the song for BOTH lists.
    if skip_first_seconds > 0:
        ref = ref[ref >= skip_first_seconds]
        est = est[est >= skip_first_seconds]

    # If either list is empty there is nothing to match -> score is 0.
    if len(ref) == 0 or len(est) == 0:
        return 0.0

    # mir_eval does the real work: it pairs each true beat with at most one
    # predicted beat inside the window, then computes precision/recall/F.
    return float(mir_eval.beat.f_measure(ref, est, f_measure_threshold=tolerance_s))
