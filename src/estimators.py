"""
estimators.py -- thin wrappers that run each tool on ONE audio file.

Each function takes an audio file path and returns either
    * a single tempo in BPM (a float), or
    * an array of beat times in seconds.

Keeping every tool behind the same simple interface means the run scripts can loop
over tools without caring how each one works inside.

Tools
-----
madmom      : neural network ("RNN") listens to the song and outputs, 100 times per
              second, "how likely is a beat RIGHT NOW?" (the *activation*).
              Tempo = pick the strongest repeating rhythm in that signal.
              Beats = a probabilistic decoder (DBN) lines the likely moments up into
              a steady beat grid.
librosa     : classic signal processing.  It measures where the music "gets louder
              suddenly" (onsets), finds the repeating pattern, and prefers tempos
              near 120 BPM by default.  This is our simple baseline.
1D-StateSpace: a neural network (trained WITHOUT GTZAN, "model 1") plus a fast
              real-time ("causal") decoder.  It only looks at the past, so it needs a
              few seconds at the start to "lock on".

All heavy libraries are imported INSIDE the functions, so simply importing this file
(for example during testing) does not require madmom/torch to be installed.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

import config

LIBROSA_SR = 22050   # librosa's usual working sample rate (audio samples per second)


# ------------------------------------------------------------------ madmom --------
@lru_cache(maxsize=1)
def _madmom_activation_model():
    """Load madmom's neural network once and reuse it (loading is slow)."""
    from madmom.features.beats import RNNBeatProcessor
    return RNNBeatProcessor()


@lru_cache(maxsize=1)
def _madmom_tempo_model():
    """madmom's tempo picker: looks for repeating rhythm in the activations."""
    from madmom.features.tempo import TempoEstimationProcessor
    return TempoEstimationProcessor(fps=100)


@lru_cache(maxsize=1)
def _madmom_beat_decoder():
    """madmom's beat decoder: turns the activations into a clean list of beat times."""
    from madmom.features.beats import DBNBeatTrackingProcessor
    return DBNBeatTrackingProcessor(fps=100)


def madmom_activations(audio_path, cache_name=None):
    """Run madmom's neural network and return its beat-activation curve.

    This is the slow part (the network "listening" to the song). Tempo AND beats both
    start from this curve, so we save it to disk (`cache_name`) and reuse it: the
    second request for the same song is then nearly instant.
    """
    cache_file = None
    if cache_name:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = config.CACHE_DIR / f"madmom_{cache_name}.npy"
        if cache_file.exists():
            return np.load(cache_file)
    activations = _madmom_activation_model()(str(audio_path))
    if cache_file is not None:
        np.save(cache_file, activations)
    return activations


def tempo_madmom(audio_path, cache_name=None):
    """Return madmom's best tempo guess (BPM) for one song."""
    tempi = _madmom_tempo_model()(madmom_activations(audio_path, cache_name))
    # `tempi` is a table of (tempo, strength) rows sorted strongest-first.
    return float(tempi[0][0]) if len(tempi) else float("nan")


def beats_madmom(audio_path, cache_name=None):
    """Return madmom's beat times (seconds) for one song."""
    return np.asarray(_madmom_beat_decoder()(madmom_activations(audio_path, cache_name)), dtype=float)


# ----------------------------------------------------------------- librosa --------
def _load_librosa(audio_path):
    """Read the audio file as mono at 22,050 samples/second (librosa's usual setup)."""
    import librosa
    return librosa.load(str(audio_path), sr=LIBROSA_SR, mono=True)


def tempo_librosa(audio_path, cache_name=None):
    """Return librosa's tempo guess (BPM) for one song, using librosa's defaults."""
    import librosa
    y, sr = _load_librosa(audio_path)
    # NOTE: in librosa >= 0.10 the function lives at librosa.feature.tempo
    # (the older librosa.beat.tempo was removed in 1.0).
    tempo = librosa.feature.tempo(y=y, sr=sr)
    return float(np.atleast_1d(tempo)[0])


def beats_librosa(audio_path, cache_name=None):
    """Return librosa's beat times (seconds) for one song, using librosa's defaults."""
    import librosa
    y, sr = _load_librosa(audio_path)
    _tempo, beat_times = librosa.beat.beat_track(y=y, sr=sr, units="time")
    return np.asarray(beat_times, dtype=float)


# ----------------------------------------------------------- 1D-StateSpace --------
@lru_cache(maxsize=1)
def _statespace_model():
    """Load the 1D-StateSpace system once. Model 1 = trained with GTZAN left OUT,
    which keeps the GTZAN test fair."""
    from jump_reward_inference.joint_tracker import joint_inference
    return joint_inference(1, plot=False)


def beats_statespace(audio_path, cache_name=None):
    """Return 1D-StateSpace beat times (seconds) for one song."""
    from jump_reward_inference.inference import inference_1D
    system = _statespace_model()
    # The decoder keeps memory while it listens, so give it a FRESH one for every song
    # (otherwise leftovers from the previous song could leak into this one).
    system.estimator = inference_1D(beats_per_bar=[], fps=50, plot=False)
    output = np.asarray(system.process(str(audio_path)))
    # Each output row = (beat time, beat-or-downbeat flag, tempo, meter). We need column 0.
    return output[:, 0].astype(float) if output.size else np.array([], dtype=float)


TEMPO_TOOLS = {"madmom": tempo_madmom, "librosa": tempo_librosa}
BEAT_TOOLS = {"madmom": beats_madmom, "librosa": beats_librosa, "statespace": beats_statespace}
