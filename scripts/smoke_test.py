"""
smoke_test.py -- 30-second check that madmom, librosa and 1D-StateSpace all run.

It builds a synthetic 120 BPM "click track" (a click every half second), runs each tool
on it, and prints the answers. Expect tempo ~120 BPM and beats about 0.5 s apart.
    python scripts/smoke_test.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from src import estimators


def make_click_track(path, bpm=120, seconds=20, sr=44100):
    """Write a WAV file with one short beep per beat."""
    audio = np.zeros(seconds * sr)
    for t in np.arange(0.5, seconds, 60.0 / bpm):
        i = int(t * sr)
        audio[i:i + 400] = np.hanning(400) * np.sin(2 * np.pi * 1000 * np.arange(400) / sr)
    sf.write(path, audio, sr)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "click120.wav"
        make_click_track(wav)
        for name, fn in estimators.TEMPO_TOOLS.items():
            print(f"tempo  {name:10s}", round(fn(wav), 1), "BPM")
        for name, fn in estimators.BEAT_TOOLS.items():
            try:
                beats = fn(wav)
                print(f"beats  {name:10s}", len(beats), "beats, first:", np.round(beats[:4], 2))
            except Exception as exc:
                print(f"beats  {name:10s} FAILED:", repr(exc)[:150])
