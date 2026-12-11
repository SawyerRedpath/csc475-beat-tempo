"""
End-to-end check on a tiny FAKE dataset (synthetic click tracks), using the real tools.
Skipped automatically if madmom/librosa are not installed. Takes about a minute.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("madmom")
pytest.importorskip("librosa")
sf = pytest.importorskip("soundfile")

ROOT = Path(__file__).resolve().parents[1]


def _make_fake_data(base):
    """Create 4 GTZAN-style songs + 2 GiantSteps-style songs with known tempos."""
    sr = 22050
    gz_audio, gz_lab = base / "genres_original", base / "gtzan_tempo_beat"
    gs_lab = base / "giantsteps-tempo-dataset"
    (gz_lab / "tempo").mkdir(parents=True); (gz_lab / "beats").mkdir()
    (gs_lab / "annotations" / "tempo").mkdir(parents=True); (gs_lab / "audio").mkdir()

    def clicks(bpm, secs=14):
        rng = np.random.default_rng(0)
        audio, times = 0.02 * rng.standard_normal(secs * sr), []   # faint background noise, like a real recording
        for t in np.arange(0.5, secs, 60.0 / bpm):
            i = int(t * sr); times.append(t)
            audio[i:i + 300] = np.hanning(300) * np.sin(2 * np.pi * 1000 * np.arange(300) / sr)
        return audio, times

    for genre, num, bpm in [("blues", "00000", 90), ("blues", "00001", 120),
                            ("rock", "00000", 100), ("rock", "00001", 140)]:
        (gz_audio / genre).mkdir(parents=True, exist_ok=True)
        audio, times = clicks(bpm)
        sf.write(gz_audio / genre / f"{genre}.{num}.wav", audio, sr)
        (gz_lab / "tempo" / f"gtzan_{genre}_{num}.bpm").write_text(f"{bpm}\n")
        (gz_lab / "beats" / f"gtzan_{genre}_{num}.beats").write_text(
            "".join(f"{t:.3f}\t{k % 4 + 1}\n" for k, t in enumerate(times)))
    for tid, bpm in [("111.LOFI", 128), ("222.LOFI", 150)]:
        audio, _ = clicks(bpm)
        sf.write(gs_lab / "audio" / f"{tid}.wav", audio, sr)
        (gs_lab / "annotations" / "tempo" / f"{tid}.bpm").write_text(f"{bpm}\n")


def test_full_pipeline(tmp_path):
    _make_fake_data(tmp_path)
    env = dict(os.environ, RESULTS_DIR=str(tmp_path / "results"), REPORT_DIR=str(tmp_path / "report"),
               GTZAN_AUDIO_DIR=str(tmp_path / "genres_original"),
               GTZAN_LABEL_DIR=str(tmp_path / "gtzan_tempo_beat"),
               GIANTSTEPS_LABEL_DIR=str(tmp_path / "giantsteps-tempo-dataset"),
               GIANTSTEPS_AUDIO_DIR=str(tmp_path / "giantsteps-tempo-dataset" / "audio"))
    run = lambda *args: subprocess.run([sys.executable, *args], cwd=ROOT, env=env,
                                       capture_output=True, text=True, timeout=900)
    r = run("scripts/run_tempo.py"); assert r.returncode == 0, r.stderr[-800:]
    r = run("scripts/run_beats.py", "--tool", "madmom"); assert r.returncode == 0, r.stderr[-800:]
    r = run("scripts/run_beats.py", "--tool", "librosa"); assert r.returncode == 0, r.stderr[-800:]
    res = tmp_path / "results"
    import pandas as pd
    t = pd.read_csv(res / "tempo" / "tempo_gtzan_madmom.csv")
    assert len(t) == 4 and t.acc2.mean() >= 0.75          # madmom should mostly nail clean clicks
    assert len(pd.read_csv(res / "tempo" / "tempo_giantsteps_librosa.csv")) == 2
    b = pd.read_csv(res / "beats" / "beat_scores_gtzan_madmom.csv")
    assert len(b) == 4 and b.f_measure.mean() > 0.5
    assert pd.read_csv(res / "beats" / "beat_scores_gtzan_librosa.csv").n_est.min() > 0   # librosa found beats
    r = run("scripts/make_figures.py"); assert r.returncode == 0, r.stderr[-800:]
    assert (res / "figures" / "genre_accuracy.pdf").exists()
