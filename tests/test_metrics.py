"""
Small hand-checkable examples for the scoring code (design spec: Obj.1 PI2, Obj.2 PI2).
Run with:   pytest -q
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `import config` / `src` work

import numpy as np
from src.metrics import accuracy1, accuracy2, classify_tempo_error, beat_f_measure
from src.datasets import read_beats_file, read_bpm_file


def test_accuracy1_boundaries():
    assert accuracy1(120, 120)            # identical
    assert accuracy1(124.8, 120)          # exactly +4 %  -> still correct
    assert not accuracy1(125.0, 120)      # just beyond 4 %
    assert accuracy1(115.2, 120)          # exactly -4 %
    assert not accuracy1(240, 120)        # double tempo is NOT Accuracy 1


def test_accuracy2_accepts_octaves():
    for factor in (1, 2, 0.5, 3, 1 / 3):
        assert accuracy2(100 * factor, 100)
    assert not accuracy2(150, 100)        # 1.5x is not an accepted relation
    assert not accuracy2(float("nan"), 100)


def test_error_buckets():
    assert classify_tempo_error(100, 100) == "correct"
    assert classify_tempo_error(200, 100) == "double"
    assert classify_tempo_error(50, 100) == "half"
    assert classify_tempo_error(300, 100) == "triple"
    assert classify_tempo_error(100 / 3, 100) == "third"
    assert classify_tempo_error(137, 100) == "other"
    assert classify_tempo_error(float("nan"), 100) == "invalid"


def test_beat_f_measure_perfect_and_shifted():
    ref = np.arange(0.5, 10, 0.5)                       # a beat every 0.5 s (120 BPM)
    assert beat_f_measure(ref, ref) == 1.0
    assert beat_f_measure(ref, ref + 0.05) == 1.0       # 50 ms late -> inside 70 ms window
    assert beat_f_measure(ref, ref + 0.10) == 0.0       # 100 ms late -> outside window


def test_beat_f_measure_half_tempo_and_empty():
    ref = np.arange(0.5, 10.5, 0.5)                     # 20 true beats
    est = ref[::2]                                       # only every other beat found (10)
    # precision = 1.0 (all hits), recall = 0.5  ->  F = 2*1*0.5/1.5 = 2/3
    assert abs(beat_f_measure(ref, est) - 2 / 3) < 1e-9
    assert beat_f_measure(ref, []) == 0.0


def test_label_readers(tmp_path):
    (tmp_path / "a.beats").write_text("0.217\t3\n0.695\t4\n")
    (tmp_path / "a.bpm").write_text("1.258700000000000045e+02\n")
    assert list(read_beats_file(tmp_path / "a.beats")) == [0.217, 0.695]
    assert abs(read_bpm_file(tmp_path / "a.bpm") - 125.87) < 1e-9
