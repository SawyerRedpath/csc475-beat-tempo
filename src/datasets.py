"""
datasets.py -- find the audio files and their "answer keys" (ground truth).

A "Track" bundles everything we know about one song:
    which file it is, its true tempo, (for GTZAN) where its true beats are.

Missing files are NOT silently ignored: every loader returns a `report`
dictionary with exact counts, because the final paper must state how many
songs were really evaluated.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import config

GTZAN_GENRES = ["blues", "classical", "country", "disco", "hiphop",
                "jazz", "metal", "pop", "reggae", "rock"]


@dataclass
class Track:
    """One song plus its ground truth."""
    track_id: str                  # e.g. "gtzan_blues_00000" or "1030011.LOFI"
    dataset: str                   # "gtzan" or "giantsteps"
    audio_path: Path               # where the audio file lives
    true_bpm: float                # the reference tempo in beats per minute
    genre: Optional[str] = None    # GTZAN genre (GiantSteps genre not used here)
    beats_path: Optional[Path] = None  # GTZAN beat-label file (None for GiantSteps)


def read_bpm_file(path: Path) -> float:
    """Read a label file that holds a single number (the BPM), e.g. '1.2587e+02'."""
    return float(Path(path).read_text().strip().split()[0])


def read_beats_file(path: Path) -> np.ndarray:
    """Read beat times (in seconds) from a GTZAN '.beats' file.

    Each line looks like  '0.217<TAB>3'  = (time in seconds, position in the bar).
    We only need the time, which is the FIRST column.
    """
    times = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            times.append(float(line.split()[0]))
    return np.array(times, dtype=float)


def _find_audio(folder: Path, stem: str, extensions=(".wav", ".au", ".mp3")) -> Optional[Path]:
    """Return the first existing file named `stem` + one of `extensions`, else None."""
    for ext in extensions:
        candidate = folder / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def load_gtzan() -> Tuple[List[Track], dict]:
    """Load every GTZAN clip that has BOTH a label and an audio file.

    Label file names look like 'gtzan_blues_00000.bpm'; the matching audio is
    '<GTZAN_AUDIO_DIR>/blues/blues.00000.wav' (or .au).
    """
    tempo_dir = config.GTZAN_LABEL_DIR / "tempo"
    beats_dir = config.GTZAN_LABEL_DIR / "beats"
    tracks, missing_audio, missing_beats = [], [], []

    label_files = sorted(tempo_dir.glob("gtzan_*.bpm"))
    for bpm_file in label_files:
        track_id = bpm_file.stem                       # "gtzan_blues_00000"
        if track_id in {"gtzan_jazz_00054"}:          # unreadable clip, see exclude_bad_clip.py
            continue
        _, genre, number = track_id.split("_")         # "gtzan", "blues", "00000"
        audio = _find_audio(config.GTZAN_AUDIO_DIR / genre, f"{genre}.{number}")
        beats = beats_dir / f"{track_id}.beats"
        if audio is None:
            missing_audio.append(track_id)
            continue
        if not beats.exists():
            missing_beats.append(track_id)
            continue
        tracks.append(Track(track_id, "gtzan", audio, read_bpm_file(bpm_file), genre, beats))

    report = {"dataset": "gtzan", "label_files_found": len(label_files),
              "audio_found_and_used": len(tracks), "missing_audio": missing_audio,
              "missing_beat_labels": missing_beats}
    return tracks, report


def load_giantsteps() -> Tuple[List[Track], dict]:
    """Load every GiantSteps track whose audio was actually downloaded.

    Labels:  <label repo>/<annotations or annotations_v2>/tempo/<id>.LOFI.bpm
    Audio :  <GIANTSTEPS_AUDIO_DIR>/<id>.LOFI.mp3
    The download script can fail for some files, so we count what is missing.
    """
    tempo_dir = config.GIANTSTEPS_LABEL_DIR / config.GIANTSTEPS_ANNOTATION_VERSION / "tempo"
    tracks, missing_audio = [], []

    label_files = sorted(tempo_dir.glob("*.bpm"))
    for bpm_file in label_files:
        track_id = bpm_file.stem                       # "1030011.LOFI"
        audio = _find_audio(config.GIANTSTEPS_AUDIO_DIR, track_id, extensions=(".mp3", ".wav"))
        if audio is None:
            missing_audio.append(track_id)
            continue
        tracks.append(Track(track_id, "giantsteps", audio, read_bpm_file(bpm_file)))

    report = {"dataset": "giantsteps", "annotation_version": config.GIANTSTEPS_ANNOTATION_VERSION,
              "label_files_found": len(label_files), "audio_found_and_used": len(tracks),
              "missing_audio": missing_audio}
    return tracks, report


def subsample(tracks, limit=None):
    """Return at most `limit` tracks, spread evenly through the list.

    Used for quick test runs (e.g. --limit 20) so that a small test still touches
    several genres instead of only the first genre alphabetically.
    `limit=None` means "use everything".
    """
    if not limit or limit >= len(tracks):
        return tracks
    step = len(tracks) / limit
    return [tracks[int(i * step)] for i in range(limit)]
