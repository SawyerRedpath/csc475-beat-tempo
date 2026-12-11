"""
config.py -- the ONE place where paths and "magic numbers" live.

Why have this file?
    If you ever move your datasets to a different folder, you only have to
    change a line here (or set an environment variable) instead of hunting
    through every script.

Everything below can be overridden from the command line, e.g.
    export GTZAN_AUDIO_DIR=/my/disk/genres
"""
import os
from pathlib import Path

# The folder that contains this file = the project root.
PROJECT_ROOT = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# Dataset locations -- all RELATIVE to this project, so it works on any computer
# ----------------------------------------------------------------------------
# Every dataset is looked for in these places, in this order:
#   1. an environment variable (only if you set one -- an optional override),
#   2. inside this project:            <project>/data/...
#   3. next to this project folder:    <project>/../...   (a "class folder" that
#      holds this project and the dataset folders side by side)
# The first location that exists wins. If none exists, we fall back to the
# <project>/data/... location so the error message tells you where to put things.
PROJECT_PARENT = PROJECT_ROOT.parent


def _find_folder(env_name, *relative_candidates):
    """Return the first folder that exists from: env variable, then the candidates.

    env_name            : name of an optional environment variable override.
    relative_candidates : paths written relative to the project root
                          (they may start with '..' to mean "next to the project").
    """
    override = os.environ.get(env_name)
    if override:
        return Path(override).expanduser().resolve()
    for rel in relative_candidates:
        candidate = (PROJECT_ROOT / rel).resolve()
        if candidate.exists():
            return candidate
    return (PROJECT_ROOT / relative_candidates[0]).resolve()  # default (may not exist yet)


# GTZAN *audio* (from Kaggle).  Needs the folder that CONTAINS the 10 genre folders:
#   <GTZAN_AUDIO_DIR>/<genre>/<genre>.<00000-00099>.(wav|au)
GTZAN_AUDIO_DIR = _find_folder(
    "GTZAN_AUDIO_DIR",
    "data/gtzan/genres_original", "data/gtzan/Data/genres_original", "data/gtzan/genres",
    "../genres_original", "../Data/genres_original", "../gtzan/genres_original",
)

# GTZAN *labels* = a clone of github.com/TempoBeatDownbeat/gtzan_tempo_beat
#   <GTZAN_LABEL_DIR>/tempo/gtzan_<genre>_<id>.bpm      (one number: BPM)
#   <GTZAN_LABEL_DIR>/beats/gtzan_<genre>_<id>.beats    (rows: "time_in_seconds<TAB>beat_position")
GTZAN_LABEL_DIR = _find_folder(
    "GTZAN_LABEL_DIR",
    "data/gtzan/gtzan_tempo_beat", "../gtzan_tempo_beat",
)

# GiantSteps *labels* = a clone of github.com/GiantSteps/giantsteps-tempo-dataset
GIANTSTEPS_LABEL_DIR = _find_folder(
    "GIANTSTEPS_LABEL_DIR",
    "data/giantsteps/giantsteps-tempo-dataset", "../giantsteps-tempo-dataset",
)

# GiantSteps *audio* = the .mp3 files made by running `bash audio_dl.sh` inside the
# giantsteps-tempo-dataset folder, which saves them in its "audio" subfolder.
GIANTSTEPS_AUDIO_DIR = _find_folder(
    "GIANTSTEPS_AUDIO_DIR",
    str((GIANTSTEPS_LABEL_DIR / "audio").relative_to(PROJECT_ROOT))
    if str(GIANTSTEPS_LABEL_DIR / "audio").startswith(str(PROJECT_ROOT))
    else str(GIANTSTEPS_LABEL_DIR / "audio"),
    "data/giantsteps/audio",
)

# Which GiantSteps label set to use: "annotations" (original, Knees et al. 2015)
# or "annotations_v2" (corrected re-annotation). The project uses the original.
GIANTSTEPS_ANNOTATION_VERSION = os.environ.get("GIANTSTEPS_ANNOTATION_VERSION", "annotations")


def describe_paths():
    """Print every dataset path and whether it exists (handy first debugging step)."""
    for name, path in [("GTZAN_AUDIO_DIR", GTZAN_AUDIO_DIR), ("GTZAN_LABEL_DIR", GTZAN_LABEL_DIR),
                       ("GIANTSTEPS_LABEL_DIR", GIANTSTEPS_LABEL_DIR),
                       ("GIANTSTEPS_AUDIO_DIR", GIANTSTEPS_AUDIO_DIR)]:
        print(f"{name:22s} {'OK     ' if path.exists() else 'MISSING'} {path}")


if __name__ == "__main__":
    describe_paths()   # run:  python config.py

# ----------------------------------------------------------------------------
# Evaluation constants (these come straight from the design specification)
# ----------------------------------------------------------------------------
TEMPO_TOLERANCE = 0.04   # "within 4 %" for Accuracy 1 and Accuracy 2
BEAT_TOLERANCE_S = 0.070  # a predicted beat is "right" if within 70 ms of a true beat

# Output folders
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", PROJECT_ROOT / "results"))  # override = handy for tests
REPORT_DIR = Path(os.environ.get("REPORT_DIR", PROJECT_ROOT / "report"))  # where generated tables/figures go
CACHE_DIR = RESULTS_DIR / "cache"   # saved madmom neural-network outputs (speeds up re-runs)
TEMPO_RESULTS_DIR = RESULTS_DIR / "tempo"
BEAT_RESULTS_DIR = RESULTS_DIR / "beats"
FIGURES_DIR = RESULTS_DIR / "figures"
