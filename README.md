# Beat Tracking and Tempo Estimation (CSC 475)

**Author:** Sawyer Redpath, University of Victoria, Computer Science

Compares **madmom** (neural networks) and **librosa** (signal-processing baseline) for
**tempo estimation** on GTZAN and GiantSteps Tempo, and madmom, librosa and
**1D-StateSpace** for **beat tracking** on GTZAN. The final report is in `report/`
(ISMIR 2021 template).

## Results

Tempo accuracy (%), Accuracy 1 = within 4% of the true tempo, Accuracy 2 = also accepts
0.5x, 2x, 1/3x, 3x (Gouyon et al., 2006):

| Dataset    | System  | Acc. 1 | Acc. 2 |   N |
|------------|---------|-------:|-------:|----:|
| GTZAN      | madmom  |   77.3 |   94.5 | 998 |
| GTZAN      | librosa |   65.8 |   84.0 | 998 |
| GiantSteps | madmom  |   59.5 |   86.9 | 664 |
| GiantSteps | librosa |   33.6 |   41.9 | 664 |

Beat tracking on GTZAN (998 clips), mean F-measure with a 70 ms window:

| System        | F-measure | F-measure, skip first 5 s |
|---------------|----------:|--------------------------:|
| madmom        |     0.871 |                     0.874 |
| librosa       |     0.753 |                     0.760 |
| 1D-StateSpace |     0.247 |                     0.250 |

The 1D-StateSpace score is low because its real-time decoder settles at about 54 BPM
(its lowest allowed tempo) on the clips inspected; the cause was not determined. See the
report for details and caveats.

## Data notes
* **GTZAN:** the label repository has no annotation for `reggae.00086`, and
  `jazz.00054.wav` cannot be decoded, so 998 clips are evaluated.
* **GiantSteps:** all 664 tracks were downloaded; the original `annotations` are used.
* The audio is **not** included in this repository.

## Folder layout
```
beat-tempo-project/
├── config.py            paths and constants (finds the datasets automatically)
├── src/                 metrics.py, datasets.py, estimators.py
├── scripts/             run_tempo.py, run_beats.py, make_figures.py, smoke_test.py,
│                        diagnose.py, exclude_bad_clip.py
├── tests/               unit tests and a small end-to-end test
├── results/             tempo/ and beats/ outputs, tables/ (CSV)
└── report/              main.tex (ISMIR 2021 format), references.bib, main.pdf
```

## Getting the data
Put these **next to** the project folder (or inside `data/`, see `config.py`):
1. GTZAN audio (Kaggle, "gtzan-dataset-music-genre-classification"): keep the
   `genres_original` folder.
2. GTZAN labels: `git clone https://github.com/TempoBeatDownbeat/gtzan_tempo_beat.git`
3. GiantSteps: `git clone https://github.com/GiantSteps/giantsteps-tempo-dataset.git`, then
   run `bash audio_dl.sh` inside it (if you see `\r` errors, run
   `sed -i 's/\r$//' audio_dl.sh md5/*` first).

Check that everything is found: `python config.py`

## Setup (tested on Ubuntu 24.04 under WSL2, Python 3.12)
```bash
sudo apt install -y python3.12 python3.12-venv python3-dev build-essential ffmpeg portaudio19-dev git
python3.12 -m venv ~/venvs/beat && source ~/venvs/beat/bin/activate
pip install --upgrade pip setuptools wheel
pip install numpy cython
pip install scipy pandas matplotlib librosa mir_eval soundfile pytest mido torch
pip install --no-build-isolation "git+https://github.com/CPJKU/madmom.git"
pip install pyaudio
pip install --no-deps jump-reward-inference BeatNet     # --no-deps skips an outdated numba pin
```
`requirements-freeze.txt` lists the exact versions used for the reported results.
macOS and native Windows were not tested.

## Run
```bash
python scripts/smoke_test.py                    # 1-2 minute check that all three tools run
python scripts/run_tempo.py --limit 20          # quick trial
python scripts/run_tempo.py                     # full tempo run (resumable)
python scripts/run_beats.py --tool madmom       # also: librosa, statespace
python scripts/exclude_bad_clip.py              # drops the unreadable GTZAN clip (run once)
python scripts/make_figures.py                  # tables and the per-genre chart
pytest -q                                       # scoring tests + small end-to-end test
```
Each run script saves progress and can be stopped and restarted.

## Report
`cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main`
