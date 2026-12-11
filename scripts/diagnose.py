"""
diagnose.py -- look INSIDE the results to understand surprising numbers.
Put this file in beat-tempo-project/scripts/ and run:  python scripts/diagnose.py

Prints:
  1. which songs crashed a tool, and why
  2. tempo "other" errors: the ratio (estimate / truth), snapped to simple fractions
  3. share of half/double errors by TRUE tempo band
  4. beat trackers: how many beats vs truth, beat-gap ratio, and a TIME-SHIFT scan
     (if shifting all predicted beats by a fixed amount raises the score a lot,
      that tool has a systematic delay or offset).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from src import datasets, metrics

# ---- tempo -----------------------------------------------------------------------
frames = []
for f in sorted(config.TEMPO_RESULTS_DIR.glob("tempo_*_*.csv")):
    df = pd.read_csv(f)
    df["tool"] = f.stem.split("_")[-1]
    df["error"] = df["error"].astype(object).where(df["error"].notna(), "").astype(str)
    frames.append(df)
t = pd.concat(frames, ignore_index=True)

print("\n=== 1. Songs where a tool crashed (tempo) ===")
bad = t[t.error != ""]
print(bad[["dataset", "tool", "track_id", "error"]].to_string(index=False) if len(bad) else "none")

print("\n=== 2. 'other' tempo errors: estimate/truth ratio ===")
fractions = {"1/4": .25, "1/3": 1/3, "1/2": .5, "2/3": 2/3, "3/4": .75,
             "4/3": 4/3, "3/2": 1.5, "2": 2, "3": 3, "4": 4}
def snap(r):
    for name, v in fractions.items():
        if abs(r - v) <= 0.04 * v:
            return name
    return "none of these"
other = t[t.error_type == "other"].copy()
other["ratio"] = (other.est_bpm / other.true_bpm).map(snap)
print(other.groupby(["dataset", "tool", "ratio"]).size().unstack(fill_value=0).to_string())

print("\n=== 3. % of songs with each error, by TRUE tempo band ===")
t["band"] = pd.cut(t.true_bpm, [0, 90, 110, 130, 150, 170, 400],
                   labels=["<90", "90-110", "110-130", "130-150", "150-170", ">170"])
for kind in ("half", "double"):
    tab = (t.assign(hit=(t.error_type == kind) * 100)
             .groupby(["dataset", "tool", "band"], observed=True).hit.mean().unstack().round(0))
    print(f"-- {kind} --\n{tab.to_string()}")
print("songs per band:\n", t[t.tool == "madmom"].groupby(["dataset", "band"], observed=True).size().unstack().to_string())

# ---- beats -----------------------------------------------------------------------
print("\n=== 4. Beat trackers on GTZAN ===")
tracks, _ = datasets.load_gtzan()
refs = {tr.track_id: datasets.read_beats_file(tr.beats_path) for tr in tracks}
subset = datasets.subsample(tracks, 100)
shifts = np.round(np.arange(-0.30, 0.3001, 0.05), 2)
for f in sorted(config.BEAT_RESULTS_DIR.glob("beats_gtzan_*.json")):
    tool = f.stem.split("_")[-1]
    preds = json.loads(f.read_text())
    n_ratio, gap_ratio = [], []
    for tr in tracks:
        est, ref = np.array(preds.get(tr.track_id, [])), refs[tr.track_id]
        if len(est) > 2 and len(ref) > 2:
            n_ratio.append(len(est) / len(ref))
            gap_ratio.append(np.median(np.diff(est)) / np.median(np.diff(ref)))
    empty = sum(1 for tr in tracks if len(preds.get(tr.track_id, [])) == 0)
    print(f"\n{tool}: songs with NO beats = {empty};  median #pred/#true = {np.median(n_ratio):.2f};"
          f"  median beat-gap ratio = {np.median(gap_ratio):.2f}")
    scan = [np.mean([metrics.beat_f_measure(refs[tr.track_id],
                                            np.array(preds.get(tr.track_id, [])) + s)
                     for tr in subset]) for s in shifts]
    print("   mean F-measure if all predicted beats are shifted by (s):")
    print("   " + "  ".join(f"{s:+.2f}:{v:.2f}" for s, v in zip(shifts, scan)))
