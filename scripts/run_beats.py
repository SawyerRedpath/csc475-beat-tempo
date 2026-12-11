"""
run_beats.py -- run the beat trackers on GTZAN, save the predicted beat times, and
score them against the true beats (70 ms F-measure).

Examples
    python scripts/run_beats.py --tool madmom
    python scripts/run_beats.py --tool statespace
    python scripts/run_beats.py --limit 20            # quick test

Outputs (in results/beats/):
    beats_gtzan_<tool>.json        predicted beat times for every song
    beat_scores_gtzan_<tool>.csv   per-song F-measure (all beats, and skipping first 5 s)
Safe to stop and restart: songs already in the JSON file are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from src import datasets, estimators, metrics


def score(tool, tracks, predictions):
    """Score every predicted song and save the per-song results CSV."""
    rows = []
    for tr in tracks:
        if tr.track_id not in predictions:
            continue
        ref = datasets.read_beats_file(tr.beats_path)       # TRUE beat times
        est = predictions[tr.track_id]                       # PREDICTED beat times
        rows.append({
            "track_id": tr.track_id, "genre": tr.genre, "n_ref": len(ref), "n_est": len(est),
            "f_measure": metrics.beat_f_measure(ref, est),                       # every beat counts
            "f_measure_skip5": metrics.beat_f_measure(ref, est, skip_first_seconds=5.0),  # warm-up skipped
        })
    df = pd.DataFrame(rows)
    df.to_csv(config.BEAT_RESULTS_DIR / f"beat_scores_gtzan_{tool}.csv", index=False)
    return df


def run(tool, limit):
    tracks, report = datasets.load_gtzan()
    print(f"[gtzan] labels: {report['label_files_found']}, audio used: {report['audio_found_and_used']}")
    tracks = datasets.subsample(tracks, limit)
    config.BEAT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    out_json = config.BEAT_RESULTS_DIR / f"beats_gtzan_{tool}.json"
    predictions = json.loads(out_json.read_text()) if out_json.exists() else {}
    todo = [t for t in tracks if t.track_id not in predictions]
    print(f"[gtzan/{tool}] {len(predictions)} already done, {len(todo)} to do")

    track_beats = estimators.BEAT_TOOLS[tool]
    failures = {}

    def save():
        out_json.write_text(json.dumps(predictions))

    try:
        for i, tr in enumerate(todo, 1):
            try:
                predictions[tr.track_id] = [round(float(b), 4)
                                            for b in track_beats(tr.audio_path, cache_name=f"gtzan_{tr.track_id}")]
            except Exception as exc:
                failures[tr.track_id] = repr(exc)[:200]
                predictions[tr.track_id] = []        # no beats found = score 0 for this song
            if i % 25 == 0 or i == len(todo):
                save()
                print(f"  {i}/{len(todo)} songs done")
    finally:
        save()

    df = score(tool, tracks, predictions)
    if len(df):
        print(f"[gtzan/{tool}] N={len(df)}  F-measure={df.f_measure.mean():.3f}  "
              f"(skip first 5 s: {df.f_measure_skip5.mean():.3f})  crashed songs={len(failures)}")
    for tid, msg in list(failures.items())[:5]:
        print("   failed:", tid, msg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", choices=["madmom", "librosa", "statespace", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="only use this many songs (quick test)")
    a = ap.parse_args()
    for tl in (estimators.BEAT_TOOLS if a.tool == "all" else [a.tool]):
        run(tl, a.limit)
