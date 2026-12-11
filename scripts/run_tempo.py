"""
run_tempo.py -- run the tempo estimators on the datasets and save one CSV per
(dataset, tool).

Examples
    python scripts/run_tempo.py --dataset gtzan --tool madmom
    python scripts/run_tempo.py                       # everything (slow!)
    python scripts/run_tempo.py --limit 20            # quick test on 20 songs

Safe to stop (Ctrl+C) and restart: songs already in the CSV are skipped.
A song that crashes a tool is recorded with an error message and the run continues.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us `import config`, `src`

import numpy as np
import pandas as pd

import config
from src import datasets, estimators, metrics

LOADERS = {"gtzan": datasets.load_gtzan, "giantsteps": datasets.load_giantsteps}


def run(dataset, tool, limit):
    tracks, report = LOADERS[dataset]()
    print(f"\n[{dataset}] labels found: {report['label_files_found']}, "
          f"audio found and used: {report['audio_found_and_used']}, "
          f"missing audio: {len(report['missing_audio'])}")
    config.TEMPO_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not limit:  # keep an exact record of what was (not) available -> goes in the paper
        (config.TEMPO_RESULTS_DIR / f"data_report_{dataset}.json").write_text(json.dumps(report, indent=2))
    tracks = datasets.subsample(tracks, limit)

    out_csv = config.TEMPO_RESULTS_DIR / f"tempo_{dataset}_{tool}.csv"
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {r["track_id"] for r in rows}
    todo = [t for t in tracks if t.track_id not in done]
    print(f"[{dataset}/{tool}] {len(done)} already done, {len(todo)} to do")

    estimate = estimators.TEMPO_TOOLS[tool]

    def save():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    try:
        for i, tr in enumerate(todo, 1):
            try:
                est, error = estimate(tr.audio_path, cache_name=f"{dataset}_{tr.track_id}"), ""
            except Exception as exc:                    # one bad file must not stop the run
                est, error = float("nan"), repr(exc)[:200]
            rows.append({
                "track_id": tr.track_id, "dataset": dataset, "genre": tr.genre or "",
                "true_bpm": tr.true_bpm, "est_bpm": est,
                "acc1": metrics.accuracy1(est, tr.true_bpm),
                "acc2": metrics.accuracy2(est, tr.true_bpm),
                "error_type": metrics.classify_tempo_error(est, tr.true_bpm),
                "error": error,
            })
            if i % 25 == 0 or i == len(todo):
                save()
                print(f"  {i}/{len(todo)} songs done")
    finally:
        save()   # also runs on Ctrl+C so progress is never lost

    df = pd.DataFrame(rows)
    if len(df):
        print(f"[{dataset}/{tool}] N={len(df)}  Accuracy1={df.acc1.mean()*100:.1f}%  "
              f"Accuracy2={df.acc2.mean()*100:.1f}%  failures={int(df.error.astype(object).where(df.error.notna(), '').ne('').sum())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["gtzan", "giantsteps", "both"], default="both")
    ap.add_argument("--tool", choices=["madmom", "librosa", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None, help="only use this many songs (quick test)")
    a = ap.parse_args()
    for ds in (LOADERS if a.dataset == "both" else [a.dataset]):
        for tl in (estimators.TEMPO_TOOLS if a.tool == "both" else [a.tool]):
            run(ds, tl, a.limit)
