"""
exclude_bad_clip.py -- remove the unreadable GTZAN clip (jazz.00054) from all saved results,
and make the loader skip it from now on.

Put in beat-tempo-project/scripts/ and run ONCE:   python scripts/exclude_bad_clip.py
Safe to run twice. Writes results/excluded_clips.json (the list goes in the paper).
Does not touch the original datasets.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
import config

BAD = ["gtzan_jazz_00054"]
removed = {}

for f in sorted(config.TEMPO_RESULTS_DIR.glob("tempo_gtzan_*.csv")):
    df = pd.read_csv(f)
    keep = ~df.track_id.isin(BAD)
    removed[f.name] = int((~keep).sum())
    df[keep].to_csv(f, index=False)

for f in sorted(config.BEAT_RESULTS_DIR.glob("beat_scores_gtzan_*.csv")):
    df = pd.read_csv(f)
    keep = ~df.track_id.isin(BAD)
    removed[f.name] = int((~keep).sum())
    df[keep].to_csv(f, index=False)

for f in sorted(config.BEAT_RESULTS_DIR.glob("beats_gtzan_*.json")):
    d = json.loads(f.read_text())
    removed[f.name] = sum(d.pop(b, None) is not None for b in BAD)
    f.write_text(json.dumps(d))

(config.RESULTS_DIR / "excluded_clips.json").write_text(json.dumps(
    {"excluded_track_ids": BAD, "reason": "audio file cannot be decoded (known corrupted GTZAN clip)"}, indent=2))

# make future runs skip the clip too
p = ROOT / "src" / "datasets.py"
s = p.read_text()
marker = "        track_id = bpm_file.stem                       # \"gtzan_blues_00000\"\n"
patch = marker + "        if track_id in {\"gtzan_jazz_00054\"}:          # unreadable clip, see exclude_bad_clip.py\n            continue\n"
if "gtzan_jazz_00054" in s:
    print("datasets.py already patched")
elif marker in s:
    p.write_text(s.replace(marker, patch, 1)); print("datasets.py patched")
else:
    print("!! could not patch src/datasets.py automatically -- tell Claude")
print("rows removed:", removed)
