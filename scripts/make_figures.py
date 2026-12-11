"""
make_figures.py -- turn the saved result files into the tables and chart for the report.

Reads  : results/tempo/tempo_<dataset>_<tool>.csv, results/beats/beat_scores_gtzan_<tool>.csv
Writes : results/tables/*.csv         (numbers you can open in Excel)
         report/generated/*.tex       (table ROWS that main.tex pulls in automatically)
         results/figures/genre_accuracy.pdf  (+ copy in report/figures/)
Run it again any time new results arrive; it uses whatever files exist.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

TABLES = config.RESULTS_DIR / "tables"
GENERATED = config.REPORT_DIR / "generated"
REPORT_FIGS = config.REPORT_DIR / "figures"
NAMES = {"gtzan": "GTZAN", "giantsteps": "GiantSteps", "madmom": "madmom", "librosa": "librosa",
         "statespace": "1D-StateSpace"}
GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]


def load_tempo():
    """Stack every tempo CSV that exists into one table with a 'tool' column."""
    frames = []
    for f in sorted(config.TEMPO_RESULTS_DIR.glob("tempo_*_*.csv")):
        df = pd.read_csv(f)
        df["tool"] = f.stem.split("_")[-1]
        df["error"] = df["error"].astype(object).where(df["error"].notna(), "").astype(str)   # empty cell = no error
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_beats():
    frames = []
    for f in sorted(config.BEAT_RESULTS_DIR.glob("beat_scores_gtzan_*.csv")):
        df = pd.read_csv(f)
        df["tool"] = f.stem.split("_")[-1]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_table(name, colspec, header, lines):
    """Save a complete LaTeX table body (the 'tabular' part) where main.tex looks for it."""
    GENERATED.mkdir(parents=True, exist_ok=True)
    body = ["\\begin{tabular}{%s}" % colspec, "\\hline", header + " \\\\ \\hline"] + lines + ["\\hline", "\\end{tabular}"]
    (GENERATED / name).write_text("\n".join(body) + "\n")


def sort_for_report(df):
    """Order rows GTZAN before GiantSteps and madmom before librosa before 1D-StateSpace."""
    key = lambda col, order: df[col].map({v: i for i, v in enumerate(order)}).fillna(99)
    cols = [c for c in ("dataset", "tool") if c in df.columns]
    return (df.assign(_d=key("dataset", ["gtzan", "giantsteps"]) if "dataset" in cols else 0,
                      _t=key("tool", ["madmom", "librosa", "statespace"]))
              .sort_values(["_d", "_t"]).drop(columns=["_d", "_t"]))


def tempo_tables(t):
    # Accuracy 1 / 2 per (dataset, tool). Songs where a tool crashed count as wrong.
    summary = (t.groupby(["dataset", "tool"])
                 .agg(N=("track_id", "count"), acc1=("acc1", "mean"), acc2=("acc2", "mean"),
                      failures=("error", lambda e: int(e.ne("").sum())))
                 .reset_index())
    summary[["acc1", "acc2"]] *= 100
    summary = sort_for_report(summary)
    summary.to_csv(TABLES / "tempo_summary.csv", index=False)
    write_table("tempo_table.tex", "|l|l|c|c|c|", "Dataset & System & Acc.~1 & Acc.~2 & $N$", [
        f"{NAMES[r.dataset]} & {NAMES[r.tool]} & {r.acc1:.1f} & {r.acc2:.1f} & {r.N} \\\\"
        for r in summary.itertuples()])

    # Octave-error breakdown: share of songs in each bucket.
    bucket = t.assign(group=t.error_type.map(lambda e: e if e in ("correct", "double", "half") else "other"))
    counts = bucket.groupby(["dataset", "tool", "group"]).size().unstack(fill_value=0)
    for col in ("correct", "double", "half", "other"):
        if col not in counts:
            counts[col] = 0
    share = counts[["correct", "double", "half", "other"]].div(counts.sum(axis=1), axis=0) * 100
    share = sort_for_report(share.reset_index()).set_index(["dataset", "tool"])
    share.reset_index().to_csv(TABLES / "octave_errors_percent.csv", index=False)
    t.groupby(["dataset", "tool", "error_type"]).size().rename("count").reset_index() \
        .to_csv(TABLES / "octave_errors_counts.csv", index=False)
    write_table("octave_table.tex", "|l|l|c|c|c|c|", "Dataset & System & Correct & 2$\\times$ & 0.5$\\times$ & Other", [
        f"{NAMES[d]} & {NAMES[tl]} & {r.correct:.1f} & {r.double:.1f} & {r.half:.1f} & {r.other:.1f} \\\\"
        for (d, tl), r in share.iterrows()])
    print(summary.round(1).to_string(index=False))


def genre_chart(t):
    g = t[t.dataset == "gtzan"]
    if g.empty:
        return
    by_genre = g.groupby(["tool", "genre"])[["acc1", "acc2"]].mean().mul(100)
    by_genre.reset_index().to_csv(TABLES / "tempo_by_genre.csv", index=False)

    tools = sorted(g.tool.unique())
    style = {"madmom": ("0.25", ""), "librosa": ("0.80", "///")}   # grey + hatch: readable in black & white
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.4), sharex=True)
    width = 0.8 / len(tools)
    for ax, metric, title in zip(axes, ["acc1", "acc2"], ["Accuracy 1", "Accuracy 2"]):
        for k, tool in enumerate(tools):
            vals = [by_genre.loc[(tool, ge), metric] if (tool, ge) in by_genre.index else 0 for ge in GENRES]
            color, hatch = style.get(tool, ("0.5", "xx"))
            ax.bar(np.arange(len(GENRES)) + k * width - 0.4 + width / 2, vals, width,
                   color=color, hatch=hatch, edgecolor="black", linewidth=0.5, label=NAMES.get(tool, tool))
        ax.set_ylabel(f"{title} (%)", fontsize=8)
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, loc="lower right", ncol=len(tools))
    axes[1].set_xticks(np.arange(len(GENRES)))
    axes[1].set_xticklabels(GENRES, rotation=45, ha="right")
    fig.tight_layout()
    for folder in (config.FIGURES_DIR, REPORT_FIGS):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / "genre_accuracy.pdf")
    plt.close(fig)


def beat_tables(b):
    s = (b.groupby("tool").agg(N=("track_id", "count"), f=("f_measure", "mean"),
                               f5=("f_measure_skip5", "mean")).reset_index())
    s = sort_for_report(s)
    s.to_csv(TABLES / "beat_summary.csv", index=False)
    write_table("beat_table.tex", "|l|c|c|", "System & F-measure & F-measure, skip 5\\,s", [
        f"{NAMES[r.tool]} & {r.f:.3f} & {r.f5:.3f} \\\\" for r in s.itertuples()])
    b.groupby(["tool", "genre"])[["f_measure", "f_measure_skip5"]].mean() \
        .reset_index().to_csv(TABLES / "beat_by_genre.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    tempo, beats = load_tempo(), load_beats()
    if len(tempo):
        tempo_tables(tempo)
        genre_chart(tempo)
    else:
        print("No tempo results yet (run scripts/run_tempo.py).")
    if len(beats):
        beat_tables(beats)
    else:
        print("No beat results yet (run scripts/run_beats.py).")
