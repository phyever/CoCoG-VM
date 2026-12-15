"""Plot wheel-level scores produced by sensitivity.py."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from tools.sensitivity.sensitivity import E2, E3


def plot(rows, output, metric=None):
    e2 = {r["test"] for r in rows} == set(E2[0])
    metric = metric or ("mean_distance" if e2 else "mean_step")
    labels = {"mean_distance":"Mean pairwise CLIP cosine distance",
              "mean_step":"Mean adjacent CLIP cosine distance",
              "mean_other":"Mean adjacent distance excluding closure",
              "step_cv":"CV of adjacent CLIP cosine distances"}
    groups = E2[0] if e2 else [c for pair in E3 for c in pair]
    if set(groups) != {r["test"] for r in rows}:
        raise ValueError("Expected complete E2 or E3 scores")
    titles = (["State → Exemplar","Exemplar → State"] if e2 else
              ["3c  Animals","3c  Foods","3d  Animals","3d  Plants","3e  Animals","3e  Tools"])
    fig, axes = plt.subplots(1 if e2 else 2, 2 if e2 else 3, squeeze=False,
                             figsize=(9,4) if e2 else (10,6), sharey=True, sharex=not e2)
    for ax,group,title in zip(axes.T.flat, groups, titles):
        pairs = sorted((float(r[metric]),r["object"],float(r["gain"]))
                       for r in rows if r["test"] == group)
        mid = len(pairs)//2
        ax.set_title(f"{title}  (n = {len(pairs)})", loc="left", weight="bold")
        ax.axhline(0, color=".3", ls="--", lw=1)
        ax.axvline((pairs[mid-1][0]+pairs[mid][0])/2, color=".55", ls=":", lw=1)
        for half,color in zip([pairs[:mid],pairs[mid:]],["#176889","#b44b20"]):
            x,_,y = zip(*half)
            ax.scatter(x,y,s=24,color=color,alpha=.72,edgecolor="white",linewidth=.35)
            ax.hlines(np.mean(y),min(x),max(x),color=color,lw=2.8)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    fig.supxlabel(labels[metric])
    fig.supylabel("Predictive gain (nats per trial)")
    fig.tight_layout()
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metric", choices=["mean_step","mean_other","mean_distance","step_cv"])
    args = parser.parse_args()
    with args.scores.open(newline="") as stream:
        plot(list(csv.DictReader(stream)), args.output, args.metric)
