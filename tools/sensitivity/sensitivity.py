"""Gaussian TCC sensitivity checks for paired Experiment 2 and 3 sets."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import log_ndtr, logsumexp, roots_hermitenorm
from tools.stimuli.wheel_quality import distances, I, J, PAIRS
from tools.stimuli.screen_morph_wheels import write_csv

E2 = [("exemplar", "state")]
E3 = [("animal_cotton_clothing_plant", "food_decorative_greens"),
      ("animal_many_colors_ice", "plant_decorative_greens"),
      ("animal_plant_ice", "tool_decorative_weaponry")]
gap = abs(I[:, None] - I)
LINEAR = 1 - np.minimum(gap, 10-gap)/5


def log_choices(matrix, grid, order):
    """Integrate over the candidate's Gaussian noise in bounded-memory chunks."""
    nodes, weights = roots_hermitenorm(order)
    delta = matrix[:, :, None] - matrix[:, None, :]
    chunks = []
    for start in range(0, len(grid), 32):
        scale = grid[start:start+32, None, None, None, None]
        cdf = log_ndtr(scale * delta[None, ..., None] + nodes)
        cdf[:, :, I, I, :] = 0
        chunks.append(logsumexp(cdf.sum(axis=3) + np.log(weights) -
                                0.5*np.log(2*np.pi), axis=-1))
    return np.concatenate(chunks).reshape(len(grid), 100)


def table(matrix, grid, order):
    logs = log_choices(matrix, grid, order)
    check = log_choices(matrix, grid[::40], order+64)
    mass = np.exp(logs).reshape(-1, 10, 10).sum(-1)
    if (not np.isfinite(logs).all() or abs(mass-1).max() > 1e-6
            or abs(np.exp(check)-np.exp(logs[::40])).max() > 1e-6):
        raise ArithmeticError("Gaussian integration check failed")
    return logs


def load_trials(path, names):
    trials = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream), 2):
            c, obj, pid = (row[k].strip() for k in ("condition", "object", "participant"))
            t, r = int(row["target"]), int(row["chosen"])
            if not pid or obj not in names.get(c, []) or not (0 <= t < 10 and 0 <= r < 10):
                raise ValueError(f"Unknown wheel, participant or image index on row {i}")
            trials[c][pid].append((obj, 10*t+r))
    for c, objects in names.items():
        seen = {obj for entries in trials[c].values() for obj, _ in entries}
        if seen != set(objects):
            raise ValueError(f"Trial and matrix wheel sets disagree for {c}")
    return trials


def paired_arrays(trials, names, pair, exp2):
    if set(trials[pair[0]]) != set(trials[pair[1]]):
        raise ValueError("Participant IDs must match within each pair")
    result = {}
    for c in pair:
        blocks = []
        for pid in sorted(trials[c]):
            rows = trials[c][pid]
            if exp2:
                rows = sorted(rows)
                if [obj for obj, _ in rows] != names[c]:
                    raise ValueError("E2 needs one trial per participant, object and condition")
            blocks.append(rows)
        if len({len(b) for b in blocks}) != 1:
            raise ValueError("Expected equal trial counts per participant within each set")
        result[c] = (np.array([[v for _, v in b] for b in blocks]),
                     np.array([[obj for obj, _ in b] for b in blocks]))
    return result


def folds_for(n, seed):
    if n < 7 or n % 7:
        raise ValueError("Use a multiple of seven objects for E2")
    folds = np.empty(n, dtype=int)
    folds[np.random.default_rng(seed).permutation(n)] = np.arange(n) % 7
    return folds


def predict(source, target, train, test):
    counts = np.stack([np.bincount(block, minlength=100) for block in train])
    best = (counts @ source.T).argmax(axis=1)
    if (best == len(source)-1).any():
        raise ValueError("Fit reached upper grid limit. Check similarity scale and input data.")
    return -target[best[:, None], test]


def transfer(source, target, train, test, folds):
    if folds is None:
        return predict(source, target, train, test)
    scores = np.empty(test.shape)
    for k in range(7):
        held = folds == k
        scores[:, held] = predict(source, target, train[:, ~held], test[:, held])
    return scores


def summarize(rows, metric):
    ordered = sorted(rows, key=lambda x: (x[metric], x["object"]))
    mid = len(rows)//2
    if not mid:
        raise ValueError("Each set requires at least two wheels")
    values = np.array([r["gain"] for r in ordered])
    return dict(test=rows[0]["test"], metric=metric, wheels=len(rows),
                positive=int(sum(values > 0)), mean=values.mean(),
                lower=values[:mid].mean(), upper=values[mid:].mean(),
                split_tied=ordered[mid-1][metric] == ordered[mid][metric])


def run(bundle, path, exp2, seed=20261214, archive=None):
    pairs = E2 if exp2 else E3
    groups = {c for pair in pairs for c in pair}
    names = {c: [] for c in groups}
    matrices = {}
    if len(bundle["wheels"]) != len(bundle["similarity"]):
        raise ValueError("Missing matrices")
    for key, x in zip(bundle["wheels"], bundle["similarity"]):
        c, obj = key.split("/")
        if c not in groups or not obj or key in matrices:
            raise ValueError(f"Unexpected or duplicate wheel {key}")
        matrices[key] = 1-distances(x, "similarity")
        names[c].append(obj)
    for c in groups:
        names[c].sort()
        if len(names[c]) < 2:
            raise ValueError(f"Missing wheels for {c}")
    if exp2 and names["state"] != names["exemplar"]:
        raise ValueError("E2 object sets differ")
    trials = load_trials(path, names)
    grid = np.arange(1601 if exp2 else 801)*.025
    order = 128 if exp2 else 96
    linear = table(LINEAR, grid, order)
    rows, summary = [], []
    for a,b in pairs:
        blocks = paired_arrays(trials, names, (a,b), exp2)
        folds = folds_for(len(names[a]), seed) if exp2 else None
        tables = {}
        for c in (a,b):
            if archive:
                m = np.load(archive/(c+".npy"), allow_pickle=False)
                m = 1-distances(m, "similarity")
            else:
                m = np.mean([matrices[c+"/"+o] for o in names[c]], axis=0)
            tables[c] = table(m, grid, order)
        for src,dst in [(a,b),(b,a)]:
            train = blocks[src][0]
            test, objects = blocks[dst]
            base = transfer(linear, linear, train, test, folds)
            empirical = transfer(tables[src], tables[dst], train, test, folds)
            subset = []
            for j,obj in enumerate(names[dst]):
                mask = objects == obj
                d = 1-matrices[dst+"/"+obj]
                step = d[I,J]
                if step.mean() <= 1e-12:
                    raise ValueError(f"No adjacent variation in {dst}/{obj}")
                subset.append(dict(train=src, test=dst, object=obj, trials=int(mask.sum()),
                    fold=int(folds[j]+1) if exp2 else "", mean_distance=d[PAIRS].mean(),
                    mean_step=step.mean(), mean_other=step[:-1].mean(), step_cv=step.std()/step.mean(),
                    baseline_nll=base[mask].mean(), empirical_nll=empirical[mask].mean(),
                    gain=(base[mask]-empirical[mask]).mean()))
            rows.extend(subset)
            for metric in (["mean_distance"] if exp2 else ["mean_step","mean_other","step_cv"]):
                summary.append(summarize(subset, metric))
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["e2","e3"])
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--averages", type=Path, help="Override fixed model averages only")
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    with np.load(args.matrices, allow_pickle=False) as data:
        rows, summary = run(data, args.trials, args.experiment=="e2", args.seed, args.averages)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, result in [("scores",rows),("summary",summary)]:
        write_csv(args.output/(name+".csv"), result, list(result[0]))
    print(f"{len(rows)} wheels, {sum(r['trials'] for r in rows)} trials")


if __name__ == "__main__":
    main()
