"""Compare TCC predictions for synthetic wheels with controlled spacing."""
import argparse
import csv
from pathlib import Path

import numpy as np

from tools.tcc.tcc_choice import choice_probabilities


def wheel_angles(size, scenario, severity):
    """Keep wheel order and vary the angles at selected positions."""
    angles = 2 * np.pi * np.arange(size) / size
    step = 2 * np.pi / size
    if scenario == "local_cluster":
        angles[:3] = angles[1] + (angles[:3] - angles[1]) * (1 - 0.9 * severity)
    elif scenario == "near_duplicate":
        angles[1] -= 0.98 * severity * step
    elif scenario != "uniform":
        raise ValueError(f"Unknown scenario: {scenario}")
    return angles


def cosine_matrix(angles, shared_component):
    distances = angles[:, None] - angles
    return shared_component + (1 - shared_component) * np.cos(distances)


def simulate(sensitivity, noise):
    size = 10
    shared = 0.40
    indices = np.arange(size)
    offsets = np.arange(-size // 2, size // 2)
    upper = np.triu_indices(size, 1)
    base = cosine_matrix(wheel_angles(size, "uniform", 0), shared)
    baseline = choice_probabilities(base, sensitivity, noise)
    summaries, predictions = [], []
    scenarios = [("uniform", 0.0)]
    scenarios.extend((scenario, severity)
                     for scenario in ("local_cluster", "near_duplicate")
                     for severity in (0.25, 0.50, 0.75, 1.0))
    for scenario, severity in scenarios:
        angles = wheel_angles(size, scenario, severity)
        similarity = cosine_matrix(angles, shared)
        probs = choice_probabilities(similarity, sensitivity, noise)
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-10, rtol=0):
            raise ArithmeticError("Choice probabilities do not sum to one.")
        distance = 1 - similarity
        accuracy = probs.diagonal()
        summaries.append(dict(
            scenario=scenario, severity=severity, noise=noise, sensitivity=sensitivity,
            mean_pairwise_distance=distance[upper].mean(),
            min_pairwise_distance=distance[upper].min(),
            mean_accuracy=accuracy.mean(),
            min_target_accuracy=accuracy.min(),
            max_target_accuracy=accuracy.max(),
            mean_tv_from_uniform=(np.abs(probs - baseline).sum(axis=1) / 2).mean(),
        ))
        for target in indices:
            for offset in offsets:
                response = (target + offset) % size
                predictions.append(dict(
                    scenario=scenario, severity=severity, noise=noise, sensitivity=sensitivity,
                    target=target, response=response, signed_offset=offset,
                    similarity=similarity[target, response], probability=probs[target, response],
                ))
    return summaries, predictions


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", type=float, default=2.4)
    parser.add_argument("--noise", choices=("gaussian", "gumbel"), default="gaussian")
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.sensitivity) or not 0 <= args.sensitivity <= 12:
        parser.error("Use a finite sensitivity from 0 to 12 for this example.")
    summaries, predictions = simulate(args.sensitivity, args.noise)
    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = args.outdir / f"geometry_summary_{args.noise}.csv"
    output = args.outdir / f"geometry_predictions_{args.noise}.csv"
    write_rows(summary, summaries)
    write_rows(output, predictions)
    print(f"Wrote {len(summaries)} scenarios to {summary}")
    print(f"Wrote {len(predictions)} choice probabilities to {output}")


if __name__ == "__main__":
    main()
