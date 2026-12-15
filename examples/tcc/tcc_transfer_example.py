"""Fit TCC to a synthetic source condition and predict a held-out condition."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from tools.tcc.tcc_choice import choice_probabilities


def wheel_similarity(size, shared_component, spacing_jitter):
    """Build cosine similarities between unit vectors on a synthetic wheel."""
    angle = np.arange(size) * (2 * np.pi / size)
    angle += spacing_jitter * np.sin(angle)
    return shared_component + (1 - shared_component) * np.cos(angle[:, None] - angle)


def simulate_counts(similarity, sensitivity, trials_per_target, noise, rng):
    probabilities = choice_probabilities(similarity, sensitivity, noise)
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-10, rtol=0):
        raise ArithmeticError("Choice probabilities do not sum to one.")
    return np.stack([rng.multinomial(trials_per_target, row) for row in probabilities])


def negative_log_likelihood(similarity, sensitivity, counts, noise):
    """Score only categories with observed responses."""
    probabilities = choice_probabilities(similarity, sensitivity, noise)
    observed = counts > 0
    with np.errstate(divide="ignore"):
        return float(-np.dot(counts[observed], np.log(probabilities[observed])))


def fit_source(similarity, counts, noise):
    """Fit one nonnegative sensitivity on the source counts alone."""
    def objective(value):
        return negative_log_likelihood(similarity, value, counts, noise)

    fit = minimize_scalar(objective, bounds=(0, 12), method="bounded",
                          options={"xatol": 1e-6})
    if not fit.success:
        raise RuntimeError(f"Sensitivity fit failed: {fit.message}")
    return min((0.0, float(fit.x), 12.0), key=objective)


def run_example(seed=2026, trials_per_target=300, noise="gaussian"):
    """Generate counts, fit each model in condition A, and score condition B."""
    if trials_per_target < 1:
        raise ValueError("Trials per target must be positive.")
    rng = np.random.default_rng(seed)
    known_sensitivity = 2.4
    size = 10
    source = wheel_similarity(size, shared_component=0.30, spacing_jitter=0.20)
    heldout = wheel_similarity(size, shared_component=0.58, spacing_jitter=0.55)
    source_counts = simulate_counts(source, known_sensitivity, trials_per_target, noise, rng)
    heldout_counts = simulate_counts(heldout, known_sensitivity, trials_per_target, noise, rng)

    positions = np.arange(size)
    gap = np.abs(positions[:, None] - positions)
    linear = 1 - np.minimum(gap, size - gap) / (size // 2)
    fits = {}
    for label, source_matrix, heldout_matrix in (
        ("synthetic_cosine", source, heldout),
        ("linear_distance", linear, linear),
    ):
        sensitivity = fit_source(source_matrix, source_counts, noise)
        fits[label] = {
            "source_fitted_sensitivity": sensitivity,
            "source_nll_per_trial": negative_log_likelihood(
                source_matrix, sensitivity, source_counts, noise
            ) / int(source_counts.sum()),
            "heldout_nll_per_trial": negative_log_likelihood(
                heldout_matrix, sensitivity, heldout_counts, noise
            ) / int(heldout_counts.sum()),
        }
    return {
        "data": "synthetic",
        "noise": noise,
        "seed": seed,
        "trials_per_target": trials_per_target,
        "generating_sensitivity": known_sensitivity,
        "source_trials": int(source_counts.sum()),
        "heldout_trials": int(heldout_counts.sum()),
        "fits": fits,
        "heldout_gain_nats_per_trial": (
            fits["linear_distance"]["heldout_nll_per_trial"]
            - fits["synthetic_cosine"]["heldout_nll_per_trial"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--trials-per-target", type=int, default=300)
    parser.add_argument("--noise", choices=("gaussian", "gumbel"), default="gaussian")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    args = parser.parse_args()
    if args.seed < 0 or args.trials_per_target < 1:
        parser.error("Use a nonnegative seed and a positive trial count.")
    report = json.dumps(run_example(args.seed, args.trials_per_target, args.noise), indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
