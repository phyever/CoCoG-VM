"""Image-only diagnostics for ordered, closed ten-image wheels."""
import numpy as np
from scipy.stats import spearmanr

N = 10
I = np.arange(N)
J = (I + 1) % N
PAIRS = np.triu_indices(N, 1)
GAP = PAIRS[1] - PAIRS[0]
ARC = np.minimum(GAP, N - GAP)


def distances(values, kind="embedding"):
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or len(x) != N or not np.isfinite(x).all():
        raise ValueError("Expected ten finite rows in wheel order.")
    if kind == "embedding":
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if not (norm > 0).all():
            raise ValueError("Zero-length embedding.")
        unit = x / norm
        x = 1 - unit @ unit.T
    elif kind == "similarity":
        x = 1 - x
    elif kind != "distance":
        raise ValueError("Unknown input type.")
    if (x.shape != (N, N) or not np.allclose(x, x.T, atol=1e-6, rtol=0)
            or np.abs(x.diagonal()).max() > 1e-6 or x.min() < -1e-6 or x.max() > 2.000001):
        raise ValueError("Expected symmetric cosine distances in [0,2] with zero diagonal.")
    d = np.clip((x + x.T) / 2, 0, 2)
    np.fill_diagonal(d, 0)
    return d


def fidelity(target, observed):
    """Compare matched concept coordinates, allowing different scales per axis."""
    a, b = [np.asarray(v, dtype=float) for v in (target, observed)]
    if any(v.shape != (10, 2) or not np.isfinite(v).all() for v in (a, b)):
        raise ValueError("Supply two finite 10 by 2 coordinate arrays.")
    return [float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None
            for x, y in zip(a.T, b.T)]


def assess(values, kind="embedding", *, low=None, high=None, min_pair=None,
           max_cv=None, max_jump=None, outlier_z=None, min_rho=None):
    """Bounds low/high apply to cosine SIMILARITY. Other pair metrics use distance."""
    for v, a, b in [(low,-1,1), (high,-1,1), (min_pair,0,2), (max_cv,0,np.inf),
                    (max_jump,0,2), (outlier_z,0,np.inf), (min_rho,-1,1)]:
        if v is not None and (not np.isfinite(v) or not a <= v <= b):
            raise ValueError("Invalid threshold.")
    if low is not None and high is not None and low > high:
        raise ValueError("Lower similarity bound exceeds upper bound.")
    d = distances(values, kind)
    step, pairs = d[I, J], d[PAIRS]
    jump = np.abs(step - np.roll(step, -1))
    cv = float(step.std() / step.mean()) if step.mean() > 1e-12 else None
    # Preserve theoretical ties in the synthetic regular wheel despite roundoff.
    ranked = pairs.round(12)
    rho = float(spearmanr(ranked, ARC).statistic) if np.ptp(ranked) else None
    means = d.sum(1) / 9
    delta = means - np.median(means)
    mad = np.median(abs(delta))
    z = delta / (1.4826 * mad) if mad > 1e-12 else None
    flags = []
    def flag(reason, indices, score):
        flags.append(dict(reason=reason, indices="-".join(map(str, indices)), value=score))
    for i, j, sim in zip(I, J, 1-step):
        if low is not None and sim < low - 1e-12:
            flag("low_similarity", [i,j], sim)
        if high is not None and sim > high + 1e-12:
            flag("high_similarity", [i,j], sim)
        if max_jump is not None and jump[i] > max_jump:
            flag("step_change", [i,j,J[j]], jump[i])
    for i, j, dist in zip(*PAIRS, pairs):
        if dist <= 1e-12 or (min_pair is not None and dist < min_pair):
            flag("coincident" if dist <= 1e-12 else "close_pair", [i,j], dist)
    if max_cv is not None and cv is not None and cv > max_cv:
        flag("step_cv", [], cv)
    if min_rho is not None and (rho is None or rho < min_rho):
        flag("circular_rank", [], rho)
    if outlier_z is not None:
        for i in I:
            if z is None and delta[i] > 1e-12:
                flag("above_median_zero_mad", [i], means[i])
            elif z is not None and z[i] > outlier_z:
                flag("outlier", [i], z[i])
    metrics = dict(mean_distance=pairs.mean(), min_pair_distance=pairs.min(),
                   min_step=step.min(), max_step=step.max(), mean_step=step.mean(),
                   step_cv=cv, mean_jump=jump.mean(), max_jump=jump.max(),
                   max_image_distance=means.max(), max_z=None if z is None else z.max(),
                   circular_rho=rho, flags=len(flags))
    return metrics, flags, d
