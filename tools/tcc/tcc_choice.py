"""Choice probabilities for Gaussian and Gumbel Target Confusability Competition."""
import numpy as np
from scipy.special import log_ndtr, logsumexp, roots_hermitenorm


def choice_probabilities(similarities, sensitivity, noise="gaussian", order=128):
    """Return choice probabilities for each target row of a similarity matrix.

    Similarities are indexed by target row and candidate column. Sensitivity
    multiplies the similarities on their supplied scale. Gaussian familiarity
    noise has unit variance. Gumbel familiarity noise has unit scale.
    """
    matrix = np.asarray(similarities, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) < 1 or not np.isfinite(matrix).all():
        raise ValueError("Provide a finite, nonempty target-by-candidate matrix.")
    if not np.isfinite(sensitivity) or sensitivity < 0:
        raise ValueError("Sensitivity must be finite and nonnegative.")
    if noise == "gumbel":
        logits = sensitivity * (matrix - matrix.max(axis=1, keepdims=True))
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    if noise != "gaussian":
        raise ValueError("Noise must be 'gaussian' or 'gumbel'.")
    if not isinstance(order, int) or not 1 <= order <= 256:
        raise ValueError("Quadrature order must be an integer from 1 to 256.")
    nodes, weights = roots_hermitenorm(order)
    differences = matrix[:, :, None] - matrix[:, None, :]
    thresholds = sensitivity * differences[..., None] + nodes
    log_cdfs = log_ndtr(thresholds)
    diagonal = np.arange(matrix.shape[1])
    log_cdfs[:, diagonal, diagonal, :] = 0
    log_probabilities = logsumexp(log_cdfs.sum(axis=2) + np.log(weights), axis=-1)
    return np.exp(log_probabilities) / np.sqrt(2 * np.pi)
