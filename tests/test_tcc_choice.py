import unittest

import numpy as np
from scipy.special import ndtr

from tools.tcc.tcc_choice import choice_probabilities


class ChoiceProbabilityTests(unittest.TestCase):
    def test_gaussian_two_choice_matches_analytic_probability(self):
        similarity = np.array([[1.0, 0.3], [0.3, 1.0]])
        probability = choice_probabilities(similarity, 2.0)
        np.testing.assert_allclose(np.diag(probability), ndtr(1.4 / np.sqrt(2)), atol=1e-12)
        np.testing.assert_allclose(probability.sum(axis=1), 1.0, atol=1e-12)

    def test_zero_sensitivity_is_uniform(self):
        for noise in ("gaussian", "gumbel"):
            probability = choice_probabilities(np.eye(10), 0.0, noise)
            np.testing.assert_allclose(probability, 0.1, atol=1e-12)

    def test_gumbel_matches_two_choice_logistic(self):
        probability = choice_probabilities([[1.0, 0.0]], 2.0, "gumbel")
        self.assertAlmostEqual(probability[0, 0], 1 / (1 + np.exp(-2)))


if __name__ == "__main__":
    unittest.main()
