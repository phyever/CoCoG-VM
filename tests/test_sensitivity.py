from pathlib import Path
import tempfile
import unittest
import numpy as np
from tools.representations.build_similarity import bundle
from tools.sensitivity.sensitivity import (LINEAR, folds_for, load_trials, paired_arrays, summarize,
                         table, transfer)
from tools.tcc.tcc_choice import choice_probabilities


class SensitivityTests(unittest.TestCase):
    def test_bundle_order_and_means(self):
        data = bundle([("a/y", np.eye(10)), ("a/x", np.ones((10,2)))])
        self.assertEqual(list(data["wheels"]), ["a/x","a/y"])
        np.testing.assert_allclose(data["averages"][0], (np.eye(10)+1)/2)
        np.testing.assert_allclose(data["rdm"], 1-data["similarity"])

    def test_duplicate_wheel(self):
        with self.assertRaises(ValueError):
            bundle([("a/x", np.eye(10))]*2)

    def test_folds(self):
        folds = folds_for(70, 20261214)
        np.testing.assert_array_equal(np.bincount(folds), np.full(7,10))
        np.testing.assert_array_equal(folds, folds_for(70, 20261214))
        with self.assertRaises(ValueError):
            folds_for(69, 1)

    def test_held_out_response_cannot_affect_fit(self):
        # Source errors on object zero change the fit only when it is included.
        logp = np.zeros((3,100))
        logp[1,1] = -1
        logp[0,2] = -2
        logp[2,:] = -10
        train = np.array([[1,2,0,0,0,0,0]])
        test = np.ones_like(train)
        def run():
            return transfer(logp,logp,train,test,np.arange(7))
        first = run()
        train[0,0] = 2
        other = run()
        self.assertEqual(first[0,0], other[0,0])
        self.assertNotEqual(first[0,1], other[0,1])

    def test_gaussian_reference(self):
        t = table(LINEAR, np.array([0.,2.4]), 96)
        np.testing.assert_allclose(np.exp(t[0]), .1)
        np.testing.assert_allclose(np.exp(t[1]).reshape(10,10),
                                   choice_probabilities(LINEAR,2.4), atol=1e-12)

    def test_odd_split_equal_wheel_weight(self):
        rows = [dict(object=str(i), gain=i, test="a", distance=i, trials=2**i)
                for i in range(5)]
        stats = summarize(rows, "distance")
        self.assertEqual((stats["lower"],stats["upper"]), (.5,3.))

    def test_bad_image_index(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"trials.csv"
            path.write_text("participant,condition,object,target,chosen\n1,a,x,0,10\n")
            with self.assertRaises(ValueError):
                load_trials(path, {"a":["x"]})

    def test_unmatched_participants(self):
        with self.assertRaises(ValueError):
            paired_arrays({"a":{"1":[]},"b":{"2":[]}}, {}, ("a","b"), False)


if __name__ == "__main__":
    unittest.main()
