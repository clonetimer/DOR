"""R1 research-only policy tests; do not imply deployment qualification."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
P = Path(__file__).resolve().parents[1] / "src/dor/multi_action_policy.py"
spec = importlib.util.spec_from_file_location("r1_policy", P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class R1PolicyTests(unittest.TestCase):
    def test_cost_sensitive(self):
        L = m.cost_matrix(3)
        self.assertEqual(m.decide([[.7,.25,.05]], L)[0], 1)
    def test_invalid_probability(self):
        for p in ([[.8,.8]], [[float("nan"),.5]], [[-1,2]]):
            with self.assertRaises(ValueError): m.decide(p,m.cost_matrix(2))
    def test_positive_stop(self):
        self.assertEqual(m.allocate([[.8,.2],[.4,.6]],["x","y"],{"a":[.2,-1],"b":[.1,-2]},{"a":.1,"b":.1},2,"positive"),{"x":"a"})
    def test_budget_zero_and_equal_cost(self):
        self.assertEqual(m.allocate([[.5,.5]],["a"],{"x":[1],"y":[2]},{"x":.1,"y":.1},0),{})
        with self.assertRaises(ValueError):
            m.allocate([[.5,.5]],["a"],{"x":[1],"y":[2]},{"x":1,"y":2},1)
    def test_gain_estimator(self):
        p=np.array([[.99,.01],[.99,.01]])
        q=np.array([[.01,.99],[.99,.01]])
        est=m.GainEstimator().fit(p,{"a":q},[1,0],m.cost_matrix(2))
        self.assertGreater(est.predict(p)["a"][0],0)
    def test_seeded_random_reproducibility(self):
        p=np.tile([.7,.3],(10,1))
        args=(p,list(map(str,range(10))),{"a":[1]*10,"b":[1]*10},{"a":.1,"b":.1},4,"random",17)
        self.assertEqual(m.allocate(*args),m.allocate(*args))
        self.assertEqual(len(m.allocate(*args)),4)
    def test_one_action_per_case(self):
        p=np.tile([.7,.3],(3,1))
        result=m.allocate(p,["a","b","c"],{"x":[1,2,3],"y":[3,2,1]},{"x":.1,"y":.1},2)
        self.assertEqual(result,{"a":"y","c":"x"})

if __name__ == "__main__": unittest.main()
