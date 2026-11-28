"""Exact budget optimizer tests, using synthetic exhaustive comparisons."""
import importlib.util
from pathlib import Path
import itertools
import unittest
import numpy as np
P=Path(__file__).resolve().parents[1]/"src/dor/r1_cost_budget_policy.py"
spec=importlib.util.spec_from_file_location("r1_cost",P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class R1CostTests(unittest.TestCase):
    def test_exhaustive(self):
        rng=np.random.default_rng(17)
        for _ in range(30):
            ids=list("abcd");g={"h":rng.normal(size=4),"a":rng.normal(size=4)};cost={"h":1,"a":2}
            for budget in range(9):
                ans=m.maximize_net_gain(ids,g,cost,budget)
                brute=max(sum(g[a][i]-.1*cost[a] for i,a in enumerate(actions) if a) for actions in itertools.product([None,"h","a"],repeat=4) if sum(cost[a] for a in actions if a)<=budget)
                self.assertAlmostEqual(ans["predicted_net_gain"],brute)
                self.assertLessEqual(ans["spend_units"],budget)
    def test_stop_and_availability(self):
        x=m.maximize_net_gain(["x","y"],{"h":[1.,-.1],"a":[5.,-.1]},{"h":1,"a":2},2,allowed={"h":[True,True],"a":[False,True]})
        self.assertEqual(x["actions"],{"x":"h"})
        self.assertEqual(x["spend_units"],1)
    def test_tie_prefers_less_spend(self):
        r=m.maximize_net_gain(["x"],{"h":[1.1],"a":[1.2]},{"h":1,"a":2},2)
        self.assertEqual(r["actions"],{"x":"h"})
    def test_zero_budget(self):
        self.assertEqual(m.maximize_net_gain(["x"],{"a":[5.]},{"a":2},0)["actions"],{})
    def test_invalid(self):
        for cost,budget in [({"a":0},1),({"a":1.5},1),({"a":1},-1)]:
            with self.assertRaises(ValueError): m.maximize_net_gain(["x"],{"a":[1.]},cost,budget)
        with self.assertRaises(ValueError): m.maximize_net_gain(["x"],{"a":[float("nan")]},{"a":1},1)
if __name__=="__main__": unittest.main()
