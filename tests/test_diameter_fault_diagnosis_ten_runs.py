import unittest,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_ten_runs as T
class TenRunsTest(unittest.TestCase):
    def test_seed_separation(self):
        seeds={T.seed(t,f,r,i) for t in T.TRIALS for f in T.FAMILIES for r in T.REPEATS for i in range(3)}
        self.assertEqual(len(seeds),5250)
        self.assertFalse(seeds&T.ORIGINAL_SEEDS)
        self.assertEqual(len(seeds)*T.HOURS,31500)
        self.assertEqual(T.N_VIEWS*len(T.TRIALS),12250)
    def test_sample_sd(self):
        x=pd.DataFrame({"trial":T.TRIALS,"a":np.arange(10,dtype=float)})
        q=T.summarize_runs(x,[],["a"])
        self.assertAlmostEqual(q.a_mean.iloc[0],4.5)
        self.assertAlmostEqual(q.a_std.iloc[0],np.std(np.arange(10),ddof=1))
        with self.assertRaises(AssertionError):T.summarize_runs(x.iloc[:-1],[],["a"])
        with self.assertRaises(AssertionError):T.summarize_runs(pd.concat([x,x.iloc[:1]]),[],["a"])
    def test_per_group(self):
        x=pd.DataFrame([dict(trial=t,kind=k,value=t if k=="a" else 2*t) for t in T.TRIALS for k in ("a","b")])
        q=T.summarize_runs(x,["kind"],["value"]).set_index("kind")
        self.assertAlmostEqual(q.loc["b","value_std"],2*q.loc["a","value_std"])
        with self.assertRaises(AssertionError):T.summarize_runs(x.iloc[:-1],["kind"],["value"])
if __name__=="__main__":unittest.main()
