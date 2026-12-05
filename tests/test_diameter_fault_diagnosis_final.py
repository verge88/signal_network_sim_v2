import sys,unittest
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_final as V
class FinalProtocolTests(unittest.TestCase):
    def test_scale_and_seeds(self):
        cal={V.seed("cal",f,r,i) for f in V.FAMILIES for r in V.CAL_REPEATS for i in range(3)}
        tst={V.seed("test",f,r,i) for f in V.FAMILIES for r in V.REPEATS for i in range(3)}
        self.assertEqual(len(cal),30);self.assertEqual(len(tst),525)
        self.assertFalse(cal&tst);self.assertEqual(V.N_TEST*V.HOURS,3150)
        self.assertEqual(V.N_VIEWS,1225);self.assertEqual(V.N_JOBS,175)
        self.assertFalse(tst&{V.E.seed("test",f,r,i) for f in V.FAMILIES for r in V.E.REPEATS for i in range(3)})
    def test_paired_bootstrap(self):
        rows=[]
        for f in V.FAMILIES:
            for r in V.REPEATS:
                for n in V.NAMES:
                    rows.append(dict(model=n,test_family=f,replicate=r,fault_recall=.8+.001*r,
                        normal_fpr=.003+.00001*r,attack_recall=.94,mixed_recall=.81,macro_f1=.9))
        ci,d=V.bootstrap(pd.DataFrame(rows))
        self.assertEqual(len(ci),len(V.NAMES)*5)
        np.testing.assert_allclose(d[["mean_delta","lo","hi"]],0.,atol=1e-12)
    def test_recursive_manifest(self):
        self.assertEqual(V.previous_seeds({"calibration_seeds":[1,2],"source_manifest":{"training_world_seeds":[3]}}),{1,2,3})
if __name__=="__main__":unittest.main()
