import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v27 as V
class FaultV27Tests(unittest.TestCase):
    def test_schedule_and_disjoint_seeds(self):
        for run in V.RUNS:
            cfg=V.P.S.SimulationConfig(seed=V.seed_for(run,V.TEST[0]),duration_hours=V.P.HOURS)
            old,attacks,normals=V.schedule(cfg)
            self.assertEqual(len(old),26)
            signatures=[]
            for novel in V.NEW:
                es,a,n=V.schedule(cfg,novel)
                self.assertEqual(len(es),29);self.assertEqual(a,attacks);self.assertEqual(n,normals)
                self.assertEqual(sum(e.fault==novel and e.attack=="none" for e in es),3)
                self.assertEqual(sum(e.fault==novel and e.attack!="none" for e in es),1)
                signatures.append([(e.node,e.start,e.stop,e.attack,"novel" if e.fault==novel else e.fault,e.strength) for e in es])
                for e in es:
                    for f in es:
                        if e.eid!=f.eid and e.node==f.node:self.assertTrue(e.stop<=f.start or f.stop<=e.start)
            self.assertTrue(all(x==signatures[0] for x in signatures))
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.D.seed_for(r,p) for r in V.D.RUNS for p in V.D.PHASES}
        self.assertEqual(len(a),45);self.assertFalse(a&b)
    def test_traffic_changes(self):
        node=SimpleNamespace(interface_dist={"S6a":.55,"Gx":.25,"Rx":.2},
                             s6a_command_dist={"a":.7,"b":.3},gx_command_dist={"c":.5,"d":.5})
        p={"base_rate_mult":2.}
        q=V.changed_traffic(node,p,"service_activity_collapse",1.)
        self.assertAlmostEqual(q["base_rate_mult"],.1)
        self.assertEqual(p,{"base_rate_mult":2.})
        q=V.changed_traffic(node,p,"routing_misallocation",.5)
        self.assertAlmostEqual(sum(q["iface_dist"].values()),1.)
        self.assertLess(q["iface_dist"]["S6a"],.55);self.assertEqual(q["base_rate_mult"],2.)
        q=V.changed_traffic(node,p,"command_mix_shift",.5)
        self.assertAlmostEqual(sum(q["s6a_dist"].values()),1.)
        self.assertLess(q["s6a_dist"]["a"],.7);self.assertNotIn("iface_dist",q)
        self.assertEqual(node.s6a_command_dist,{"a":.7,"b":.3})
    def test_all_known_only_before_test(self):
        for phase in V.TRAIN+V.CAL:
            c=V.P.S.SimulationConfig(seed=V.seed_for(1,phase),duration_hours=V.P.HOURS)
            e,_,_=V.schedule(c)
            self.assertEqual({x.fault for x in e if x.fault!="none"},set(V.KNOWN))
if __name__=="__main__":unittest.main()
