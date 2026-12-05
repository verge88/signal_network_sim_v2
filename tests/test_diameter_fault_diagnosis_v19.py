import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v19 as V
import diameter_fault_diagnosis_v18 as Old

class FaultV19Tests(unittest.TestCase):
    def test_schedule_replaces_only_cache_family(self):
        config=V.P.S.SimulationConfig(seed=200101,duration_hours=V.P.HOURS)
        original,a,n=V.P.schedule(config)
        events,b,m=V.schedule(config)
        self.assertEqual(len(events),len(original))
        self.assertEqual(len(a),len(b));self.assertEqual(len(n),len(m))
        for x,y in zip(original,events):
            self.assertEqual(y,V.replace(x,fault=V.NEW_FAULT) if x.fault=="report_cache_stall" else x)
        self.assertEqual(sum(e.fault==V.NEW_FAULT and e.attack=="none" for e in events),3)
        self.assertEqual(sum(e.fault==V.NEW_FAULT and e.attack!="none" for e in events),1)
        self.assertFalse(any(e.fault=="report_cache_stall" for e in events))
    def test_leave_family_out_removes_mechanism(self):
        config=V.P.S.SimulationConfig(seed=200101,duration_hours=V.P.HOURS)
        events,_,_=V.schedule(config)
        for f in V.FAULTS:
            out=V.omit_family(events,f)
            self.assertEqual(len(out),len(events)-3)
            self.assertFalse(any(e.fault==f for e in out))
            self.assertEqual([(x.eid,x.attack,x.node,x.start,x.stop) for x in events if x.attack!="none"],
                             [(x.eid,x.attack,x.node,x.start,x.stop) for x in out if x.attack!="none"])
    def test_interface_expected_rates_preserved(self):
        node=SimpleNamespace(interface_dist={"S6a":.55,"Gx":.25,"Rx":.1,"S13":.05,"Other":.05})
        original={"base_rate_mult":2.,"iface_dist":{"S6a":.8},"s6a_dist":{"AIR":.4}}
        q=V.attenuate_interface(node,original,1.)
        initial=dict(node.interface_dist);initial.update(original["iface_dist"])
        for k,w in initial.items():
            before=2.*w/sum(initial.values())
            after=q["base_rate_mult"]*q["iface_dist"][k]/sum(q["iface_dist"].values())
            self.assertAlmostEqual(after,before*(.1 if k=="S6a" else 1.))
        self.assertEqual(original["iface_dist"],{"S6a":.8})
        self.assertEqual(q["s6a_dist"],original["s6a_dist"])
        self.assertEqual(node.interface_dist["S6a"],.55)
    def test_recovery_modes_and_seeds(self):
        self.assertEqual(sum(V.outage_active("nominal",i) for i in range(20)),20)
        self.assertEqual(sum(V.outage_active("intermittent",i) for i in range(20)),12)
        self.assertEqual(sum(V.outage_active("fast",i) for i in range(20)),12)
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={Old.seed_for(r,p) for r in Old.RUNS for p in Old.PHASES}
        self.assertEqual(len(a),35);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
