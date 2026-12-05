"""Reproduce the exact link-degradation exclusion on old fit/validation seeds."""
import json
from run_fault_stable import load,SPLITS
from sip_fault_stable import StableDetector


def main():
    train=load(SPLITS["train"],"train","link_degradation")
    val=load(SPLITS["validation"],"validation","link_degradation")
    results={}
    for use_ticd in (True,False):
        m=StableDetector(use_ticd=use_ticd).fit(train).calibrate(val)
        result={"heads":m.head_calibration,"guard":m.guard_validation,
                "final":m.final_calibration,"thresholds":m.thresholds.tolist(),"margin":m.margin}
        results[str(use_ticd)]=result
        print(json.dumps(results,indent=2),flush=True)
        assert max(m.thresholds)+m.margin<1
        assert m.final_calibration["class_recall"]["attack"]>0
        assert m.final_calibration["class_recall"]["mixed"]>0
        assert m.final_calibration["head_recall"]["attack_pure"]>0
        assert m.final_calibration["head_recall"]["attack_mixed"]>0
    print("Nondegenerate attribution regression passed.")


if __name__=="__main__":
    main()
