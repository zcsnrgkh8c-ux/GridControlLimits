"""Replay pre-existing four-fold JEPA checkpoints with and without the new cutoff."""
from __future__ import annotations

import numpy as np
from evals.phase_jepa.model import predict
from .dataset import FEEDERS, PREVIOUS, OUT, read, digest
from .leaveout import partition, groups_for
from .train import SEEDS, check_lock, retain_cut, write
from .evaluate import performance


def main():
    check_lock()
    manifest=read(PREVIOUS/"checkpoints"/"manifest.json")
    raw=read(PREVIOUS/"results.json")["original"]["overall"]
    earlier=read(PREVIOUS/"calibration.json")["jepa"]
    all_blocks,outputs=[],[]
    masks={"zero":[], "previous_threshold":[], "current_calibration":[]}
    report={}
    for held in FEEDERS:
        _,cal,test=partition(held)
        folder=PREVIOUS/"checkpoints"/held
        fit=read(folder/"fit.json")
        if any(x[0]==held for x in fit["training_blocks"]):
            raise RuntimeError("Held feeder in historical training set")
        ws=[]
        for seed in SEEDS:
            filename=f"jepa_{seed}.npz"
            if digest(folder/filename)!=manifest["models"][held+"/"+filename]:
                raise RuntimeError("Changed historical weights")
            with np.load(folder/filename,allow_pickle=False) as saved:
                ws.append(dict(saved))
        def infer(panel):
            return np.mean([np.concatenate([predict(w,b.inp) for b in panel]) for w in ws],axis=0)
        a=retain_cut(infer(cal),np.concatenate([b.allowed for b in cal]))
        logits=infer(test)
        all_blocks.extend(test)
        outputs.append(logits)
        masks["zero"].append(logits>=0)
        masks["current_calibration"].append(logits>=a)
        masks["previous_threshold"].append(logits>=earlier["thresholds"][held]["cutoff"])
        report[held]=dict(cutoff=a)
    valid=np.concatenate([b.allowed for b in all_blocks])
    for name,mask in masks.items():
        report[name]=performance(valid,np.concatenate(mask),np.concatenate(outputs),list(groups_for(all_blocks)))
        print(name,[report[name][k] for k in ("wrong_share","miss","error","hard_pct")])
    for k in ("fp","fn"):
        assert report["zero"][k]==raw["sets"]["jepa"][k]
        assert report["previous_threshold"][k]==earlier["original"]["overall"][k]
    assert report["zero"]["top1"]==raw["methods"]["jepa"]["hard_passed"]
    write(OUT/"historical.json",report)


if __name__=="__main__":
    main()
