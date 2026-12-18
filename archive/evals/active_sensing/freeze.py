"""Seal derived choices and upstream artifacts before opening fresh_risk."""
import json
from pathlib import Path
import sys
from importlib.metadata import version

import numpy as np

from evals.constraint_regions import train as heads_train
from evals.graph_regions import train as local_train
from evals.phase_jepa.data import ROOT,digest,read
from .build import write
from .evaluate import evaluate
from .grids import DESIGN,OUT,validate_shapes,jobs
from .models import MODELS,SEEDS
from .risk import TRAIN, WEIGHTS

HERE=Path(__file__).resolve().parent


def provenance():
    files=[*HERE.glob("*.py"),HERE/"protocol.md",HERE/"README.md"]
    files += [OUT/"calibration.json",OUT/"cal_results.json",OUT/"cal_blocks.csv",
              WEIGHTS,OUT/"risk.json",local_train.LOCK,heads_train.LOCK]
    for split in (*TRAIN,"cal"):
        files.extend(OUT/"packets"/(split+ext) for ext in (".json",".npz"))
    files += [heads_train.weight_file("heads",s) for s in SEEDS]
    files += [local_train.MODELS/f"local_{s}.npz" for s in SEEDS]
    files += [ROOT/"voltpilot"/n for n in ("engine.py","standards.py","schemas.py","feeders/registry.py")]
    files.extend((ROOT/"voltpilot"/"standards_data").glob("*.yaml"))
    return {f.relative_to(ROOT).as_posix():digest(f) for f in sorted(files)}


def derive(cal):
    def rank(sensor):
        m=cal["methods"]["fixed_"+"abc"[sensor]+"_local"]
        return (m["served_kw"],-m["wrong_share"],-m["error"],-sensor)
    best=max(range(3),key=rank)
    return dict(best_fixed_sensor=best,best_fixed_selection="maximum cal served_kw; ties: wrong_share, error, A/B/C",
                models=MODELS,seeds=SEEDS,python=sys.version.split()[0],numpy=np.__version__,
                dss=version("dss-python"),topologies=validate_shapes(),held_out=list(DESIGN),
                conditions=list(jobs()),hashes=provenance())


def check(lock,expected):
    # Canonical JSON also checks types and all derived fields, not just file hashes.
    if json.dumps(lock,sort_keys=True)!=json.dumps(expected,sort_keys=True):
        raise RuntimeError("Frozen baseline, experiment configuration or input drift")


def freeze():
    local_train.verify()
    path=OUT/"lock.json"
    if any((OUT/n).exists() for n in ("lock.json","lock.sha256","fresh_risk")):
        raise RuntimeError("Already frozen or holdout opened")
    if len(validate_shapes())!=12 or len(set(jobs()))!=192:
        raise ValueError("Incomplete design")
    from .audit import calibration_check, audit_split
    calibration_check()
    audit_split("cal")
    cal,_=evaluate("cal")
    lock=derive(cal)
    write(path,lock)
    with (OUT/"lock.sha256").open("x",encoding="ascii") as f:
        f.write(digest(path)+"\n")
    verify()
    print("locked",path,"fixed sensor",lock["best_fixed_sensor"],"sha256",digest(path))


def verify():
    local_train.verify()
    path=OUT/"lock.json"
    if digest(path)!=(OUT/"lock.sha256").read_text(encoding="ascii").strip():
        raise RuntimeError("Frozen manifest changed")
    check(read(path),derive(read(OUT/"cal_results.json")))


if __name__=="__main__":
    freeze()
