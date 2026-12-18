"""Freeze before generating holdout labels. Rebuild both neural and physical estimates."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from evals.phase_jepa.data import ROOT,PHASES,digest,read
from evals.joint_sensing import seal as parent
from evals.joint_sensing.data import prepare
from evals.active_sensing.build import write
from evals.active_sensing.audit import replay_sensor
from .grids import OUT,DESIGN,jobs,specs,shapes
from .holdout import RAW,simulate_all,rebuild
from .evaluate import evaluate
from .channel import NOISE
from .policy import GUARD,BAND,LIMIT


def expected():
    here=Path(__file__).resolve().parent
    files=[*here.glob("*.py"),here/"protocol.md",parent.LOCK]
    files.extend(OUT/(name+".dss") for name in DESIGN)
    return dict(topologies=shapes(),conditions=list(jobs()),noise=NOISE,guard=GUARD.tolist(),
                band=BAND,limit=LIMIT,hashes={p.relative_to(ROOT).as_posix():digest(p)
                                               for p in sorted(files)})


def verify():
    parent.verify()
    path=OUT/"lock.json"
    if (digest(path)!=(OUT/"lock.sha256").read_text().strip()
            or json.dumps(read(path),sort_keys=True)!=json.dumps(expected(),sort_keys=True)):
        raise ValueError("Noisy experiment drift")
    for name in DESIGN:
        if specs(name)["master_dss_content"]!=(OUT/(name+".dss")).read_text(encoding="utf8"):
            raise ValueError("Network changed")


def freeze():
    parent.verify()
    if len(set(jobs()))!=256 or len(shapes())!=16:
        raise ValueError("Invalid topology or condition set")
    OUT.mkdir(exist_ok=False)
    for name in DESIGN:
        (OUT/(name+".dss")).write_text(specs(name)["master_dss_content"],encoding="utf8")
    write(OUT/"lock.json",expected())
    (OUT/"lock.sha256").write_text(digest(OUT/"lock.json")+"\n")
    verify()
    print("Locked",digest(OUT/"lock.json"))


def score(audit=False):
    verify()
    meta,data,source=rebuild()
    ctx,y,_=prepare(meta,data,source)
    result,traces,inputs=evaluate(meta,data,ctx,source)
    for g in meta["groups"]:
        b=source[tuple(g["key"])]
        before=[b["states"][h]["before"] for h in PHASES]
        for p in g["policies"]:
            replay_sensor(before,p)
            for impl in p["implementations"]:
                replay_sensor(before,{**p,**impl})
    result["lock"]=digest(OUT/"lock.json")
    result["raw"]=digest(RAW/"manifest.json")
    primary=result["0.002"]["comparisons"]
    result["passed"]=all(primary["boundary_vs_"+k]["passed"] for k in ("direct","clean"))
    arrays=dict(inputs,change=data["change"],response=data["response"],target=y,state=data["state"])
    files=dict(index=meta,results=result,traces=traces)
    if audit:
        for name,d in files.items():
            if read(OUT/(name+".json"))!=json.loads(json.dumps(d,allow_nan=False)):
                raise ValueError("Replay failed "+name)
        with np.load(OUT/"scores.npz",allow_pickle=False) as z:
            for k,a in arrays.items():
                np.testing.assert_array_equal(a,z[k])
        write(OUT/"audit.json",dict(lock=result["lock"],groups=len(source),excluded=len(meta["excluded"]),
              rows=meta["rows"],labels_predictions_traces_recomputed=True))
    else:
        for name,d in files.items():
            write(OUT/(name+".json"),d)
        np.savez_compressed(OUT/"scores.npz",**arrays)
        with (OUT/"blocks.csv").open("w",encoding="utf-8-sig",newline="") as f:
            fields=["eps","method",*traces["0.0"]["direct"][0]]
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            for eps,methods in traces.items():
                for k,rows in methods.items():
                    for row in rows:
                        writer.writerow(dict(eps=eps,method=k,**row))
    for name,m in result["0.002"]["methods"].items():
        print(name,m["failed"],m["worst"],m["error"],m["served_kw"],m["leaks"])
    print("passed",result["passed"])


if __name__=="__main__":
    {"freeze":freeze,"simulate":simulate_all,"score":score,"audit":lambda:score(True)}[sys.argv[1]]()
