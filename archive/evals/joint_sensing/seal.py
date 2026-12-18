"""Local study freeze and holdout evaluation. Never train or recalibrate on new data."""
import csv
import json
from pathlib import Path
import numpy as np
from evals.active_sensing import freeze
from evals.active_sensing.build import write
from evals.phase_jepa.data import digest,read,ROOT
from .data import OUT, SEEDS, TRAIN, prior_panel,prepare
from .train import MODES,calibration
from .grids import jobs,shapes,specs,DESIGN
from .evaluate import evaluate

LOCK=OUT/"lock.json"


def expected():
    here=Path(__file__).parent
    files=[*here.glob("*.py"),here/"protocol.md",freeze.OUT/"lock.json",
           OUT/"cuts.json",OUT/"fit.json",OUT/"cal_results.json"]
    files.extend(OUT/f"{mode}_{seed}.npz" for mode in MODES for seed in SEEDS)
    files.extend(freeze.OUT/"packets"/(s+suffix) for s in (*TRAIN,"cal") for suffix in (".npz",".json"))
    files.extend(OUT/(s+".npy") for s in ("x","now","physics","mass","y"))
    files.extend(OUT/(name+".dss") for name in DESIGN)
    return dict(topologies=shapes(),jobs=list(jobs()),training=TRAIN,seeds=SEEDS,
                hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)})


def verify():
    freeze.verify()
    if digest(LOCK)!=(OUT/"lock.sha256").read_text().strip():
        raise ValueError("Lock changed")
    if json.dumps(read(LOCK),sort_keys=True)!=json.dumps(expected(),sort_keys=True):
        raise ValueError("Study drift")
    for name in DESIGN:
        if (OUT/(name+".dss")).read_text(encoding="utf8")!=specs(name)["master_dss_content"]:
            raise ValueError("Circuit drift")


def freeze_model():
    freeze.verify()
    if LOCK.exists() or (OUT/"raw").exists() or (OUT/"lock.sha256").exists():
        raise RuntimeError("Already sealed or opened")
    if len(set(jobs()))!=192 or calibration()!=read(OUT/"cuts.json"):
        raise ValueError("Calibration or design not reproducible")
    m,d,(ctx,_,_)=prior_panel("cal")
    report,_,_=evaluate(m,d,ctx)
    write(OUT/"cal_results.json",report)
    for name in DESIGN:
        (OUT/(name+".dss")).write_text(specs(name)["master_dss_content"],encoding="utf8")
    write(LOCK,expected())
    (OUT/"lock.sha256").write_text(digest(LOCK)+"\n")
    verify()
    print(digest(LOCK))


def score(replay=False):
    from .holdout import rebuild,RAW
    from evals.active_sensing.audit import replay_sensor
    from evals.phase_jepa.data import PHASES
    verify()
    meta,d,source=rebuild()
    ctx,y,mass=prepare(meta,d,source)
    report,rows,scores=evaluate(meta,d,ctx)
    report.update(lock=digest(LOCK),raw=digest(RAW/"manifest.json"))
    for g in meta["groups"]:
        before=[source[tuple(g["key"])]["states"][s]["before"] for s in PHASES]
        for p in g["policies"]:
            replay_sensor(before,p)
            for impl in p["implementations"]:
                replay_sensor(before,{**p,**impl})
    files={"index":meta,"results":report,"records":rows}
    arrays=dict(scores,state=d["state"],common=d["common"],target=y,mass=mass)
    if replay:
        for k,v in files.items():
            if read(OUT/(k+".json"))!=json.loads(json.dumps(v,allow_nan=False)):
                raise ValueError("Reconstruction mismatch: "+k)
        with np.load(OUT/"scores.npz",allow_pickle=False) as z:
            for k,v in arrays.items():
                np.testing.assert_array_equal(v,z[k])
        write(OUT/"audit.json",dict(lock=digest(LOCK),rows=meta["rows"],groups=len(source),
              excluded=len(meta["excluded"]),all_scores_labels_records_replayed=True))
    else:
        for k,v in files.items():
            write(OUT/(k+".json"),v)
        np.savez_compressed(OUT/"scores.npz",**arrays)
        with (OUT/"blocks.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(next(iter(rows.values()))[0]))
            writer.writeheader()
            for rr in rows.values():
                writer.writerows(rr)
    for k,v in report["methods"].items():
        print(k,v["served_kw"],v["error"],v["miss"],v["fp"],v["fn"])


if __name__=="__main__":
    import sys
    from .holdout import simulate_all
    {"freeze":freeze_model,"simulate":simulate_all,"score":score,"audit":lambda:score(True)}[sys.argv[1]]()
