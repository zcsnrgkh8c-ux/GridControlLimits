"""Fixed time splits and passive data reader. No access to the live controller."""
import csv
import json
from pathlib import Path
import numpy as np
from evals.margin_information.feeders import E,HOURS,read_data
from evals.margin_information.capacity import model,sites
from evals.robust_information.config import EXCLUDED
from evals.robust_information.tube import Tube

OUT=Path(__file__).resolve().parents[2]/"outputs"/"information-20261218-validity"
PAST=EXCLUDED|{"Rural_"+n for n in "T58875 T58884 T59009 T59044 T60267 T60273".split()}|{"Urban_"+n for n in "T40752 T42075 T46552 T55387 T56513 T57424".split()}
STYLES=("remote","head")
EPS=.001
RHO=.01
KAPPA=.04
SEED=2026121807


def networks():
    for area in HOURS:
        nets,_=read_data(area)
        subset=[n for n in nets if n.label not in PAST and 12<=int(n.has_load.sum())<=41][:8]
        if len(subset)!=8:
            raise ValueError("Missing networks")
        yield from subset


def split(label):
    if label.startswith("Rural"):
        return 48,[(a,a+24) for a in range(48,168,24)]
    return 12,[(12,24)]


def save(name,data):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/(name+".json")).write_text(json.dumps(data,allow_nan=False,indent=1),encoding="utf8")


def load(name):
    return json.loads((OUT/(name+".json")).read_bytes())


def table(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def signals(y,reference):
    # Accept exactly one three-phase reading at a time.
    y=np.asarray(y)
    if y.shape!=(3,):
        raise ValueError("Expected one three-phase sample")
    return float(abs(reference-y).max(1).min()),float(abs(y-1).max())


def decide(y,d):
    tr=np.asarray(d["triggers"])
    base=d["default"]
    if not len(tr):
        return base
    return 1-base if (abs(tr[:,:3]-y)<=tr[:,3:]).all(1).any() else base


def threshold(y):
    g=abs(y[:,None]-y[None,:]).max(2)
    np.fill_diagonal(g,np.inf)
    scores=np.column_stack((g.min(1),abs(y-1).max(1),np.r_[0.,abs(y[1:]-y[:-1]).max(1)]))
    return np.quantile(scores,.9,axis=0).tolist()
