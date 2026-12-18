"""Build deterministic policy/score caches without choosing a test policy."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from evals.constraint_regions import dataset as old
from evals.constraint_regions.network import satisfies
from evals.phase_jepa.data import ACCEPT,PHASES,digest,read
from .grids import OUT
from .models import MODELS,score
from .packets import make_panel,policies
from .physics import pre_states


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def raw_blocks(split):
    if split=="fresh_risk":
        from .simulate import raw
        reader=raw()
    elif split=="fresh":
        from evals.graph_regions.simulate import raw
        reader=raw()
    else:
        reader=old.raw(split)
    for block in reader:
        before=[block["states"][s]["before"] for s in PHASES]
        if not all(o["grade"] in ACCEPT for o in before):
            continue
        unknown=sum(point.get("grade") not in {"GREEN","YELLOW","RED"}
                    for state in block["states"].values()
                    for row in state.get("after",{}).values() for point in row.values())
        if unknown:
            continue
        if split=="fresh_risk":
            from .packets import unrepresented_actions
            if unrepresented_actions(block):
                continue
        yield block


def build_group(job):
    index,split,block=job
    before=[block["states"][s]["before"] for s in PHASES]
    candidates=policies(before)
    ident=(block["feeder"],block["bus"],float(block["scale"]),int(block["existing_kw"]))
    states=pre_states(split,ident,before)
    rows=[]
    state_safe=None
    for policy in candidates:
        panel,linear,graph,state_future=make_panel(split,block,policy,states)
        common=satisfies(panel.future)
        current_state_safe=satisfies(state_future)
        if state_safe is None:
            state_safe=current_state_safe
        else:
            np.testing.assert_array_equal(state_safe,current_state_safe)
        for c,members in enumerate(policy.cells):
            np.testing.assert_array_equal(common[c],state_safe[list(members)].all(axis=0))
        policy_data=policy.json()
        policy_data["mse"]=[float(sum(len(c)*np.var(np.array([o["vabc"][sensor] for o in before])[list(c)])
                                      for c in policy.cells)) for sensor in range(3)]
        entry=dict(policy=policy_data,common=common,
                   scores={name:score(name,panel,linear,graph) for name in MODELS})
        rows.append(entry)
    spread=max(range(3),key=lambda s:(float(np.var(np.array([o["vabc"][s] for o in before]))),-s))
    return dict(index=index,key=ident,profile=block["profile"],rows=rows,state_safe=state_safe,
                spread_sensor=spread)


def build(split,workers=5):
    if split=="fresh_risk":
        from .freeze import verify
        verify()
    folder=OUT/"packets"
    folder.mkdir(parents=True,exist_ok=True)
    meta_path=folder/(split+".json")
    data_path=folder/(split+".npz")
    if meta_path.exists() or data_path.exists():
        raise RuntimeError("Use a clean cache path for "+split)
    jobs=[(i,split,b) for i,b in enumerate(raw_blocks(split))]
    if not jobs:
        raise ValueError("No eligible groups")
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(build_group,jobs):
            results.append(result)
            if len(results)%10==0 or len(results)==len(jobs):
                print(split,len(results),"of",len(jobs),flush=True)
    groups=[]
    common_parts=[]
    score_parts={name:[] for name in MODELS}
    state_parts=[]
    offset=0
    for result in results:
        entries=[]
        for row in result["rows"]:
            common=row["common"]
            end=offset+common.shape[0]
            policy=dict(row["policy"],start=int(offset),stop=int(end))
            entries.append(policy)
            common_parts.append(common)
            for name in MODELS:
                score_parts[name].append(row["scores"][name])
            offset=end
        groups.append(dict(key=result["key"],profile=result["profile"],
                           spread_sensor=result["spread_sensor"],
                           state_index=len(state_parts),policies=entries))
        state_parts.append(result["state_safe"])
    arrays=dict(common=np.concatenate(common_parts),state=np.stack(state_parts))
    for name in MODELS:
        arrays["score_"+name]=np.concatenate(score_parts[name]).astype(np.float32)
    np.savez_compressed(data_path,**arrays)
    write(meta_path,dict(split=split,checksum=digest(data_path),groups=groups,
                         models=MODELS,rows=offset,seed_mean=True))
    print(split,"saved",len(groups),"groups",offset,"packets",flush=True)


def load(split):
    folder=OUT/"packets"
    meta=read(folder/(split+".json"))
    path=folder/(split+".npz")
    if digest(path)!=meta["checksum"]:
        raise ValueError("Packet cache drift")
    with np.load(path,allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    if data["common"].shape[0]!=meta["rows"] or data["state"].shape[0]!=len(meta["groups"]):
        raise ValueError("Packet metadata drift")
    for name in MODELS:
        if data["score_"+name].shape!=data["common"].shape:
            raise ValueError("Score and label shapes differ")
    return meta,data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("splits",nargs="+",choices=("cal","test","fresh","fresh_risk"))
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    for split in args.splits:
        build(split,args.workers)


if __name__=="__main__":
    main()
