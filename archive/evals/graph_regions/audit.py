"""Independent action re-count and restoration of all seed checkpoints."""
from __future__ import annotations

import numpy as np
from evals.phase_jepa.data import digest,read,key,PHASES,POWERS
from evals.constraint_regions import dataset as older
from evals.constraint_regions.audit import independent_labels,validate_cutoff,recount
from .grids import OUT,validate_shapes,DESIGN,make_tree
from .features import input_jobs,build_one,cached
from .simulate import raw
from .train import LOCK, ALL, SEEDS, verify, infer, write, prior


def check_structures():
    new=validate_shapes()
    counts={s:{x["key"][0]:x["buses"] for x in read(OUT/"inputs"/(s+".json"))["blocks"]}
            for s in ("original","dev","cal","test","fresh")}
    if set(counts["original"].values()).intersection(len(make_tree(j)[0])+1 for j in range(len(new))):
        raise ValueError("An original topology needs a detailed comparison")
    assert set(counts["fresh"])<=set(new)
    return counts


def restore_inputs(split,panels,lin,graph):
    """Rebuild the first eligible three-state input of every participating feeder."""
    if split=="fresh":
        from .validation import input_jobs_verified
        jobs = input_jobs_verified()
    else:
        jobs = input_jobs(split)
    offset=0
    seen=set()
    for job,p in zip(jobs,panels,strict=True):
        name=p.inp.ident[0]
        end=offset+len(p.inp.cells)
        if name not in seen:
            a,b,info=build_one(job)
            assert tuple(info["key"])==p.inp.ident
            np.testing.assert_allclose(a,lin[offset:end],rtol=0,atol=1e-8)
            np.testing.assert_allclose(b,graph[offset:end],rtol=0,atol=2e-6)
            seen.add(name)
        offset=end
    assert len(lin)==offset
    return len(seen)


def replay(split):
    result=read(OUT/(split+"_results.json"))
    assert result["lock"]==digest(LOCK)
    if split=="fresh":
        from .validation import verified_fresh,input_jobs_verified
        panels,lin,graph,ex=verified_fresh()
    else:
        panels,lin,graph,ex=cached(split)
    source={key(b):b for b in (raw() if split=="fresh" else older.raw("test"))}
    index=read(OUT/(split+"_index.json"))
    assert len(index)+len(ex)==len(source)
    checked=restore_inputs(split,panels,lin,graph)
    cuts=read(OUT/"cuts.json")
    differences={}
    with np.load(OUT/(split+"_scores.npz"),allow_pickle=False) as z:
        y=z["truth"]
        for g,p in zip(index,panels,strict=True):
            assert list(p.inp.ident)==g["key"] and [list(c) for c in p.inp.cells]==g["cells"]
            s=slice(g["start"],g["stop"])
            truth=independent_labels(source[p.inp.ident],g)
            np.testing.assert_allclose(np.sinh(p.future)*np.array([.02,.02,30,2]),truth,atol=1e-10)
            np.testing.assert_array_equal(y[s],p.allowed)
        valid_heads=np.sinh(z["future"])
        baseline=None
        for name in ALL:
            scores=infer(name,panels,lin,graph).mean(0)
            np.testing.assert_allclose(scores,z[name],rtol=0,atol=1e-10)
            accept=(scores>=cuts[name]["cutoff"]).all(-1)
            info=result["methods"][name]
            recount(y,accept,info["primary"])
            if baseline is None:
                baseline=accept
            differences[name]={"fixed":int(((accept==y)&(baseline!=y)).sum()),
                               "introduced":int(((baseline==y)&(accept!=y)).sum())}
            for i,label in ((2,"line_thermal"),(3,"unbalance")):
                bad=valid_heads[...,i]<=0
                a=info["constraint_leaks"][label]
                assert a["violations"]==int(bad.sum()) and a["admitted"]==int(accept[bad].sum())
                assert info["head_calibrated"][label]["fp"]==int((scores[...,i][bad]>=cuts[name]["cutoff"]).sum())
    return dict(checks=checked,errors_vs_control=differences,actions=y.size,
                scores_sha256=digest(OUT/(split+"_scores.npz")))


def main():
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    verify()
    counts=check_structures()
    calibration,lin,graph,_=cached("cal")
    y=np.concatenate([b.allowed for b in calibration])
    cuts=read(OUT/"cuts.json")
    checks=restore_inputs("cal",calibration,lin,graph)
    for s in ("original","dev"):
        cases,m,g,_=cached(s)
        checks+=restore_inputs(s,cases,m,g)
    for name in ALL:
        logits=infer(name,calibration,lin,graph)
        validate_cutoff(logits.mean(0).min(-1),y,cuts[name]["cutoff"])
        for i,seed in enumerate(SEEDS):
            validate_cutoff(logits[i].min(-1),y,cuts[name]["seed_cutoffs"][i])
    r={s:replay(s) for s in ("fresh","test")}
    checks+=sum(a["checks"] for a in r.values())
    write(OUT/"audit.json",dict(restored_topologies=checks,bus_counts=counts,results=r))
    print("Verified all scores, margins and decisions, sampled graph reconstruction on",checks,"topologies")


if __name__=="__main__":
    main()
