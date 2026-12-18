"""Additional check on previously known networks, keeping each outer topology unseen in fit."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np

from evals.constraint_regions import leaveout as reference
from evals.constraint_regions.dataset import FEEDERS
from evals.constraint_regions.evaluate import performance, counts
from .train import verify,SEEDS,OUT,retain_cut,read,digest,write
from .network import fit,predict,base,old,physical_score
from .evaluate import index,leak_counts
from .features import cached

DIR=OUT/"leaveout"
LEARNED=("local_jepa","graph","graph_jepa")


@lru_cache(maxsize=3)
def part(split):
    return cached(split)[:3]


def choose(pack,held,training):
    items,lin,graph=pack
    selected=[(p,i) for p,i in zip(items,index(items)) if (p.inp.ident[0]!=held)==training]
    idx=np.concatenate([np.arange(i["start"],i["stop"]) for _,i in selected])
    return [p for p,_ in selected],lin[idx],graph[idx]


@lru_cache(maxsize=1)
def sample(held):
    a,x,g=choose(part("original"),held,True)
    b,y,v=part("dev")
    if {p.inp.ident[0] for p in a}!=set(FEEDERS)-{held} or any(p.inp.ident[0]==held for p in b):
        raise ValueError("Outer split overlap")
    return old.prepare(a+b),np.concatenate((x,y)),np.concatenate((g,v))


def train_one(job):
    held,mode,seed=job
    w,_=fit(*sample(held),seed,mode)
    dest=DIR/f"{held}_{mode}_{seed}.npz"
    np.savez_compressed(dest,**w)
    return dest.name,digest(dest)


def ensemble(pack,held,mode,hashes):
    items,lin,graph=pack
    if mode=="physics":
        return physical_score(lin)
    scores=[]
    for seed in SEEDS:
        if mode=="frozen_heads":
            file=reference.FOLDER/f"{held}_heads_{seed}.npz"
        else:
            file=DIR/f"{held}_{mode}_{seed}.npz"
        if digest(file)!=hashes[file.name]:
            raise ValueError("Held-out checkpoint changed")
        with np.load(file,allow_pickle=False) as z:
            w=dict(z)
        values=[]
        for p,row in zip(items,index(items)):
            s=slice(row["start"],row["stop"])
            v=base.predict(w,p.inp,"heads") if mode=="frozen_heads" else predict(w,p.inp,lin[s],graph[s],mode)
            values.append(v)
        scores.append(np.concatenate(values))
    return np.mean(scores,axis=0)


def main():
    verify()
    DIR.mkdir(exist_ok=True)
    jobs=[(held,mode,seed) for held in FEEDERS for seed in SEEDS for mode in LEARNED]
    manifest=DIR/"manifest.json"
    if not manifest.exists():
        hashes={}
        with ProcessPoolExecutor(max_workers=6) as pool:
            for name,value in pool.map(train_one,jobs):
                hashes[name]=value
                if len(hashes)%15==0:
                    print(len(hashes),"of",len(jobs),flush=True)
        write(manifest,hashes)
    hashes=read(manifest)
    hashes.update(read(reference.FOLDER/"manifest.json"))
    cal=part("cal")
    val=np.concatenate([p.allowed for p in cal[0]])
    allitems=[p for f in FEEDERS for p in part("original")[0] if p.inp.ident[0]==f]
    y=np.concatenate([p.allowed for p in allitems])
    ok=base.satisfies(np.concatenate([p.future for p in allitems]))
    arrays={"truth":y}
    results={}
    for mode in ("frozen_heads","physics",*LEARNED):
        by_feeder={}
        masks=[]
        scores=[]
        for f in FEEDERS:
            group=choose(part("original"),f,False)
            trainonly=ensemble(cal,f,mode,hashes).min(-1)
            cut=retain_cut(trainonly,val)
            score=ensemble(group,f,mode,hashes)
            mask=score.min(-1)>=cut
            actual=np.concatenate([p.allowed for p in group[0]])
            ge=base.satisfies(np.concatenate([p.future for p in group[0]]))
            by_feeder[f]=dict(cut=cut,metrics=performance(actual,mask,score.min(-1),list(index(group[0]))),
                              leaks=leak_counts(ge,mask))
            masks.append(mask)
            scores.append(score)
        pred,score=np.concatenate(masks),np.concatenate(scores)
        info=performance(y,pred,score.min(-1),list(index(allitems)))
        if mode=="frozen_heads" and info!=read(reference.FOLDER/"results.json")["heads"]["primary"]:
            raise RuntimeError("Previous four-fold model not reproduced")
        results[mode]=dict(primary=info,folds=by_feeder,leaks=leak_counts(ok,pred))
        arrays[mode]=score
        arrays[mode+"_mask"]=pred
        print(mode,info["error"],info["miss"],info["wrong_share"],flush=True)
    write(DIR/"results.json",results)
    write(DIR/"index.json",list(index(allitems)))
    np.savez_compressed(DIR/"scores.npz",**arrays)


if __name__=="__main__":
    main()
