"""Score held-out models and write replayable per-message scores and exact denominators."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

from .data import FEEDERS, OUT, SOURCE, PHASES, POWERS, ACCEPT, digest, read, panel
from .model import SEEDS, predict
from .train import MODELS, EXTERNAL, FOLDS, fold_train


def verify_manifest():
    manifest = read(MODELS/"manifest.json")
    for folder, name in ((Path(__file__).parent,"code"),(SOURCE/"raw","panel"),(MODELS,"models")):
        for file,reference in manifest[name].items():
            if digest(folder/file)!=reference:
                raise ValueError("Training inputs changed: "+file)


def restore(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def models(fold, samples):
    folder = MODELS/fold
    allowed_training = [list(b.inp.ident) for b in fold_train(samples,fold)]
    if read(folder/"fit.json")["training_blocks"]!=allowed_training:
        raise ValueError("Unexpected fold membership")
    return {p.stem:restore(p) for p in folder.glob("*.npz")}


def scores(weights, inp):
    ridge = weights["ridge"]
    score = ((inp.ridge - ridge["center"])/ridge["sd"]) @ ridge["coef"]
    result = {"voltage":inp.voltage, "ridge":np.round(score,10)}
    for method in ("jepa","supervised"):
        runs = []
        for seed in SEEDS:
            name = f"{method}_{seed}"
            s = predict(weights[name],inp)
            runs.append(s)
            result[name]=s
        result[method]=np.mean(runs,axis=0)
    return result


def requests(y, score):
    selected = score.argmax(axis=-1)
    passed = np.take_along_axis(y,selected[...,None],axis=-1)[...,0].all(axis=0)
    return passed,selected


def equal_size_set(voltage,predicted):
    order = np.argsort(-voltage,axis=-1,kind="stable")
    ranks = np.argsort(order,axis=-1)
    return ranks < predicted.sum(axis=-1,keepdims=True)


def add_set(counter,truth,pred):
    union = (truth | pred).sum(axis=-1)
    tp = (truth & pred).sum(axis=-1)
    iou = np.divide(tp,union,out=np.ones_like(union,dtype=float),where=union>0)
    counter.update(dict(packets=int(union.size),exact=int((truth==pred).all(axis=-1).sum()),
                        iou_sum=float(iou.sum()),included=int(pred.sum()),true=int(truth.sum()),
                        empty=int((~pred.any(axis=-1)).sum()),fp=int((~truth & pred).sum()),
                        fn=int((truth & ~pred).sum()),nontrivial=int((~truth.all(axis=-1)).sum()),
                        exact_nontrivial=int(((truth==pred).all(axis=-1)& ~truth.all(axis=-1)).sum()),
                        any_wrong=int((~truth & pred).any(axis=-1).sum()),
                        covered_requests=int(pred.any(axis=-1).all(axis=0).sum()),
                        covered_with_error=int((pred.any(axis=-1).all(axis=0) &
                                            (~truth & pred).any(axis=(0,2))).sum())))


def set_report(counts):
    info = dict(counts)
    for name, num, den in (("exact_pct","exact","packets"),("iou_pct","iou_sum","packets"),
                           ("wrong_share_pct","fp","included"),("miss_pct","fn","true"),
                           ("exact_nontrivial_pct","exact_nontrivial","nontrivial")):
        info[name] = round(100*info[num]/info[den],4) if info[den] else None
    return info


def report(samples, name):
    """Each element contains identifiers, a truth mask and logits for all methods."""
    if not samples:
        return {"blocks":0}
    totals, by_method, sets, details = Counter(),{}, {}, []
    extra = {}
    for inp, y, pred in samples:
        feasible = y.any(axis=-1).all(axis=0)
        hard = feasible & ~y.all(axis=(0,2))
        totals.update(blocks=1,requests=len(hard),feasible=int(feasible.sum()),hard=int(hard.sum()),
                      blocks_with_hard=int(hard.any()))
        passed = {n:requests(y,s)[0] for n,s in pred.items()}
        row = dict(zip(("feeder","bus","scale","existing_kw"),inp.ident))
        row.update(hard=int(hard.sum()),feasible=int(feasible.sum()),
                   cells="|".join("".join(PHASES[i] for i in c) for c in inp.cells))
        for n,p in passed.items():
            if (p & ~feasible).any() or not np.isfinite(pred[n]).all():
                raise ValueError("Invalid prediction")
            by_method.setdefault(n,Counter()).update(passed=int(p.sum()),hard_passed=int((p&hard).sum()),
                   only_vs_voltage=int((p & ~passed["voltage"]).sum()),
                   only_voltage=int((~p & passed["voltage"]).sum()))
            if n in ("jepa","supervised","ridge","voltage"):
                row[n] = int((p&hard).sum())
        for n in ("jepa","supervised"):
            mask = pred[n]>=0
            add_set(sets.setdefault(n,Counter()),y,mask)
            add_set(sets.setdefault("voltage_matched_"+n,Counter()),y,equal_size_set(pred["voltage"],mask))
        row["only_jepa"] = int((passed["jepa"] & ~passed["supervised"]).sum())
        row["only_supervised"] = int((passed["supervised"] & ~passed["jepa"]).sum())
        details.append(row)
    for info in by_method.values():
        info["hard_pct"] = round(info["hard_passed"]*100/totals["hard"],4) if totals["hard"] else None
    for method in ("jepa","supervised"):
        seed_counts = [by_method[f"{method}_{seed}"]["hard_passed"] for seed in SEEDS]
        extra[method] = dict(min=min(seed_counts),max=max(seed_counts),mean=float(np.mean(seed_counts)),
                             wins_vs_voltage=sum(n>by_method["voltage"]["hard_passed"] for n in seed_counts))
    return dict(**totals,methods=by_method,sets={m:set_report(v) for m,v in sets.items()},
                seeds=extra,paired={k:sum(row[k] for row in details) for k in ("only_jepa","only_supervised")})


def archive(samples, name):
    if not samples:
        return {"overall":{"blocks":0}}
    meta, arrays, offset = [], {}, 0
    for inp,y,pred in samples:
        item = dict(key=inp.ident,cells=inp.cells,start=offset,end=offset+len(inp.cells))
        meta.append(item)
        offset = item["end"]
        for k,v in (("truth",y),*pred.items()):
            arrays.setdefault(k,[]).append(v)
    np.savez_compressed(OUT/(name+".npz"),**{k:np.concatenate(v) for k,v in arrays.items()})
    (OUT/(name+"_index.json")).write_text(json.dumps(meta,indent=2),encoding="utf-8")
    stats = {f:report([s for s in samples if s[0].ident[0]==f],f)
             for f in sorted({s[0].ident[0] for s in samples})}
    stats["overall"] = report(samples,"overall")
    for f,results in stats.items():
        print(name,f,results["hard"],[results["methods"][m]["hard_passed"]
                                     for m in ("voltage","ridge","supervised","jepa")])
    return stats


def path_truth(inp, replay):
    y = np.zeros((3,2,3),dtype=bool)
    for p in replay["paths"]:
        if len(p["points"])!=4 or any(pt["grade"]=="UNKNOWN" for pt in p["points"]):
            raise ValueError("Missing trajectory result")
        y[PHASES.index(p["hidden"]),("even","uneven").index(p["profile"]),PHASES.index(p["action"])] = (
            all(pt["grade"] in ACCEPT for pt in p["points"]))
    return np.stack([y[list(c)].all(axis=0) for c in inp.cells])


def legacy_audit(samples):
    with (SOURCE/"transfer.csv").open(encoding="utf-8-sig") as f:
        table = {(r["feeder"],r["bus"],float(r["scale"]),int(r["existing_kw"])):r
                 for r in csv.DictReader(f)}
    if len(samples)!=len(table):
        raise ValueError("Wrong number of blocks")
    for inp,y,sc in samples:
        row = table[inp.ident]
        for name in ("voltage","ridge"):
            picks = sc[name].argmax(axis=-1)
            actual = "|".join("".join(PHASES[i] for i in group) for group in picks)
            if actual != row[name+"_choices"]:
                raise ValueError("Baseline choices drifted: " + name + str(inp.ident))


def main():
    verify_manifest()
    originals,excluded = panel()
    original_scores, paths = [],[]
    traces = read(SOURCE/"replays.json")
    replays = {(b["feeder"],b["bus"],b["scale"],b["existing_kw"]):b for b in traces["blocks"]}
    indices = [[POWERS.index(p) for p in traces["profiles"][m]] for m in ("even","uneven")]
    for fold in FEEDERS:
        frozen = models(fold, originals)
        for b in originals:
            if b.inp.ident[0] != fold:
                continue
            sc = scores(frozen,b.inp)
            original_scores.append((b.inp,b.allowed,sc))
            path_scores = {k:np.stack([s[:,ii].min(axis=1) for ii in indices],axis=1) for k,s in sc.items()}
            paths.append((b.inp,path_truth(b.inp,replays[b.inp.ident]),path_scores))
    legacy_audit(original_scores)
    frozen = models(EXTERNAL,originals)
    new,new_excluded = panel(blind=True)
    unseen = [(b.inp,b.allowed,scores(frozen,b.inp)) for b in new]
    results = dict(original=archive(original_scores,"original"),unseen=archive(unseen,"unseen"),
                   paths=archive(paths,"paths"),excluded=excluded,new_excluded=new_excluded,
                   training_manifest=digest(MODELS/"manifest.json"))
    (OUT/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
