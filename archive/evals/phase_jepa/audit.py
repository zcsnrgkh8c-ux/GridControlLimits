"""Independent replay of saved rankings against raw OpenDSS labels, without fitting."""
from __future__ import annotations

from collections import Counter
import csv
import json

import numpy as np

from .data import SOURCE, OUT, FEEDERS, PHASES, POWERS, blocks, key, read, standard, digest, panel
from .train import FOLDS, EXTERNAL, MODELS
from .model import SEEDS, predict
from .evaluate import verify_manifest, models, restore


def physical_rows(block, paths):
    if paths:
        records = {(p["hidden"],p["profile"],p["action"]):p["points"] for p in block["paths"]}
        for profile in ("even","uneven"):
            yield profile, [[records[s,profile,a] for a in PHASES] for s in PHASES]
    else:
        for p in POWERS:
            yield p, [[[block["states"][s]["after"][str(p)][a]] for a in PHASES] for s in PHASES]


def verify_scores():
    verify_manifest()
    original,_ = panel()
    extra,_ = panel(blind=True)
    weights = {f:models(f,original) for f in FOLDS}
    for name,batch in (("original",original),("unseen",extra)):
        data = restore(OUT/(name+".npz"))
        by_key = {p.inp.ident:p.inp for p in batch}
        for g in read(OUT/(name+"_index.json")):
            inp = by_key[tuple(g["key"])]
            hold = inp.ident[0] if name=="original" else EXTERNAL
            ss = slice(g["start"],g["end"])
            assert data["truth"][ss].shape == inp.voltage.shape
            np.testing.assert_array_equal(data["voltage"][ss],inp.voltage)
            for method in ("jepa","supervised"):
                pred = []
                for seed in SEEDS:
                    k = f"{method}_{seed}"
                    y = predict(weights[hold][k],inp)
                    np.testing.assert_allclose(data[k][ss],y,rtol=0,atol=1e-10)
                    pred.append(y)
                np.testing.assert_allclose(data[method][ss],np.mean(pred,axis=0),rtol=0,atol=1e-10)


def check(section):
    is_path = section=="paths"
    if is_path:
        raw = {key(b):b for b in read(SOURCE/"replays.json")["blocks"]}
    else:
        raw = {key(b):b for b in blocks(section=="unseen")}
    data = restore(OUT/(section+".npz"))
    index = read(OUT/(section+"_index.json"))
    stats = read(OUT/"results.json")[section]
    assert len(index)==len(set(tuple(g["key"]) for g in index))==stats["overall"]["blocks"]
    rows, reasons = [], Counter()
    for g in index:
        b = raw[tuple(g["key"])]
        f = b["feeder"]
        std = standard(b["profile"]) if not is_path else None
        row = dict(section=section,feeder=f,bus=b["bus"],scale=b["scale"],existing_kw=b["existing_kw"])
        totals = Counter()
        for j,(p,checkpoints) in enumerate(physical_rows(b,is_path)):
            totals["requests"] += 1
            actions = []
            picks = {m:[] for m in ("jepa","supervised","voltage","ridge")}
            for i,c in enumerate(g["cells"], start=g["start"]):
                allowed = {a for a in range(3) if all(
                    pt["grade"] in ("YELLOW","GREEN") for h in c for pt in checkpoints[h][a])}
                assert allowed==set(np.flatnonzero(data["truth"][i,j]))
                actions.append(allowed)
                for name in picks:
                    scores = data[name][i,j]
                    picks[name].append(sorted(range(3),key=lambda a:-scores[a]))
                pred = set(np.flatnonzero(data["jepa"][i,j]>=0))
                totals["set_fp"] += len(pred-allowed)
                totals["set_fn"] += len(allowed-pred)
                totals["set_exact"] += pred==allowed
            if not all(actions):
                continue
            totals["feasible"]+=1
            if all(len(a)==3 for a in actions):
                continue
            totals["hard"]+=1
            passed = {}
            for m,rank in picks.items():
                passed[m]=all(order[0] in a for a,order in zip(actions,rank))
                totals[m]+=passed[m]
                totals[m+"_top2"]+=all(a.intersection(order[:2]) for a,order in zip(actions,rank))
            for winner, loser in (("jepa","voltage"),("voltage","jepa")):
                if passed[winner] and not passed[loser]:
                    totals[winner+"_only"] += 1
                    if not is_path:
                        failed = [checkpoints[h][rank[0]][0] for c,rank in zip(g["cells"],picks[loser])
                                  for h in c if checkpoints[h][rank[0]][0]["grade"]=="RED"]
                        assert failed
                        reasons[winner+"_only"] += 1
                        reasons[winner+"_only_with_high"] += any(x["vmax"]>std.v_max_pu for x in failed)
                        reasons[winner+"_only_with_low"] += any(x["vmin"]<std.v_min_pu for x in failed)
        rows.append(dict(**row,**{k:totals[k] for k in ("requests","hard","feasible","voltage","ridge",
            "supervised","jepa","voltage_only","jepa_only","voltage_top2","jepa_top2","supervised_top2",
            "set_fp","set_fn","set_exact")}))
    report = {}
    for f,r in stats.items():
        members = [b for b in rows if f=="overall" or f==b["feeder"]]
        def total(k):
            return sum(t[k] for t in members)
        assert all(r[k]==total(k) for k in ("requests","hard","feasible"))
        assert all(r["methods"][m]["hard_passed"]==total(m) for m in ("jepa","voltage","ridge","supervised"))
        assert all(r["sets"]["jepa"][k]==total("set_"+k) for k in ("fp","fn","exact"))
        report[f] = dict(blocks_won=sum(b["jepa"]>b["voltage"] for b in members),
                         blocks_lost=sum(b["jepa"]<b["voltage"] for b in members),
                         blocks_tied=sum(b["jepa"]==b["voltage"] for b in members),
                         voltage_top2=total("voltage_top2"),jepa_top2=total("jepa_top2"),
                         supervised_top2=total("supervised_top2"))
    report["failure_flags"] = dict(reasons)
    print(section, report["overall"], dict(reasons),flush=True)
    return rows,report


def main():
    if not __debug__:
        raise RuntimeError("Run without -O for audit assertions")
    verify_scores()
    rows, report = [], {}
    for section in ("original","unseen","paths"):
        section_rows,report[section] = check(section)
        rows.extend(section_rows)
    with (OUT/"per_block.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report["verified_files"] = {f.name:digest(f) for f in OUT.glob("*.npz")}
    (OUT/"audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
