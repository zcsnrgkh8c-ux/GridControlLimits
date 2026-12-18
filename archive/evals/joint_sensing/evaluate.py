"""Paired measurement choice and action scoring, before seeing any realized bit."""
import numpy as np

from evals.active_sensing import evaluate as old
from evals.active_sensing import risk
from evals.phase_jepa.data import read
from .data import OUT
from .train import MODES,ensemble

METHODS=("risk_local","local99","physics99","direct","jepa","direct_fixed","jepa_fixed")


def inputs_for(meta,data,ctx):
    scores={k:v for k,v in data.items() if k.startswith("score_")}
    with np.load(risk.WEIGHTS,allow_pickle=False) as z:
        scores["risk"]=risk.predictions(meta,scores,z["coef"])["risk"]
    for mode in MODES:
        scores["score_"+mode],scores["value_"+mode]=ensemble(mode,ctx)
    return scores


def joint_policy(g,scores,name,cut):
    def rank(p):
        d=old.decision(g,p,scores,name,cut)
        sl=slice(p["start"],p["stop"])
        mass=np.array([len(c)/3 for c in p["cells"]])[:,None,None]
        # Message-value head shares the action predictor. Blend predicted service
        # and thresholded prefix, with soft penalties near estimated violations.
        value=risk.sigmoid(scores["value_"+name][sl])
        soft=5*value.min(0).sum()
        prob=risk.sigmoid(-scores["score_"+name][sl]/.12)
        any_bad=prob.max(-1)
        leaks=(mass*d["pred"]*prob[...,2:].sum(-1)).sum()
        error=(mass*np.where(d["pred"],any_bad,1-any_bad)).sum()
        utility=.8*d["claimed_kw"]+.2*soft-5*leaks-error
        d.update(utility=float(utility),estimated_leaks=float(leaks),estimated_error=float(error))
        return p,d
    return min(map(rank,g["policies"]),key=lambda pair:(
        -pair[1]["utility"],pair[0]["bit_cost"],pair[0]["family"]))


def select(g,scores,cuts):
    base=old.choose_risk(g,scores,"local",cuts["risk_local"])
    result={"risk_local":base}
    for name in ("local","physics"):
        result[name+"99"]=old.choose_risk(g,scores,name,cuts[name])
    for name in MODES:
        result[name]=joint_policy(g,scores,name,cuts[name])
        result[name+"_fixed"]=(base[0],old.decision(g,base[0],scores,name,cuts[name]))
    return result


def evaluate(meta,data,ctx):
    cuts={k:v["cut"] for k,v in read(OUT/"cuts.json").items()}
    cuts["risk_local"]=read(risk.OUT/"calibration.json")["local"]["cutoff"]
    scores=inputs_for(meta,data,ctx)
    rows={k:[] for k in METHODS}
    for i,g in enumerate(meta["groups"]):
        policies=select(g,scores,cuts)
        for name,(p,d) in policies.items():
            record=old.make_record(g,i,p,d,data,name)
            record.update(start=p["start"],stop=p["stop"])
            rows[name].append(record)
    methods={k:old.summarize(v) for k,v in rows.items()}
    comparisons={}
    for a,b in ([(k,"risk_local") for k in METHODS[1:]]+
                [("jepa","direct"),("jepa_fixed","direct_fixed"),
                 ("jepa","jepa_fixed"),("direct","direct_fixed"),("jepa","physics99")]):
        comp=old.bootstrap_compare(rows[a],rows[b])
        comp["changed_partitions"]=sum(x["start"]!=y["start"] for x,y in zip(rows[a],rows[b],strict=True))
        comp["joint_goal"]=bool(comp["checks"]["capacity"] and comp["checks"]["error"]
                                and methods[a]["miss"]<.05)
        comparisons[a+"_vs_"+b]=comp
    return dict(groups=len(meta["groups"]),methods=methods,comparisons=comparisons,cuts=cuts),rows,scores
