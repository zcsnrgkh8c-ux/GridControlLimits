"""Independently replay constructive branches in four-wire OpenDSS."""
import csv
import numpy as np
from gridlimits.worker import _run_on_dss_thread, _get_dss_on_worker
from evals.margin_information.dss_check import Audit
from .data import networks, model, OUT, get, save, decide, EPS


def verify():
    with (OUT/"directions.csv").open(encoding="utf-8-sig") as f:
        examples = list(csv.DictReader(f))
    with (OUT/"continuous.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ctx = _get_dss_on_worker().DSS.NewContext()
    cache = np.load(OUT/"data.npz")
    checked = 0
    solved = 0
    pairs = []
    worst = 0.
    margin = np.inf
    for n in networks():
        d = Audit(ctx,n,model(n))
        d.cmd("set voltagebases=[0.4]")
        d.cmd("calcvoltagebases")
        print(n.label,flush=True)
        done = set()
        def check(s):
            nonlocal solved
            v,i = d.solve(s)
            solved += 1
            return v,float(min(v.min()-.9,1.1-v.max(),1-i.max()/n.rated))
        for p in [r for r in get("plans") if r["name"]==n.label]:
            for r in rows:
                if r["net"]!=n.label or r["style"]!=p["style"] or r["constructive"]!="1":
                    continue
                t,k,a,inc = int(r["hour"])-1,n.buses.index(r["bus"]),int(r["phase"]),float(r["inc_W"])
                if not (0<inc<=float(r["VA"])+1.e-9):
                    raise AssertionError("global budget")
                if r["local"]=="1":
                    cap = abs(np.diff(n.powers[:p["through"],k,a].real)).max()*int(r["h"])
                    assert inc<=cap+1.e-9
                checked += 1
                key = (t,k,a,inc,p["style"])
                if key in done:
                    continue
                done.add(key)
                s = n.powers[t].copy()
                v,before = check(s)
                worst = max(worst,float(abs(v-cache[n.label][t,:,:3]).max()))
                assert p["actual"][t] and before>0
                request = s.copy()
                request[p["node"],p["actions"][t]] += p["power"]
                _,stay = check(request)
                s[k,a] += inc
                v,pre = check(s)
                action = decide(v[p["site"]],p)
                s[p["node"],action] += p["power"]
                _,end = check(s)
                margin = min(margin,pre,stay,-end)
                if min(pre,stay,-end)<=0:
                    raise ArithmeticError((n.label,key,pre,stay,end))
            for r in examples:
                if r["net"]!=n.label or r["style"]!=p["style"]:
                    continue
                record = {}
                for label in ("safe","failed"):
                    s = n.powers[int(r["hour"])-1].copy()
                    s[n.buses.index(r[label+"_bus"]),"ABC".index(r[label+"_phase"])] += float(r["inc_W"])
                    v,pre = check(s)
                    a = decide(v[p["site"]],p)
                    assert "ABC"[a]==r["request_phase"] and pre>0
                    s[p["node"],a] += p["power"]
                    v,end = check(s)
                    assert (end>0 if label=="safe" else end<0)
                    record[label+"_Vmin"] = float(v.min())
                    record[label+"_slack"] = end
                pairs.append(dict(net=n.label,hour=r["hour"],style=p["style"],same_phase=r["same_phase"],**record))
    save("paired_dss",pairs)
    return dict(witness_rows=checked,distinct=solved//4-len(pairs),pairs=len(pairs),flows=solved,
                max_voltage_error=worst,min_slack_separation=margin)


if __name__=="__main__":
    result = _run_on_dss_thread(verify)
    save("dss",result)
    print(result)
