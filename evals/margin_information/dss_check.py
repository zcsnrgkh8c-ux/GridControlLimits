"""Recover the four conductors explicitly in OpenDSS and check the switching watts."""
import json
import numpy as np
from gridlimits.worker import _get_dss_on_worker,_run_on_dss_thread
from .feeders import E,OUT
from .capacity import networks,add,model


from gridlimits.audit import Audit

def verify():
    dss=_get_dss_on_worker().DSS.NewContext()
    records=json.loads((OUT/"results.json").read_bytes())
    rows=[]
    for net in networks():
        c=model(net)
        d=Audit(dss,net,c)
        v,i=c.solve(net.powers)
        for r in [q for q in records if q["name"]==net.label]:
            fail=np.array(r["fail"])
            tests=set()
            for lev in r["levels"]:
                for seg in lev["designs"][1:]:
                    tests.update((h-1,0,None) for h in seg["pair"])
                    for h in seg["pair"]:
                        for a in range(2):
                            if fail[h-1,a]==seg["start"]:
                                tests.update((h-1,p,a) for p in [seg["start"]-1,seg["start"]])
            h=r["hour"]-1
            tests.add((h,0,None))
            for a in range(2):
                tests.update((h,p,a) for p in [fail[h,a]-1,fail[h,a]])
            if r["name"]=="Rural_T58808" and r["style"]=="remote":
                # Every state at the point where the second sensor becomes necessary.
                tests.update((h,0,None) for h in range(len(fail)))
                for h in (156,85):
                    for p in range(9592,9611):
                        tests.update((h,p,a) for a in (0,1))
            for h,p,a in sorted(tests):
                s=net.powers[h:h+1] if a is None else add(net,r["injections"],a,p/1000,[h])
                if a is None:
                    rv,ri=v[h],i[h,0]
                else:
                    z,w=c.solve(s)
                    rv,ri=z[0],w[0,0]
                vm,im=d.solve(s[0])
                dv=float(abs(vm-rv).max())
                di=float(abs(im-ri).max())
                good=bool(vm.min()>.90 and vm.max()<1.10 and im.max()<net.rated)
                if dv>1.e-7 or di>1.e-4 or good!=(a is None or p<fail[h,a]):
                    raise ArithmeticError((net.label,r["style"],h,p,a,dv,di,good,fail[h]))
                rows.append([net.label,r["style"],h+1,int(p),a,good,dv,di])
    return dict(n=len(rows),max_pu=max(x[-2] for x in rows),max_A=max(x[-1] for x in rows),rows=rows)


if __name__=="__main__":
    data=_run_on_dss_thread(verify)
    (OUT/"dss.json").write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
    print({k:v for k,v in data.items() if k!="rows"})
