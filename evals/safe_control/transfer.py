"""Freeze early-only policies, then score their certificate expiry on later blocks."""
from collections import defaultdict
import json
import pandas as pd
from gridlimits import Tube,read_data
from gridlimits.physics import build
from .build import OUT,VALID,SOURCES,menu,save
from .policy import decoder,words,unit


def main():
    design=json.loads((VALID/"plans.json").read_bytes())
    later=defaultdict(list)
    for r in json.loads((OUT/"menus.json").read_bytes()):
        if r["kind"]=="drift":
            later[(r["net"],r["style"])].append(r)
    result=[]
    for area in ("Rural","Urban"):
        for n in read_data(area)[0]:
            for p in [a for a in design if a["name"]==n.label]:
                train=[]
                for u in SOURCES:
                    f=Tube(build(n,"rated",0.,u))
                    train.extend(menu(f,f.demand()[:p["through"]],p))
                for mode in ("curtail","update","both"):
                    frozen=decoder(train,mode)
                    for r in later[n.label,p["style"]]:
                        w=words(r,mode)
                        ids=[frozen.get(x,(x[0],0)) for x in w]
                        unsupported=any(x not in frozen for x in w)
                        expired=any(level>r["levels"][a] for a,level in ids)
                        result.append(dict(net=n.label,style=p["style"],group=r["group"],
                            source=r["source"],hour=r["index"],mode=mode,
                            unsupported=int(unsupported),expired=int(expired),
                            issued_mW=min(level for a,level in ids)*unit(p["power"]),
                            request_mW=10*unit(p["power"])))
    frame=pd.DataFrame(result)
    frame.to_csv(OUT/"transfer.csv",index=False)
    print(frame.groupby("mode")[["unsupported","expired","issued_mW","request_mW"]].sum())


if __name__=="__main__":
    main()
