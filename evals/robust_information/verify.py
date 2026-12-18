"""Cross-check continuous guarantees with fresh states and explicit-neutral OpenDSS."""
import json
import numpy as np
from .config import RHO,STYLES,model,networks,OUT,E,Tube
from .projection import R
from .counterexample import V,power,current,point
from evals.margin_information.dss_check import Audit
from gridlimits.worker import _get_dss_on_worker,_run_on_dss_thread


def tiny(dss):
    def cmd(text):
        dss.Text.Command=text
    cmd("clear")
    cmd("set defaultbasefrequency=50")
    cmd(f"new circuit.tiny phases=3 bus1=n basekv={V*np.sqrt(3)/1000:.14f} pu=1")
    cmd("edit vsource.source r1=.02 r0=.02 x1=.008 x0=.008")
    for k in range(2):
        cmd(f"new load.x{k} phases=1 bus1=n.{k+1} kv=.23 kw=20 kvar=0 conn=wye model=1 vminpu=.5 vmaxpu=1.5")
    cmd("set tolerance=0.0000000001 maxiterations=200")
    c=dss.ActiveCircuit
    dev=[]
    for z in (90.,91.8):
        for rho in (0.,.01,.05,.06,.07):
            r=point(z,rho)
            for p in [(r["heavy_W"],r["light_W"]),(r["light_W"],r["heavy_W"]),
                      (r["balanced_W"],r["balanced_W"]),
                      (power(100)-1,power(100)+1)]:
                for k in range(2):
                    cmd(f"edit load.x{k} kw={p[k]/1000:.14f} kvar=0")
                cmd("solve")
                c.SetActiveElement("Vsource.source")
                amps=np.array(c.ActiveCktElement.CurrentsMagAng[:4:2])
                error=max(abs(amps-np.array([current(w) for w in p])))
                if not c.Solution.Converged or error>1.e-6:
                    raise ArithmeticError("Analytic example mismatch")
                dev.append(float(error))
    return {"n":len(dev),"max_A":max(dev)}


def validate():
    dss=_get_dss_on_worker().DSS.NewContext()
    out={"example":tiny(dss),"seed":2026121806}
    rng=np.random.default_rng(out["seed"])
    rows=json.loads((OUT/"projected.json").read_bytes())
    stats=[]
    for net in networks():
        c=model(net)
        f=Tube(c)
        d=Audit(dss,net,c)
        s=f.demand()
        for style in STYLES:
            slug=net.label+"_"+style
            with np.load(OUT/(slug+".npz")) as z:
                raw=dict(z)
            with np.load(OUT/(slug+"_projection.npz")) as z:
                proj=dict(z)
            js=[f.index(int(raw["node"]),a) for a in range(2)]
            samples=0
            for rad in (1,2,3):
                rho=RHO[rad]
                bound=proj["low"] if rad==R else raw["low"][rad]
                radius=proj["radius"] if rad==R else raw["radius"][rad]
                for trial in range(3):
                    xi=rng.choice([-1.,1.],s.shape) if trial==0 else rng.uniform(-1,1,s.shape)
                    p=s*(1+rho*xi)
                    pt=f.point(p)
                    y=abs(pt.v).reshape(len(s),-1,3)/E
                    if ((abs(y-raw["y"])-radius)>1.e-10).any():
                        raise ArithmeticError("Observation outside enclosure")
                    for a,j in enumerate(js):
                        frac=1 if trial<2 else rng.uniform(size=len(s))
                        check=f.injection(p,j,bound[:,a]*frac)
                        if f.slack(check).min()<=-1.e-10:
                            raise ArithmeticError("Unsafe certified sample")
                    samples+=3*len(s)
            errors=[]
            def test(load,must_pass):
                demand=np.zeros((len(net.buses),3),complex)
                demand[c.active]=load.reshape(-1,3)
                v,i=d.solve(demand)
                x=f.point(load[None,:])
                dv=float(abs(v-abs(x.v).reshape(-1,3)/E).max())
                di=float(abs(i-abs(f.root(x.i))[0]).max())
                good=v.min()>.90 and v.max()<1.10 and i.max()<net.rated
                if dv>1.e-7 or di>1.e-4 or not np.isfinite([dv,di]).all() or bool(good)!=must_pass:
                    raise ArithmeticError((slug,dv,di,must_pass,good))
                errors.append((dv,di))
                return v
            base=[s,s*1.05,*[s*(1+.05*sg) for sg in proj["signs"]]]
            ceilings=[raw["hi"],raw["witness"][R],*proj["vals"]]
            def state(label):
                kind=" +ab".index(label[-1]) if label[-1] in "+ab" else 0
                h=int(label.rstrip("+ab"))-1
                return base[kind][h],ceilings[kind][h]
            n_witness=0
            for q in rows:
                if (q["style"],q["feeder"],q["mode"],q["eps"],q["window"])!=(
                        style,net.label,"one",.002,"test"):
                    continue
                hours=np.arange(q["first"]-1,q["last"])
                h=hours[proj["low"][hours].max(1).argmin()]
                for a,j in enumerate(js):
                    load=(s[h]*(1+rng.uniform(-.05,.05,size=s.shape[1]))).copy()
                    load[j]+=proj["low"][h,a]-.001
                    test(load,True)
                # Upper physical bound at one actual state, two forced failures.
                _,k,h=min((ceilings[k][h].max(),k,h) for h in hours for k in range(4))
                for a,j in enumerate(js):
                    load=base[k][h].copy()
                    load[j]+=ceilings[k][h,a]
                    test(load,False)
                if q["loss_lo"]>0:
                    sensors=[]
                    for a,key in enumerate(("witness_i","witness_j")):
                        load,limits=state(q[key])
                        sensors.append(test(load,True)[q["site"]])
                        z=load.copy()
                        z[js[a]]+=limits[a]
                        test(z,False)
                    if abs(sensors[0]-sensors[1]).max()>2*q["eps"]+1.e-9:
                        raise ArithmeticError("Separated witness")
                    n_witness+=1
            stats.append(dict(net=net.label,style=style,samples=samples,
                              dss=len(errors),max_pu=max(x[0] for x in errors),
                              max_A=max(x[1] for x in errors),conflicts=n_witness))
    out.update(stats=stats,samples=sum(r["samples"] for r in stats),dss=sum(r["dss"] for r in stats),
               conflicts=sum(r["conflicts"] for r in stats),max_A=max(r["max_A"] for r in stats),
               max_pu=max(r["max_pu"] for r in stats))
    return out


if __name__=="__main__":
    result=_run_on_dss_thread(validate)
    (OUT/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print({k:v for k,v in result.items() if k!="stats"})
