"""Cross-check branch currents and negative sequence with a four-wire simulator."""
import numpy as np
from gridlimits.worker import _get_dss_on_worker, _run_on_dss_thread
from evals.margin_information.dss_check import Audit
from evals.validity_information.envelope import varied
from .prepare import networks, load, get, OUT, branches, save, table, model, E, KAPPA


def verify():
    dss = _get_dss_on_worker().DSS.NewContext()
    cache = np.load(OUT/"signals.npz")
    old, new = networks()
    rows = []
    seq = np.exp(-2j*np.pi/3)
    for net in old+new:
        name = net.label
        x = cache[name]
        hours = {49, 96, 97, 120, 144, 168}
        for r in load("histories"):
            if r["net"] == name:
                for key in ("left", "right"):
                    hours.update(range(r[key], r[key]+r["prefix"]))
        for r in get("windows"):
            if r["net"] == name and r["event"]:
                e = r["first"]+r["event"]-1
                hours.update(range(max(r["first"], e-6), e+1))
        ids = branches(net)
        for hour in sorted(hours):
            case = varied(net, KAPPA*(hour-49)/119)
            d = Audit(dss, case, model(case))
            vm, src = d.solve(net.powers[hour-1])
            c = d.circ
            y = x[hour-1]
            di = float(abs(src-y[0, 3:6]).max())
            dv = float(abs(vm-y[:, :3]).max())
            dz = 0.
            for j in ids:
                c.SetActiveElement(f"Line.l{j}")
                amps = np.asarray(c.ActiveCktElement.CurrentsMagAng[:6:2])
                di = max(di, float(abs(amps-y[j, 3:6]).max()))
            for k in d.nodes:
                c.SetActiveBus(f"b{k}")
                raw = np.array(c.ActiveBus.Voltages)
                vec = dict(zip(c.ActiveBus.Nodes, raw[::2]+1j*raw[1::2]))
                # A common neutral potential cancels from symmetrical components.
                z = abs(vec[1]+seq*vec[2]+seq**2*vec[3])/(3*E)
                dz = max(dz, float(abs(z-y[k, 6])))
            if not (di<1.e-4 and dv<1.e-7 and dz<1.e-7):
                raise ArithmeticError((name, hour, di, dv, dz))
            rows.append(dict(net=name, hour=hour, branches=len(ids), error_A=di,
                             error_pu=dv, error_neg=dz))
    return rows


if __name__ == "__main__":
    rows = _run_on_dss_thread(verify)
    table("dss", rows)
    check = dict(samples=len(rows), branch_checks=sum(r["branches"] for r in rows),
                 **{k:max(r[k] for r in rows) for k in ("error_A","error_pu","error_neg")})
    print(check)
    save("dss", check)
