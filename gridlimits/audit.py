"""Explicit four-wire OpenDSS audit, running on the private DSS worker."""
import numpy as np
from .feeders import E

class Audit:
    def __init__(self,dss,net,c):
        self.dss=dss
        def cmd(s):
            dss.Text.Command=s
        cmd("clear")
        cmd("set defaultbasefrequency=50")
        cmd(f"new circuit.audit phases=3 bus1=b0 basekv=0.4 pu={c.source_pu:.16g}")
        z=c.src_z
        cmd(f"edit Vsource.source r1={z.real:.16f} x1={z.imag:.16f} "
            f"r0={z.real:.16f} x0={z.imag:.16f}")
        rep=[0]
        def endpoint(k):
            return "b0.1.2.3.0" if k==0 else f"b{k}.1.2.3.4"
        def mat(diag):
            return "["+" | ".join(" ".join(f"{v:.16f}" for v in x[:j+1]) for j,x in enumerate(diag))+"]"
        for j,k in enumerate(net.parent[1:],start=1):
            if not np.any(c.primitive[j]):
                rep.append(rep[k])
                continue
            rep.append(j)
            cmd(f"new Line.l{j} phases=4 bus1={endpoint(rep[k])} bus2={endpoint(j)} "
                f"length=1 units=km rmatrix={mat(c.primitive[j].real)} xmatrix={mat(c.primitive[j].imag)} "
                f"cmatrix={mat(np.zeros((4,4)))}")
        self.rep=rep
        self.active=c.active
        self.nodes=sorted(set(rep))
        for k in c.active:
            j=rep[k]
            for a in range(3):
                cmd(f"new Load.p{k}_{a} phases=1 bus1=b{j}.{a+1}.{4 if j else 0} conn=wye "
                    f"kv={E/1000:.14f} kw=0.001 kvar=0 model=1 vminpu=.4 vmaxpu=2")
        cmd("set maxiterations=200 tolerance=0.0000000001")
        cmd("set voltagebases=[0.4]")
        cmd("calcvoltagebases")
        self.circ=dss.ActiveCircuit
        self.cmd=cmd

    def solve(self,s):
        c=self.circ
        for k in self.active:
            for a in range(3):
                pq=s[k,a]/1000
                self.cmd(f"edit Load.p{k}_{a} kw={pq.real:.13f} kvar={pq.imag:.13f}")
        self.cmd("solve")
        if not c.Solution.Converged or c.NumBuses!=len(self.nodes):
            raise ArithmeticError(("DSS convergence / topology",c.Solution.Converged,c.NumBuses,len(self.nodes)))
        vm=np.empty((len(self.rep),3))
        for k in self.nodes:
            c.SetActiveBus(f"b{k}")
            raw=np.asarray(c.ActiveBus.Voltages)
            v=dict(zip(c.ActiveBus.Nodes,raw[::2]+1j*raw[1::2]))
            vm[k]=[abs(v[a]-v.get(4,0j))/E for a in (1,2,3)]
        c.SetActiveElement("Vsource.source")
        im=c.ActiveCktElement.CurrentsMagAng[:6:2].copy()
        return vm[self.rep],im

    def line_currents(self):
        currents=np.zeros((len(self.rep),4))
        for j in self.nodes:
            if j:
                self.circ.SetActiveElement(f"Line.l{j}")
                currents[j]=self.circ.ActiveCktElement.CurrentsMagAng[:8:2]
        return currents


