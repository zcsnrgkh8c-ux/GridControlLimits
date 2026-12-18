"""Physical pre-action operators, including the new active-sensing feeders."""
from __future__ import annotations

from functools import lru_cache
import os

import numpy as np

from voltpilot.engine import OpenDSSEngine, _get_dss_on_worker, _run_on_dss_thread
from voltpilot.feeders.registry import get_feeder_spec, register_custom_feeder
from voltpilot.standards import load_standard_profile
from evals.graph_regions import physics as old
from evals.phase_jepa.data import FEEDERS, PHASES
from .grids import OUT, specs


@lru_cache(maxsize=None)
def grid(split,name):
    if split!="fresh_risk":
        return old.grid(split,name)
    if name in FEEDERS:
        spec=get_feeder_spec(name)
    else:
        spec=register_custom_feeder(staging_root=OUT/"staging"/str(os.getpid()),**specs(name))
    return load_standard_profile(spec.default_standard)


def pre_states(split,ident,before):
    if split!="fresh_risk":
        return old.pre_graphs(split,ident,before)
    name,bus,scale,kw=ident
    std=grid(split,name)
    engine=OpenDSSEngine()

    def worker():
        cases=[]
        for h,phase in enumerate(PHASES):
            snap=engine.run_power_flow(name,std,scale,[old.ev(bus,scale,kw,phase)],save_snapshot=False)
            if not snap.converged or snap.compliance.grade!=before[h]["grade"]:
                raise ValueError(("Initial state changed",ident,phase))
            g=old.read_grid(_get_dss_on_worker().DSS.ActiveCircuit,bus)
            local=abs(g["volts"][g["inj"]])/g["base"][g["inj"]]
            np.testing.assert_allclose(local,before[h]["vabc"],atol=1e-7,rtol=0)
            peak=float((abs(g["current"])/g["amps"][:,None]).max()*100)
            if abs(peak-before[h]["line_pct"])>.0051:
                raise ValueError(("Inconsistent current",ident,phase,peak))
            cases.append(g)
        return cases
    return _run_on_dss_thread(worker)
