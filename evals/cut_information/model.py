"""Adversarially paired loads. State bit 1 places the higher A load at U."""
from pathlib import Path
import numpy as np
from evals.radial_information.network import E, Tree, Feeder

OUT = Path(__file__).resolve().parents[2] / "outputs" / "information-20261218-cuts"
AMP_ERR = 1.
PU_ERR = .002
SIZES = (33, 65, 129)
SHAPES = ("star", "binary", "spine")
ODD = (1, 3, 5, 7, 9, 15, 17, 31, 63)


def bits(k):
    return ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(int)


class Pairs:
    def __init__(self, k, n=None, shape="star", mutual=0., skew=0.):
        self.local = n is not None
        if k < 1 or (self.local and (n < 2+3*k or shape not in SHAPES)):
            raise ValueError("Invalid tree parameters")
        self.k = k
        self.n = n if self.local else 2+2*k
        self.u = np.arange(self.n-2*k, self.n, 2)
        self.w = self.u+1
        if self.local:
            # Buses 2..k+1 host a pair each. Extra buses have positive loads.
            parent = [-1, 0]
            for j in range(2, self.n-2*k):
                parent.append({"star": 1, "binary": j//2, "spine": j-1}[shape])
            parent += np.repeat(np.arange(k)+2, 2).tolist()
            r = [.3, .7] + [.35]*(self.n-2*k-2) + [40., 40.*(1+skew)]*k
            name = f"{shape}_{n}_{k}_{mutual}_{skew}"
        else:
            parent = [-1, 0]+[1]*(2*k)
            r = [1., 3.]+[50.*k, 50.*k*(1+skew)]*k
            name = f"shared_{k}_{skew}"
        self.tree = Tree(name, tuple(parent), tuple(r), mutual)
        self.grid = Feeder(self.tree)
        self.grid.limit[:] = 1000.
        if self.local:
            self.grid.limit[self.u] = 52.

    def loads(self, x, action=None):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.k or not np.isin(x, [0, 1]).all():
            raise ValueError("Expected a matrix of binary states")
        z = np.zeros((len(x), self.n, 3))
        if self.local:
            z[:, 1:self.u[0]] = 300./(self.u[0]-1)
        scale = 1 if self.local else self.k
        vals = np.array([[2000., 9000., 1000.], [9000., 2000., 1000.]])/scale
        z[:, self.u] = vals[x.astype(int)]
        z[:, self.w] = vals[1-x.astype(int)]
        if action is not None:
            a = np.asarray(action)
            if not np.isin(a, [0, 1]).all():
                raise ValueError("Action 0=A, 1=B")
            a = np.broadcast_to(a, x.shape)
            if not self.local and np.any(a != a[:, :1]):
                raise ValueError("Only one common command in the shared case")
            z[:, self.u] += 6000./scale*np.eye(3)[a.astype(int)]
        return z

    def delta(self, z, watts=None):
        d = np.zeros_like(z)
        if self.local:
            d[:, 1:self.u[0]] = 30./(self.u[0]-1)
            d[:, self.u[0]:] = 100. if watts is None else watts
        else:
            d[:, 2:] = (.1 if watts is None else watts)/self.k
        return d

    def signature(self, tol=1.e-7):
        """Identify which edge currents and node voltages change for each single flip."""
        x = np.vstack((np.zeros(self.k, int), np.eye(self.k, dtype=int)))
        v, i, _ = self.grid.solve(self.loads(x))
        rows = []
        for values in (i, v):
            diff = np.max(abs(values[1:]-values[0]), axis=-1)
            rows.append([np.flatnonzero(row>tol).tolist() for row in diff])
        expected = [[int(u), int(w)] for u, w in zip(self.u, self.w)]
        if any(r != expected for r in rows):
            raise AssertionError("Wrong support of a swap")
        return expected, float(abs(i[1:, 0]-i[0, 0]).max())


def reference_limit():
    net = Pairs(2)
    z = net.loads([[1, 0]], 0)
    return float(abs(net.grid.solve(z)[1][0, 1, 0]))


def representatives(k):
    return (np.arange(k) < np.arange(k+1)[:, None]).astype(int)


def safe_labels(net, z, watts=None):
    """Separate definite pass, definite violation and unknown over each load box."""
    f = net.grid
    v, i, dv, di, beta = f.enclose(z, net.delta(z, watts))
    ok = f.safe(v, i, dv, di)
    bad = ((abs(v)+dv <= .95*E) | (abs(v)-dv >= 1.05*E) |
           (abs(i)-di >= f.limit)).any((-2, -1))
    return ok, bad, (v, i, dv, di, beta)
