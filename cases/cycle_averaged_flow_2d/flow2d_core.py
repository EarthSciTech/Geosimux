"""2D cycle-averaged flow with creep memory (standalone).

Rectangle 0 <= x <= W, 0 <= z <= H, cell-centred finite volumes, porosity as the conserved
unknown. Mechanics: the local uniaxial-strain model of the creep-consolidation column in every cell (vertical strain
only, prescribed total vertical stress sigma_v(x, t)); flow: 2D Darcy with kappa(phi). This is the
uncoupled-total-stress closure of reservoir compaction; horizontal stress redistribution (full
Biot coupling) is not represented. Drained sides have p = 0, the others are closed.

NumPy/SciPy only.
"""

from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "creep_consolidation_column"))

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp

from column_core import LAWS, SGN_EPS, Par, corners

SIDES = ("top", "bottom", "left", "right")


@dataclass(frozen=True)
class Geo:
    nx: int = 24
    nz: int = 24
    W: float = 1.0
    H: float = 1.0
    drains: tuple[str, ...] = ("top", "right")
    load: str = "uniform"  # "uniform" | "strip" (smooth footprint, loaded towards x = 0)
    strip_centre: float = 0.5
    strip_width: float = 0.1
    kappa_field: str = "uniform"  # "uniform" | "gradx" (ln kappa0 linear in x, factor kfac)
    kfac: float = 3.0

    @property
    def dx(self) -> float:
        return self.W / self.nx

    @property
    def dz(self) -> float:
        return self.H / self.nz

    @property
    def n(self) -> int:
        return self.nx * self.nz

    def xc(self) -> np.ndarray:
        return np.tile((np.arange(self.nx) + 0.5) * self.dx, self.nz)

    def zc(self) -> np.ndarray:
        return np.repeat((np.arange(self.nz) + 0.5) * self.dz, self.nx)

    def footprint(self) -> np.ndarray:
        if self.load == "uniform":
            return np.ones(self.n)
        return 0.5 * (1.0 - np.tanh((self.xc() - self.strip_centre * self.W) / (self.strip_width * self.W)))

    def kmult(self) -> np.ndarray:
        if self.kappa_field == "uniform":
            return np.ones(self.n)
        return np.exp(np.log(self.kfac) * (self.xc() / self.W - 0.5))


def law2(base: Par, name: str, tau_R: float = 5.0) -> Par:
    kw = dict(LAWS[name])
    if name in ("L3", "L3i"):
        kw["tau_R"] = tau_R
    return replace(base, **kw)


class Model:
    """State y = [phi, e, theta, r] (4 n) followed by the cumulative outflow through each
    drained side."""

    def __init__(self, p: Par, g: Geo, creep_on: bool = True) -> None:
        self.p, self.g = p, g
        self.creep_on = creep_on and p.A > 0.0
        self.tc, self.sc = corners(p)
        self.fp = g.footprint()
        self.km = g.kmult()
        self.nd = len(g.drains)

    # ---- loading
    def sv(self, t: float) -> np.ndarray:
        s = float(np.interp(t, self.tc, self.sc))
        return self.p.s_lo + (s - self.p.s_lo) * self.fp

    # ---- algebraic fields
    def fields(self, y: np.ndarray, sv: np.ndarray) -> dict[str, np.ndarray]:
        p, n = self.p, self.g.n
        phi, e, th, r = y[:n], y[n : 2 * n], y[2 * n : 3 * n], y[3 * n : 4 * n]
        pr = (phi - p.phi0 + th + p.alpha * (sv - 4.0 * p.G / 3.0 * th + 2.0 * p.G * e) / p.M) / p.cs
        eps = (sv - p.alpha * pr + p.K * th + 2.0 * p.G * e) / p.M
        return dict(phi=phi, e=e, th=th, r=r, p=pr, eps=eps, q=2.0 * p.G * eps - 3.0 * p.G * e, pe=p.K * (eps - th))

    def kappa(self, phi: np.ndarray) -> np.ndarray:
        return self.p.kappa0 * self.km * (phi / self.p.phi0) ** self.p.m_k

    def face_k(self, kap: np.ndarray) -> dict[str, np.ndarray]:
        g = self.g
        k = kap.reshape(g.nz, g.nx)
        return dict(
            x=2.0 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1]),  # (nz, nx-1)
            z=2.0 * k[1:, :] * k[:-1, :] / (k[1:, :] + k[:-1, :]),  # (nz-1, nx)
            top=k[0, :], bottom=k[-1, :], left=k[:, 0], right=k[:, -1],
        )

    def fluxes(self, kf: dict[str, np.ndarray], pr: np.ndarray) -> dict[str, np.ndarray]:
        """Interior face fluxes (positive towards +x, +z) and outward fluxes on drained sides."""
        g = self.g
        P = pr.reshape(g.nz, g.nx)
        out = dict(x=-kf["x"] * (P[:, 1:] - P[:, :-1]) / g.dx, z=-kf["z"] * (P[1:, :] - P[:-1, :]) / g.dz)
        for s in g.drains:
            if s == "top":
                out[s] = kf[s] * P[0, :] / (0.5 * g.dz)
            elif s == "bottom":
                out[s] = kf[s] * P[-1, :] / (0.5 * g.dz)
            elif s == "left":
                out[s] = kf[s] * P[:, 0] / (0.5 * g.dx)
            else:
                out[s] = kf[s] * P[:, -1] / (0.5 * g.dx)
        return out

    def divergence(self, fl: dict[str, np.ndarray]) -> np.ndarray:
        g = self.g
        d = np.zeros((g.nz, g.nx))
        d[:, :-1] += fl["x"] / g.dx
        d[:, 1:] -= fl["x"] / g.dx
        d[:-1, :] += fl["z"] / g.dz
        d[1:, :] -= fl["z"] / g.dz
        if "top" in fl:
            d[0, :] += fl["top"] / g.dz
        if "bottom" in fl:
            d[-1, :] += fl["bottom"] / g.dz
        if "left" in fl:
            d[:, 0] += fl["left"] / g.dx
        if "right" in fl:
            d[:, -1] += fl["right"] / g.dx
        return d.ravel()

    def side_total(self, fl: dict[str, np.ndarray]) -> np.ndarray:
        g = self.g
        return np.array([fl[s].sum() * (g.dx if s in ("top", "bottom") else g.dz) for s in g.drains])

    # ---- right-hand side
    def rhs(self, t: float, z: np.ndarray) -> np.ndarray:
        p, n = self.p, self.g.n
        y = z[: 4 * n]
        f = self.fields(y, self.sv(t))
        fl = self.fluxes(self.face_k(self.kappa(f["phi"])), f["p"])
        out = np.zeros_like(z)
        out[:n] = -self.divergence(fl)
        if self.creep_on:
            drive = np.abs(f["q"]) + p.beta * f["pe"]
            H = 1.0 if np.isinf(p.gstar) else np.exp(-f["r"] / p.gstar)
            gd = p.A * (np.maximum(drive, 0.0) / p.s_hi) ** p.n * H
            out[n : 2 * n] = gd * f["q"] / np.sqrt(f["q"] ** 2 + SGN_EPS**2)
            out[2 * n : 3 * n] = p.beta * gd
            out[3 * n : 4 * n] = gd - (0.0 if np.isinf(p.tau_R) else f["r"] / p.tau_R)
        out[4 * n :] = self.side_total(fl)
        return out

    def sparsity(self) -> sp.csr_matrix:
        g, n = self.g, self.g.n
        ex = sp.diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(g.nx, g.nx))
        ez = sp.diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(g.nz, g.nz))
        lap = (sp.kron(sp.identity(g.nz), ex) + sp.kron(ez, sp.identity(g.nx))).tocsr()
        lap.data[:] = 1.0
        eye = sp.identity(n)
        core = sp.bmat([[lap, lap, lap, None], [eye, eye, eye, eye], [eye, eye, eye, eye], [eye, eye, eye, eye]])
        side = sp.csr_matrix(np.ones((self.nd, 3 * n)))
        return sp.bmat([[core, None], [sp.hstack([side, sp.csr_matrix((self.nd, n))]), sp.csr_matrix((self.nd, self.nd))]], format="csr")

    def y0(self) -> np.ndarray:
        n = self.g.n
        y = np.zeros(4 * n + self.nd)
        y[:n] = self.p.phi0 - self.p.alpha * self.p.s_lo / self.p.M
        return y


@dataclass
class Cycle:
    """Cycle means and totals (fluxes are time integrals over the cycle)."""

    t0: float
    V: np.ndarray  # exact outflow per drained side (from the ODE states)
    Vq: np.ndarray  # the same by quadrature of the sampled flux
    S: float  # stroke: half the integral of |side flux| summed over the sides
    dphi: np.ndarray  # porosity change over the cycle (n)
    I: dict[str, np.ndarray] = field(default_factory=dict)  # integrated face fluxes
    kf: dict[str, np.ndarray] = field(default_factory=dict)  # cycle-mean face kappa
    pbar: np.ndarray | None = None
    phibar: np.ndarray | None = None
    state_end: np.ndarray | None = None


def simpson_weights(m: int) -> np.ndarray:
    assert m % 2 == 1
    w = np.ones(m)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w / 3.0


def run(model: Model, y0: np.ndarray | None = None, t0: float = 0.0, ns: int = 41, rtol: float = 1e-8,
        atol: float = 1e-12, keep: str = "all") -> list[Cycle]:
    """Integrate cycle by cycle; ns Simpson samples per load segment (odd)."""
    p, g = model.p, model.g
    n = g.n
    z = model.y0() if y0 is None else y0.copy()
    spar = model.sparsity()
    tc = model.tc
    ncyc = int(round((p.T - t0) / p.t_cyc)) if p.cyclic else int(round((p.T - t0) / p.t_cyc))
    out: list[Cycle] = []
    w = simpson_weights(ns)
    for k in range(ncyc):
        a0 = t0 + k * p.t_cyc
        brk = np.unique(np.concatenate([[a0], tc[(tc > a0 + 1e-12) & (tc < a0 + p.t_cyc - 1e-12)], [a0 + p.t_cyc]]))
        zs = z.copy()
        I: dict[str, np.ndarray] = {}
        K: dict[str, np.ndarray] = {}
        pb = np.zeros(n)
        phb = np.zeros(n)
        S = 0.0
        for a, b in zip(brk[:-1], brk[1:]):
            te = np.linspace(a, b, ns)
            sol = solve_ivp(model.rhs, (a, b), z, method="Radau", t_eval=te, rtol=rtol, atol=atol, jac_sparsity=spar)
            if not sol.success:
                raise RuntimeError(sol.message)
            h = (b - a) / (ns - 1)
            for i in range(ns):
                f = model.fields(sol.y[: 4 * n, i], model.sv(te[i]))
                kf = model.face_k(model.kappa(f["phi"]))
                fl = model.fluxes(kf, f["p"])
                wi = w[i] * h
                for key, v in fl.items():
                    I[key] = I.get(key, 0.0) + wi * v
                for key, v in kf.items():
                    K[key] = K.get(key, 0.0) + wi * v / p.t_cyc
                pb += wi * f["p"] / p.t_cyc
                phb += wi * f["phi"] / p.t_cyc
                S += 0.5 * wi * sum(np.abs(fl[s]).sum() * (g.dx if s in ("top", "bottom") else g.dz) for s in g.drains)
            z = sol.y[:, -1]
        Vq = np.array([I[s].sum() * (g.dx if s in ("top", "bottom") else g.dz) for s in g.drains])
        c = Cycle(a0, z[4 * n :] - zs[4 * n :], Vq, S, z[:n] - zs[:n])
        if keep == "all" or k == ncyc - 1:
            c.I, c.kf, c.pbar, c.phibar = I, K, pb, phb
        if k == ncyc - 1:
            c.state_end = z.copy()
        out.append(c)
    return out


# ----------------------------------------------------------------------------- mean-flow analysis
def weight_field(model: Model, kf: dict[str, np.ndarray], side_a: str) -> np.ndarray:
    """kappa-bar-harmonic w with w = 1 on drained side `side_a`, 0 on the other drained sides."""
    g = model.g
    n = g.n
    idx = np.arange(n).reshape(g.nz, g.nx)
    rows, cols, vals = [], [], []
    b = np.zeros(n)

    def add(i, j, c):
        rows.extend([i, i, j, j])
        cols.extend([i, j, j, i])
        vals.extend([c, -c, c, -c])

    cx = kf["x"] * g.dz / g.dx
    cz = kf["z"] * g.dx / g.dz
    for (i, j), c in zip(zip(idx[:, :-1].ravel(), idx[:, 1:].ravel()), cx.ravel()):
        add(i, j, c)
    for (i, j), c in zip(zip(idx[:-1, :].ravel(), idx[1:, :].ravel()), cz.ravel()):
        add(i, j, c)
    for s in g.drains:
        cells = dict(top=idx[0, :], bottom=idx[-1, :], left=idx[:, 0], right=idx[:, -1])[s]
        c = kf[s] * ((g.dx / (0.5 * g.dz)) if s in ("top", "bottom") else (g.dz / (0.5 * g.dx)))
        rows.extend(cells)
        cols.extend(cells)
        vals.extend(c)
        if s == side_a:
            b[cells] += c
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return spla.spsolve(A.tocsc(), b)


def decompose(model: Model, c: Cycle, side_a: str) -> dict[str, float]:
    """V_A = sum_c w s V_c (storage share) + sum_f R_f A_f (w_2 - w_1) (rectified transfer T).

    R_f = qbar_f + kbar_f grad(pbar)_f on every face (ghost values pbar = 0, w = 1 or 0 on the
    drained sides). All quantities are totals over the cycle.
    """
    g, p = model.g, model.p
    w = weight_field(model, c.kf, side_a).reshape(g.nz, g.nx)
    P = c.pbar.reshape(g.nz, g.nx)
    tcy = p.t_cyc
    storage = float((w.ravel() * (-c.dphi)).sum() * g.dx * g.dz)
    # interior faces
    Rx = c.I["x"] + c.kf["x"] * (P[:, 1:] - P[:, :-1]) / g.dx * tcy
    Rz = c.I["z"] + c.kf["z"] * (P[1:, :] - P[:-1, :]) / g.dz * tcy
    T = float((Rx * (w[:, 1:] - w[:, :-1])).sum() * g.dz + (Rz * (w[1:, :] - w[:-1, :])).sum() * g.dx)
    rect_norm = float(np.abs(Rx).sum() * g.dz + np.abs(Rz).sum() * g.dx)
    for s in g.drains:
        wb = 1.0 if s == side_a else 0.0
        if s == "top":
            pc, wc, d, a = P[0, :], w[0, :], 0.5 * g.dz, g.dx
        elif s == "bottom":
            pc, wc, d, a = P[-1, :], w[-1, :], 0.5 * g.dz, g.dx
        elif s == "left":
            pc, wc, d, a = P[:, 0], w[:, 0], 0.5 * g.dx, g.dz
        else:
            pc, wc, d, a = P[:, -1], w[:, -1], 0.5 * g.dx, g.dz
        Rb = c.I[s] - c.kf[s] * pc / d * tcy  # outward
        T += float((Rb * (wb - wc)).sum() * a)
    ia = model.g.drains.index(side_a)
    return dict(V_A=float(c.V[ia]), storage=storage, T=T, resid=float(c.V[ia] - storage - T), rect_norm=rect_norm,
                S=c.S, dV=float(-c.dphi.sum() * g.dx * g.dz), quad=float(np.max(np.abs(c.V - c.Vq))))


def circulation(model: Model, c: Cycle, side_a: str) -> dict[str, float]:
    """Residual (divergence-free) mean flow q_c = qbar - q_s, q_s = -kbar grad(psi) the flow
    that the cycle's pore-volume change alone would drive; reports its size."""
    g, p = model.g, model.p
    n = g.n
    idx = np.arange(n).reshape(g.nz, g.nx)
    rows, cols, vals = [], [], []
    cx = c.kf["x"] * g.dz / g.dx
    cz = c.kf["z"] * g.dx / g.dz

    def add(i, j, cc):
        rows.extend([i, i, j, j]); cols.extend([i, j, j, i]); vals.extend([cc, -cc, cc, -cc])

    for (i, j), cc in zip(zip(idx[:, :-1].ravel(), idx[:, 1:].ravel()), cx.ravel()):
        add(i, j, cc)
    for (i, j), cc in zip(zip(idx[:-1, :].ravel(), idx[1:, :].ravel()), cz.ravel()):
        add(i, j, cc)
    for s in g.drains:
        cells = dict(top=idx[0, :], bottom=idx[-1, :], left=idx[:, 0], right=idx[:, -1])[s]
        cc = c.kf[s] * ((g.dx / (0.5 * g.dz)) if s in ("top", "bottom") else (g.dz / (0.5 * g.dx)))
        rows.extend(cells); cols.extend(cells); vals.extend(cc)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    src = -c.dphi * g.dx * g.dz  # volume released per cell over the cycle
    psi = spla.spsolve(A, src).reshape(g.nz, g.nx)
    qsx = -c.kf["x"] * (psi[:, 1:] - psi[:, :-1]) / g.dx
    qsz = -c.kf["z"] * (psi[1:, :] - psi[:-1, :]) / g.dz
    qcx, qcz = c.I["x"] - qsx, c.I["z"] - qsz
    return dict(qc_max=float(max(np.abs(qcx).max(), np.abs(qcz).max())),
                qc_l1=float(np.abs(qcx).sum() * g.dz * g.dx + np.abs(qcz).sum() * g.dx * g.dz),
                qbar_max=float(max(np.abs(c.I["x"]).max(), np.abs(c.I["z"]).max())))
