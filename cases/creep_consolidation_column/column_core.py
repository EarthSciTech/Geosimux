"""Conservative 1D creep-consolidation-solute column (standalone).

Compression positive, small
strain, column 0 <= z <= L drained at z = 0 and closed at z = L, reference (solid) coordinates.

Hydro-mechanics: finite volumes, porosity as the conserved unknown, pressure algebraic, stiff
method-of-lines integration between the corners of the load history.
Solute E: finite volumes in z with flux-limited advection and implicit diffusion/dispersion; the
advective flux is reconstructed from the stored porosity change, so the discrete solute balance
is consistent with the discrete fluid balance.
Solute P: the same problem in the pore-volume coordinate m = int_z^L phi dz', where advection is
absent; it uses the stored porosity and flux only.

No Geosimux import. NumPy/SciPy only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded

SGN_EPS = 1e-9  # smoothing of sgn(q) [stress units]


@dataclass(frozen=True)
class Par:
    """Non-dimensional parameters."""

    K: float = 0.6
    G: float = 0.3
    alpha: float = 0.9
    S: float = 0.05
    phi0: float = 0.20
    kappa0: float = 0.86
    m_k: float = 3.0
    s_hi: float = 0.02
    s_lo: float = 0.002
    n: float = 2.0
    beta: float = 0.5
    A: float = 0.005
    gstar: float = 0.003  # inf: no hardening
    tau_R: float = np.inf  # inf: no recovery
    t_cyc: float = 1.0
    duty: float = 0.5
    ramp: float = 0.1  # fraction of t_cyc
    T: float = 40.0
    cyclic: bool = True
    Dm: float = 2e-4
    aL: float = 1e-3
    N: int = 200
    n_out: int = 200  # stored times per cycle
    frozen: bool = False  # T5: transport properties frozen at phi0

    @property
    def M(self) -> float:
        return self.K + 4.0 * self.G / 3.0

    @property
    def cs(self) -> float:
        return self.S + self.alpha**2 / self.M


LAWS = {
    "L0": dict(A=0.0),
    "L1": dict(gstar=np.inf, tau_R=np.inf),
    "L2": dict(tau_R=np.inf),
    "L3": dict(),  # tau_R from the case
    "L3i": dict(beta=0.0),
}


def law(base: Par, name: str, tau_R: float = 5.0) -> Par:
    kw = dict(LAWS[name])
    if name in ("L3", "L3i"):
        kw["tau_R"] = tau_R
    return replace(base, **kw)


# ----------------------------------------------------------------------------- loading
def corners(p: Par) -> tuple[np.ndarray, np.ndarray]:
    """Corner times and values of the piecewise-linear load history on [0, T]."""
    rt = p.ramp * p.t_cyc
    if not p.cyclic:
        return np.array([0.0, rt, p.T]), np.array([p.s_lo, p.s_hi, p.s_hi])
    hold_hi = p.duty * p.t_cyc - rt
    hold_lo = p.t_cyc - 2 * rt - hold_hi
    assert hold_hi > 0 and hold_lo > 0
    ncyc = int(round(p.T / p.t_cyc))
    t, s = [0.0], [p.s_lo]
    for k in range(ncyc):
        t0 = k * p.t_cyc
        t += [t0 + rt, t0 + rt + hold_hi, t0 + 2 * rt + hold_hi, t0 + p.t_cyc]
        s += [p.s_hi, p.s_hi, p.s_lo, p.s_lo]
    return np.array(t), np.array(s)


def load_at(p: Par, t: np.ndarray | float) -> np.ndarray:
    tc, sc = corners(p)
    return np.interp(t, tc, sc)


def t_load(p: Par, t: np.ndarray) -> np.ndarray:
    """Time under load int (s - s_lo)/(s_hi - s_lo) dt, exact for the piecewise-linear load."""
    tc, sc = corners(p)
    w = (sc - p.s_lo) / (p.s_hi - p.s_lo)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(tc))])
    wi = np.interp(t, tc, w)
    k = np.clip(np.searchsorted(tc, t, side="right") - 1, 0, len(tc) - 2)
    return cum[k] + 0.5 * (w[k] + wi) * (t - tc[k])


# ----------------------------------------------------------------------------- hydro-mechanics
def fields(p: Par, y: np.ndarray, sv: float) -> dict[str, np.ndarray]:
    N = p.N
    phi, e, th, r = y[:N], y[N : 2 * N], y[2 * N : 3 * N], y[3 * N : 4 * N]
    M, K, G, a = p.M, p.K, p.G, p.alpha
    pr = (phi - p.phi0 + th + a * (sv - 4.0 * G / 3.0 * th + 2.0 * G * e) / M) / p.cs
    eps = (sv - a * pr + K * th + 2.0 * G * e) / M
    q = 2.0 * G * eps - 3.0 * G * e
    pe = K * (eps - th)
    return dict(phi=phi, e=e, th=th, r=r, p=pr, eps=eps, q=q, pe=pe)


def darcy(p: Par, phi: np.ndarray, pr: np.ndarray) -> np.ndarray:
    """Face fluxes (N + 1), positive downward; face 0 is the drained top, face N the base."""
    dz = 1.0 / p.N
    kap = p.kappa0 * (phi / p.phi0) ** p.m_k
    qf = np.zeros(p.N + 1)
    kh = 2.0 * kap[1:] * kap[:-1] / (kap[1:] + kap[:-1])
    qf[1:-1] = -kh * (pr[1:] - pr[:-1]) / dz
    qf[0] = -kap[0] * pr[0] / (0.5 * dz)
    return qf


def rhs(t: float, y: np.ndarray, p: Par, tc: np.ndarray, sc: np.ndarray) -> np.ndarray:
    N = p.N
    sv = float(np.interp(t, tc, sc))
    f = fields(p, y, sv)
    qf = darcy(p, f["phi"], f["p"])
    out = np.empty_like(y)
    out[:N] = -(qf[1:] - qf[:-1]) * N
    if p.A == 0.0:
        out[N:] = 0.0
        return out
    drive = np.abs(f["q"]) + p.beta * f["pe"]
    H = 1.0 if np.isinf(p.gstar) else np.exp(-f["r"] / p.gstar)
    gd = p.A * (np.maximum(drive, 0.0) / p.s_hi) ** p.n * H
    sg = f["q"] / np.sqrt(f["q"] ** 2 + SGN_EPS**2)
    out[N : 2 * N] = gd * sg
    out[2 * N : 3 * N] = p.beta * gd
    out[3 * N :] = gd - (0.0 if np.isinf(p.tau_R) else f["r"] / p.tau_R)
    return out


def sparsity(N: int) -> sp.csr_matrix:
    tri = sp.diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(N, N))
    eye = sp.identity(N)
    blocks = [
        [tri, tri, tri, None],
        [eye, eye, eye, eye],
        [eye, eye, eye, eye],
        [eye, eye, eye, eye],
    ]
    return sp.bmat(blocks, format="csr")


@dataclass
class HM:
    p: Par
    t: np.ndarray  # stored times
    Y: np.ndarray  # states (nt, 4N)
    Q: np.ndarray  # cumulative boundary outflow from the Darcy flux (nt)
    qD: np.ndarray  # Darcy face flux at stored times (nt, N + 1)
    nfev: int

    def f(self, i: int) -> dict[str, np.ndarray]:
        return fields(self.p, self.Y[i], float(load_at(self.p, self.t[i])))


def run_hm(
    p: Par,
    y0: np.ndarray | None = None,
    t0: float = 0.0,
    rtol: float = 1e-8,
    atol: float = 1e-12,
    method: str = "Radau",
) -> HM:
    """Integrate from t0 to p.T; the extra last state is the cumulative boundary outflow."""
    N = p.N
    tc, sc = corners(p)
    if y0 is None:
        y0 = np.zeros(4 * N)
        y0[:N] = p.phi0 - p.alpha * sc[0] / p.M  # drained equilibrium under the initial load
    spar = sp.bmat([[sparsity(N), None], [sp.csr_matrix(np.r_[1, 1, 1, np.zeros(4 * N - 3)]), sp.csr_matrix((1, 1))]], format="csr")
    spar = spar.tolil()
    spar[4 * N, N] = 1
    spar[4 * N, 2 * N] = 1
    spar = spar.tocsr()

    def fun(t: float, z: np.ndarray) -> np.ndarray:
        d = rhs(t, z[:-1], p, tc, sc)
        f = fields(p, z[:-1], float(np.interp(t, tc, sc)))
        q0 = -p.kappa0 * (f["phi"][0] / p.phi0) ** p.m_k * f["p"][0] / (0.5 / N)
        return np.append(d, -q0)

    dt_out = p.t_cyc / p.n_out
    nt = int(round((p.T - t0) / dt_out))
    tout = t0 + dt_out * np.arange(nt + 1)
    Y = np.empty((nt + 1, 4 * N))
    Q = np.empty(nt + 1)
    z = np.append(y0, 0.0)
    Y[0], Q[0] = y0, 0.0
    nfev = 0
    brk = np.unique(np.concatenate([[t0], tc[(tc > t0 + 1e-12) & (tc < p.T - 1e-12)], [p.T]]))
    for a, b in zip(brk[:-1], brk[1:]):
        sel = np.where((tout > a + 1e-12) & (tout <= b + 1e-12))[0]
        te = np.clip(tout[sel], a, b)
        if te.size == 0 or te[-1] < b - 1e-12:
            te = np.append(te, b)
        sol = solve_ivp(fun, (a, b), z, method=method, t_eval=te, rtol=rtol, atol=atol, jac_sparsity=spar)
        if not sol.success:
            raise RuntimeError(sol.message)
        nfev += sol.nfev
        Y[sel] = sol.y[:-1, : sel.size].T
        Q[sel] = sol.y[-1, : sel.size]
        z = sol.y[:, -1]
    qD = np.empty((nt + 1, N + 1))
    sv = load_at(p, tout)
    for i in range(nt + 1):
        f = fields(p, Y[i], float(sv[i]))
        qD[i] = darcy(p, f["phi"], f["p"])
    return HM(p, tout, Y, Q, qD, nfev)


# ----------------------------------------------------------------------------- solute, common
def kinematic_flux(p: Par, phi_a: np.ndarray, phi_b: np.ndarray, dt: float) -> np.ndarray:
    """Mean face flux over a stored interval from the porosity change (base closed)."""
    dz = 1.0 / p.N
    qf = np.zeros(p.N + 1)
    qf[:-1] = np.cumsum(((phi_b - phi_a) * dz)[::-1])[::-1] / dt
    return qf


def gaussian(z: np.ndarray, z0: float, s0: float) -> np.ndarray:
    return np.exp(-0.5 * ((z - z0) / s0) ** 2)


def moments(w: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    tot = w.sum()
    mu = float((w * x).sum() / tot)
    return mu, float((w * (x - mu) ** 2).sum() / tot)


def _de(p: Par, phi: np.ndarray) -> np.ndarray:
    """Effective molecular diffusivity phi tau(phi) D_m with tau = phi (frozen: at phi0)."""
    return np.full_like(phi, p.phi0**2 * p.Dm) if p.frozen else phi**2 * p.Dm


# ----------------------------------------------------------------------------- solute E
def run_E(
    hm: HM,
    z0: float = 0.30,
    s0: float = 0.03,
    c_init: np.ndarray | None = None,
    c_res: float = 0.0,
    cfl: float = 0.4,
    every: int = 1,
) -> dict[str, np.ndarray]:
    """Eulerian (solid-frame) finite volumes; returns moments at every `every`-th stored time."""
    p = hm.p
    N = p.N
    dz = 1.0 / N
    zc = (np.arange(N) + 0.5) * dz
    phi = hm.Y[:, :N]
    c = gaussian(zc, z0, s0) if c_init is None else c_init.copy()
    mass0 = float((phi[0] * c).sum() * dz)
    out_adv = out_dif = 0.0
    rec: dict[str, list[float]] = {k: [] for k in ("t", "mass", "out", "zbar", "zvar", "mbar", "mvar", "cmax", "cmin")}

    def record(i: int) -> None:
        w = phi[i] * c * dz
        Phi = np.concatenate([np.cumsum((phi[i] * dz)[::-1])[::-1], [0.0]])
        mc = Phi[1:] + 0.5 * phi[i] * dz
        zb, zv = moments(w, zc)
        mb, mv = moments(w, mc)
        for k, v in zip(rec, (hm.t[i], w.sum(), out_adv + out_dif, zb, zv, mb, mv, c.max(), c.min())):
            rec[k].append(float(v))

    record(0)
    nsub_tot = 0
    for i in range(len(hm.t) - 1):
        dt = hm.t[i + 1] - hm.t[i]
        qf = kinematic_flux(p, phi[i], phi[i + 1], dt)
        vmax = np.max(np.abs(qf[:-1]) / np.minimum(phi[i], phi[i + 1]))
        nsub = max(1, int(np.ceil(vmax * dt / (cfl * dz))))
        nsub_tot += nsub
        d = dt / nsub
        for s in range(nsub):
            pa = phi[i] + (phi[i + 1] - phi[i]) * (s / nsub)
            pb = phi[i] + (phi[i + 1] - phi[i]) * ((s + 1) / nsub)
            # limited slopes (van Leer)
            dc = np.zeros(N)
            dl, dr = c[1:-1] - c[:-2], c[2:] - c[1:-1]
            dc[1:-1] = np.where(dl * dr > 0, 2 * dl * dr / (dl + dr + 1e-300), 0.0)
            v = qf[1:-1] / (0.5 * (pa[1:] + pa[:-1]))
            nu = np.abs(v) * d / dz
            cf = np.empty(N + 1)
            up_dn = c[:-1] + 0.5 * (1 - nu) * dc[:-1]  # flow downward: upstream is the cell above
            up_up = c[1:] - 0.5 * (1 - nu) * dc[1:]
            cf[1:-1] = np.where(qf[1:-1] > 0, up_dn, up_up)
            cf[0] = c_res if qf[0] > 0 else c[0]
            cf[-1] = 0.0
            F = qf * cf
            m = pa * c - d / dz * (F[1:] - F[:-1])
            out_adv += -F[0] * d
            # implicit diffusion and dispersion
            pf = 0.5 * (pb[1:] + pb[:-1])
            Dint = _de(p, pf) + p.aL * np.abs(qf[1:-1])
            D0 = _de(p, pb[:1])[0] + p.aL * abs(qf[0])
            ab = np.zeros((3, N))
            lo = np.zeros(N)
            up = np.zeros(N)
            up[:-1] = Dint / dz**2
            lo[1:] = Dint / dz**2
            diag = pb / d + lo + up
            diag[0] += D0 / (0.5 * dz**2)
            rhs_ = m / d
            rhs_[0] += D0 / (0.5 * dz**2) * c_res
            ab[0, 1:] = -up[:-1]
            ab[1] = diag
            ab[2, :-1] = -lo[1:]
            c = solve_banded((1, 1), ab, rhs_)
            out_dif += D0 * (c[0] - c_res) / (0.5 * dz) * d
        if (i + 1) % every == 0:
            record(i + 1)
    res = {k: np.array(v) for k, v in rec.items()}
    res["mass0"] = np.array(mass0)
    res["c"] = c
    res["nsub"] = np.array(nsub_tot)
    return res


# ----------------------------------------------------------------------------- solute P
def _map(p: Par, phi: np.ndarray, qf: np.ndarray, mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z, porosity and flux at the pore-volume coordinates mm (measured from the base)."""
    N = p.N
    dz = 1.0 / N
    zf = np.arange(N + 1) * dz
    Phi = np.concatenate([np.cumsum((phi * dz)[::-1])[::-1], [0.0]])  # decreasing in z
    z = np.interp(mm, Phi[::-1], zf[::-1])
    zc = (np.arange(N) + 0.5) * dz
    return z, np.interp(z, zc, phi), np.interp(z, zf, qf)


def coefficient_P(hm: HM, mf: np.ndarray, i: int) -> np.ndarray:
    """D(m) = phi (phi tau D_m + a_L |q|) on the m-faces for stored interval i."""
    p = hm.p
    N = p.N
    pa, pb = hm.Y[i, :N], hm.Y[i + 1, :N]
    qf = kinematic_flux(p, pa, pb, hm.t[i + 1] - hm.t[i])
    pm = 0.5 * (pa + pb)
    _, ph, q = _map(p, pm, qf, mf)
    return ph * (_de(p, ph) + p.aL * np.abs(q))


def run_P(
    hm: HM,
    z0: float = 0.30,
    s0: float = 0.03,
    Nm: int = 400,
    averaged: bool = False,
    every: int = 1,
    avg_top: str = "mean",
) -> dict[str, np.ndarray]:
    """Pore-volume-coordinate solver (Crank-Nicolson), m measured from the closed base.

    avg_top (averaged mode only): position of the absorbing top, "mean" or "min" of the total
    pore volume over the cycle (post hoc test of the boundary-flushing closure).

    The drained top is the moving point m = Phi_top(t) (total pore volume) with the reservoir
    concentration 0; parcels beyond it have left the column (first-order treatment of the
    boundary cell). `averaged`: cycle-mean coefficient and one step per cycle (test T6).
    """
    p = hm.p
    N = p.N
    pore = hm.Y[:, :N].sum(axis=1) / N
    dm = pore.max() / Nm
    mf = np.arange(1, Nm) * dm  # interior faces
    mc = (np.arange(Nm) + 0.5) * dm
    zc0, _, _ = _map(p, hm.Y[0, :N], np.zeros(N + 1), mc)
    c = gaussian(zc0, z0, s0)
    c[mc >= pore[0]] = 0.0
    out = 0.0
    rec: dict[str, list[float]] = {k: [] for k in ("t", "mass", "out", "mbar", "mvar", "zbar", "zvar", "Dloc")}

    def record(i: int, Dloc: float) -> None:
        w = c * dm
        mb, mv = moments(w, mc)
        z, _, _ = _map(p, hm.Y[i, :N], np.zeros(N + 1), np.minimum(mc, pore[i]))
        zb, zv = moments(w, z)
        for k, v in zip(rec, (hm.t[i], w.sum(), out, mb, mv, zb, zv, Dloc)):
            rec[k].append(float(v))

    def step(c: np.ndarray, D: np.ndarray, Dtop: float, top: float, dt: float) -> tuple[np.ndarray, float]:
        na = int(np.searchsorted(mc, top))  # active cells: mc < top
        lost = float(c[na:].sum() * dm)
        c = c.copy()
        c[na:] = 0.0
        if na < 2:
            return c, lost
        Dn = D[: na - 1] / dm**2
        g = Dtop / (max(top - mc[na - 1], 0.25 * dm) * dm)
        lo = np.zeros(na)
        up = np.zeros(na)
        up[:-1] = Dn
        lo[1:] = Dn
        diag = lo + up
        diag[-1] += g
        ca = c[:na]
        Lc = -diag * ca
        Lc[:-1] += Dn * ca[1:]
        Lc[1:] += Dn * ca[:-1]
        ab = np.zeros((3, na))
        ab[0, 1:] = -0.5 * dt * up[:-1]
        ab[1] = 1.0 + 0.5 * dt * diag
        ab[2, :-1] = -0.5 * dt * lo[1:]
        cn = solve_banded((1, 1), ab, ca + 0.5 * dt * Lc)
        lost += float(g * 0.5 * (cn[-1] + ca[-1]) * dm * dt)
        c[:na] = cn
        return c, lost

    def coef(i: int) -> tuple[np.ndarray, float, float]:
        D = coefficient_P(hm, mf, i)
        top = 0.5 * (pore[i] + pore[i + 1])
        Dtop = float(coefficient_P(hm, np.array([top]), i)[0])
        return D, Dtop, top

    record(0, 0.0)
    nt = len(hm.t) - 1
    if not averaged:
        for i in range(nt):
            D, Dtop, top = coef(i)
            c, lost = step(c, D, Dtop, top, hm.t[i + 1] - hm.t[i])
            out += lost
            if (i + 1) % every == 0:
                record(i + 1, float(np.interp(rec["mbar"][-1], mf, D)))
    else:
        nc = p.n_out
        for k in range(nt // nc):
            cs = [coef(i) for i in range(k * nc, (k + 1) * nc)]
            D = np.mean([x[0] for x in cs], axis=0)
            Dtop = float(np.mean([x[1] for x in cs]))
            top = float(np.mean([x[2] for x in cs]) if avg_top == "mean" else np.min(pore[k * nc : (k + 1) * nc + 1]))
            c, lost = step(c, D, Dtop, top, hm.t[(k + 1) * nc] - hm.t[k * nc])
            out += lost
            record((k + 1) * nc, float(np.interp(rec["mbar"][-1], mf, D)))
    res = {k: np.array(v) for k, v in rec.items()}
    res["c"] = c
    res["mc"] = mc
    return res


# ----------------------------------------------------------------------------- diagnostics
def summary_hm(hm: HM) -> dict[str, float]:
    p = hm.p
    N = p.N
    phi = hm.Y[:, :N]
    pore = phi.sum(axis=1) / N
    lost = pore[0] - pore
    dt = np.diff(hm.t)
    qk = np.array([kinematic_flux(p, phi[i], phi[i + 1], dt[i])[0] for i in range(len(dt))])
    qd_mid = 0.5 * (hm.qD[1:, 0] + hm.qD[:-1, 0])
    return dict(
        Q_end=float(hm.Q[-1]),
        v2_fluid_identity=float(np.max(np.abs(hm.Q - lost))),
        v5_flux=float(np.max(np.abs(qk - qd_mid)) / max(np.max(np.abs(qk)), 1e-300)),
        phi_min=float(phi.min()),
        phi_max=float(phi.max()),
        nfev=float(hm.nfev),
    )


def cycle_series(hm: HM, zs: float = 0.30) -> dict[str, np.ndarray]:
    """Per-cycle quantities: outflow per cycle, absolute fluid excursion at depth zs, state there."""
    p = hm.p
    N = p.N
    nc = p.n_out
    ncyc = (len(hm.t) - 1) // nc
    phi = hm.Y[:, :N]
    j = int(zs * N)
    dQ, path, net, r, th, e = [], [], [], [], [], []
    for k in range(ncyc):
        a, b = k * nc, (k + 1) * nc
        dQ.append(hm.Q[b] - hm.Q[a])
        below = phi[a : b + 1, j:].sum(axis=1) / N  # pore volume below zs
        path.append(np.abs(np.diff(below)).sum())
        net.append(below[0] - below[-1])
        r.append(hm.Y[b, 3 * N + j])
        th.append(hm.Y[b, 2 * N + j])
        e.append(hm.Y[b, N + j])
    return {k: np.array(v) for k, v in dict(dQ=dQ, path=path, net=net, r=r, th=th, e=e).items()}
