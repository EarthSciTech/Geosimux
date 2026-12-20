"""Time-integration prototype: goal-oriented step control with a memory adjoint.

A minimal coupled global-local system with the structure of the FEM problem:
``N`` parallel bars ("integration points", volume weights ``a_i``) share one global unknown
``u`` (strain), each bar carries the L2b creep law with static recovery (spec 01 D.5, D.6,
D.8: hardening variable r, creep strain e_c), and equilibrium ``sum_i a_i sigma_i = F(t)`` is
the global residual. Backward Euler, scalar return map in the overstress form (G.8), exact
algorithmic derivatives (checked against finite differences in ``self_test``).

What it tests:
1. the discrete memory adjoint and the error representation  Q_ex - Q_h ~ sum_n mu_n . d_n
   (effectivity against Richardson references);
2. decay ("fading memory") of the history adjoint for hardening/recovery variables and the
   non-decaying creep-strain mode under load control;
3. controllers on matched-accuracy work-precision: M0 fixed steps, M1 max increment,
   M2 Ellsiepen-Hartmann-type max local error, M3a volume-weighted RMS local error,
   M3 goal-oriented with windowed adjoint (sequential window acceptance).

Standalone (NumPy only). Usage: ``python3 proto_parallel_bars.py OUT_DIR``.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DAY = 1.0  # time unit: day; stress unit: MPa


# ----------------------------------------------------------------------------- material
@dataclass(frozen=True)
class Bars:
    a: np.ndarray  # volume weights (sum 1)
    E: np.ndarray  # Young's modulus [MPa]
    A: np.ndarray  # creep rate at sigma_ref = 1 MPa, no hardening [1/day]
    n: np.ndarray  # stress exponent
    r0: np.ndarray  # hardening strain scale
    c: np.ndarray  # hardening exponent
    rr: np.ndarray  # static recovery rate [1/day]
    sref: float = 1.0


def local_update(b: Bars, eps: float, ec: np.ndarray, r: np.ndarray, dt: float,
                 derivs: bool = False):
    """BE return map for every bar at total strain ``eps``.

    Returns ec1, r1, sig, dg and, with ``derivs``, the algorithmic derivatives
    dsig/deps, d(ec1, r1)/deps (Z_eps, shape (N, 2)) and d(ec1, r1)/d(ec, r) (G, (N, 2, 2)).
    """
    sig_tr = b.E * (eps - ec)
    q = np.abs(sig_tr)
    s = np.where(sig_tr >= 0.0, 1.0, -1.0)
    rec = 1.0 / (1.0 + dt * b.rr)
    g = np.zeros_like(q)
    active = q > 0.0
    lo = np.zeros_like(q)
    hi = q / b.E
    x = np.minimum(dt * b.A * (q / b.sref) ** b.n, 0.5 * hi)

    def Ft(gg):
        hard = ((b.r0 + (r + gg) * rec) / b.r0) ** b.c
        psi = (np.maximum(gg, 0.0) * hard / (dt * b.A)) ** (1.0 / b.n)
        return (q - b.E * gg) / b.sref - psi, hard, psi

    for _ in range(200):
        f, hard, psi = Ft(x)
        lo = np.where(f > 0, x, lo)
        hi = np.where(f <= 0, x, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            dpsi = np.where(x > 0, psi / (b.n * x) * (1.0 + x * b.c * rec / (b.r0 + (r + x) * rec)),
                            np.inf)
        dF = -b.E / b.sref - dpsi
        xn = x - f / dF
        bad = ~np.isfinite(xn) | (xn <= lo) | (xn >= hi)
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        if np.all(np.abs(xn - x) <= 1e-13 * np.maximum(np.abs(xn), 1e-300) + 1e-300):
            x = xn
            break
        x = xn
    g = np.where(active, x, 0.0)
    ec1 = ec + s * g
    r1 = (r + g) * rec
    sig = b.E * (eps - ec1)
    if not derivs:
        return ec1, r1, sig, g
    # implicit-function derivatives of the scalar residual Ft(g; q, r) = 0
    hard = ((b.r0 + (r + g) * rec) / b.r0) ** b.c
    psi = (g * hard / (dt * b.A)) ** (1.0 / b.n)
    with np.errstate(divide="ignore", invalid="ignore"):
        dpsi_dg = np.where(g > 0, psi / (b.n * g) * (1.0 + g * b.c * rec / (b.r0 + (r + g) * rec)), np.inf)
    dF_dg = -b.E / b.sref - dpsi_dg
    dF_dq = 1.0 / b.sref
    dF_dr = -(psi / b.n) * b.c * rec / (b.r0 + (r + g) * rec)
    dg_dq = np.where(active & np.isfinite(dF_dg), -dF_dq / dF_dg, 0.0)
    dg_dr = np.where(active & np.isfinite(dF_dg), -dF_dr / dF_dg, 0.0)
    N = q.size
    Ze = np.zeros((N, 2))
    G = np.zeros((N, 2, 2))
    Ze[:, 0] = b.E * dg_dq  # d ec1 / d eps  (s*dg/dq*s*E)
    Ze[:, 1] = rec * dg_dq * s * b.E
    G[:, 0, 0] = 1.0 - b.E * dg_dq
    G[:, 0, 1] = s * dg_dr
    G[:, 1, 0] = -rec * dg_dq * s * b.E
    G[:, 1, 1] = rec * (1.0 + dg_dr)
    dsig = b.E * (1.0 - b.E * dg_dq)
    return ec1, r1, sig, g, dsig, Ze, G


# ----------------------------------------------------------------------------- global step
@dataclass
class Counters:
    newton: int = 0
    local: int = 0
    adjoint: int = 0
    accepted: int = 0
    rejected: int = 0


def global_step(b: Bars, u0: float, ec: np.ndarray, r: np.ndarray, F: float, dt: float,
                cnt: Counters, defect: np.ndarray | None = None):
    """Solve sum a_i sigma_i(u) = F by Newton with the consistent tangent.

    ``defect`` (N, 2) is added to the updated history (used only by the adjoint check)."""
    u = u0
    for it in range(50):
        ec1, r1, sig, g, dsig, Ze, G = local_update(b, u, ec, r, dt, derivs=True)
        if defect is not None:
            ec1 = ec1 + defect[:, 0]
            r1 = r1 + defect[:, 1]
            sig = b.E * (u - ec1)
        cnt.local += 1
        res = float(np.dot(b.a, sig) - F)
        J = float(np.dot(b.a, dsig))
        cnt.newton += 1
        if abs(res) <= 1e-13 * max(abs(F), 1.0) and it > 0:
            break
        u -= res / J
    ec1, r1, sig, g, dsig, Ze, G = local_update(b, u, ec, r, dt, derivs=True)
    if defect is not None:
        ec1 = ec1 + defect[:, 0]
        r1 = r1 + defect[:, 1]
        sig = b.E * (u - ec1)
    return u, ec1, r1, sig, g, J, Ze, G


def local_defect(b: Bars, u_prev: float, u: float, ec: np.ndarray, r: np.ndarray, dt: float,
                 ec1: np.ndarray, r1: np.ndarray, cnt: Counters) -> np.ndarray:
    """Local truncation estimate at prescribed (linear) strain path: 2 (z^{1/2,1/2} - z^1)."""
    um = 0.5 * (u_prev + u)
    e1, q1, _, _ = local_update(b, um, ec, r, 0.5 * dt)
    e2, q2, _, _ = local_update(b, u, e1, q1, 0.5 * dt)
    cnt.local += 2
    return np.stack([2.0 * (e2 - ec1), 2.0 * (q2 - r1)], axis=1)  # (N, 2)


# ----------------------------------------------------------------------------- loading
@dataclass(frozen=True)
class Load:
    F0: float = 10.0
    ramp: float = 1.0
    hold: float = 100.0
    n_cycles: int = 10
    half: float = 10.0
    low: float = 0.2

    @property
    def T(self) -> float:
        return self.ramp + self.hold + 2 * self.n_cycles * self.half

    def breakpoints(self) -> list[float]:
        bp = [self.ramp, self.ramp + self.hold]
        t = self.ramp + self.hold
        for _ in range(self.n_cycles):
            bp += [t + self.half - 0.1, t + self.half, t + 2 * self.half - 0.1, t + 2 * self.half]
            t += 2 * self.half
        return [x for x in bp if x < self.T]

    def F(self, t: float) -> float:
        if t <= self.ramp:
            return self.F0 * t / self.ramp
        t1 = self.ramp + self.hold
        if t <= t1:
            return self.F0
        tc = (t - t1) % (2 * self.half)
        if tc <= self.half - 0.1:
            return self.F0
        if tc <= self.half:
            return self.F0 + (self.low * self.F0 - self.F0) * (tc - (self.half - 0.1)) / 0.1
        if tc <= 2 * self.half - 0.1:
            return self.low * self.F0
        return self.low * self.F0 + (self.F0 - self.low * self.F0) * (tc - (2 * self.half - 0.1)) / 0.1


# ----------------------------------------------------------------------------- QoIs
def qoi(name: str, b: Bars, u: float, ec: np.ndarray, r: np.ndarray):
    """Value and partial derivatives (q_u, q_z (N,2)) of a terminal QoI."""
    N = ec.size
    qz = np.zeros((N, 2))
    if name == "u":
        return u, 1.0, qz
    if name == "ec_thin":  # creep strain of the thin layer (last bar)
        qz[-1, 0] = 1.0
        return float(ec[-1]), 0.0, qz
    raise ValueError(name)


# ----------------------------------------------------------------------------- runs
@dataclass
class Trajectory:
    t: list = field(default_factory=list)
    u: list = field(default_factory=list)
    ec: list = field(default_factory=list)
    r: list = field(default_factory=list)
    J: list = field(default_factory=list)
    Ze: list = field(default_factory=list)
    G: list = field(default_factory=list)
    d: list = field(default_factory=list)
    dg: list = field(default_factory=list)


def adjoint(b: Bars, tr: Trajectory, qname: str, k0: int, k1: int, terminal=None):
    """Backward discrete adjoint over steps k0 < n <= k1 (indices into tr lists).

    State index n corresponds to tr.*[n]; step n maps state n-1 -> n. Terminal QoI at k1.
    Returns mu[n] (N,2) for n = k0+1 .. k1 and lam[n].
    """
    N = b.a.size
    mu = {}
    lam = {}
    _, qu, qz = qoi(qname, b, tr.u[k1], tr.ec[k1], tr.r[k1])
    w = np.zeros((N, 2))  # G_{n+1}^T mu_{n+1}
    for n in range(k1, k0, -1):
        qu_n = qu if n == k1 else 0.0
        qz_n = qz if n == k1 else np.zeros((N, 2))
        Rz = np.zeros((N, 2))
        Rz[:, 0] = -b.a * b.E  # dR/d ec_n (explicit dependence of sigma on ec_n)
        rhs = qu_n + np.sum((qz_n + w) * tr.Ze[n])
        lam_n = rhs / tr.J[n]
        mu_n = qz_n - lam_n * Rz + w
        mu[n] = mu_n
        lam[n] = lam_n
        w = np.einsum("nij,ni->nj", tr.G[n], mu_n)  # G_n^T mu_n for step n-1 -> n
    return mu, lam


def run_fixed(b: Bars, ld: Load, dt: float, keep: bool = False):
    cnt = Counters()
    tr = Trajectory()
    N = b.a.size
    t, u, ec, r = 0.0, 0.0, np.zeros(N), np.zeros(N)
    tr.t.append(t); tr.u.append(u); tr.ec.append(ec); tr.r.append(r)
    tr.J.append(None); tr.Ze.append(None); tr.G.append(None); tr.d.append(None); tr.dg.append(None)
    grid = np.unique(np.concatenate([np.arange(0.0, ld.T, dt), ld.breakpoints(), [ld.T]]))
    for t1 in grid[1:]:
        h = t1 - t
        u1, ec1, r1, sig, g, J, Ze, G = global_step(b, u, ec, r, ld.F(t1), h, cnt)
        if keep:
            d = local_defect(b, u, u1, ec, r, h, ec1, r1, cnt)
            tr.t.append(t1); tr.u.append(u1); tr.ec.append(ec1); tr.r.append(r1)
            tr.J.append(J); tr.Ze.append(Ze); tr.G.append(G); tr.d.append(d); tr.dg.append(g)
        t, u, ec, r = t1, u1, ec1, r1
        cnt.accepted += 1
    if not keep:
        tr.t.append(t); tr.u.append(u); tr.ec.append(ec); tr.r.append(r)
    return tr, cnt


def run_adaptive(b: Bars, ld: Load, method: str, tol: float, qname: str = "u",
                 window: int = 20, dt0: float = 1e-3):
    """M1 max increment, M2 max local error (EH), M3a RMS local error, M3 goal-oriented."""
    cnt = Counters()
    N = b.a.size
    bps = sorted(ld.breakpoints() + [ld.T])
    t, u, ec, r = 0.0, 0.0, np.zeros(N), np.zeros(N)
    dt = dt0
    fs, fmin, fmax = 0.9, 0.2, 2.0
    T = ld.T
    tr = Trajectory()
    tr.t.append(t); tr.u.append(u); tr.ec.append(ec); tr.r.append(r)
    for L in (tr.J, tr.Ze, tr.G, tr.d, tr.dg):
        L.append(None)
    wbar = np.ones((N, 2))  # M3 causal weights (|mu| per bar), refreshed per window
    if method in ("M3", "M3s"):
        wbar = np.abs(qoi(qname, b, u, ec, r)[2]) + 0.0
        wbar[:, 0] += b.a  # start: unit influence of creep strain (persistent mode) ~ volume
    if method == "M3s":
        window = 1  # ablation: instantaneous dual (terminal QoI at the current step), no memory
    win_start = 0
    win_state = (t, u, ec.copy(), r.copy(), dt)
    budget_used = 0.0
    redo_factor = None
    win_redos = 0
    last_rejected = False
    while t < T - 1e-12:
        nxt = next(x for x in bps if x > t + 1e-12)
        h = min(dt, nxt - t)
        if t + 1.25 * h >= nxt and not last_rejected:
            h = nxt - t
        u1, ec1, r1, sig, g, J, Ze, G = global_step(b, u, ec, r, ld.F(t + h), h, cnt)
        d = local_defect(b, u, u1, ec, r, h, ec1, r1, cnt) if method != "M1" else None
        # --- error measure of the step
        if method == "M1":
            em = float(np.max(g)) / tol
            expo = 1.0
        elif method == "M2":  # Ellsiepen-Hartmann eq (54): max over points and variables
            em = float(np.max(np.abs(d))) / tol
            expo = 0.5
        elif method == "M3a":  # volume-weighted RMS
            em = float(np.sqrt(np.sum(b.a[:, None] * d ** 2) / np.sum(b.a))) / tol
            expo = 0.5
        elif method in ("M3", "M3s"):  # goal-weighted local error, error per step (EPS)
            eta = float(np.sum(np.abs(wbar * d)))
            em = eta / tol
            expo = 0.5
        else:
            raise ValueError(method)
        if em > 1.0 and h > 1e-9:
            cnt.rejected += 1
            dt = h * max(fmin, fs * em ** (-expo))
            last_rejected = True
            continue
        last_rejected = False
        # accept
        t, u, ec, r = t + h, u1, ec1, r1
        cnt.accepted += 1
        tr.t.append(t); tr.u.append(u); tr.ec.append(ec); tr.r.append(r)
        tr.J.append(J); tr.Ze.append(Ze); tr.G.append(G); tr.d.append(d); tr.dg.append(g)
        fac = fmax if em <= 1e-12 else min(fmax, max(fmin, fs * em ** (-expo)))
        dt = h * fac
        if redo_factor is not None:
            dt *= redo_factor
        # --- M3 window: backward adjoint over the window with terminal QoI at window end
        if method in ("M3", "M3s") and (len(tr.t) - 1 - win_start >= window or t >= T - 1e-12):
            k1 = len(tr.t) - 1
            mu, _ = adjoint(b, tr, qname, win_start, k1)
            cnt.adjoint += k1 - win_start
            E_w = sum(float(np.sum(np.abs(mu[n] * tr.d[n]))) for n in mu)
            allowed = tol * (k1 - win_start)  # error per step (EPS), summed over the window
            if E_w > 1.5 * allowed and win_redos < 3:
                # reject window: restore and redo with smaller steps
                win_redos += 1
                t, u, ec, r, dt = win_state
                del tr.t[win_start + 1:]; del tr.u[win_start + 1:]; del tr.ec[win_start + 1:]
                del tr.r[win_start + 1:]
                for L in (tr.J, tr.Ze, tr.G, tr.d, tr.dg):
                    del L[win_start + 1:]
                wbar = np.mean([np.abs(mu[n]) for n in mu], axis=0)
                redo_factor = None
                dt *= max(0.2, (allowed / E_w) ** 0.5)
                cnt.rejected += 1
                last_rejected = True
                continue
            win_redos = 0
            budget_used += E_w
            wbar = np.mean([np.abs(mu[n]) for n in mu], axis=0)  # causal weights, next window
            win_start = k1
            win_state = (t, u, ec.copy(), r.copy(), dt)
    return tr, cnt, budget_used


# ----------------------------------------------------------------------------- tests
def self_test(b: Bars) -> dict:
    """Finite-difference check of the algorithmic derivatives."""
    rng = np.random.default_rng(1)
    N = b.a.size
    ec = rng.uniform(0, 2e-4, N)
    r = rng.uniform(0, 5e-4, N)
    eps, dt = 1.2e-3, 3.0
    ec1, r1, sig, g, dsig, Ze, G = local_update(b, eps, ec, r, dt, derivs=True)
    h = 1e-9
    out = {}
    e_p = local_update(b, eps + h, ec, r, dt)
    e_m = local_update(b, eps - h, ec, r, dt)
    fd_sig = (e_p[2] - e_m[2]) / (2 * h)
    fd_ze = np.stack([(e_p[0] - e_m[0]) / (2 * h), (e_p[1] - e_m[1]) / (2 * h)], axis=1)
    out["dsig_deps"] = float(np.max(np.abs(fd_sig - dsig) / np.abs(dsig)))
    out["Z_eps"] = float(np.max(np.abs(fd_ze - Ze)) / np.max(np.abs(Ze)))
    errs = []
    for j, (dec, dr) in enumerate([(1e-10, 0.0), (0.0, 1e-10)]):
        p = local_update(b, eps, ec + dec, r + dr, dt)
        m = local_update(b, eps, ec - dec, r - dr, dt)
        hh = 2 * (dec + dr)
        fd = np.stack([(p[0] - m[0]) / hh, (p[1] - m[1]) / hh], axis=1)
        errs.append(float(np.max(np.abs(fd - G[:, :, j]))))
    out["G"] = max(errs)
    return out


def adjoint_taylor_check(b: Bars, ld: Load, dt: float, qname: str) -> dict:
    """Discrete adjoint vs finite-difference sensitivity of Q to a defect injected at step k."""
    tr, _ = run_fixed(b, ld, dt, keep=True)
    K = len(tr.t) - 1
    mu, _ = adjoint(b, tr, qname, 0, K)
    q0 = qoi(qname, b, tr.u[K], tr.ec[K], tr.r[K])[0]
    res = []
    for k in (K // 5, K // 2, (4 * K) // 5):
        for comp in (0, 1):
            for i in range(b.a.size):
                eps_inj = 1e-8
                # re-solve step k with a defect added to z_k, then march to K
                cnt = Counters()
                dvec = np.zeros((b.a.size, 2))
                dvec[i, comp] = eps_inj
                h = tr.t[k] - tr.t[k - 1]
                u, ec, r, *_ = global_step(b, tr.u[k - 1], tr.ec[k - 1], tr.r[k - 1],
                                           ld.F(tr.t[k]), h, cnt, defect=dvec)
                for n in range(k + 1, K + 1):
                    h = tr.t[n] - tr.t[n - 1]
                    u, ec, r, *_ = global_step(b, u, ec, r, ld.F(tr.t[n]), h, cnt)
                q1 = qoi(qname, b, u, ec, r)[0]
                fd = (q1 - q0) / eps_inj
                res.append(abs(fd - mu[k][i, comp]) / max(abs(fd), 1e-12))
    return {"max_rel_mismatch": float(max(res)), "n_checks": len(res)}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # three bars: bulk, a fast-creeping "concentration" (small weight), a thin layer
    b = Bars(
        a=np.array([0.98, 0.01, 0.01]),
        E=np.array([10e3, 10e3, 10e3]),
        A=np.array([1e-8, 1e-5, 3e-8]),
        n=np.array([3.0, 3.0, 3.0]),
        r0=np.array([1e-4, 1e-4, 1e-4]),
        c=np.array([2.0, 2.0, 2.0]),
        rr=np.array([1.0 / 30, 1.0 / 30, 1.0 / 30]),
    )
    ld = Load()
    rec: dict = {"params": {k: np.asarray(v).tolist() for k, v in b.__dict__.items()},
                 "load": ld.__dict__}
    t0 = time.time()
    rec["self_test"] = self_test(b)
    rec["adjoint_taylor"] = {q: adjoint_taylor_check(b, ld, 2.0, q) for q in ("u", "ec_thin")}
    # references: fixed-step BE sequence + Richardson (order 1)
    refs = {}
    seq = [0.05, 0.025, 0.0125]
    vals = {q: [] for q in ("u", "ec_thin")}
    for dt in seq:
        tr, _ = run_fixed(b, ld, dt)
        for q in vals:
            vals[q].append(qoi(q, b, tr.u[-1], tr.ec[-1], tr.r[-1])[0])
    for q in vals:
        v = vals[q]
        refs[q] = {"values": v, "richardson": 2 * v[2] - v[1],
                   "ratio": (v[1] - v[0]) / (v[2] - v[1])}
    rec["reference"] = refs
    # effectivity of the full-horizon memory-adjoint estimate on fixed-step runs
    eff = {q: [] for q in refs}
    for dt in (4.0, 2.0, 1.0, 0.5, 0.25):
        tr, _ = run_fixed(b, ld, dt, keep=True)
        K = len(tr.t) - 1
        for q in refs:
            mu, _ = adjoint(b, tr, q, 0, K)
            est = sum(float(np.sum(mu[n] * tr.d[n])) for n in mu)
            true = refs[q]["richardson"] - qoi(q, b, tr.u[K], tr.ec[K], tr.r[K])[0]
            eff[q].append({"dt": dt, "est": est, "true": true, "theta": est / true})
            if dt == 1.0:
                # decay of the history adjoint backwards from T (per variable, per bar)
                ns = sorted(mu)
                rec.setdefault("adjoint_profile", {})[q] = {
                    "t": [tr.t[n] for n in ns[::10]],
                    "mu_ec": [mu[n][:, 0].tolist() for n in ns[::10]],
                    "mu_r": [mu[n][:, 1].tolist() for n in ns[::10]],
                }
    rec["effectivity"] = eff
    # work-precision
    wp = []
    tols = {"M1": [3e-4, 1e-4, 3e-5, 1e-5, 3e-6], "M2": [1e-5, 3e-6, 1e-6, 3e-7, 1e-7],
            "M3a": [1e-5, 3e-6, 1e-6, 3e-7, 1e-7], "M3": [1e-5, 3e-6, 1e-6, 3e-7, 1e-7]}
    for q in refs:
        for m, tl in tols.items():
            for tol in tl:
                tr, cnt, used = run_adaptive(b, ld, m, tol if m != "M3" else tol, qname=q)
                K = len(tr.t) - 1
                err = abs(refs[q]["richardson"] - qoi(q, b, tr.u[K], tr.ec[K], tr.r[K])[0])
                wp.append({"qoi": q, "method": m, "tol": tol, "err": err,
                           "accepted": cnt.accepted, "rejected": cnt.rejected,
                           "newton": cnt.newton, "local": cnt.local, "adjoint": cnt.adjoint,
                           "budget_estimate": used})
        for dt in (8.0, 4.0, 2.0, 1.0, 0.5, 0.25):
            tr, cnt = run_fixed(b, ld, dt)
            err = abs(refs[q]["richardson"] - qoi(q, b, tr.u[-1], tr.ec[-1], tr.r[-1])[0])
            wp.append({"qoi": q, "method": "M0", "tol": dt, "err": err, "accepted": cnt.accepted,
                       "rejected": 0, "newton": cnt.newton, "local": cnt.local, "adjoint": 0})
    rec["work_precision"] = wp
    rec["seconds"] = time.time() - t0
    (out / "proto_parallel_bars.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("self_test", "adjoint_taylor", "reference")}, indent=1))
    for q in refs:
        print("effectivity", q, [(e["dt"], round(e["theta"], 3)) for e in eff[q]])
    for row in wp:
        print(f'{row["qoi"]:8s} {row["method"]:4s} tol={row["tol"]:.1e} err={row["err"]:.3e} '
              f'acc={row["accepted"]:5d} rej={row["rejected"]:4d} newton={row["newton"]:6d} '
              f'adj={row["adjoint"]:5d}')


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
