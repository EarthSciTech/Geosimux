"""Time-integration prototype: goal-oriented cycle acceleration on a coupled creep column.

1D consolidating column (uniaxial strain, compression-positive in this prototype only):
pore pressure p (P1 nodes, drained top, impermeable base), two Gauss points per element,
uniform total stress sigma(t) (equilibrium), effective stress sigma' = sigma - alpha p,
eps = sigma'/M + e_c, L2b creep with static recovery (A, n, r0, c, r_r, threshold sigma_t),
fluid content zeta = S p - alpha eps, balance zeta_t - (k p_z)_z = 0. Backward Euler,
Newton with the consistent tangent, scalar log-form return map.

Methods: RES (all cycles resolved), CK (Cojocaru & Karlsson 2006), HZ (Heinzmann et al.
type global monitor), GO (goal-oriented, cycle-map adjoint), GO-p and GO-inst (ablations).
Standalone NumPy. Usage: ``python3 proto_cycle.py OUT_DIR PART`` (see ``main``).
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

# ============================================================================ parameters


@dataclass(frozen=True)
class Params:
    H: float = 10.0
    n_el: int = 40
    M: float = 1000.0  # MPa
    alpha: float = 1.0
    S: float = 1e-4  # 1/MPa
    beta_S: float = 0.0  # nonlinear storage S(p) = S (1 + beta_S p) (post hoc scenario only)
    n: float = 3.0
    sref: float = 1.0
    A_bulk: float = 4e-6  # 1/day
    A_weak: float = 8e-5
    weak: tuple = (4.5, 5.0)
    r0_bulk: float = 1e-4
    r0_weak: float = 1e-4
    c_bulk: float = 2.0
    c_weak: float = 2.0
    st_bulk: float = 0.0
    st_weak: float = 0.0
    rr_weak_factor: float = 1.0  # weak-layer recovery rate = factor * r_r
    P: float = 10.0
    sig_hi: float = 5.0
    sig_lo: float = 2.0
    sig_hi2: float | None = None  # schedule change: sigma_hi from cycle `change_cycle`
    change_cycle: int = 61
    K: int = 120
    td_over_P: float = 3.0
    tauR_over_P: float = 3.0
    steps: tuple = (2, 12, 2, 12)  # ramp up, high, ramp down, low
    ramp: float = 0.2
    validity: str = "per_cycle"  # "cumulative": post hoc rule, growth^(cycles left) > 2

    @property
    def storage(self) -> float:
        return self.S + self.alpha ** 2 / self.M

    @property
    def k(self) -> float:
        t_d = self.td_over_P * self.P
        c_v = self.H ** 2 / t_d
        return c_v * self.storage

    @property
    def rr(self) -> float:
        return 1.0 / (self.tauR_over_P * self.P)


# ============================================================================ discretisation


class Column:
    def __init__(self, P: Params):
        self.P = P
        ne = P.n_el
        h = P.H / ne
        self.h = h
        self.nn = ne + 1
        g = np.array([-1.0, 1.0]) / math.sqrt(3.0)
        zc = (np.arange(ne) + 0.5) * h
        self.z_ip = (zc[:, None] + 0.5 * h * g[None, :]).reshape(-1)
        self.w = np.full(self.z_ip.size, 0.5 * h)
        self.el = np.repeat(np.arange(ne), 2)
        xi = np.tile(g, ne)
        self.N0 = 0.5 * (1.0 - xi)  # weight of node el
        self.N1 = 0.5 * (1.0 + xi)  # weight of node el+1
        self.dN = 1.0 / h
        nip = self.z_ip.size
        self.nip = nip
        # interpolation matrix p_ip = B p
        B = np.zeros((nip, self.nn))
        B[np.arange(nip), self.el] = self.N0
        B[np.arange(nip), self.el + 1] = self.N1
        self.B = B
        self.Bw = B * self.w[:, None]
        G = np.zeros((nip, self.nn))
        G[np.arange(nip), self.el] = -self.dN
        G[np.arange(nip), self.el + 1] = self.dN
        self.G = G
        self.K = (G * (self.w * P.k)[:, None]).T @ G  # stiffness k * int dN dN
        weak = (self.z_ip > P.weak[0]) & (self.z_ip < P.weak[1])
        self.weak = weak
        self.A = np.where(weak, P.A_weak, P.A_bulk)
        self.r0 = np.where(weak, P.r0_weak, P.r0_bulk)
        self.c = np.where(weak, P.c_weak, P.c_bulk)
        self.st = np.where(weak, P.st_weak, P.st_bulk)
        self.rr = np.where(weak, P.rr_weak_factor * P.rr, P.rr)
        self.free = np.arange(1, self.nn)  # node 0 drained (p = 0)
        self.hi_step = P.steps[0] + P.steps[1]  # index (1-based) of the end of the high phase

    # loading ------------------------------------------------------------------------
    def sigma(self, t: float) -> float:
        P = self.P
        m = int(math.floor(t / P.P + 1e-12)) + 1  # cycle number (1-based)
        tc = t - (m - 1) * P.P
        if tc < 1e-12 and m > 1:  # cycle boundary belongs to the previous cycle's end
            m -= 1
            tc = P.P
        hi = P.sig_hi2 if (P.sig_hi2 is not None and m >= P.change_cycle) else P.sig_hi
        lo = P.sig_lo
        r = P.ramp
        if tc <= r:
            return lo + (hi - lo) * tc / r
        if tc <= 0.5 * P.P:
            return hi
        if tc <= 0.5 * P.P + r:
            return hi + (lo - hi) * (tc - 0.5 * P.P) / r
        return lo

    def cycle_times(self, m: int, refine: int = 1) -> np.ndarray:
        """Step end times of cycle m (1-based)."""
        P = self.P
        t0 = (m - 1) * P.P
        r = P.ramp
        seg = [(0.0, r, P.steps[0]), (r, 0.5 * P.P, P.steps[1]),
               (0.5 * P.P, 0.5 * P.P + r, P.steps[2]), (0.5 * P.P + r, P.P, P.steps[3])]
        out = []
        for a, b, nst in seg:
            ns = nst * refine
            out.extend((t0 + a + (b - a) * np.arange(1, ns + 1) / ns).tolist())
        return np.array(out)

    # storage -------------------------------------------------------------------------
    def S_of_p(self, p):
        return self.P.S * (1.0 + self.P.beta_S * p)

    def Sint(self, p):  # int_0^p S(q) dq
        return self.P.S * (p + 0.5 * self.P.beta_S * p * p)


# ============================================================================ local update


def local_update(col: Column, sp: np.ndarray, ec: np.ndarray, r: np.ndarray, dt: float):
    """BE return map at effective stress sp. Returns g, ec1, r1 and derivatives."""
    x = np.maximum(sp - col.st, 0.0) / col.P.sref
    rho = 1.0 / (1.0 + dt * col.rr)
    active = x > 0.0
    g = np.zeros_like(sp)
    dg_ds = np.zeros_like(sp)
    dg_dr = np.zeros_like(sp)
    if np.any(active):
        L0 = np.log(dt * col.A[active]) + col.P.n * np.log(x[active])
        ra, r0a, ca, rhoa = r[active], col.r0[active], col.c[active], rho[active]
        base = r0a + ra * rhoa
        if np.any(base <= 0):
            raise FloatingPointError("inadmissible hardening state")
        y = L0 - ca * np.log(base / r0a)
        for _ in range(60):
            gg = np.exp(y)
            arg = (r0a + (ra + gg) * rhoa) / r0a
            hval = y - L0 + ca * np.log(arg)
            dh = 1.0 + ca * gg * rhoa / (r0a + (ra + gg) * rhoa)
            dy = -hval / dh
            y = y + np.clip(dy, -5.0, 5.0)
            if np.max(np.abs(dy)) < 1e-14:
                break
        gg = np.exp(y)
        den = r0a + (ra + gg) * rhoa
        dhdy = 1.0 + ca * gg * rhoa / den
        g[active] = gg
        dg_ds[active] = gg * col.P.n / (sp[active] - col.st[active]) / dhdy
        dg_dr[active] = -gg * (ca * rhoa / den) / dhdy
    ec1 = ec + g
    r1 = (r + g) * rho
    return g, ec1, r1, dg_ds, dg_dr, rho


# ============================================================================ state and steps


@dataclass
class State:
    p: np.ndarray
    ec: np.ndarray
    r: np.ndarray
    t: float = 0.0
    Qout: float = 0.0  # cumulative outflow

    def copy(self) -> "State":
        return State(self.p.copy(), self.ec.copy(), self.r.copy(), self.t, self.Qout)


@dataclass
class Counters:
    newton: int = 0
    tsolve: int = 0
    recon: int = 0
    local: int = 0
    proj: int = 0
    proj_points: int = 0


def eps_of(col: Column, sig: float, p: np.ndarray, ec: np.ndarray) -> np.ndarray:
    return (sig - col.P.alpha * (col.B @ p)) / col.P.M + ec


def content_ip(col: Column, sig: float, p: np.ndarray, ec: np.ndarray) -> np.ndarray:
    pip = col.B @ p
    return col.Sint(pip) - col.P.alpha * eps_of(col, sig, p, ec)


def nodal_content(col: Column, sig: float, p, ec) -> np.ndarray:
    return col.Bw.T @ content_ip(col, sig, p, ec)


def mass(col: Column, sig: float, s: State) -> float:
    return float(np.sum(col.w * content_ip(col, sig, s.p, s.ec)))


def step(col: Column, s: State, t1: float, cnt: Counters, keep: bool = False):
    """One BE step to t1. Returns new state and (optionally) the step record for the adjoint."""
    P = col.P
    dt = t1 - s.t
    sig1 = col.sigma(t1)
    sig0 = col.sigma(s.t)
    zeta0 = content_ip(col, sig0, s.p, s.ec)
    p = s.p.copy()
    fr = col.free
    for it in range(30):
        pip = col.B @ p
        sp = sig1 - P.alpha * pip
        g, ec1, r1, dg_ds, dg_dr, rho = local_update(col, sp, s.ec, s.r, dt)
        cnt.local += 1
        eps = sp / P.M + ec1
        zeta = col.Sint(pip) - P.alpha * eps
        R = col.Bw.T @ (zeta - zeta0) + dt * (col.K @ p)
        deps_ds = 1.0 / P.M + dg_ds
        dzeta_dp = col.S_of_p(pip) + P.alpha ** 2 * deps_ds
        J = col.Bw.T @ (col.B * dzeta_dp[:, None]) + dt * col.K
        cnt.newton += 1
        res = np.max(np.abs(R[fr]))
        if res <= 1e-14 and it > 0:
            break
        dp = np.linalg.solve(J[np.ix_(fr, fr)], -R[fr])
        p[fr] += dp
        if np.max(np.abs(dp)) < 1e-15 * max(1.0, np.max(np.abs(p))):
            break
    pip = col.B @ p
    sp = sig1 - P.alpha * pip
    g, ec1, r1, dg_ds, dg_dr, rho = local_update(col, sp, s.ec, s.r, dt)
    eps = sp / P.M + ec1
    zeta = col.Sint(pip) - P.alpha * eps
    R = col.Bw.T @ (zeta - zeta0) + dt * (col.K @ p)
    Qstep = -float(R[0])  # outflow through the drained node over the step (exact balance)
    s1 = State(p, ec1, r1, t1, s.Qout + Qstep)
    rec = None
    if keep:
        deps_ds = 1.0 / P.M + dg_ds
        dzeta_dp = col.S_of_p(pip) + P.alpha ** 2 * deps_ds
        J = col.Bw.T @ (col.B * dzeta_dp[:, None]) + dt * col.K
        rec = {"J": J, "dg_ds": dg_ds, "dg_dr": dg_dr, "rho": rho, "p": p.copy(),
               "pprev": s.p.copy(), "sp": sp}
    return s1, rec


def run_cycle(col: Column, s: State, m: int, cnt: Counters, keep=False, refine=1):
    """Resolve cycle m. Returns end state, per-step records, QoI data of the cycle."""
    recs = []
    sp_peak = None
    s_hi = None
    for i, t1 in enumerate(col.cycle_times(m, refine)):
        s, rec = step(col, s, t1, cnt, keep)
        if keep:
            recs.append(rec)
        sig = col.sigma(t1)
        spv = sig - col.P.alpha * (col.B @ s.p)
        sp_peak = spv if sp_peak is None else np.maximum(sp_peak, spv)
        if i + 1 == col.hi_step * refine:
            s_hi = s.copy()
    return s, recs, {"s_hi": s_hi, "sp_peak": sp_peak}


# ============================================================================ QoIs


QOIS = ("Q1_settle_T", "Q2_settle_peak", "Q3_weak_T", "Q4_pbase_peak")


def qoi_values(col: Column, s_end: State, s_hi: State) -> dict:
    P = col.P
    sig_end = col.sigma(s_end.t)
    sig_hi = col.sigma(s_hi.t)
    return {
        "Q1_settle_T": float(np.sum(col.w * eps_of(col, sig_end, s_end.p, s_end.ec))),
        "Q2_settle_peak": float(np.sum(col.w * eps_of(col, sig_hi, s_hi.p, s_hi.ec))),
        "Q3_weak_T": float(np.mean(s_end.ec[col.weak])),
        "Q4_pbase_peak": float(s_hi.p[-1]),
    }


def qoi_grad(col: Column, name: str):
    """(q_p over nodes, q_ec over points, q_r over points) of a QoI at its evaluation state."""
    P = col.P
    qp = np.zeros(col.nn)
    qe = np.zeros(col.nip)
    qr = np.zeros(col.nip)
    if name in ("Q1_settle_T", "Q2_settle_peak"):
        qp = col.B.T @ (col.w * (-P.alpha / P.M))
        qe = col.w.copy()
    elif name == "Q3_weak_T":
        qe = col.weak / np.sum(col.weak)
    elif name == "Q4_pbase_peak":
        qp[-1] = 1.0
    return qp, qe, qr


# ============================================================================ cycle adjoint


def cycle_adjoint(col: Column, recs: list, q_at: dict, carry=None, cnt: Counters | None = None):
    """Backward memory adjoint through one resolved cycle.

    recs: step records of the cycle (1..ns); q_at: {step index (1-based): (qp, qe, qr) arrays
    with a trailing QoI axis}; carry: (cp, ce, cr) incoming from after the cycle (or None).
    Returns the carries at the cycle start = d Q / d (p, ec, r) of the cycle-start state.
    Multiple QoIs are processed together (one multi-RHS transposed solve per step).
    """
    P = col.P
    fr = col.free
    nq = next(iter(q_at.values()))[0].shape[1]
    if carry is None:
        cp = np.zeros((col.nn, nq)); ce = np.zeros((col.nip, nq)); cr = np.zeros((col.nip, nq))
    else:
        cp, ce, cr = (c.copy() for c in carry)
    ns = len(recs)
    for n in range(ns, 0, -1):
        rec = recs[n - 1]
        qp, qe, qr = q_at.get(n, (np.zeros((col.nn, nq)), np.zeros((col.nip, nq)),
                                  np.zeros((col.nip, nq))))
        dg_ds, dg_dr, rho = rec["dg_ds"], rec["dg_dr"], rec["rho"]
        # Z_p: d(ec1, r1)/d p_ip = -alpha * (dg_ds, rho dg_ds)
        zpe = -P.alpha * dg_ds
        zpr = -P.alpha * rho * dg_ds
        # rhs = q_p + Z_p^T (q_z + c_z) + c_p   (point quantities scattered to nodes by B^T)
        pt = zpe[:, None] * (qe + ce) + zpr[:, None] * (qr + cr)
        rhs = qp + col.B.T @ pt + cp
        lam = np.zeros((col.nn, nq))
        J = rec["J"]
        lam[fr] = np.linalg.solve(J[np.ix_(fr, fr)].T, rhs[fr])
        if cnt is not None:
            cnt.tsolve += 1
        lam_ip = col.B @ lam  # (nip, nq)
        # R_{n,z}^T lam: d zeta/d ec = -alpha  ->  (-alpha w lam_ip, 0)
        mue = qe + P.alpha * col.w[:, None] * lam_ip + ce
        mur = qr + cr
        # carries to step n-1
        # p_{n-1} enters R_n through -zeta_{n-1}:  -(S(p) + alpha^2/M) w N  -> c_p = +B^T(...)
        Sprev = col.S_of_p(col.B @ rec["pprev"]) + P.alpha ** 2 / P.M
        cp = col.B.T @ (col.w[:, None] * Sprev[:, None] * lam_ip)
        # ec_{n-1} enters R_n through -zeta_{n-1}: +alpha w N  -> -R^T lam = -alpha w lam_ip
        # G = d(ec1, r1)/d(ec0, r0) = [[1, dg_dr], [0, rho (1 + dg_dr)]]
        ce = -P.alpha * col.w[:, None] * lam_ip + mue
        cr = dg_dr[:, None] * mue + (rho * (1.0 + dg_dr))[:, None] * mur
    return cp, ce, cr


def stack_q(col: Column, names, which: str):
    qs = [qoi_grad(col, n) for n in names]
    return tuple(np.stack([q[i] for q in qs], axis=1) for i in range(3))


def cycle_duals(col: Column, recs: list, remaining: int, cnt: Counters, max_iter: int = 6):
    """Duals of every QoI w.r.t. the cycle-start state, propagated over `remaining` cycles.

    Terminal QoIs (Q1, Q3): q at the cycle end, then (A^T)^(remaining) by power iteration on
    the frozen cycle map (capped at max_iter). Cycle-extreme QoIs (Q2, Q4): q at the high-phase
    end of a cycle, partial pass, then the same propagation over remaining - 1 cycles.
    Returns duals (cp, ce, cr) with QoI axis in QOIS order, and the growth ratio.
    """
    ns = len(recs)
    term = [QOIS[0], QOIS[2]]
    ext = [QOIS[1], QOIS[3]]
    qt = stack_q(col, term, "end")
    qx = stack_q(col, ext, "hi")
    # state after the last of the remaining cycles -> back one cycle at a time
    # terminal: QoI evaluated at the end state of the final cycle; one pass gives the dual at
    # the start of the final cycle.
    ct = cycle_adjoint(col, recs, {ns: qt}, None, cnt)
    cx = cycle_adjoint(col, recs, {col.hi_step: qx}, None, cnt)
    c = tuple(np.concatenate([a, b], axis=1) for a, b in zip(ct, cx))
    growth = []
    idx = [(term + ext).index(n) for n in QOIS]
    iterates = [tuple(x[:, idx] for x in c)]
    iters = min(max(remaining - 1, 0), max_iter)
    for _ in range(iters):
        nrm0 = np.sqrt(sum(np.sum(x ** 2, axis=0) for x in c))
        c_new = cycle_adjoint(col, recs, {ns: c}, None, cnt)
        nrm1 = np.sqrt(sum(np.sum(x ** 2, axis=0) for x in c_new))
        growth.append(float(np.max(nrm1 / np.maximum(nrm0, 1e-300))))
        conv = max(float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
                   for a, b in zip(c_new, c))
        c = c_new
        iterates.append(tuple(x[:, idx] for x in c))
        if conv < 1e-3:
            break
    # iterates[j] = dual w.r.t. the start state of cycle K - j (j + 1 cycles remaining)
    return iterates, growth


# ============================================================================ runs


def initial_state(col: Column) -> State:
    return State(np.zeros(col.nn), np.zeros(col.nip), np.zeros(col.nip), 0.0, 0.0)


def run_resolved(P: Params, refine: int = 1):
    col = Column(P)
    cnt = Counters()
    s = initial_state(col)
    t0 = time.time()
    for m in range(1, P.K + 1):
        s, _, info = run_cycle(col, s, m, cnt, refine=refine)
    q = qoi_values(col, s, info["s_hi"])
    return {"qoi": q, "cost": cost(cnt), "counters": cnt.__dict__, "seconds": time.time() - t0,
            "mass_balance": mass(col, col.sigma(s.t), s) - mass(col, col.sigma(0.0), initial_state(col)) + s.Qout}


def cost(cnt: Counters) -> int:
    return cnt.newton + cnt.tsolve + cnt.recon


def _project(s: State, prev: State, cnt: Counters):
    bad_r = s.r < 0.0
    bad_e = s.ec < prev.ec
    nb = int(np.sum(bad_r) + np.sum(bad_e))
    if nb:
        cnt.proj += 1
        cnt.proj_points += nb
        s.r = np.maximum(s.r, 0.0)
        s.ec = np.maximum(s.ec, prev.ec)
    return nb


def run_jumping(P: Params, method: str, par: float, ref_q: dict | None = None,
                n_res: int = 4):
    """Cycle-jump run. method in CK, HZ, GO, GO-p, GO-inst; par = q, lambda or rho."""
    col = Column(P)
    cnt = Counters()
    s = initial_state(col)
    starts = {0: s.copy()}  # cycle-start states of resolved cycles (index = completed cycles)
    hz_hist = [(0, float(np.sum(col.w * eps_of(col, col.sigma(0.0), s.p, s.ec))))]
    peaks = {}
    m = 0  # completed cycles
    jumps = []
    t0 = time.time()
    n_fea = n_res
    since_jump = 0
    breaks = [P.change_cycle - 1] if P.sig_hi2 is not None else []
    invalid = False
    tol = None
    if method.startswith("GO"):
        floor = {"Q4_pbase_peak": 0.1 * par}
        tol = {q: max(par * abs(ref_q[q]), floor.get(q, 0.0)) for q in QOIS}
    last_recs = None
    while m < P.K:
        # resolve one cycle
        keep = method.startswith("GO")
        s, recs, info = run_cycle(col, s, m + 1, cnt, keep=keep)
        m += 1
        since_jump += 1
        starts[m] = s.copy()
        hz_hist.append((m, float(np.sum(col.w * eps_of(col, col.sigma(s.t), s.p, s.ec)))))
        peaks[m] = info["sp_peak"]
        last_info = info
        if keep:
            last_recs = recs
        if m >= P.K:
            break
        need = n_fea if method == "CK" else n_res
        # four consecutive resolved cycle starts are needed for the differences
        if since_jump < need or not all(k in starts for k in (m, m - 1, m - 2, m - 3)):
            continue
        n_max = P.K - 1 - m
        for b in breaks:  # b = last cycle under the old schedule (correction 3)
            if m <= b:
                n_max = min(n_max, b - m)
        if n_max < 2:
            continue
        y = [starts[m - i] for i in range(4)]  # y[0] = current
        N, info_j = choose_jump(col, method, par, y, peaks, m, n_max, tol, last_recs, cnt,
                                {"__hz__": hz_hist})
        if info_j.get("invalid"):
            invalid = True
        if N < 2:
            if method == "CK":
                n_fea += 2
            since_jump = 0
            continue
        s_new = extrapolate(col, method, y, N, cnt)
        nproj = _project(s_new, y[0], cnt)
        s_new.t = (m + N) * P.P
        jr = {"from": m, "N": N, "proj_points": nproj, **{k: v for k, v in info_j.items()
                                                           if k not in ("eta_vec",)}}
        # mass balance of the jump: content change + extrapolated outflow
        sig = col.sigma(s_new.t)
        dM = mass(col, sig, s_new) - mass(col, sig, y[0])
        jr["mass_imbalance"] = dM + (s_new.Qout - y[0].Qout)
        jr["Qout_before"] = y[0].Qout
        jumps.append(jr)
        if method == "CK" and N >= n_fea and n_fea - 1 >= 4:
            n_fea -= 1
        s = s_new
        m += N
        starts = {m: s.copy()}
        since_jump = 0
    q = qoi_values(col, s, last_info["s_hi"])
    out = {"method": method, "par": par, "qoi": q, "cost": cost(cnt), "counters": cnt.__dict__,
           "jumps": jumps, "n_jumps": len(jumps),
           "cycles_jumped": int(sum(j["N"] for j in jumps)), "invalid": invalid,
           "seconds": time.time() - t0,
           # final state exported for history errors (no change to the algorithm)
           "final_ec": s.ec.tolist(), "final_r": s.r.tolist()}
    if method.startswith("GO"):
        for qn in QOIS:
            # estimate of E = Q(jump) - Q(RES): the extrapolated state misses the defect,
            # so E ~ -sum_j c . delta_j (deviation 2 in the results: sign convention)
            out[f"est_signed_{qn}"] = float(-sum(j["eta"][qn] for j in jumps))
            out[f"est_abs_{qn}"] = float(sum(abs(j["eta"][qn]) for j in jumps))
            out[f"est2_abs_{qn}"] = float(sum(abs(j["eta2"][qn]) for j in jumps))
        out["tol"] = tol
    return out


def _vec(s: State, method: str, col: Column, sig: float):
    if method == "GO-p" or method in ("CK", "HZ"):
        return np.concatenate([s.p, s.ec, s.r, [s.Qout]])
    return np.concatenate([nodal_content(col, sig, s.p, s.ec), s.ec, s.r, [s.Qout]])


def _unvec(v: np.ndarray, method: str, col: Column, sig: float, cnt: Counters) -> State:
    nn, nip = col.nn, col.nip
    a, ec, r, Q = v[:nn], v[nn:nn + nip], v[nn + nip:nn + 2 * nip], float(v[-1])
    if method == "GO-p" or method in ("CK", "HZ"):
        p = a.copy(); p[0] = 0.0
        return State(p, ec, r, 0.0, Q)
    p = reconstruct_p(col, sig, a, ec, cnt)
    return State(p, ec, r, 0.0, Q)


def reconstruct_p(col: Column, sig: float, Z: np.ndarray, ec: np.ndarray, cnt: Counters):
    """p (free nodes) with nodal contents Z at fixed history (Newton; linear if beta_S = 0)."""
    fr = col.free
    p = np.zeros(col.nn)
    for _ in range(20):
        R = nodal_content(col, sig, p, ec) - Z
        pip = col.B @ p
        dz = col.S_of_p(pip) + col.P.alpha ** 2 / col.P.M
        J = col.Bw.T @ (col.B * dz[:, None])
        dp = np.linalg.solve(J[np.ix_(fr, fr)], -R[fr])
        cnt.recon += 1
        p[fr] += dp
        if np.max(np.abs(dp)) < 1e-14:
            break
    return p


def extrapolate(col: Column, method: str, y: list, N: int, cnt: Counters) -> State:
    sig = col.sigma(y[0].t)
    v = [_vec(yy, method, col, sig) for yy in y]
    if method == "CK":  # Heun: y + N s + N^2/2 (s - s_prev)
        s12 = v[0] - v[1]
        s23 = v[1] - v[2]
        w = v[0] + N * s12 + 0.5 * N * N * (s12 - s23)
    elif method == "HZ":  # second-order Taylor, backward differences
        d1 = 0.5 * (3 * v[0] - 4 * v[1] + v[2])
        d2 = v[0] - 2 * v[1] + v[2]
        w = v[0] + N * d1 + 0.5 * N * N * d2
    else:  # GO: Newton backward-difference formula in the cycle index (second order;
        # deviation 1 in the results: the first version printed N(N-1), the forward-difference form)
        D1 = v[0] - v[1]
        D2 = v[0] - 2 * v[1] + v[2]
        w = v[0] + N * D1 + 0.5 * N * (N + 1) * D2
    return _unvec(w, method, col, sig, cnt)


def choose_jump(col, method, par, y, peaks, m, n_max, tol, recs, cnt, starts):
    P = col.P
    sig = col.sigma(y[0].t)
    info: dict = {}
    if method == "CK":
        v = [np.concatenate([yy.p, yy.ec, yy.r]) for yy in y]
        scale = np.concatenate([np.ones(col.nn), np.full(col.nip, 1e-3), np.full(col.nip, 1e-4)])
        s12 = v[0] - v[1]
        s23 = v[1] - v[2]
        ok = np.abs(s12) > 1e-9 * scale
        dn = np.abs(s12 - s23)
        with np.errstate(divide="ignore", invalid="ignore"):
            cand = np.where(ok & (dn > 0), par * np.abs(s12) / dn, np.inf)
        N = int(min(np.floor(np.min(cand)), n_max)) if np.isfinite(np.min(cand)) else n_max
        return max(N, 0), info
    if method == "HZ":
        hist = starts["__hz__"][-12:]
        x = np.array([h[0] for h in hist], dtype=float) - m
        lam = np.array([h[1] for h in hist])
        A = np.stack([np.ones_like(x), x, x * x], axis=1)
        c0, b, a = np.linalg.lstsq(A, lam, rcond=None)[0]
        target = par * abs(lam[-1])
        roots = np.roots([a, b, -target]) if abs(a) > 1e-300 else np.array([])
        roots = [rt.real for rt in np.atleast_1d(roots) if abs(rt.imag) < 1e-12 and rt.real > 0]
        if roots:
            N = min(roots)
        elif abs(b) > 0:
            N = target / abs(b)
        else:
            N = n_max
        return int(max(0, min(math.floor(N), n_max))), info
    # ---------------------------------------------------------------- GO family
    v = [_vec(yy, method, col, sig) for yy in y]
    D1 = v[0] - v[1]
    D2 = v[0] - 2 * v[1] + v[2]
    D3 = v[0] - 3 * v[1] + 3 * v[2] - v[3]
    remaining = P.K - m
    if method == "GO-inst":
        c_list = [tuple(np.stack([qoi_grad(col, n)[i] for n in QOIS], axis=1) for i in range(3))]
        growth = []
    else:
        c_list, growth = cycle_duals(col, recs, remaining, cnt)
    info["growth"] = growth
    # validity: spectral estimate = last power-iteration ratio (post hoc: the
    # maximum over iterations also catches transient, non-normal accumulation of the
    # hardening dual over the fading time, which is not amplification)
    amplifying = len(growth) >= 3 and growth[-1] > 1.05
    if P.validity == "cumulative" and len(growth) >= 3:
        amplifying = growth[-1] ** max(P.K - m, 1) > 2.0
    if amplifying:
        info["invalid"] = True
        return 0, info
    # map a defect in the jump variables to (p, ec, r) and weight by the duals
    nn, nip = col.nn, col.nip

    def to_state_defect(dv):
        a, de, dr = dv[:nn], dv[nn:nn + nip], dv[nn + nip:nn + 2 * nip]
        if method == "GO-p":
            dp = a.copy(); dp[0] = 0.0
        else:  # linearised reconstruction: J dp = dZ + (dZ/dec) * de terms
            fr = col.free
            pip = col.B @ y[0].p
            dz = col.S_of_p(pip) + P.alpha ** 2 / P.M
            J = col.Bw.T @ (col.B * dz[:, None])
            rhs = a + col.Bw.T @ (P.alpha * de)
            dp = np.zeros(nn)
            dp[fr] = np.linalg.solve(J[np.ix_(fr, fr)], rhs[fr])
        return dp, de, dr

    def eta_of(dv, c):
        dp, de, dr = to_state_defect(dv)
        return c[0].T @ dp + c[1].T @ de + c[2].T @ dr  # per QoI

    # the defect sits at the landing cycle m + N: weight it with the dual over the
    # K - m - N cycles that remain after landing (correction 4)
    e3_list = [eta_of(D3, c) for c in c_list]
    e2_list = [eta_of(D2, c) for c in c_list]

    def jdx(NN):
        return min(max(P.K - m - NN - 1, 0), len(c_list) - 1)

    tolv = np.array([tol[q] for q in QOIS])
    N = n_max
    # |(N(N+1)(N+2)/6) e3| <= 0.5 tol N / K  for the second-order backward-difference jump
    for NN in range(2, n_max + 1):
        f3 = NN * (NN + 1) * (NN + 2) / 6.0
        if np.any(np.abs(f3 * e3_list[jdx(NN)]) > 0.5 * tolv * NN / P.K):
            N = NN - 1
            break
    # local ceiling on r
    r_now = y[0].r
    dr1 = D1[nn + nip:nn + 2 * nip]
    with np.errstate(divide="ignore"):
        lim = np.where(np.abs(dr1) > 0, (col.r0 + np.abs(r_now)) / np.abs(dr1), np.inf)
    N = int(min(N, np.floor(np.min(lim))))
    # event: extrapolated peak overstress changing sign within N cycles
    if all(k in peaks for k in (m, m - 1, m - 2)):
        g0 = peaks[m] - col.st
        g1 = peaks[m - 1] - col.st
        g2 = peaks[m - 2] - col.st
        d1 = g0 - g1
        d2 = g0 - 2 * g1 + g2
        for NN in range(1, N + 1):
            gN = g0 + NN * d1 + 0.5 * NN * (NN + 1) * d2
            if np.any(np.sign(gN) != np.sign(g0)):
                info["event_cut"] = NN - 1
                N = NN - 1
                break
    f3 = N * (N + 1) * (N + 2) / 6.0
    f2 = N * (N + 1) / 2.0
    e3, e2 = e3_list[jdx(N)], e2_list[jdx(N)]
    info["eta"] = {q: float(f3 * e3[i]) for i, q in enumerate(QOIS)}
    info["eta2"] = {q: float(f2 * e2[i]) for i, q in enumerate(QOIS)}
    return max(int(N), 0), info


# ============================================================================ checks


def check_derivatives(P: Params) -> dict:
    col = Column(P)
    rng = np.random.default_rng(3)
    sp = rng.uniform(2.5, 5.0, col.nip)
    ec = rng.uniform(0, 1e-3, col.nip)
    r = rng.uniform(0, 5e-4, col.nip)
    dt = 0.4
    g, ec1, r1, dg_ds, dg_dr, rho = local_update(col, sp, ec, r, dt)
    h = 1e-7
    gp = local_update(col, sp + h, ec, r, dt)[0]
    gm = local_update(col, sp - h, ec, r, dt)[0]
    hr = 1e-10
    rp = local_update(col, sp, ec, r + hr, dt)[0]
    rm = local_update(col, sp, ec, r - hr, dt)[0]
    return {"dg_ds": float(np.max(np.abs((gp - gm) / (2 * h) - dg_ds) / np.abs(dg_ds))),
            "dg_dr": float(np.max(np.abs((rp - rm) / (2 * hr) - dg_dr)
                                  / np.maximum(np.abs(dg_dr), 1e-30)))}


def check_cycle_adjoint(P: Params, warm: int = 5) -> dict:
    """Cycle dual vs finite differences of the QoIs to perturbations of the cycle-start state."""
    col = Column(P)
    cnt = Counters()
    s = initial_state(col)
    for mm in range(1, warm + 1):
        s, _, _ = run_cycle(col, s, mm, cnt)
    s_start = s.copy()
    s_end, recs, info = run_cycle(col, s, warm + 1, cnt, keep=True)
    q0 = qoi_values(col, s_end, info["s_hi"])
    qt = stack_q(col, QOIS, "")
    # QoIs evaluated within this cycle: Q1, Q3 at the end; Q2, Q4 at the high-phase end
    term_idx = [0, 2]
    ext_idx = [1, 3]
    ct = cycle_adjoint(col, recs, {len(recs): tuple(x[:, term_idx] for x in qt)}, None, cnt)
    cx = cycle_adjoint(col, recs, {col.hi_step: tuple(x[:, ext_idx] for x in qt)}, None, cnt)
    rng = np.random.default_rng(7)
    out = []
    for kind, idx in (("p", 20), ("p", 35), ("ec", 37), ("ec", 10), ("r", 37), ("r", 60)):
        eps = {"p": 1e-6, "ec": 1e-8, "r": 1e-8}[kind]
        sp_ = s_start.copy()
        getattr(sp_, kind)[idx] += eps
        se, _, inf2 = run_cycle(col, sp_, warm + 1, Counters())
        q1 = qoi_values(col, se, inf2["s_hi"])
        arr = {"p": 0, "ec": 1, "r": 2}[kind]
        for j, qn in enumerate(QOIS):
            fd = (q1[qn] - q0[qn]) / eps
            if j in term_idx:
                ad = ct[arr][idx, term_idx.index(j)]
            else:
                ad = cx[arr][idx, ext_idx.index(j)]
            if abs(fd) > 1e-10 or abs(ad) > 1e-10:
                out.append({"var": kind, "i": idx, "qoi": qn, "fd": fd, "adj": float(ad),
                            "rel": abs(fd - ad) / max(abs(fd), abs(ad), 1e-30)})
    return {"max_rel": max(o["rel"] for o in out), "n": len(out), "rows": out}


# ============================================================================ main


SCEN = {
    "base": Params(),
}
for td in (0.3, 3.0, 30.0):
    for tr in (0.3, 3.0, 30.0):
        SCEN[f"grid_td{td}_tr{tr}"] = Params(td_over_P=td, tauR_over_P=tr)
SCEN["event"] = Params(st_weak=3.2)
SCEN["schedule"] = Params(sig_hi2=6.0)
SCEN["softening"] = Params(c_weak=-1.0, r0_weak=0.02, A_weak=2e-6, rr_weak_factor=0.0)
# post hoc (labelled in the results): event with slow consolidation; nonlinear storage
SCEN["posthoc_event_td30"] = Params(st_weak=2.79, td_over_P=30.0)
SCEN["posthoc_softening_cum"] = Params(c_weak=-1.0, r0_weak=0.02, A_weak=2e-6, rr_weak_factor=0.0,
                                       validity="cumulative")
SCEN["posthoc_base_cum"] = Params(validity="cumulative")
SCEN["posthoc_grid_td30.0_tr30.0_cum"] = Params(td_over_P=30.0, tauR_over_P=30.0, validity="cumulative")
SCEN["posthoc_long_tr30"] = Params(K=1000, tauR_over_P=30.0)
SCEN["posthoc_long_norec"] = Params(K=1000, tauR_over_P=1e6)
SCEN["posthoc_nonlinear_storage"] = Params(beta_S=0.5)


def main(out: Path, part: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"cycle_{part}.json"
    rec: dict = {}
    if part == "checks":
        rec["derivatives"] = check_derivatives(Params())
        rec["cycle_adjoint"] = check_cycle_adjoint(Params())
        print(json.dumps({k: (v if k != "cycle_adjoint" else {kk: vv for kk, vv in v.items()
                                                               if kk != "rows"})
                          for k, v in rec.items()}, indent=1))
    elif part.startswith("res_"):
        name = part[4:]
        P = SCEN[name]
        rec["RES"] = run_resolved(P)
        rec["RES2"] = run_resolved(P, refine=2)
        print(json.dumps({k: {"qoi": v["qoi"], "cost": v["cost"], "s": v["seconds"]}
                          for k, v in rec.items()}, indent=1))
    elif part.startswith("jump_"):
        # jump_<scenario>_<method>_<par>
        name, method, par = part[5:].rsplit("_", 2)
        P = SCEN[name]
        res = json.loads((out / f"cycle_res_{name}.json").read_text())["RES"]
        r = run_jumping(P, method, float(par), ref_q=res["qoi"])
        r["error"] = {q: r["qoi"][q] - res["qoi"][q] for q in QOIS}
        r["res_cost"] = res["cost"]
        rec = r
        print(json.dumps({k: r[k] for k in ("method", "par", "cost", "res_cost", "n_jumps",
                                            "cycles_jumped", "invalid", "error")}))
    path.write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
