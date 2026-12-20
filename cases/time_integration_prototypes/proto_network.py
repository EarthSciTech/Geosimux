"""Time-integration prototype on an FE-like network with a persistent stress concentration.

Structure (1D, small strain): a chain of a bulk segment A and a short notch segment B (area
ratio A_B/A_A = 0.2, so the notch carries 5x the bulk stress), in parallel with a linear spring
k_s; a force F(t) at the end node. Global unknowns U = (x1, x2) (node displacements),
element strains eps = B U, virtual-work residual R(U, z) = B^T (v * sigma) + K U - f F(t).
Every element carries the L2b law with static recovery (``proto_parallel_bars.local_update``).

Under load control the notch keeps a high stress and creeps fast for the whole history,
but holds 0.2 % of the volume: the minimal analogue of a 3D stress concentration.
QoIs: ``u`` (end displacement x2, global) and ``ec_notch`` (notch creep strain, local).

Methods (same BE solver; differ only in step control):
M0 fixed steps; M1 max increment Delta gamma (Geosimux today); M2 Ellsiepen-Hartmann-type
max local error over points; M3a volume-weighted RMS local error; M3s goal weights from the
instantaneous dual (no memory transport); M3 goal weights from the windowed memory adjoint
with window acceptance.

Usage: ``python3 proto_network.py OUT_DIR [part]`` with part in {checks, refs, wp, all}.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from proto_parallel_bars import Bars, Load, local_update


@dataclass(frozen=True)
class Network:
    law: Bars  # element laws (vectorised over elements); law.a are the volumes v_i
    B: np.ndarray  # (n_el, n_dof) strain-displacement rows
    K: np.ndarray  # (n_dof, n_dof) linear springs
    f: np.ndarray  # (n_dof,) load direction


def make_network(area_ratio: float = 0.2, notch_len: float = 0.01, k_s: float = 2000.0,
                 A_scale: float = 1.0) -> Network:
    LA, LB = 1.0 - notch_len, notch_len
    AA, AB = 1.0, area_ratio
    vol = np.array([AA * LA, AB * LB])
    law = Bars(a=vol, E=np.array([10e3, 10e3]), A=A_scale * np.array([1e-8, 1e-8]),
               n=np.array([3.0, 3.0]), r0=np.array([1e-4, 1e-4]), c=np.array([2.0, 2.0]),
               rr=np.array([1.0 / 30, 1.0 / 30]))
    B = np.array([[1.0 / LA, 0.0], [-1.0 / LB, 1.0 / LB]])
    K = np.array([[0.0, 0.0], [0.0, k_s]])
    f = np.array([0.0, 1.0])
    return Network(law, B, K, f)


@dataclass
class Counters:
    newton: int = 0
    local: int = 0
    adjoint: int = 0
    accepted: int = 0
    rejected: int = 0


def step(net: Network, U0, ec, r, F, dt, cnt: Counters, defect=None):
    b = net.law
    U = U0.copy()
    for it in range(50):
        eps = net.B @ U
        ec1, r1, sig, g, dsig, Ze, G = _upd(b, eps, ec, r, dt)
        if defect is not None:
            ec1 = ec1 + defect[:, 0]; r1 = r1 + defect[:, 1]; sig = b.E * (eps - ec1)
        cnt.local += 1
        R = net.B.T @ (b.a * sig) + net.K @ U - net.f * F
        J = net.B.T @ np.diag(b.a * dsig) @ net.B + net.K
        cnt.newton += 1
        if np.max(np.abs(R)) <= 1e-13 * max(abs(F), 1.0) and it > 0:
            break
        U = U - np.linalg.solve(J, R)
    eps = net.B @ U
    ec1, r1, sig, g, dsig, Ze, G = _upd(b, eps, ec, r, dt)
    if defect is not None:
        ec1 = ec1 + defect[:, 0]; r1 = r1 + defect[:, 1]; sig = b.E * (eps - ec1)
    J = net.B.T @ np.diag(b.a * dsig) @ net.B + net.K
    return U, ec1, r1, sig, g, J, Ze, G


def _upd(b: Bars, eps: np.ndarray, ec, r, dt):
    """local_update with element-wise strains (the bar version takes one shared strain)."""
    out = local_update(_with_eps(b), 0.0, ec - eps, r, dt, derivs=True)
    ec1m, r1, sig, g, dsig, Ze, G = out
    # local_update was called with strain 0 and history ec - eps: sigma = E (0 - (ec - eps) - s g)
    ec1 = ec1m + eps
    # derivatives w.r.t. eps: d ec1/d eps = 1 - d ec1m / d(ec_in) (chain rule through ec - eps)
    Ze2 = Ze.copy()
    Ze2[:, 0] = Ze[:, 0]
    Ze2[:, 1] = Ze[:, 1]
    return ec1, r1, sig, g, dsig, Ze2, G


def _with_eps(b: Bars) -> Bars:
    return b


def defect(net: Network, U0, U1, ec, r, dt, ec1, r1, cnt: Counters) -> np.ndarray:
    b = net.law
    em = net.B @ (0.5 * (U0 + U1))
    e1 = net.B @ U1
    a1, q1, _, _ = _plain(b, em, ec, r, 0.5 * dt)
    a2, q2, _, _ = _plain(b, e1, a1, q1, 0.5 * dt)
    cnt.local += 2
    return np.stack([2.0 * (a2 - ec1), 2.0 * (q2 - r1)], axis=1)


def _plain(b: Bars, eps, ec, r, dt):
    ec1m, r1, sig, g = local_update(b, 0.0, ec - eps, r, dt)
    return ec1m + eps, r1, sig, g


def qoi(name, net: Network, U, ec, r):
    n_el = ec.size
    qz = np.zeros((n_el, 2))
    qU = np.zeros(U.size)
    if name == "u":
        qU[-1] = 1.0
        return float(U[-1]), qU, qz
    if name == "ec_notch":
        qz[1, 0] = 1.0
        return float(ec[1]), qU, qz
    raise ValueError(name)


@dataclass
class Traj:
    t: list = field(default_factory=list)
    U: list = field(default_factory=list)
    ec: list = field(default_factory=list)
    r: list = field(default_factory=list)
    J: list = field(default_factory=list)
    Ze: list = field(default_factory=list)
    G: list = field(default_factory=list)
    d: list = field(default_factory=list)
    g: list = field(default_factory=list)

    def push(self, t, U, ec, r, J=None, Ze=None, G=None, d=None, g=None):
        for name, val in zip(("t", "U", "ec", "r", "J", "Ze", "G", "d", "g"),
                             (t, U, ec, r, J, Ze, G, d, g)):
            getattr(self, name).append(val)

    def truncate(self, k):
        for name in ("t", "U", "ec", "r", "J", "Ze", "G", "d", "g"):
            del getattr(self, name)[k + 1:]


def adjoint(net: Network, tr: Traj, qname: str, k0: int, k1: int):
    """Discrete memory adjoint for steps k0 < n <= k1, terminal QoI at state k1.

    mu_n = q_z - (dR/dz_n)^T lam_n + G_{n+1}^T mu_{n+1};
    J_n^T lam_n = q_U + B^T (Z_eps . (q_z + G_{n+1}^T mu_{n+1})).
    """
    b = net.law
    n_el = b.a.size
    _, qU, qz = qoi(qname, net, tr.U[k1], tr.ec[k1], tr.r[k1])
    w = np.zeros((n_el, 2))
    mu, lam = {}, {}
    for n in range(k1, k0, -1):
        qU_n = qU if n == k1 else np.zeros_like(qU)
        qz_n = qz if n == k1 else np.zeros((n_el, 2))
        s = np.sum(tr.Ze[n] * (qz_n + w), axis=1)  # per element
        lam_n = np.linalg.solve(tr.J[n].T, qU_n + net.B.T @ s)
        Rz_T_lam = np.zeros((n_el, 2))
        Rz_T_lam[:, 0] = -b.a * b.E * (net.B @ lam_n)
        mu_n = qz_n - Rz_T_lam + w
        mu[n], lam[n] = mu_n, lam_n
        w = np.einsum("nij,ni->nj", tr.G[n], mu_n)
    return mu, lam


def nested_grid(ld: Load, level: int, base: float = 1.0) -> np.ndarray:
    """Breakpoint-aligned base grid (steps <= base) with every interval split into 2**level."""
    pts = sorted(set([0.0, ld.T] + list(ld.breakpoints())))
    g = []
    for a, b in zip(pts[:-1], pts[1:]):
        m = int(np.ceil((b - a) / base - 1e-12))
        g.extend(np.linspace(a, b, m + 1)[:-1].tolist())
    g.append(ld.T)
    g = np.array(g)
    k = 2 ** level
    fine = [g[0]]
    for a, b in zip(g[:-1], g[1:]):
        fine.extend((a + (b - a) * np.arange(1, k + 1) / k).tolist())
    return np.array(fine)


def run_fixed(net: Network, ld: Load, dt: float, keep=False, level: int | None = None):
    """Fixed steps: ``level`` gives the nested grid (base step 1 day / 2**level); else dt."""
    cnt = Counters()
    tr = Traj()
    n_el = net.law.a.size
    t, U, ec, r = 0.0, np.zeros(2), np.zeros(n_el), np.zeros(n_el)
    tr.push(t, U, ec, r)
    if level is not None:
        grid = nested_grid(ld, level)
    else:
        grid = np.unique(np.concatenate([np.arange(0.0, ld.T, dt), ld.breakpoints(), [ld.T]]))
    for t1 in grid[1:]:
        h = t1 - t
        U1, ec1, r1, sig, g, J, Ze, G = step(net, U, ec, r, ld.F(t1), h, cnt)
        if keep:
            d = defect(net, U, U1, ec, r, h, ec1, r1, cnt)
            tr.push(t1, U1, ec1, r1, J, Ze, G, d, g)
        t, U, ec, r = t1, U1, ec1, r1
        cnt.accepted += 1
    if not keep:
        tr.push(t, U, ec, r)
    return tr, cnt


def run_adaptive(net: Network, ld: Load, method: str, tol: float, qname="u", window=20,
                 dt0=1e-3):
    b = net.law
    cnt = Counters()
    n_el = b.a.size
    bps = sorted(ld.breakpoints() + [ld.T])
    T = ld.T
    t, U, ec, r = 0.0, np.zeros(2), np.zeros(n_el), np.zeros(n_el)
    dt = dt0
    fs, fmin, fmax = 0.9, 0.2, 2.0
    tr = Traj()
    tr.push(t, U, ec, r)
    if method == "M3s":
        window = 1
    # initial goal weights: instantaneous dual at the initial (elastic) state
    wbar = None
    win_start, win_state, win_redos = 0, (t, U.copy(), ec.copy(), r.copy(), dt), 0
    est_total = 0.0
    last_rejected = False
    while t < T - 1e-12:
        nxt = next(x for x in bps if x > t + 1e-12)
        h = min(dt, nxt - t)
        if t + 1.25 * h >= nxt and not last_rejected:
            h = nxt - t
        U1, ec1, r1, sig, g, J, Ze, G = step(net, U, ec, r, ld.F(t + h), h, cnt)
        d = defect(net, U, U1, ec, r, h, ec1, r1, cnt) if method != "M1" else None
        if method in ("M3", "M3s") and wbar is None:
            tmp = Traj(); tmp.push(t, U, ec, r); tmp.push(t + h, U1, ec1, r1, J, Ze, G, d, g)
            mu0, _ = adjoint(net, tmp, qname, 0, 1)
            wbar = np.abs(mu0[1])
        if method == "M1":
            em, expo = float(np.max(g)) / tol, 1.0
        elif method == "M2":
            em, expo = float(np.max(np.abs(d))) / tol, 0.5
        elif method == "M3a":
            em = float(np.sqrt(np.sum(b.a[:, None] * d ** 2) / np.sum(b.a))) / tol
            expo = 0.5
        else:
            em, expo = float(np.sum(np.abs(wbar * d))) / tol, 0.5
        if em > 1.0 and h > 1e-9:
            cnt.rejected += 1
            dt = h * max(fmin, fs * em ** (-expo))
            last_rejected = True
            continue
        last_rejected = False
        t, U, ec, r = t + h, U1, ec1, r1
        cnt.accepted += 1
        tr.push(t, U, ec, r, J, Ze, G, d, g)
        dt = h * (fmax if em <= 1e-12 else min(fmax, max(fmin, fs * em ** (-expo))))
        if method in ("M3", "M3s") and (len(tr.t) - 1 - win_start >= window or t >= T - 1e-12):
            k1 = len(tr.t) - 1
            mu, _ = adjoint(net, tr, qname, win_start, k1)
            cnt.adjoint += k1 - win_start
            E_w = sum(float(np.sum(np.abs(mu[n] * tr.d[n]))) for n in mu)
            allowed = tol * (k1 - win_start)
            new_w = np.mean([np.abs(mu[n]) for n in mu], axis=0)
            if method == "M3" and E_w > 1.5 * allowed and win_redos < 3:
                win_redos += 1
                t, U, ec, r, dt = win_state
                U, ec, r = U.copy(), ec.copy(), r.copy()
                tr.truncate(win_start)
                wbar = new_w
                dt *= max(0.2, (allowed / E_w) ** 0.5)
                cnt.rejected += 1
                last_rejected = True
                continue
            win_redos = 0
            est_total += E_w
            wbar = new_w
            win_start = k1
            win_state = (t, U.copy(), ec.copy(), r.copy(), dt)
    return tr, cnt, est_total


# ----------------------------------------------------------------------------- checks
def adjoint_check(net: Network, ld: Load, dt: float, qname: str) -> dict:
    tr, _ = run_fixed(net, ld, dt, keep=True)
    K = len(tr.t) - 1
    mu, _ = adjoint(net, tr, qname, 0, K)
    q0 = qoi(qname, net, tr.U[K], tr.ec[K], tr.r[K])[0]
    res = []
    for k in (K // 5, K // 2, (4 * K) // 5):
        for i in range(net.law.a.size):
            for comp in (0, 1):
                cnt = Counters()
                dv = np.zeros((net.law.a.size, 2)); dv[i, comp] = 1e-8
                U, ec, r, *_ = step(net, tr.U[k - 1], tr.ec[k - 1], tr.r[k - 1], ld.F(tr.t[k]),
                                    tr.t[k] - tr.t[k - 1], cnt, defect=dv)
                for n in range(k + 1, K + 1):
                    U, ec, r, *_ = step(net, U, ec, r, ld.F(tr.t[n]), tr.t[n] - tr.t[n - 1], cnt)
                fd = (qoi(qname, net, U, ec, r)[0] - q0) / 1e-8
                res.append(abs(fd - mu[k][i, comp]) / max(abs(fd), 1e-10))
    return {"max_rel_mismatch": float(max(res)), "n": len(res)}


def reference(rec: dict) -> dict:
    """Richardson (order 1) from the two finest nested levels."""
    levs = sorted(rec["refs"], key=int)
    a, b = rec["refs"][levs[-2]], rec["refs"][levs[-1]]
    return {q: 2 * b[q] - a[q] for q in ("u", "ec_notch")}


def main(out: Path, part: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    net = make_network()
    ld = Load()
    path = out / "proto_network.json"
    rec = json.loads(path.read_text()) if path.exists() else {}
    if part in ("checks", "all"):
        rec["adjoint_check"] = {q: adjoint_check(net, ld, 4.0, q) for q in ("u", "ec_notch")}
        tr, cnt = run_fixed(net, ld, 1.0, keep=True)
        K = len(tr.t) - 1
        prof = {}
        for q in ("u", "ec_notch"):
            mu, lam = adjoint(net, tr, q, 0, K)
            ns = sorted(mu)[::8]
            prof[q] = {"t": [tr.t[n] for n in ns],
                       "mu_ec": [mu[n][:, 0].tolist() for n in ns],
                       "mu_r": [mu[n][:, 1].tolist() for n in ns],
                       "d_max": [float(np.max(np.abs(tr.d[n][:, 0]))) for n in ns]}
        rec["adjoint_profile"] = prof
        rec["states_dt1"] = {"u": float(tr.U[-1][-1]), "ec": tr.ec[-1].tolist(),
                             "r": tr.r[-1].tolist(), "max_dgamma_per_el": np.max(
                                 np.array([x for x in tr.g[1:]]), axis=0).tolist()}
        print(json.dumps(rec["adjoint_check"]), flush=True)
    if part in ("refs", "all"):
        vals = {}
        for lev in (3, 4, 5, 6, 7):
            t0 = time.time()
            tr, cnt = run_fixed(net, ld, 0.0, level=lev)
            vals[str(lev)] = {"u": float(tr.U[-1][-1]), "ec_notch": float(tr.ec[-1][1]),
                              "steps": cnt.accepted, "seconds": time.time() - t0}
            print(lev, vals[str(lev)], flush=True)
        rec["refs"] = vals
    if part in ("eff", "all"):
        ref = reference(rec)
        eff = {q: [] for q in ref}
        for lev in (0, 1, 2, 3):
            dt = 2.0 ** -lev
            tr, _ = run_fixed(net, ld, 0.0, keep=True, level=lev)
            K = len(tr.t) - 1
            for q in ref:
                mu, _ = adjoint(net, tr, q, 0, K)
                est = sum(float(np.sum(mu[n] * tr.d[n])) for n in mu)
                est_abs = sum(float(np.sum(np.abs(mu[n] * tr.d[n]))) for n in mu)
                true = ref[q] - qoi(q, net, tr.U[K], tr.ec[K], tr.r[K])[0]
                eff[q].append({"dt": dt, "est": est, "est_abs": est_abs, "true": true,
                               "theta": est / true})
        rec["effectivity"] = eff
        print(json.dumps(eff), flush=True)
    if part in ("wp", "all"):
        ref = reference(rec)
        tols = {"M1": [1e-3, 3e-4, 1e-4, 3e-5],
                "M2": [1e-5, 3e-6, 1e-6, 3e-7],
                "M3a": [1e-5, 3e-6, 1e-6, 3e-7],
                "M3s": [3e-7, 1e-7, 3e-8, 1e-8],
                "M3": [3e-7, 1e-7, 3e-8, 1e-8]}
        rows = []
        for q in ref:
            for m, tl in tols.items():
                for tol in tl:
                    t0 = time.time()
                    tr, cnt, est = run_adaptive(net, ld, m, tol, qname=q)
                    K = len(tr.t) - 1
                    err = abs(ref[q] - qoi(q, net, tr.U[K], tr.ec[K], tr.r[K])[0])
                    rows.append({"qoi": q, "method": m, "tol": tol, "err": err,
                                 "accepted": cnt.accepted, "rejected": cnt.rejected,
                                 "newton": cnt.newton, "local": cnt.local,
                                 "adjoint": cnt.adjoint, "estimate": est,
                                 "seconds": time.time() - t0})
                    print(rows[-1], flush=True)
            for lev in (0, 1, 2, 3, 4):
                dt = 2.0 ** -lev
                tr, cnt = run_fixed(net, ld, 0.0, level=lev)
                err = abs(ref[q] - qoi(q, net, tr.U[-1], tr.ec[-1], tr.r[-1])[0])
                rows.append({"qoi": q, "method": "M0", "tol": dt, "err": err,
                             "accepted": cnt.accepted, "rejected": 0, "newton": cnt.newton,
                             "local": cnt.local, "adjoint": 0, "estimate": None})
                print(rows[-1], flush=True)
        rec["work_precision"] = rows
    path.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "all")
