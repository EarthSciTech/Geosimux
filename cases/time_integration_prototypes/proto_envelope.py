"""Time-integration prototype: implicit cycle-envelope integration on the column of proto_cycle.py.

Envelope step (White & Leeb form, written in conserved-content variables G = (Z_free, e_cr, r)):
given s_k and H >= 1, find y (start of the last resolved cycle) with

    R(y) = H G(y) - (H - 1) G(Phi(y)) - G(s_k) = 0,     s_{k+H} = Phi(y),

solved by inexact Newton-GMRES with matrix-free products of the one-cycle transition matrix
M = dPhi/ds (forward tangent through the resolved cycle). Step control:
    IE      standard: weighted state norm of the truncation defect d = H(H-1)/2 F'
    IE-GO   proposed: dual-weighted (cycle memory adjoint of proto_cycle.py)
    IE-GOi  ablation: instantaneous QoI gradient
    IE-p    ablation: relation written in (p, e_cr, r) instead of contents
Standalone NumPy/SciPy; imports the column from proto_cycle.py.
Usage: python3 proto_envelope.py OUT_DIR PART
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import scipy.linalg as sla
from scipy.sparse.linalg import LinearOperator, gmres

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proto_cycle as pc  # noqa: E402
from proto_cycle import QOIS, Column, Counters, Params, State  # noqa: E402

THETA = 0.5


@dataclass
class EC(Counters):
    tangent: int = 0
    newton_env: int = 0
    gmres_it: int = 0
    rejects: int = 0
    newton_fail: int = 0
    proj_iterates: int = 0


def cost_unit(c) -> int:
    return c.newton + c.tsolve + c.recon + getattr(c, "tangent", 0)


def cost_reuse(c) -> float:
    return c.newton + c.recon + 0.25 * (c.tsolve + getattr(c, "tangent", 0))


# ============================================================================ scenarios


def scenario(name: str, K: int) -> Params:
    base = Params(K=K)
    return {
        "E1": base,
        "E2": replace(base, td_over_P=0.3),
        "E3": replace(base, td_over_P=30.0),
        "E4": replace(base, tauR_over_P=0.3),
        "E5": replace(base, tauR_over_P=30.0),
        "E6": replace(base, tauR_over_P=1e6),
        "E7": replace(base, beta_S=0.5, tauR_over_P=30.0),
        "E8": replace(base, sig_hi2=6.0, change_cycle=K // 2 + 1),
        "E9": replace(base, c_weak=-1.0, r0_weak=0.02, A_weak=2e-6, rr_weak_factor=0.0),
        "E10": replace(base, td_over_P=30.0, st_weak=2.79),
    }[name]


SMOOTH = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")

# ============================================================================ content map


def Gvec(col: Column, s: State, form: str = "G") -> np.ndarray:
    if form == "p":
        return np.concatenate([s.p[col.free], s.ec, s.r])
    Z = pc.nodal_content(col, col.P.sig_lo, s.p, s.ec)
    return np.concatenate([Z[col.free], s.ec, s.r])


def Z0(col: Column, s: State) -> float:
    return float(pc.nodal_content(col, col.P.sig_lo, s.p, s.ec)[0])


class DGop:
    """DG(s) and its inverse in (p_free, e_cr, r) <-> G coordinates."""

    def __init__(self, col: Column, s: State, form: str = "G"):
        self.col, self.form = col, form
        fr = col.free
        self.nf = fr.size
        if form == "G":
            pip = col.B @ s.p
            dz = col.S_of_p(pip) + col.P.alpha ** 2 / col.P.M
            A = (col.Bw.T @ (col.B * dz[:, None]))[np.ix_(fr, fr)]
            self.A = A
            self.lu = sla.lu_factor(A)
            self.C = -col.P.alpha * col.Bw.T[fr, :]  # dZ_free / d e_cr

    def apply(self, v):
        if self.form == "p":
            return v.copy()
        nf = self.nf
        out = v.copy()
        out[:nf] = self.A @ v[:nf] + self.C @ v[nf:nf + self.col.nip]
        return out

    def inv(self, w):
        if self.form == "p":
            return w.copy()
        nf = self.nf
        out = w.copy()
        out[:nf] = sla.lu_solve(self.lu, w[:nf] - self.C @ w[nf:nf + self.col.nip])
        return out


def x_of(col, s):
    return np.concatenate([s.p[col.free], s.ec, s.r])


def state_of(col, x, t):
    nf, nip = col.free.size, col.nip
    p = np.zeros(col.nn)
    p[col.free] = x[:nf]
    return State(p, x[nf:nf + nip].copy(), x[nf + nip:].copy(), t, 0.0)


# ============================================================================ forward tangent


def tangent(col: Column, recs: list, v: np.ndarray, cnt) -> np.ndarray:
    """M v: forward tangent of the resolved cycle (p_free, e_cr, r) -> (p_free, e_cr, r)."""
    P, fr = col.P, col.free
    nf, nip = fr.size, col.nip
    dp = np.zeros(col.nn)
    dp[fr] = v[:nf]
    de = v[nf:nf + nip].copy()
    dr = v[nf + nip:].copy()
    for rec in recs:
        if "lu" not in rec:
            rec["lu"] = sla.lu_factor(rec["J"][np.ix_(fr, fr)])
            rec["Sprev"] = col.S_of_p(col.B @ rec["pprev"]) + P.alpha ** 2 / P.M
        rhs = col.Bw.T @ (rec["Sprev"] * (col.B @ dp) + P.alpha * rec["dg_dr"] * dr)
        dpn = np.zeros(col.nn)
        dpn[fr] = sla.lu_solve(rec["lu"], rhs[fr])
        cnt.tangent += 1
        dg = rec["dg_ds"] * (-P.alpha * (col.B @ dpn)) + rec["dg_dr"] * dr
        de = de + dg
        dr = rec["rho"] * (dr + dg)
        dp = dpn
    return np.concatenate([dp[fr], de, dr])


# ============================================================================ control


class Control:
    def __init__(self, col, method, par, ref_q):
        self.col, self.method, self.par = col, method, par
        self.K = col.P.K
        if method in ("IE-GO", "IE-GOi", "IE-p"):
            floor = {"Q4_pbase_peak": 0.1 * par}
            self.tol = np.array([max(par * abs(ref_q[q]), floor.get(q, 0.0)) for q in QOIS])
        self.goal = method != "IE"

    def classes(self, n):
        col = self.col
        nf, nip = col.free.size, col.nip
        return [slice(0, nf), slice(nf, nf + nip), slice(nf + nip, nf + 2 * nip)]

    def weights(self, Gref, scale=1.0):
        w = np.empty_like(Gref)
        for sl in self.classes(Gref.size):
            m = np.max(np.abs(Gref[sl])) if Gref[sl].size else 0.0
            w[sl] = scale * (np.abs(Gref[sl]) + 0.01 * m + 1e-30)
        return w

    def measure(self, d, dgop, Gref, c):
        """Per-QoI eta (goal) or weighted RMS norm (IE) of a defect d in G coordinates."""
        if not self.goal:
            w = self.weights(Gref, self.par)
            return np.array([math.sqrt(np.mean((d / w) ** 2))])
        col = self.col
        nf, nip = col.free.size, col.nip
        v = dgop.inv(d)
        dp = np.zeros(col.nn)
        dp[col.free] = v[:nf]
        return c[0].T @ dp + c[1].T @ v[nf:nf + nip] + c[2].T @ v[nf + nip:]

    def allowance(self, H):
        if not self.goal:
            return np.array([THETA * H / self.K])
        return THETA * self.tol * H / self.K

    def H_from(self, a):
        """Largest H with H(H-1) a <= 0.9 allowance(H)."""
        a = np.abs(a)
        lim = self.allowance(1.0)  # per unit H
        with np.errstate(divide="ignore"):
            r = np.where(a > 0, 0.9 * lim / a, np.inf)
        h = float(np.min(r))
        return 1 + (int(math.floor(h)) if math.isfinite(h) else 10 ** 9)


def dual_for(col, method, recs, remaining, cnt):
    if method in ("IE-GOi",):
        return [tuple(np.stack([pc.qoi_grad(col, n)[i] for n in QOIS], axis=1)
                      for i in range(3))], []
    return pc.cycle_duals(col, recs, remaining, cnt)


# ============================================================================ envelope step


def envelope_step(col, ctl, s_k, k, H, x0, c_newton, cnt, form="G", maxit=10):
    """Solve the envelope relation. Returns dict or None on failure."""
    P = col.P
    m_last = k + H
    t_y = (m_last - 1) * P.P
    Gk = Gvec(col, s_k, form)
    if H == 1:
        y = s_k.copy()
        y.Qout = 0.0
        s1, recs, info = pc.run_cycle(col, y, m_last, cnt, keep=True)
        return {"y": y, "s1": s1, "recs": recs, "info": info, "R": np.zeros_like(Gk), "its": 0}
    x = x0.copy()
    for it in range(maxit):
        y = state_of(col, x, t_y)
        try:
            s1, recs, info = pc.run_cycle(col, y, m_last, cnt, keep=True)
        except (FloatingPointError, np.linalg.LinAlgError):
            return None
        Gy = Gvec(col, y, form)
        G1 = Gvec(col, s1, form)
        R = H * Gy - (H - 1) * G1 - Gk
        cnt.newton_env += 1
        dgy = DGop(col, y, form)
        meas = ctl.measure(R, dgy, Gy, c_newton)
        # correction N1 (post hoc, after V1 failed in run 1): the discrete mass balance of the
        # step equals sum(R_Z) (P6), so it is converged explicitly in the content form
        nf = col.free.size
        mass_ok = form == "p" or abs(R[:nf].sum()) <= 1e-9 * max(s_k.Qout, 1e-6)
        if (np.all(np.abs(meas) <= 0.1 * ctl.allowance(H)) and mass_ok) or \
                np.sqrt(np.mean((R / ctl.weights(Gy)) ** 2)) < 1e-12:
            return {"y": y, "s1": s1, "recs": recs, "info": info, "R": R, "its": it}
        dg1 = DGop(col, s1, form)
        w = ctl.weights(Gy)

        def mv(z):
            v = dgy.inv(w * z) / H
            Mv = tangent(col, recs, v, cnt)
            return (H * dgy.apply(v) - (H - 1) * dg1.apply(Mv)) / w

        n = Gk.size
        op = LinearOperator((n, n), matvec=mv, dtype=float)
        k_it = [0]

        def cb(_):
            k_it[0] += 1

        z, _ = gmres(op, -R / w, rtol=0.1, atol=0.0, restart=60, maxiter=2,
                     callback=cb, callback_type="pr_norm")
        cnt.gmres_it += k_it[0]
        dx = dgy.inv(w * z) / H
        # keep iterates in the domain of Phi: damp until the hardening variable is admissible
        lam = 1.0
        nf, nip = col.free.size, col.nip
        for _ in range(6):
            r_new = x[nf + nip:] + lam * dx[nf + nip:]
            if np.all(col.r0 + r_new > 0.0):
                break
            lam *= 0.5
            cnt.proj_iterates += 1
        x = x + lam * dx
    return None


# ============================================================================ runs


def run_res(P: Params, refine: int = 1) -> dict:
    col = Column(P)
    cnt = EC()
    s = pc.initial_state(col)
    t0 = time.time()
    info = None
    onset = None
    for m in range(1, P.K + 1):
        try:
            with np.errstate(over="raise", invalid="raise"):
                s, _, info = pc.run_cycle(col, s, m, cnt, refine=refine)
        except (FloatingPointError, np.linalg.LinAlgError):
            return {"infeasible": True, "cycle": m}
        if not np.all(np.isfinite(s.ec)):
            return {"infeasible": True, "cycle": m}
        if onset is None and np.any((info["sp_peak"] - col.st)[col.weak] > 0):
            onset = m
    q = pc.qoi_values(col, s, info["s_hi"])
    return {"qoi": q, "cost": cost_unit(cnt), "cost_reuse": cost_reuse(cnt),
            "counters": cnt.__dict__, "seconds": time.time() - t0, "onset": onset,
            "final_ec": s.ec.tolist(), "final_r": s.r.tolist(), "Qout": s.Qout}


def run_envelope(P: Params, method: str, par: float, ref_q: dict) -> dict:
    col = Column(P)
    cnt = EC()
    form = "p" if method == "IE-p" else "G"
    ctl = Control(col, method, par, ref_q)
    K = P.K
    s = pc.initial_state(col)
    k = 0
    b = (P.change_cycle - 1) if P.sig_hi2 is not None else None
    n_resolved_since_reset = 0
    last = None  # dict F, g, c_list, dx
    H_next = 1
    steps = []
    invalid = False
    consecutive_fail = 0
    onset = None
    t0 = time.time()
    c_inst = [tuple(np.stack([pc.qoi_grad(col, n)[i] for n in QOIS], axis=1) for i in range(3))]
    final_info = None
    est = np.zeros(4)
    bound = np.zeros(4)
    while k < K:
        Hmax = K - k
        if b is not None and k < b:
            Hmax = min(Hmax, b - k)
        if n_resolved_since_reset < 3 or invalid or last is None:
            H = 1
        else:
            H = max(1, min(H_next, Hmax))
        while True:
            if last is not None and ctl.goal:
                cl = last["c_list"]
                c_newton = cl[min(max(K - k - H - 1, 0), len(cl) - 1)]
            else:
                c_newton = c_inst[0]
            x0 = x_of(col, s) + (H - 1) * (last["dx"] if last is not None else 0.0)
            res = envelope_step(col, ctl, s, k, H, x0, c_newton, cnt, form)
            if res is None:
                cnt.newton_fail += 1
                consecutive_fail += 1
                if consecutive_fail >= 2 and H > 1 and last is not None:
                    invalid = True
                H = 1 if invalid else max(1, H // 2)
                continue
            consecutive_fail = 0
            y, s1, recs, info = res["y"], res["s1"], res["recs"], res["info"]
            Gy, G1 = Gvec(col, y, form), Gvec(col, s1, form)
            F = G1 - Gy
            g = float(np.max((info["sp_peak"] - col.st)[col.weak]))
            remaining = K - (k + H)
            # dual only where it is used: a posteriori check of H > 1, or choice of the next H
            # (development choice on E1/K=120: skipped on forced resolved start-up cycles)
            need_dual = H > 1 or (n_resolved_since_reset + 1 >= 3 and not invalid)
            if ctl.goal and method != "IE-GOi" and need_dual:
                c_list, growth = dual_for(col, method, recs, max(remaining, 1), cnt)
            elif ctl.goal and method != "IE-GOi":
                c_list, growth = c_inst, []
            elif method == "IE-GOi":
                c_list, growth = c_inst, []
            else:
                c_list, growth = [None], []
            reject = None
            eta = np.zeros(4)
            if last is not None and n_resolved_since_reset >= 1 and H > 1:
                Fp = (F - last["F"]) / H
                d = 0.5 * H * (H - 1) * Fp
                dg = DGop(col, s1, form)
                c_post = c_list[min(max(remaining - 1, 0), len(c_list) - 1)]
                meas = ctl.measure(d, dg, G1, c_post)
                ratio = float(np.max(np.abs(meas) / ctl.allowance(H)))
                if ratio > 1.5:
                    a = ctl.measure(0.5 * Fp, dg, G1, c_post)
                    reject = ("accuracy", max(1, min(ctl.H_from(a), H // 2)))
                if ctl.goal:
                    eta = meas
                # event
                if reject is None and np.sign(g) != np.sign(last["g"]):
                    kstar = k + H * last["g"] / (last["g"] - g)
                    reject = ("event", max(1, int(math.floor(kstar - k)) - 1))
                # validity (growth of the cycle increment)
                nF0, nF1 = np.linalg.norm(last["F"] / last["scale"]), np.linalg.norm(F / last["scale"])
                if reject is None and nF0 > 1e-12 * max(1.0, np.linalg.norm(G1 / last["scale"])):
                    gam = (nF1 / nF0) ** (1.0 / H)
                    if gam > 1.0 and (H - 1) * (gam - 1.0) > 0.15:
                        reject = ("validity", max(1, 1 + int(math.floor(0.1 / (gam - 1.0)))))
            if reject is not None and H > 1:
                cnt.rejects += 1
                H = min(reject[1], H - 1)
                continue
            break
        # accept: outflow bookkeeping (P6)
        Qc = s1.Qout
        dQ = H * Qc + H * (Z0(col, s1) - Z0(col, y)) - (Z0(col, s1) - Z0(col, s))
        s_new = s1.copy()
        s_new.Qout = s.Qout + dQ
        sig = P.sig_lo
        imb = (pc.mass(col, sig, s_new) - pc.mass(col, sig, s)) + dQ
        if onset is None and g > 0 and np.any(col.st[col.weak] > 0):
            onset = k + H
        steps.append({"k": k, "H": H, "its": res["its"], "mass_imbalance": imb,
                      "Qout_before": s.Qout, "Qout_after": s_new.Qout, "eta": eta.tolist(),
                      "growth_last": growth[-1] if growth else None,
                      "admissible": bool(np.all(s_new.r >= 0.0) and np.all(s_new.ec >= s.ec - 1e-15))})
        if H > 1:
            est += eta
            bound += np.abs(eta)
        # next step size from this step's F' and dual
        scale = ctl.weights(G1, 1.0)
        H_next = 1
        if last is not None:
            Fp = (F - last["F"]) / H
            dg = DGop(col, s1, form)
            c_pred = c_list[min(max(K - (k + H) - 2, 0), len(c_list) - 1)]
            a = ctl.measure(0.5 * Fp, dg, G1, c_pred)
            H_next = min(ctl.H_from(a), 4 * max(H, 1))
            nF0 = np.linalg.norm(last["F"] / last["scale"])
            if nF0 > 0:
                gam = (np.linalg.norm(F / last["scale"]) / nF0) ** (1.0 / H)
                if gam > 1.0:
                    H_next = min(H_next, 1 + int(math.floor(0.1 / (gam - 1.0))))
        last = {"F": F, "g": g, "c_list": c_list, "dx": x_of(col, s1) - x_of(col, y),
                "scale": scale}
        s = s_new
        k += H
        n_resolved_since_reset += 1
        final_info = info
        if b is not None and k == b:  # restart after the programme change
            n_resolved_since_reset = 0
            last = None
    q = pc.qoi_values(col, s, final_info["s_hi"])
    out = {"method": method, "par": par, "qoi": q, "cost": cost_unit(cnt),
           "cost_reuse": cost_reuse(cnt), "counters": cnt.__dict__, "steps": steps,
           "n_steps": len(steps), "max_H": max(st["H"] for st in steps), "invalid": invalid,
           "onset": onset, "seconds": time.time() - t0,
           "final_ec": s.ec.tolist(), "final_r": s.r.tolist(), "Qout": s.Qout}
    if ctl.goal:
        out["tol"] = dict(zip(QOIS, ctl.tol.tolist()))
        out["est_signed"] = dict(zip(QOIS, est.tolist()))
        out["est_abs"] = dict(zip(QOIS, bound.tolist()))
    return out


# ============================================================================ checks


def check_tangent(P: Params) -> dict:
    col = Column(P)
    cnt = EC()
    s = pc.initial_state(col)
    for m in range(1, 6):
        s, _, _ = pc.run_cycle(col, s, m, cnt)
    s1, recs, _ = pc.run_cycle(col, s, 6, cnt, keep=True)
    x = x_of(col, s)
    rng = np.random.default_rng(11)
    rows = []
    for i in range(6):
        v = rng.standard_normal(x.size)
        v *= np.concatenate([np.full(col.free.size, 1e-2), np.full(col.nip, 1e-4),
                             np.full(col.nip, 1e-4)])
        Mv = tangent(col, recs, v, cnt)
        h = 1e-3
        sp = pc.run_cycle(col, state_of(col, x + h * v, s.t), 6, EC())[0]
        sm = pc.run_cycle(col, state_of(col, x - h * v, s.t), 6, EC())[0]
        fd = (x_of(col, sp) - x_of(col, sm)) / (2 * h)
        rows.append(float(np.linalg.norm(fd - Mv) / np.linalg.norm(fd)))
    # H = 1 envelope step reproduces the resolved cycle
    ctl = Control(col, "IE", 1e-3, None)
    r1 = envelope_step(col, ctl, s, 5, 1, x, None, EC())
    diff = float(np.max(np.abs(x_of(col, r1["s1"]) - x_of(col, s1))) / np.max(np.abs(x_of(col, s1))))
    return {"jvp_rel": rows, "jvp_max": max(rows), "H1_rel": diff}


# ============================================================================ main


def main(out: Path, part: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if part == "checks":
        rec = {name: check_tangent(scenario(name, 120)) for name in ("E1", "E7", "E9")}
        print(json.dumps(rec, indent=1))
        (out / "env_checks.json").write_text(json.dumps(rec, indent=1))
        return
    kind, rest = part.split("_", 1)
    if kind == "res":  # res_<scen>_<K>[_2]
        bits = rest.split("_")
        name, K = bits[0], int(bits[1])
        refine = 2 if len(bits) > 2 else 1
        r = run_res(scenario(name, K), refine)
        tag = f"res{'2' if refine == 2 else ''}_{name}_{K}"
        (out / f"{tag}.json").write_text(json.dumps(r))
        print(tag, {k: r[k] for k in ("cost", "seconds")} if "cost" in r else r)
        return
    # env_<scen>_<K>_<method>_<par> or jump_<scen>_<K>_<method>_<par>
    name, K, method, par = rest.split("_")
    K = int(K)
    P = scenario(name, K)
    ref = json.loads((out / f"res_{name}_{K}.json").read_text())
    if ref.get("infeasible"):
        print("reference infeasible")
        return
    if kind == "env":
        r = run_envelope(P, method, float(par), ref["qoi"])
    else:  # jump: CK or GO (code of proto_cycle.py)
        r = pc.run_jumping(P, "GO" if method == "GO2b" else method, float(par), ref_q=ref["qoi"])
        r["cost_unit"] = r["cost"]
    r["error"] = {q: r["qoi"][q] - ref["qoi"][q] for q in QOIS}
    r["res_cost"] = ref["cost"]
    r["res_cost_reuse"] = ref["cost_reuse"]
    (out / f"{kind}_{name}_{K}_{method}_{par}.json").write_text(json.dumps(r, default=float))
    print(kind, name, K, method, par, "cost", r["cost"], "res", ref["cost"],
          "worst", max(abs(r["error"][q]) / abs(ref["qoi"][q]) for q in QOIS),
          "steps", r.get("n_steps", r.get("n_jumps")), "s %.1f" % r["seconds"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
