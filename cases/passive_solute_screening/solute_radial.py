"""Passive-solute screening on the hydrostatic-rest histories of the cylinder.

A one-dimensional radial reduction of configuration T0 used as a decision tool only: fields depend
on the radius, the axial strain is uniform (generalised plane strain), the axial force balance is
enforced. Displacement quadratic, pressure linear, backward Euler, the production constitutive
classes and the frozen parameters, initial elastic strain as in the package. Not part of the
package; its adequacy against the stored 3D runs is tested before any
transport result is read.

Flow output per step: nodal fluid storage m_i = int psi_i zeta r dr (the storage functional of the
hydraulic residual) and the element fluxes Phi_e of the same weak form, so that
m_i^{n+1} - m_i^n = Phi_{i-1} - Phi_i holds to solver tolerance (nodal conservation).

Transport (``transport``): nodal control volumes with storage (phi0 V_i + m_i), fluxes Phi_e,
implicit upwind advection, diffusion phi D, sub-stepping with linear interpolation of the storage.
The scheme preserves a constant, conserves solute mass and satisfies a discrete maximum principle.

Usage: ``CYL_AMEND=1 python solute_radial.py flow law=L3 base=U hw=4e-4 out=<npz>``
"""

from __future__ import annotations

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "porous_viscoplastic_cylinder"))

import json
import sys
import time
from pathlib import Path

import numpy as np

import cylinder_model as c
import run_cylinder as fem
from geosimux.constitutive.base import ConstitutiveInputs

SPC, HOLD, REST_LEVEL, PREP, CYCLES = 80, 5.0, c.K0 * c.S_LO, 0.9, 10
RESTS = {"U": 3.0, "M": 8.0, "R": 18.0}
GP = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
GW = np.array([5.0, 8.0, 5.0]) / 9.0
CP = (c.ALPHA - c.PHI0) / c.K_S


def mesh(hw: float, grow: float = 1.08, hmax: float = 0.04) -> np.ndarray:
    """Nodes on [0, 1], graded geometrically from the wall (first cell ``hw``)."""
    x, h = [1.0], hw
    while x[-1] - h > hmax:
        x.append(x[-1] - h)
        h = min(h * grow, hmax)
    n_in = max(int(round(x[-1] / hmax)), 1)
    inner = np.linspace(0.0, x[-1], n_in + 1)
    return np.concatenate([inner, np.array(x[-2::-1])])


class Radial:
    def __init__(self, law: str, hw: float):
        self.law = law
        self.r = mesh(hw)
        self.ne = len(self.r) - 1
        self.h = np.diff(self.r)
        rm = 0.5 * (self.r[:-1] + self.r[1:])
        self.rg = rm[:, None] + 0.5 * self.h[:, None] * GP[None, :]  # (ne, 3)
        self.wg = 0.5 * self.h[:, None] * GW[None, :] * self.rg  # weights including r
        xi = GP
        self.N = np.stack([xi * (xi - 1) / 2, 1 - xi**2, xi * (xi + 1) / 2], axis=1)  # (gp, 3)
        dn = np.stack([xi - 0.5, -2 * xi, xi + 0.5], axis=1)
        self.dN = dn[None, :, :] * (2.0 / self.h)[:, None, None]  # (ne, gp, 3)
        self.P = np.stack([(1 - xi) / 2, (1 + xi) / 2], axis=1)  # (gp, 2)
        self.dP = np.array([-1.0, 1.0])[None, :] / self.h[:, None]  # (ne, 2)
        self.nu, self.npn = 2 * self.ne + 1, self.ne + 1
        self.iu = np.stack([2 * np.arange(self.ne), 2 * np.arange(self.ne) + 1, 2 * np.arange(self.ne) + 2], axis=1)
        self.ip = np.stack([np.arange(self.ne), np.arange(self.ne) + 1], axis=1)
        self.ntot = self.nu + self.npn + 1
        self.model = c.make_model(law, c.frozen_a() if law != "L0" else 0.0)
        npt = self.ne * 3
        self.state = {k: np.array(v, copy=True) for k, v in self.model.initial_state(npt).items()}
        s0 = np.array([-c.K0 * c.S_LO, -c.K0 * c.S_LO, -c.S_LO])
        m0 = s0.sum() / 3.0
        self.eps0 = (s0 - m0) / (2.0 * c.G) + m0 / (3.0 * c.K)
        self.x = np.zeros(self.ntot)
        self.xn = self.x.copy()
        self.evin_n = np.zeros((self.ne, 3))
        self.V = np.zeros(self.npn)
        np.add.at(self.V, self.ip, np.einsum("eg,gj->ej", self.wg, self.P))

    # ---- kinematics and constitutive update at the Gauss points
    def fields(self, x: np.ndarray, dt: float):
        u, p, ez = x[: self.nu], x[self.nu : self.nu + self.npn], x[-1]
        ue, pe = u[self.iu], p[self.ip]
        err = np.einsum("egk,ek->eg", self.dN, ue)
        ett = np.einsum("gk,ek->eg", self.N, ue) / self.rg
        pg = np.einsum("gj,ej->eg", self.P, pe)
        dpdr = np.einsum("ej,ej->e", self.dP, pe)
        n = self.ne * 3
        eps = np.zeros((n, 3, 3))
        eps[:, 0, 0] = self.eps0[0] + err.ravel()
        eps[:, 1, 1] = self.eps0[1] + ett.ravel()
        eps[:, 2, 2] = self.eps0[2] + ez
        out = self.model.update(ConstitutiveInputs(eps, np.full(n, c.T_REF), pg.ravel(), dt), self.state)
        sig = np.stack([out.stress[:, i, i] for i in range(3)], axis=1).reshape(self.ne, 3, 3)
        tg = np.stack([np.stack([out.tangent[:, i, i, j, j] for j in range(3)], axis=1) for i in range(3)], axis=1)
        tg = tg.reshape(self.ne, 3, 3, 3)
        if "eps_cr" in out.state:
            ecr = np.asarray(out.state["eps_cr"])
            evin = (ecr[:, 0, 0] + ecr[:, 1, 1] + ecr[:, 2, 2]).reshape(self.ne, 3)
        else:
            evin = np.zeros((self.ne, 3))
        ev = err + ett + ez
        return {"err": err, "ett": ett, "pg": pg, "dpdr": dpdr, "sig": sig, "tg": tg, "evin": evin, "ev": ev, "out": out}

    def zeta(self, f: dict) -> np.ndarray:
        return c.STORAGE * f["pg"] + c.ALPHA * f["ev"] + (c.ALPHA_IN - c.ALPHA) * f["evin"]

    def kappa(self, f: dict) -> np.ndarray:
        phi = c.PHI0 + c.ALPHA * f["ev"] + (c.ALPHA_IN - c.ALPHA) * f["evin"] + CP * f["pg"]
        return c.KAPPA0 * (phi / c.PHI0) ** c.M_K

    def residual(self, x, dt, sa, fn, jac: bool):
        f = self.fields(x, dt)
        w, rg, N, dN, P, dP = self.wg, self.rg, self.N, self.dN, self.P, self.dP
        a = c.ALPHA
        sr, st, sz = f["sig"][:, :, 0] - a * f["pg"], f["sig"][:, :, 1] - a * f["pg"], f["sig"][:, :, 2] - a * f["pg"]
        Nr = N[None, :, :] / rg[:, :, None]  # (ne, gp, 3)
        res = np.zeros(self.ntot)
        np.add.at(res, self.iu, np.einsum("eg,egk->ek", w * sr, dN) + np.einsum("eg,egk->ek", w * st, Nr))
        res[self.nu - 1] += c.K0 * c.S_LO * 1.0
        res[-1] = np.sum(w * sz) + sa * 0.5
        zt = self.zeta(f)
        kap = self.kappa(f)
        kint = np.sum(w * kap, axis=1)  # int kappa r dr per element
        rp = np.einsum("eg,gj->ej", w * (zt - fn["zeta"]), P) + dt * kint[:, None] * f["dpdr"][:, None] * dP
        np.add.at(res, self.nu + self.ip, rp)
        f["zeta"], f["kint"] = zt, kint
        if not jac:
            return res, f, None
        J = np.zeros((self.ntot, self.ntot))
        D = f["tg"]  # (ne, gp, 3, 3): r, t, z
        B = np.stack([dN, Nr], axis=2)  # (ne, gp, 2, 3)
        kuu = np.einsum("eg,egak,egab,egbl->ekl", w, B, D[:, :, :2, :2], B)
        np.add.at(J, (self.iu[:, :, None], self.iu[:, None, :]), kuu)
        kuz = np.einsum("eg,egak,ega->ek", w, B, D[:, :, :2, 2])
        np.add.at(J[:, -1], self.iu, kuz)
        kzu = np.einsum("eg,egb,egbl->el", w, D[:, :, 2, :2], B)
        np.add.at(J[-1, :], self.iu, kzu)
        J[-1, -1] = np.sum(w * D[:, :, 2, 2])
        div = dN + Nr  # (ne, gp, 3)
        kup = -a * np.einsum("eg,egk,gj->ekj", w, div, P)
        np.add.at(J, (self.iu[:, :, None], self.nu + self.ip[:, None, :]), kup)
        np.add.at(J, (self.nu + self.ip[:, :, None], self.iu[:, None, :]), -np.transpose(kup, (0, 2, 1)))
        kzp = -a * np.einsum("eg,gj->ej", w, P)
        np.add.at(J[-1, :], self.nu + self.ip, kzp)
        np.add.at(J[:, -1], self.nu + self.ip, -kzp)
        kpp = c.STORAGE * np.einsum("eg,gj,gm->ejm", w, P, P) + dt * kint[:, None, None] * dP[:, :, None] * dP[:, None, :]
        np.add.at(J, (self.nu + self.ip[:, :, None], self.nu + self.ip[:, None, :]), kpp)
        return res, f, J

    def step(self, dt: float, sa: float, fn: dict) -> dict:
        x = self.x.copy()
        fix = [0, self.nu + self.npn - 1]  # u(0) = 0, p(R) = 0
        for it in range(60):
            res, f, J = self.residual(x, dt, sa, fn, True)
            res[fix] = x[fix]
            J[fix, :] = 0.0
            J[fix, fix] = 1.0
            dx = np.linalg.solve(J, -res)
            x += dx
            if np.max(np.abs(dx[: self.nu])) < 1e-14 and np.max(np.abs(dx[self.nu : -1])) < 1e-15 and abs(dx[-1]) < 1e-14:
                break
        else:
            raise RuntimeError(f"radial Newton did not converge: {np.max(np.abs(dx))}")
        res, f, _ = self.residual(x, dt, sa, fn, False)
        f["newton"], f["res_u"], f["res_p"] = it + 1, float(np.max(np.abs(res[1 : self.nu]))), float(np.max(np.abs(res[self.nu : -2])))
        f["res_z"] = float(abs(res[-1]))
        self.x = x
        self.state = {k: np.array(v, copy=True) for k, v in f["out"].state.items()}
        return f


def run_flow(law: str, base: str, hw: float, spc: int = SPC) -> dict:
    m = Radial(law, hw)
    k_unl = round((2.0 * c.RAMP + HOLD) * spc)
    k0 = k_unl + round(RESTS[base] * spc)
    k_prep = round((c.RAMP + PREP) * spc)
    n = k0 + k_prep + CYCLES * spc
    wave = fem.history_wave(k0 / spc, CYCLES, HOLD, REST_LEVEL, PREP)
    dt = 1.0 / spc
    f0 = m.fields(m.x, 0.0)  # initial state: no time elapsed, no creep
    fn = {"zeta": m.zeta(f0)}
    vol = 0.5
    keep = {k: [] for k in ("t", "sa", "Q", "gamma", "r", "evin", "ez", "uR", "p_axis", "p_max", "p_min", "newton", "s1_max", "q_max")}
    mi, phi_e, zeta_e = [], [], []
    m_prev = np.zeros(m.npn)
    np.add.at(m_prev, m.ip, np.einsum("eg,gj->ej", m.wg * fn["zeta"], m.P))
    cum = 0.0
    stores = {"m0": None, "m": [], "Phi": [], "zeta_e": [], "O": []}
    worst = {"res_u": 0.0, "res_p": 0.0, "res_z": 0.0, "bal": 0.0, "viol": 0}
    t_start = time.perf_counter()
    for i in range(n):
        t = (i + 1) * dt
        sa = float(wave.value(t)) / fem.SIG
        f = m.step(dt, sa, fn)
        zt = f["zeta"]
        m_new = np.zeros(m.npn)
        np.add.at(m_new, m.ip, np.einsum("eg,gj->ej", m.wg * zt, m.P))
        Phi = -dt * f["kint"] * f["dpdr"] / m.h  # element flux functional, outward positive
        dm = m_new - m_prev
        bal = dm[:-1] - (np.concatenate(([0.0], Phi[:-1])) - Phi)  # interior nodal balance
        O = Phi[-1] - dm[-1]  # wall reaction (outflow of the step)
        cum += O
        worst["bal"] = max(worst["bal"], float(np.max(np.abs(bal))))
        for k in ("res_u", "res_p", "res_z"):
            worst[k] = max(worst[k], f[k])
        worst["viol"] += int(f["out"].admissibility_violations)
        st = m.state
        wsum = np.sum(m.wg)
        sig = f["sig"]
        terz = sig + ((c.ALPHA_IN - c.ALPHA) * f["pg"])[:, :, None]
        mean = sig.sum(axis=2) / 3.0
        qv = np.sqrt(1.5 * np.sum((sig - mean[:, :, None]) ** 2, axis=2))
        p_nodes = m.x[m.nu : m.nu + m.npn]
        vals = {"t": t, "sa": sa, "Q": cum / vol,
                "gamma": float(np.sum(m.wg.ravel() * st["gamma"]) / wsum) if "gamma" in st else 0.0,
                "r": float(np.sum(m.wg.ravel() * st["r"]) / wsum) if "r" in st else 0.0,
                "evin": float(np.sum(m.wg * f["evin"]) / wsum), "ez": float(m.x[-1]), "uR": float(m.x[m.nu - 1]),
                "p_axis": float(p_nodes[0]), "p_max": float(p_nodes.max()), "p_min": float(p_nodes.min()),
                "newton": f["newton"], "s1_max": float(terz.max()), "q_max": float(qv.max())}
        for k, v in vals.items():
            keep[k].append(v)
        if i + 1 == k0:
            stores["m0"] = m_new.copy()
        if i + 1 > k0:
            stores["m"].append(m_new.copy())
            stores["Phi"].append(Phi.copy())
            stores["O"].append(O)
            stores["zeta_e"].append(np.sum(m.wg * zt, axis=1) / np.sum(m.wg, axis=1))
        fn = {"zeta": zt}
        m_prev = m_new
    out = {k: np.array(v) for k, v in keep.items()}
    out |= {"r_nodes": m.r, "V": m.V, "k0": k0, "k_prep": k_prep, "spc": spc, "hw": hw,
            "m0": stores["m0"], "m": np.array(stores["m"]), "Phi": np.array(stores["Phi"]), "O": np.array(stores["O"]),
            "zeta_e": np.array(stores["zeta_e"]), "worst": json.dumps(worst), "wall_s": time.perf_counter() - t_start,
            "law": law, "base": base}
    return out


# ------------------------------------------------------------------------------- transport
def transport(fl: dict, dhat: float, bc: str = "B1", nsub: int = 8, mode: str = "full", c_in: float = 0.0) -> dict:
    """Passive solute over the continuation. ``bc``: B1 (c = 0 at the wall) or B2 (advective
    outflow, entering fluid has ``c_in``, no diffusive exchange). ``mode``: full, or diffusion
    (no flow, storage frozen at its value at the start)."""
    r, V = fl["r_nodes"], fl["V"]
    h = np.diff(r)
    rm = 0.5 * (r[:-1] + r[1:])
    nn = len(r)
    M_prev = c.PHI0 * V + fl["m0"]
    cc = np.ones(nn)
    if bc == "B1":
        cc[-1] = 0.0
    M0 = float(np.sum(M_prev * np.ones(nn)))  # inventory at c = 1 before the wall condition is applied
    inv0 = float(np.sum(M_prev * cc))
    rel_wall0 = M0 - inv0  # solute of the wall control volume removed at once by B1
    nst = len(fl["m"])
    dt = 1.0 / fl["spc"]
    released, rel = rel_wall0, []
    cmin, cmax, defect = 1.0, 0.0, 0.0
    for n in range(nst):
        M_new = c.PHI0 * V + fl["m"][n] if mode == "full" else M_prev
        Phi = fl["Phi"][n] if mode == "full" else np.zeros(nn - 1)
        O = fl["O"][n] if mode == "full" else 0.0
        phi_e = c.PHI0 + (fl["zeta_e"][n] if mode == "full" else 0.0)
        for s in range(nsub):
            Ma = M_prev + (M_new - M_prev) * s / nsub
            Mb = M_prev + (M_new - M_prev) * (s + 1) / nsub
            Fp, Fm = np.maximum(Phi, 0.0) / nsub, np.maximum(-Phi, 0.0) / nsub
            d = dt / nsub * dhat * phi_e * rm / h
            A = np.zeros((nn, nn))
            idx = np.arange(nn)
            A[idx, idx] = Mb
            A[idx[:-1], idx[:-1]] += Fp + d
            A[idx[:-1], idx[1:]] += -Fm - d
            A[idx[1:], idx[1:]] += Fm + d
            A[idx[1:], idx[:-1]] += -Fp - d
            b = Ma * cc
            Op, Om = max(O, 0.0) / nsub, max(-O, 0.0) / nsub
            if bc == "B1":
                A[-1, :] = 0.0
                A[-1, -1] = 1.0
                b[-1] = 0.0
            else:
                A[-1, -1] += Op
                b[-1] += Om * c_in
            cn = np.linalg.solve(A, b)
            if bc == "B1":
                out_s = Fp[-1] * cn[-2] - Fm[-1] * cn[-1] + d[-1] * (cn[-2] - cn[-1])
                inv_a, inv_b = float(np.sum(Ma[:-1] * cc[:-1])), float(np.sum(Mb[:-1] * cn[:-1]))
            else:
                out_s = Op * cn[-1] - Om * c_in
                inv_a, inv_b = float(np.sum(Ma * cc)), float(np.sum(Mb * cn))
            defect = max(defect, abs(inv_b - inv_a + out_s))
            released += out_s
            cc = cn
            cmin, cmax = min(cmin, float(cc.min())), max(cmax, float(cc.max()))
        rel.append(released)
        M_prev = M_new
    return {"release": np.array(rel) / M0, "M0": M0, "c_final": cc, "c_min": cmin, "c_max": cmax,
            "defect_over_M0": defect / M0, "wall_cv_release": rel_wall0 / M0}


def main() -> None:
    a = dict(kv.split("=", 1) for kv in sys.argv[2:])
    if sys.argv[1] == "flow":
        res = run_flow(a.get("law", "L3"), a.get("base", "U"), float(a.get("hw", 4e-4)), int(a.get("spc", SPC)))
        np.savez_compressed(a["out"], **res)
        print(a["out"], "steps", len(res["t"]), "newton max", int(res["newton"].max()), "wall s", round(float(res["wall_s"]), 1), res["worst"])


if __name__ == "__main__":
    main()
