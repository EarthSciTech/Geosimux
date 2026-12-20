"""Porous viscoplastic cylinder: 3D driver on the Geosimux solver.

Geometry: quarter cylinder R = H = 1 from three mapped hexahedral blocks (square core and two
ring blocks) through ``structured.hex_block_mesh``; or a column for V0-8. Fields M and H,
monolithic, direct solver. The non-dimensional problem is run in SI by the exact
similarity scaling of ``cylinder_model`` (stress unit 1 GPa, 1 m, 1 s); every stored number is
converted back to non-dimensional form here.

Cases (``python3 run_cylinder.py <case> key=value ...``):
  cyc    load-controlled production problem (lat=K|T, law=L0..L3, n, cycles, spc)
  v06    radial benchmark: top displacement ramp-and-hold, lateral T (n, refine)
  v06b   one load step held to full drainage (lat=K|T, n)
  col    uniaxial-strain column, drained top (law, nz, spc, cycles)
  t6     assembled Jacobian against directional differences of the assembled residual (serial)
  xchg   state exchange: a fresh problem continued from the stored state of another
  hist   Tier 2 history attribution: role=pre|cont|mono; with lat=T0 and
         restlo: the hydrostatic-rest histories U, M, R

Newton convergence is recorded raw (block residual norms per iteration). "Quadratic in the last
two iterations" is evaluated afterwards with this rule, fixed here before any run: with
rho_k = max over blocks of r_k / r_0, the step counts as quadratic if it needed one iteration or
if ln(rho_last)/ln(rho_previous) >= 1.5.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

import cylinder_model as c

SIG = c.SI_STRESS
TOL = 1e-8
OUTDIR = Path("results/porous_viscoplastic_cylinder") / c.SUBDIR


# ------------------------------------------------------------------------------------ meshes
def cylinder_mesh(comm, n: int, radius: float = 1.0, height: float = 1.0, core: float = 0.55):
    """Quarter cylinder: ``n`` cells across the core, ``n`` radially in the ring, ``2n`` in z."""
    from geosimux.geometry.structured import HexBlock, hex_block_mesh

    cc = core * radius

    def core_map(p):
        return np.column_stack([cc * p[:, 0], cc * p[:, 1], height * p[:, 2]])

    def ring(major: int):
        def mapping(p):
            w, s = p[:, 0][:, None], p[:, 1]
            ang = 0.25 * np.pi * s
            if major == 0:
                inner = np.column_stack([np.full_like(s, cc), cc * s])
                outer = radius * np.column_stack([np.cos(ang), np.sin(ang)])
            else:
                inner = np.column_stack([cc * s, np.full_like(s, cc)])
                outer = radius * np.column_stack([np.sin(ang), np.cos(ang)])
            return np.column_stack([(1.0 - w) * inner + w * outer, height * p[:, 2]])

        return HexBlock(mapping, (n, n, 2 * n))

    return hex_block_mesh(comm, [HexBlock(core_map, (n, n, 2 * n)), ring(0), ring(1)])


# ----------------------------------------------------------------------------------- problem
def build(
    msh, law: str, lateral: str, top: object, *, column: bool = False, side: float = 0.2,
    kf: float | None = None, tau_factor: float = 1.0, kappa_factor: float = 1.0,
    patch: tuple[float, float, float] | None = None,
):
    """THMProblem with the frozen parameters. ``top``: a load Waveform, or ("disp", Waveform)."""
    from geosimux.coupling.materials import Region, RockProperties, all_local_cells
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import boundary_facets

    a = c.frozen_a() if law != "L0" else 0.0
    # Tier 1 sensitivity cases: recovery time and mobility
    # multiplied by a factor; every other parameter unchanged.
    model = c.make_model(law, a, tau_r=c.TAU_R * tau_factor, scale=SIG)
    k_f, k_perm = c.K_F, c.K_PERM * kappa_factor
    if kf is not None:
        # exploratory diagnostic only: another fluid bulk modulus, with the
        # mobility again set by the frozen rule R^2/c_v = t_cyc. Not a frozen parameter set.
        k_f = kf
        storage = c.PHI0 / kf + (c.ALPHA - c.PHI0) / c.K_S
        k_perm = (c.ALPHA**2 + storage * c.M_C) / c.M_C * c.MU_F / SIG
    props = RockProperties(
        bulk_modulus=c.K * SIG,
        shear_modulus=c.G * SIG,
        alpha=c.ALPHA,
        alpha_in=c.ALPHA_IN,
        phi0=c.PHI0,
        K_s=c.K_S * SIG,
        k0=k_perm,
        permeability_law="power",
        m_k=c.M_K,
        K_f=k_f * SIG,
        mu_f0=c.MU_F,
        t_ref=c.T_REF,
    )
    region = Region("rock", all_local_cells(msh), model, props)
    prob = THMProblem(
        msh,
        [region],
        THMSettings("three_dimensional", fields=("M", "H"), inactive_temperature=c.T_REF),
    )
    prob.boundary("base", boundary_facets(msh, lambda x: np.abs(x[2]) < TOL))
    prob.boundary("top", boundary_facets(msh, lambda x: np.abs(x[2] - 1.0) < TOL))
    prob.boundary("x0", boundary_facets(msh, lambda x: np.abs(x[0]) < TOL))
    prob.boundary("y0", boundary_facets(msh, lambda x: np.abs(x[1]) < TOL))
    prob.add_dirichlet("M", "base", 0.0, 2)
    prob.add_dirichlet("M", "x0", 0.0, 0)
    prob.add_dirichlet("M", "y0", 0.0, 1)
    if column:
        prob.boundary("x1", boundary_facets(msh, lambda x: np.abs(x[0] - side) < TOL))
        prob.boundary("y1", boundary_facets(msh, lambda x: np.abs(x[1] - side) < TOL))
        prob.add_dirichlet("M", "x1", 0.0, 0)
        prob.add_dirichlet("M", "y1", 0.0, 1)
        prob.add_dirichlet("H", "top", 0.0)
        drained = "top"
    else:
        prob.boundary("wall", boundary_facets(msh, lambda x: np.hypot(x[0], x[1]) > 1.0 - 1e-6))
        if lateral == "K":
            prob.add_dirichlet("M", "wall", 0.0, 0)
            prob.add_dirichlet("M", "wall", 0.0, 1)
        elif lateral == "T0":
            # Stage 2: same K0 initial state as K; the rigid wall is replaced by the
            # traction it carries in that state, K0 sigma_lo (+ back pressure), held constant
            prob.add_normal_load("wall", (c.K0 * c.S_LO + c.P_BACK) * SIG)
        elif lateral == "T":
            prob.add_normal_load("wall", c.S_LO * SIG)
        else:
            raise ValueError(lateral)
        prob.add_dirichlet("H", "wall", c.P_BACK * SIG)
        drained = "wall"
    if isinstance(top, tuple):
        prob.add_dirichlet("M", "top", top[1], 2)
    elif patch is not None:
        # Stage 2: holding load everywhere plus the cyclic increment on a smooth
        # elliptical patch, sigma_lo + (sigma_a(t) - sigma_lo) w(x, y). ``top`` is the waveform of
        # the increment. w = 1 for rho <= f, cos^2 taper to 0 at rho = 1 (f = 0: pure cos^2),
        # rho^2 = (x/a)^2 + (y/b)^2. The waveform is registered with the problem so that it is
        # updated in time like any other load (tools-level use of the problem's own registration).
        import ufl

        a_p, b_p, f_p = patch
        x = ufl.SpatialCoordinate(msh)
        rho = ufl.sqrt((x[0] / a_p) ** 2 + (x[1] / b_p) ** 2)
        s_t = ufl.max_value(0.0, (rho - f_p) / (1.0 - f_p))
        wgt = ufl.conditional(ufl.lt(rho, 1.0), ufl.cos(0.5 * ufl.pi * s_t) ** 2, 0.0)
        prob.add_normal_load("top", (c.S_LO + c.P_BACK) * SIG)
        prob.add_normal_load("top", prob._scalar_value(top) * wgt)
    else:
        prob.add_normal_load("top", top)
    lat0 = c.K0 * c.S_LO if (lateral in ("K", "T0") or column) else c.S_LO
    pb = c.P_BACK  # total stresses and pore pressure raised together (Terzaghi stress unchanged)
    prob.set_initial_state(
        stress=-np.diag([lat0 + pb, lat0 + pb, c.S_LO + pb]) * SIG, pressure=pb * SIG
    )
    prob.p1g = {"law": law, "lateral": lateral, "drained": drained, "column": column,
                "k_perm": k_perm}
    return prob


def load_wave(n_cycles: int, cyclic: bool = True, increment: bool = False, hold: bool = False):
    """Axial load. ``increment``: only sigma_a(t) - sigma_lo (for the patch); ``hold``: sigma_lo."""
    from geosimux.loading.waveforms import PiecewiseLinear

    if hold:
        return PiecewiseLinear((0.0, 1e9), ((c.S_LO + c.P_BACK) * SIG, (c.S_LO + c.P_BACK) * SIG))
    if increment:
        ts, vs = [0.0], [0.0]
        for k in range(n_cycles):
            for x, v in ((c.RAMP, c.S_HI), (c.DUTY, c.S_HI), (c.DUTY + c.RAMP, c.S_LO), (c.T_CYC, c.S_LO)):
                ts.append(k * c.T_CYC + x)
                vs.append((v - c.S_LO) * SIG)
        return PiecewiseLinear(tuple(ts), tuple(vs))

    if not cyclic:
        return PiecewiseLinear((0.0, c.RAMP, 1e9), ((c.S_LO + c.P_BACK) * SIG, (c.S_HI + c.P_BACK) * SIG, (c.S_HI + c.P_BACK) * SIG))
    ts, vs = [0.0], [(c.S_LO + c.P_BACK) * SIG]
    for k in range(n_cycles):
        for x, v in ((c.RAMP, c.S_HI), (c.DUTY, c.S_HI), (c.DUTY + c.RAMP, c.S_LO), (c.T_CYC, c.S_LO)):
            ts.append(k * c.T_CYC + x)
            vs.append((v + c.P_BACK) * SIG)
    return PiecewiseLinear(tuple(ts), tuple(vs))


# ------------------------------------------------------------------------------- observation
class Observer:
    """Integrals, point values and state statistics of the committed state (non-dimensional)."""

    def __init__(self, prob):
        import basix
        import ufl
        from dolfinx import fem
        from mpi4py import MPI

        self.prob, self.comm, self.MPI = prob, prob.msh.comm, MPI
        self.fem = fem
        msh = prob.msh
        parts = ufl.split(prob.w)
        u, p = parts[prob.index["M"]], parts[prob.index["H"]]
        dx, n = prob.dx, ufl.FacetNormal(msh)
        one = fem.Constant(msh, 1.0)
        drained = prob.p1g["drained"]
        cp = (c.ALPHA - c.PHI0) / (c.K_S * SIG)
        phi_el = c.PHI0 + c.ALPHA * ufl.div(u) + cp * p  # exact for L0 only
        mob = (prob.p1g["k_perm"] / c.MU_F) * (phi_el / c.PHI0) ** c.M_K
        self.forms, self.errors = {}, {}
        specs = {
            "vol": lambda: one * dx,
            "p_int": lambda: p * dx,
            "divu_int": lambda: ufl.div(u) * dx,
            "phi_int": lambda: prob.phi_n * dx,
            "szz_int": lambda: prob.bridge.q["sig"][2] * dx,
            "top_area": lambda: one * prob.ds("top"),
            "uz_top": lambda: u[2] * prob.ds("top"),
            "drain_area": lambda: one * prob.ds(drained),
            "un_drain": lambda: ufl.dot(u, n) * prob.ds(drained),
            "darcy_out_rate": lambda: -mob * ufl.dot(ufl.grad(p), n) * prob.ds(drained),
        }
        if not prob.p1g["column"]:
            # non-conservative surface-gradient outflow through three 30-degree wall sectors,
            # measured from the x axis (the long axis of the patch); for comparison with the
            # conservative nodal reactions of ``sector_outflow``
            xs = ufl.SpatialCoordinate(msh)
            t30, t60 = float(np.tan(np.pi / 6.0)), float(np.tan(np.pi / 3.0))
            ind = (ufl.conditional(ufl.lt(xs[1], t30 * xs[0]), 1.0, 0.0),
                   ufl.conditional(ufl.And(ufl.ge(xs[1], t30 * xs[0]), ufl.lt(xs[1], t60 * xs[0])), 1.0, 0.0),
                   ufl.conditional(ufl.ge(xs[1], t60 * xs[0]), 1.0, 0.0))
            for i_s in range(3):
                specs[f"darcy_s{i_s}"] = (
                    lambda i_s=i_s: -mob * ufl.dot(ufl.grad(p), n) * ind[i_s] * prob.ds(drained)
                )
        for key, make in specs.items():
            try:
                self.forms[key] = fem.form(make())
            except KeyError:
                self.forms[key] = None  # this rank holds no facet of that boundary
            except Exception as exc:  # recorded, the run continues with the other outputs
                self.forms[key] = None
                self.errors[key] = repr(exc)
        # quadrature weights of the constitutive points (owned cells), for state integrals
        try:
            _pts, wts = basix.make_quadrature(msh.basix_cell(), prob.qdeg)
            expr = fem.Expression(ufl.JacobianDeterminant(msh), prob.bridge.points)
            rd = prob.bridge.regions[0]
            detj = prob.bridge._eval(expr, rd.cells, 1)[:, 0]
            self.w = np.abs(detj) * np.tile(np.asarray(wts), len(rd.cells))
        except Exception as exc:
            self.w = None
            self.errors["weights"] = repr(exc)
        try:
            xq = prob.bridge.quadrature_coordinates(prob.bridge.regions[0])
            self.rq, self.zq = np.hypot(xq[:, 0], xq[:, 1]), xq[:, 2]
            self.xyq = xq[:, :2]
        except Exception as exc:
            self.rq = self.zq = None
            self.errors["xq"] = repr(exc)
        self.pdofs = self._dofs(prob.subspace("H"), lambda x: np.ones(len(x), dtype=bool))
        self.last_fields = None
        # owned dofs on the axis (pressure) and on the top rim (axial displacement)
        self.axis = self._dofs(prob.subspace("H"), lambda x: np.hypot(x[:, 0], x[:, 1]) < 1e-6)
        if prob.p1g["column"]:
            self.rim = self._dofs(prob.subspace("M", 2), lambda x: np.abs(x[:, 2] - 1.0) < 1e-6)
            self.base = self._dofs(prob.subspace("H"), lambda x: np.abs(x[:, 2]) < 1e-6)
        else:
            self.rim = self._dofs(
                prob.subspace("M", 2),
                lambda x: (np.hypot(x[:, 0], x[:, 1]) > 1.0 - 1e-6) & (np.abs(x[:, 2] - 1.0) < 1e-6),
            )
            self.base = None
            self.centre = self._dofs(
                prob.subspace("M", 2),
                lambda x: (np.hypot(x[:, 0], x[:, 1]) < 1e-6) & (np.abs(x[:, 2] - 1.0) < 1e-6),
            )

    def _dofs(self, sub, where):
        try:
            collapsed, parent = sub.collapse()
            n_owned = collapsed.dofmap.index_map.size_local
            x = collapsed.tabulate_dof_coordinates()[:n_owned]
            parent = np.asarray(parent).reshape(-1)[:n_owned]
            mask = where(x)
            return parent[mask], x[mask]
        except Exception as exc:
            self.errors["dofs"] = repr(exc)
            return None

    def total(self, key: str) -> float | None:
        form = self.forms.get(key)
        local = 0.0 if form is None else float(self.fem.assemble_scalar(form))
        if key in self.errors:
            return None
        return float(self.comm.allreduce(local, op=self.MPI.SUM))

    def _stats(self, values, weights=None):
        """Global min, max and (weighted) sum of a per-rank array."""
        MPI, comm = self.MPI, self.comm
        v = np.asarray(values, dtype=float)
        lo = comm.allreduce(float(v.min()) if v.size else np.inf, op=MPI.MIN)
        hi = comm.allreduce(float(v.max()) if v.size else -np.inf, op=MPI.MAX)
        s = None
        if weights is not None:
            s = comm.allreduce(float(np.dot(v, weights)) if v.size else 0.0, op=MPI.SUM)
        return lo, hi, s

    def _extreme(self, values, r, z, largest: bool = True):
        """Global extreme of a per-rank array with its (r, z) position."""
        v = np.asarray(values, dtype=float)
        if v.size:
            i = int(np.argmax(v) if largest else np.argmin(v))
            local = (float(v[i]), float(r[i]), float(z[i]))
        else:
            local = None
        cands = [x for x in self.comm.allgather(local) if x is not None]
        best = max(cands) if largest else min(cands)
        return {"value": best[0], "r": best[1], "z": best[2]}

    def dump_fields(self, path) -> None:
        """Write the last evaluated quadrature and nodal fields (all ranks) to one npz file."""
        if self.last_fields is None:
            return
        self.last_fields.update(self.extra_fields())
        parts = self.comm.gather(self.last_fields, root=0)
        if self.comm.rank == 0:
            keys = parts[0].keys()
            np.savez_compressed(path, **{k: np.concatenate([p[k] for p in parts]) for k in keys})

    def extra_fields(self) -> dict:
        """Total strain (xx, yy, zz, yz, xz, xy), displacement and porosity at the constitutive
        points (Tier 2 state comparison). Evaluated only for field dumps."""
        import ufl

        prob, out = self.prob, {}
        rd = prob.bridge.regions[0]
        u = ufl.split(prob.w)[prob.index["M"]]
        e = ufl.sym(ufl.grad(u))
        specs = {
            "eps": (lambda: ufl.as_vector([e[0, 0], e[1, 1], e[2, 2], e[1, 2], e[0, 2], e[0, 1]]), 6),
            "u_q": (lambda: ufl.as_vector([u[0], u[1], u[2]]), 3),
            "phi_q": (lambda: prob.phi_n, 1),
        }
        if not hasattr(self, "_extra"):
            self._extra = {}
        for key, (make, size) in specs.items():
            try:
                if key not in self._extra:
                    self._extra[key] = self.fem.Expression(make(), prob.bridge.points)
                out[key] = prob.bridge._eval(self._extra[key], rd.cells, size).copy()
            except Exception as exc:
                self.errors[f"extra_{key}"] = repr(exc)
        return out

    def point_values(self, dofs):
        if dofs is None:
            return None
        v = self.prob.w.x.array[dofs[0]]
        lo, hi, _ = self._stats(v)
        tot = self.comm.allreduce(float(v.sum()), op=self.MPI.SUM)
        cnt = self.comm.allreduce(int(v.size), op=self.MPI.SUM)
        return {"mean": tot / max(cnt, 1), "min": lo, "max": hi, "count": cnt}

    def __call__(self) -> dict:
        prob = self.prob
        out: dict = {}
        g = {k: self.total(k) for k in self.forms}
        vol = g["vol"]
        out["volume"] = vol
        out["p_mean"] = g["p_int"] / vol / SIG
        out["divu_int"] = g["divu_int"]
        out["phi_int"] = g["phi_int"]
        out["szz_mean"] = None if g["szz_int"] is None else g["szz_int"] / vol / SIG
        out["top_area"] = g["top_area"]
        out["uz_top"] = g["uz_top"] / g["top_area"]
        out["drain_area"] = g["drain_area"]
        out["un_drain"] = g["un_drain"] / g["drain_area"]
        out["darcy_out_rate"] = g["darcy_out_rate"]
        if "darcy_s0" in g:
            out["darcy_sector_rate"] = [g[f"darcy_s{i}"] for i in range(3)]
        if getattr(self, "centre", None) is not None:
            out["uz_centre"] = self.point_values(self.centre)["mean"]
        ax = self.point_values(self.axis)
        if ax is not None:
            out["p_axis"] = {k: (v / SIG if k != "count" else v) for k, v in ax.items()}
        out["uz_rim"] = self.point_values(self.rim)
        if self.base is not None:
            pb = self.point_values(self.base)
            out["p_base"] = pb["mean"] / SIG
        # constitutive-point statistics
        try:
            st = prob.bridge.committed_state()["rock"]
            sig = prob.bridge.gather_array("sig")["rock"] / SIG
            pq = prob.bridge.gather_array("p")["rock"][:, 0] / SIG
            mean = sig[:, :3].sum(axis=1) / 3.0
            dev = sig.copy()
            dev[:, :3] -= mean[:, None]
            q = np.sqrt(1.5 * np.sum(dev * dev, axis=1))
            pp = -(mean + (c.ALPHA_IN - c.ALPHA) * pq)
            gfun = np.maximum(pp, 0.0) / (np.maximum(pp, 0.0) + c.SIGMA_C)
            w = self.w
            out["weights_sum"] = None if w is None else self._stats(np.ones_like(pp), w)[2]
            for name, arr in (("pp", pp), ("g", gfun), ("q", q), ("q_plus_beta_pp", q + c.BETA_C0 * gfun * pp)):
                lo, hi, _ = self._stats(arr)
                out[name] = {"min": lo, "max": hi}
            if self.rq is not None and w is not None:
                from geosimux.core.tensors import from_mandel

                # Terzaghi effective stress (tension positive): Biot effective + (1 - alpha) p I
                st_t = from_mandel(sig, 3) + ((c.ALPHA_IN - c.ALPHA) * pq)[:, None, None] * np.eye(3)
                eig = np.linalg.eigvalsh(st_t)
                s1, m_t = eig[:, -1], -pp
                vol_q = self._stats(np.ones_like(pp), w)[2]
                out["tension"] = {
                    "vol_frac_mean_tensile": self._stats((m_t > 0).astype(float), w)[2] / vol_q,
                    "vol_frac_s1_tensile": self._stats((s1 > 0).astype(float), w)[2] / vol_q,
                    "s1_max": self._extreme(s1, self.rq, self.zq),
                    "mean_max": self._extreme(m_t, self.rq, self.zq),
                    "s3_min": self._extreme(eig[:, 0], self.rq, self.zq, largest=False),
                }
                try:
                    rr_ = np.maximum(self.rq, 1e-12)
                    er_ = np.column_stack([self.xyq[:, 0] / rr_, self.xyq[:, 1] / rr_, 0 * rr_])
                    srr = np.einsum("ni,nij,nj->n", er_, st_t, er_)
                    near = self.rq > 0.97
                    low = near & (self.zq < 0.9)
                    out["wall_stress"] = {
                        # Terzaghi radial stress next to the wall (tension positive); the total
                        # radial stress there is this minus the local pore pressure
                        "srr_max": self._extreme(np.where(near, srr, -1e30), self.rq, self.zq),
                        "srr_max_below_0.9": self._extreme(np.where(low, srr, -1e30), self.rq, self.zq),
                        "total_srr_max": self._extreme(np.where(near, srr - pq, -1e30), self.rq, self.zq),
                    }
                except Exception as exc:
                    out["wall_error"] = repr(exc)
                pv = prob.w.x.array[self.pdofs[0]] / SIG
                xp = self.pdofs[1]
                out["p_min"] = self._extreme(pv, np.hypot(xp[:, 0], xp[:, 1]), xp[:, 2], largest=False)
                out["p_max"] = self._extreme(pv, np.hypot(xp[:, 0], xp[:, 1]), xp[:, 2])
                cyl = {}
                try:
                    rr = np.maximum(self.rq, 1e-12)
                    e_r = np.column_stack(
                        [self.xyq[:, 0] / rr, self.xyq[:, 1] / rr, np.zeros_like(rr)]
                    )
                    e_t = np.column_stack([-e_r[:, 1], e_r[:, 0], np.zeros_like(rr)])
                    cyl = {
                        "s_rr": np.einsum("ni,nij,nj->n", e_r, st_t, e_r),
                        "s_tt": np.einsum("ni,nij,nj->n", e_t, st_t, e_t),
                        "s_zz": st_t[:, 2, 2],
                        "s_rz": np.einsum("ni,ni->n", e_r, st_t[:, :, 2]),
                        "s_rt": np.einsum("ni,nij,nj->n", e_r, st_t, e_t),
                    }
                except Exception as exc:
                    out["cyl_error"] = repr(exc)
                self.last_fields = {
                    "x": self.xyq[:, 0], "y": self.xyq[:, 1], "x_nodal": xp[:, 0], "y_nodal": xp[:, 1],
                    "r": self.rq, "z": self.zq, "w": w, "mean_T": m_t, "s1_T": s1, "s3_T": eig[:, 0],
                    "p_q": pq, "q": q, "p_nodal": pv, "r_nodal": np.hypot(xp[:, 0], xp[:, 1]),
                    "z_nodal": xp[:, 2], **cyl,
                    "sT": st_t.reshape(len(pp), 9),
                }
            dint = prob.bridge.gather_array("dint")["rock"][:, 0]
            out["dissipation_min"] = self._stats(dint)[0] / SIG
            for name in ("gamma", "r"):
                if name in st:
                    lo, hi, s = self._stats(st[name], w)
                    out[name] = {"min": lo, "max": hi, "int": s}
                    if self.last_fields is not None:
                        self.last_fields[f"state_{name}"] = np.asarray(st[name]).reshape(-1).copy()
            if "eps_cr" in st:
                ecr = np.asarray(st["eps_cr"])
                tr = ecr[:, 0, 0] + ecr[:, 1, 1] + ecr[:, 2, 2] if ecr.ndim == 3 else ecr[:, :3].sum(axis=1)
                lo, hi, s = self._stats(tr, w)
                out["ev_in"] = {"min": lo, "max": hi, "int": s}
                if self.last_fields is not None:
                    self.last_fields["state_ev_in"] = np.asarray(tr).copy()
                    self.last_fields["eps_cr"] = ecr.reshape(len(tr), -1).copy()
        except Exception as exc:
            out["state_error"] = repr(exc)
        return out


def lumped_local_residual(prob) -> float | None:
    """C3 (serial only): max over free pressure dofs of |R_i| / (S p_ref int psi_i)."""
    import ufl
    from dolfinx import fem

    if prob.msh.comm.size > 1:
        return None
    try:
        tests = ufl.TestFunctions(prob.W)
        vec = fem.assemble_vector(fem.form(tests[prob.index["H"]] * prob.dx))
        idx = prob._dof_index["H"]
        lump = np.asarray(vec.array)[idx]
        res = np.asarray(prob._problem.solver.getFunction()[0].array)[idx]
        bc = np.zeros(len(prob.w.x.array), dtype=bool)
        for d in prob._dirichlet:
            bc[d.bc.dof_indices()[0]] = True
        free = ~bc[idx]
        dt = float(prob.dt.value)
        _ = dt
        return float(np.max(np.abs(res[free]) / (c.STORAGE / SIG * c.S_HI * SIG * lump[free])))
    except Exception as exc:
        return repr(exc)  # type: ignore[return-value]


class SectorOutflow:
    """Conservative outflow of the converged step through three 30-degree sectors of the drained
    wall, from the nodal reactions of the hydraulic residual at the wall's Dirichlet dofs (the
    same quantity whose sum is the balance record's ``dirichlet_out``). A node lying exactly on a
    sector boundary is shared half and half. Evaluated before the step is committed."""

    def __init__(self, prob):
        from mpi4py import MPI

        self.prob, self.MPI = prob, MPI
        sub = prob.subspace("H")
        collapsed, parent = sub.collapse()
        n_owned = collapsed.dofmap.index_map.size_local
        x = collapsed.tabulate_dof_coordinates()[:n_owned]
        parent = np.asarray(parent).reshape(-1)[:n_owned]
        on = np.hypot(x[:, 0], x[:, 1]) > 1.0 - 1e-6
        self.dofs = parent[on]
        th = np.degrees(np.arctan2(x[on, 1], x[on, 0]))
        wts = np.zeros((3, th.size))
        for i, (lo, hi) in enumerate(((0.0, 30.0), (30.0, 60.0), (60.0, 90.0))):
            wts[i] = ((th > lo + 1e-7) & (th < hi - 1e-7)).astype(float)
            wts[i] += 0.5 * (np.abs(th - lo) <= 1e-7) * (lo > 0.0) + 1.0 * (np.abs(th - lo) <= 1e-7) * (lo == 0.0)
            wts[i] += 0.5 * (np.abs(th - hi) <= 1e-7) * (hi < 90.0) + 1.0 * (np.abs(th - hi) <= 1e-7) * (hi == 90.0)
        self.wts = wts

    def __call__(self) -> list[float]:
        from dolfinx import fem
        from dolfinx.la import InsertMode

        vec = fem.assemble_vector(self.prob._residual_form)
        vec.scatter_reverse(InsertMode.add)
        arr = np.asarray(vec.array)[self.dofs]
        comm = self.prob.msh.comm
        return [-float(comm.allreduce(float(np.dot(self.wts[i], arr)), op=self.MPI.SUM)) for i in range(3)]


# -------------------------------------------------------------------------------------- runs
def maxrss_gb(comm) -> float:
    from mpi4py import MPI

    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(comm.allreduce(kb, op=MPI.SUM)) / 1024.0**2


def advance(prob, times, tag: str, meta: dict, hook=None, keep_newton: bool = True) -> dict:
    """Step through ``times`` with fixed steps; one record per accepted step; JSON on rank 0."""
    comm = prob.msh.comm
    obs, records, t_start = None, [], time.perf_counter()
    sect = None
    result = {"tag": tag, "meta": meta, "ranks": comm.size, "records": records, "status": "running"}
    path = OUTDIR / f"{tag}.json"
    # Restart: wall-time checkpoints every CYL_CKPT seconds (default 1800; 0 = off) through the
    # package's own checkpoint and run-control modules; ``ckstep`` adds checkpoints every n steps
    # and ``halt`` stops after a given step (both for the restart test only). A rerun of the same
    # command skips a finished run and resumes an unfinished one from its last checkpoint; the
    # rank count must be unchanged.
    ck_s = float(__import__("os").environ.get("CYL_CKPT", "1800"))
    ck_n, halt = int(meta.get("ckstep") or 0), int(meta.get("halt") or 0)
    rc, k0 = None, 0
    if ck_s > 0 or ck_n > 0:
        from geosimux.io.checkpoint import load_checkpoint, save_checkpoint
        from geosimux.io.run_control import RunControl

        old = None
        if comm.rank == 0 and path.exists():
            try:
                old = json.loads(path.read_text())
            except ValueError:
                old = None
            if old is not None and not (
                old.get("status") == "done" and len(old.get("records", ())) == len(times) - 1
            ):
                old = None
        if comm.bcast(old is not None, root=0):
            if comm.rank == 0:
                print(f"{tag}: already complete, skipped", flush=True)
            return old or {}
        rc = RunControl(comm, OUTDIR, tag, every_s=ck_s)
        info = rc.latest()
        if info is not None:
            base = rc.slot_path(info["slot"])
            load_checkpoint(prob, rc.ck_dir, tag=base.name)
            k0 = int(info["step"])
            if comm.rank == 0:
                saved = json.loads(Path(str(base) + "_records.json").read_text())
                records.extend(saved["records"][:k0])
                if saved.get("observer_errors"):
                    result["observer_errors_before_resume"] = saved["observer_errors"]
                result["resumed"] = [*saved.get("resumed", []), {"step": k0, "t": float(times[k0])}]
                print(f"{tag}: resumed at step {k0}, t={float(times[k0]):.4f}", flush=True)

    def dump():
        if comm.rank == 0:
            OUTDIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, default=str))
            tmp.replace(path)

    for k in range(k0, len(times) - 1):
        t0, t1 = float(times[k]), float(times[k + 1])
        tic = time.perf_counter()
        out = prob.try_step(t0, t1)
        if not out.converged:
            result["status"] = f"FAILED at t={t1}: {out.failure_reason}"
            dump()
            return result
        c3 = lumped_local_residual(prob) if meta.get("c3") else None
        extra = hook(prob, k, t1) if hook is not None else None
        sector = None
        if meta.get("sectors"):
            try:
                if sect is None:
                    sect = SectorOutflow(prob)
                sector = sect()
            except Exception as exc:
                sector = repr(exc)
        prob.commit(t1)
        if obs is None:
            obs = Observer(prob)
            result["observer_errors"] = obs.errors
            n_dof = comm.allreduce(len(prob._dof_index["M"]) + len(prob._dof_index["H"]))
            result["dofs"] = int(n_dof)
        h = prob.history[-1]
        bal = h["balance"]["fluid"]
        rec = {
            "t": t1,
            "dt": t1 - t0,
            "wall": time.perf_counter() - tic,
            "newton": h["newton_iterations"],
            "phi_min": h["phi_min"],
            "phi_max": h["phi_max"],
            "violations": int(out.metrics.admissibility_violations),
            "max_dgamma": float(out.metrics.max_dgamma),
            "balance": {kk: float(v) for kk, v in bal.items()},
            "cum_dirichlet": float(prob.cumulative["fluid"]["dirichlet"]),
            "cum_closure": float(prob.cumulative["fluid"]["closure"]),
            "cum_storage": float(prob.cumulative["fluid"]["storage"]),
            "c3": c3,
            "extra": extra,
        }
        if sector is not None:
            rec["sector_out"] = sector
        if keep_newton:
            rec["residual_history"] = [
                {kk: float(v) for kk, v in it.items()} for it in h["residual_history"]
            ]
        seen = obs()
        clash = set(seen) & set(rec)
        if clash:
            raise RuntimeError(f"observer keys overwrite step record: {sorted(clash)}")
        rec.update(seen)
        records.append(rec)
        if any(abs(t1 - td) < 1e-9 for td in meta.get("dump_times", ())):
            try:
                obs.dump_fields(OUTDIR / f"{tag}_fields_{k + 1:04d}.npz")
            except Exception as exc:
                rec["dump_error"] = repr(exc)
        if comm.rank == 0 and (k % 10 == 0 or k == len(times) - 2):
            print(f"{tag} step {k + 1}/{len(times) - 1} t={t1:.4f} its={rec['newton']} "
                  f"wall={rec['wall']:.2f}s", flush=True)
            dump()
        last = k == len(times) - 2
        if rc is not None and not last and ((ck_n > 0 and (k + 1) % ck_n == 0) or rc.due()):

            def save(base, _result=result):
                save_checkpoint(prob, rc.ck_dir, tag=base.name)
                if comm.rank == 0:
                    Path(str(base) + "_records.json").write_text(json.dumps(_result, default=str))

            rc.commit(save, {"step": k + 1, "t": t1})
        if halt and k + 1 == halt:
            result["status"] = "halted (restart test)"
            dump()
            return result
    result["status"] = "done"
    result["wall_total"] = time.perf_counter() - t_start
    result["maxrss_gb_sum"] = maxrss_gb(comm)
    result["timings"] = {k: float(v) for k, v in prob.timings.items()}
    dump()
    return result


def cycle_times(n_cycles: int, spc: int) -> np.ndarray:
    return np.arange(n_cycles * spc + 1) / spc * c.T_CYC


def case_cyc(a: dict) -> None:
    from mpi4py import MPI

    n, law, lat = int(a.get("n", 3)), a.get("law", "L0"), a.get("lat", "K")
    cycles, spc = int(a.get("cycles", 3)), int(a.get("spc", 40))
    msh = cylinder_mesh(MPI.COMM_WORLD, n)
    kf = float(a["kf"]) if "kf" in a else None
    cont = a.get("cont") == "1"  # continuous load: ramp to the peak load and hold
    from fractions import Fraction

    tau_f, kap_f = float(Fraction(a.get("tau", "1"))), float(Fraction(a.get("kap", "1")))
    hold = a.get("hold") == "1"  # constant holding load (control H)
    patch = tuple(float(v) for v in a["patch"].split(",")) if "patch" in a else None
    if patch is not None and len(patch) == 2:
        patch = (*patch, 0.0)
    wave = load_wave(cycles, cyclic=not cont, increment=patch is not None, hold=hold)
    prob = build(msh, law, lat, wave, kf=kf, tau_factor=tau_f, kappa_factor=kap_f, patch=patch)
    tag = a.get("tag", f"cyc_{lat}_{law}_n{n}_s{spc}")
    dumps = [float(x) for x in a["dump"].split(",")] if "dump" in a else []
    steps = int(a.get("steps", cycles * spc))
    advance(prob, cycle_times(cycles, spc)[: steps + 1], tag,
            {"case": "cyc", "law": law, "lat": lat, "n": n, "spc": spc, "c3": a.get("c3") == "1",
             "kf": kf, "continuous": cont, "tau_factor": tau_f, "kappa_factor": kap_f,
             "ckstep": int(a.get("ckstep", 0)), "halt": int(a.get("halt", 0)),
             "hold": hold, "patch": patch, "sectors": a.get("sectors", "1") == "1",
             "dump_times": dumps, "lu": __import__("os").environ.get("GEOSIMUX_LU_PACKAGE"),
             "petsc_options": __import__("os").environ.get("PETSC_OPTIONS")})


def case_v06(a: dict) -> None:
    from mpi4py import MPI

    from geosimux.loading.waveforms import PiecewiseLinear

    n, refine = int(a.get("n", 6)), int(a.get("refine", 1))
    base = np.concatenate([[0.0], np.linspace(0.005, 0.1, 20), np.linspace(0.125, 1.5, 56)])
    times = np.concatenate([[0.0]] + [
        np.linspace(t0, t1, refine + 1)[1:] for t0, t1 in zip(base[:-1], base[1:], strict=True)
    ])
    wave = PiecewiseLinear((0.0, 0.02, 1e9), (0.0, -0.01, -0.01))
    msh = cylinder_mesh(MPI.COMM_WORLD, n)
    prob = build(msh, "L0", "T", ("disp", wave))
    advance(prob, times, f"v06_n{n}_r{refine}", {"case": "v06", "n": n, "refine": refine})


def case_v06b(a: dict) -> None:
    from mpi4py import MPI

    n, lat = int(a.get("n", 3)), a.get("lat", "K")
    times = np.concatenate([np.linspace(0.0, 1.0, 41), np.linspace(1.1, 8.0, 70)])
    msh = cylinder_mesh(MPI.COMM_WORLD, n)
    prob = build(msh, "L0", lat, load_wave(0, cyclic=False))
    advance(prob, times, f"v06b_{lat}_n{n}", {"case": "v06b", "lat": lat, "n": n})


def case_col(a: dict) -> None:
    from mpi4py import MPI

    from geosimux.geometry.structured import box

    law, nz = a.get("law", "L1"), int(a.get("nz", 40))
    cycles, spc = int(a.get("cycles", 5)), int(a.get("spc", 40))
    msh = box(MPI.COMM_WORLD, (0.2, 0.2, 1.0), (1, 1, nz), cell="hexahedron")
    prob = build(msh, law, "K", load_wave(cycles), column=True)
    advance(prob, cycle_times(cycles, spc), f"col_{law}_nz{nz}_s{spc}",
            {"case": "col", "law": law, "nz": nz, "spc": spc})


def case_t6(a: dict) -> None:
    """Directional central differences of the assembled residual against the assembled Jacobian."""
    from mpi4py import MPI

    law, n, spc = a.get("law", "L3"), int(a.get("n", 3)), int(a.get("spc", 40))
    msh = cylinder_mesh(MPI.COMM_WORLD, n)
    if msh.comm.size != 1:
        raise SystemExit("t6 is a serial check")
    prob = build(msh, law, "K", load_wave(1))
    rng = np.random.default_rng(7)
    probes = {2: "loading ramp", 12: "plateau", 22: "unloading ramp"}  # step index (0-based)

    def hook(prob, k, _t1):
        if k not in probes:
            return None
        snes = prob._problem.solver
        x = prob._problem.x.copy()
        amat = prob._problem.A
        bc = np.zeros(x.getLocalSize(), dtype=bool)
        for d in prob._dirichlet:
            idx = np.asarray(d.bc.dof_indices()[0])
            bc[idx[idx < bc.size]] = True
        d = x.duplicate()
        arr = np.zeros(x.getLocalSize())
        im, ih = prob._dof_index["M"], prob._dof_index["H"]
        arr[im] = rng.uniform(-1.0, 1.0, len(im)) * 1e-4
        arr[ih] = rng.uniform(-1.0, 1.0, len(ih)) * 1e5
        arr[bc] = 0.0
        d.setArray(arr)
        b0, bp, bm, jd = x.duplicate(), x.duplicate(), x.duplicate(), x.duplicate()
        prob._residual_callback(snes, x, b0)
        pmat = getattr(prob._problem, "P_mat", None)
        prob._jacobian_callback(snes, x, amat, amat if pmat is None else pmat)
        amat.mult(d, jd)
        jda = np.asarray(jd.array).copy()
        rows = []
        for eps in (1.0, 1e-1, 1e-2, 1e-3):
            xp, xm = x.copy(), x.copy()
            xp.axpy(eps, d)
            xm.axpy(-eps, d)
            prob._residual_callback(snes, xp, bp)
            prob._residual_callback(snes, xm, bm)
            fd = (np.asarray(bp.array) - np.asarray(bm.array)) / (2.0 * eps)
            row = {"eps": eps}
            for name, idx in (("M", im), ("H", ih)):
                free = idx[~bc[idx]]
                row[name] = float(np.linalg.norm(fd[free] - jda[free]) / np.linalg.norm(jda[free]))
            rows.append(row)
        prob._residual_callback(snes, x, b0)  # restore the converged constitutive state
        return {"state": probes[k], "rows": rows}

    advance(prob, cycle_times(1, spc)[:26], f"t6_{law}_n{n}", {"case": "t6", "law": law, "n": n},
            hook=hook)


def case_xchg(a: dict) -> None:
    """Continue a fresh problem from the stored state of another and compare with the original."""
    from mpi4py import MPI

    law, n = a.get("law", "L3"), int(a.get("n", 3))
    comm = MPI.COMM_WORLD
    times = cycle_times(1, 40)
    msh = cylinder_mesh(comm, n)
    pa = build(msh, law, "K", load_wave(1))
    for k in range(10):
        assert pa.try_step(times[k], times[k + 1]).converged
        pa.commit(times[k + 1])
    stored = {
        "w": pa.w_n.x.array.copy(),
        "phi": pa.phi_n.x.array.copy(),
        "state": {k: np.array(v, copy=True) for k, v in pa.bridge.committed_state()["rock"].items()},
        "block_ref": dict(pa.block_ref),
    }
    pb = build(msh, law, "K", load_wave(1))
    pb.w.x.array[:] = stored["w"]
    pb.w_n.x.array[:] = stored["w"]
    pb.phi_n.x.array[:] = stored["phi"]
    store = pb.bridge.regions[0].store
    for name, val in stored["state"].items():
        store.set_committed(name, val)
    pb.t = times[10]
    pb.block_ref = dict(stored["block_ref"])
    diffs = []
    for k in range(10, 26):
        for pr in (pa, pb):
            assert pr.try_step(times[k], times[k + 1]).converged
            pr.commit(times[k + 1])
        dw = comm.allreduce(float(np.max(np.abs(pa.w.x.array - pb.w.x.array))), op=MPI.MAX)
        sw = comm.allreduce(float(np.max(np.abs(pa.w.x.array))), op=MPI.MAX)
        sa, sb = pa.bridge.committed_state()["rock"], pb.bridge.committed_state()["rock"]
        ds = max(float(np.max(np.abs(sa[m] - sb[m]))) if sa[m].size else 0.0 for m in sa)
        ds = comm.allreduce(ds, op=MPI.MAX)
        diffs.append({"t": float(times[k + 1]), "w_rel": dw / sw, "state_abs": ds,
                      "newton": [pa.history[-1]["newton_iterations"], pb.history[-1]["newton_iterations"]]})
    if comm.rank == 0:
        OUTDIR.mkdir(parents=True, exist_ok=True)
        (OUTDIR / f"xchg_{law}_n{n}.json").write_text(
            json.dumps({"status": "done", "diffs": diffs, "state_names": list(stored["state"])})
        )
        print("xchg done", max(d["w_rel"] for d in diffs), flush=True)


def history_wave(t_cont: float | None, n_cycles: int, hold: float, rest_level: float | None = None,
                 prep: float | None = None):
    """Tier 2: ramp to sigma_hi, hold, ramp to sigma_lo, rest until
    ``t_cont``, then ``n_cycles`` of the standard cycle. ``t_cont`` None: rest for ever.

    ``rest_level`` (hydrostatic-rest histories): the axial traction of the rest instead
    of sigma_lo; the first ramp of the continuation then starts from it. The cycles after it are
    the standard ones between sigma_lo and sigma_hi.

    ``prep``: the continuation starts with a preparatory ramp
    from the rest level to sigma_lo and a dwell of length ``prep`` there; the ``n_cycles``
    standard cycles follow."""
    from geosimux.loading.waveforms import PiecewiseLinear

    lo, hi = (c.S_LO + c.P_BACK) * SIG, (c.S_HI + c.P_BACK) * SIG
    rest = lo if rest_level is None else (rest_level + c.P_BACK) * SIG
    ts, vs = [0.0, c.RAMP, c.RAMP + hold, 2.0 * c.RAMP + hold], [lo, hi, hi, rest]
    if t_cont is None:
        ts.append(1e9)
        vs.append(rest)
        return PiecewiseLinear(tuple(ts), tuple(vs))
    t_cyc0 = t_cont
    if prep is not None:
        ts.extend([t_cont, t_cont + c.RAMP])
        vs.extend([rest, lo])
        t_cyc0 = t_cont + c.RAMP + prep
    for k in range(n_cycles):
        first = rest if (k == 0 and prep is None) else lo
        for x, v in ((0.0, first), (c.RAMP, hi), (c.DUTY, hi), (c.DUTY + c.RAMP, lo)):
            ts.append(t_cyc0 + k * c.T_CYC + x)
            vs.append(v)
    ts.append(t_cyc0 + n_cycles * c.T_CYC)
    vs.append(lo)
    return PiecewiseLinear(tuple(ts), tuple(vs))


def case_hist(a: dict) -> None:
    """Tier 2 history attribution in configuration K.

    Histories U and R are identical up to the end of the short rest (t_U); R rests 3 tau_R longer
    (t_R). ``role=pre`` runs the common history once and stores the full committed state (the
    package's checkpoint format) at the end of the hold (H), at t_U (U) and at t_R (R).
    ``role=cont`` continues from a stored state (``base=U|R``) with the common cyclic
    continuation; ``rfrom`` different from ``base`` replaces the hardening variable r by that of
    the other state (numerical state exchange, not a physically realised history).
    ``role=mono`` runs history and continuation in one piece (check of the stored-state start).

    Hydrostatic-rest histories: ``lat=T0`` selects the traction-controlled
    configuration, ``restlo`` the axial traction of the rest (0.004 = the wall traction) and
    ``restm`` an intermediate state M at t_U + restm, stored between U and R (``base=M``).
    Without these arguments the case is the Tier 2 one, unchanged. ``prep``: the
    continuation starts with a preparatory ramp to sigma_lo and a dwell of that length.
    """
    import os

    from mpi4py import MPI

    from geosimux.io.checkpoint import load_checkpoint, save_checkpoint

    comm = MPI.COMM_WORLD
    law, n, spc = a.get("law", "L3"), int(a.get("n", 3)), int(a.get("spc", 80))
    role, cycles = a.get("role", "pre"), int(a.get("cycles", 10))
    hold = float(a.get("hold", 5.0 * c.T_CYC))
    rest_u = float(a.get("restu", 3.0 * c.T_CYC))  # t_eq = 3 hydraulic times (R^2/c_v = t_cyc)
    rest_r = float(a.get("restr", 3.0 * c.TAU_R))  # additional rest of history R
    pre = a.get("pre", f"t2_{law}_n{n}")  # name of the stored states
    lat = a.get("lat", "K")
    rest_lo = float(a["restlo"]) if "restlo" in a else None
    rest_m = float(a["restm"]) if "restm" in a else None
    k_h = round((c.RAMP + hold) * spc)
    k_u = round((2.0 * c.RAMP + hold + rest_u) * spc)
    k_r = k_u + round(rest_r * spc)
    k_m = None if rest_m is None else k_u + round(rest_m * spc)
    if k_m is not None and not k_u < k_m < k_r:
        raise ValueError("restm must lie inside the additional rest")
    k_of = {"U": k_u, "R": k_r} | ({} if k_m is None else {"M": k_m})
    prep = float(a["prep"]) if "prep" in a else None
    k_prep = 0 if prep is None else round((c.RAMP + prep) * spc)
    n_cont = k_prep + cycles * spc  # steps of a continuation
    grid = np.arange(k_r + n_cont + 1) / spc
    sdir = OUTDIR / "t2_states"
    msh = cylinder_mesh(comm, n)
    meta = {"case": "hist", "role": role, "law": law, "lat": lat, "n": n, "spc": spc,
            "hold": hold, "rest_u": rest_u, "rest_r": rest_r, "k_h": k_h, "k_u": k_u, "k_r": k_r,
            "t_h": float(grid[k_h]), "t_u": float(grid[k_u]), "t_r": float(grid[k_r]),
            "rest_level": rest_lo, "rest_m": rest_m, "k_m": k_m, "prep": prep, "k_prep": k_prep,
            "cycles": cycles,
            "t_m": None if k_m is None else float(grid[k_m]),
            "ckstep": int(a.get("ckstep", 0)), "halt": int(a.get("halt", 0)), "sectors": False,
            "lu": os.environ.get("GEOSIMUX_LU_PACKAGE"), "petsc_options": os.environ.get("PETSC_OPTIONS")}

    def marker(name: str) -> Path:
        return sdir / f"{pre}_{name}.json"

    def have(name: str) -> bool:
        return bool(comm.bcast(marker(name).exists() if comm.rank == 0 else None, root=0))

    if role == "pre":
        prob = build(msh, law, lat, history_wave(None, 0, hold, rest_lo))
        if k_m is None:
            segs = (("H", 0, k_h), ("U", k_h, k_u), ("R", k_u, k_r))
        else:
            segs = (("H", 0, k_h), ("U", k_h, k_u), ("M", k_u, k_m), ("R", k_m, k_r))
        k_unl = round((2.0 * c.RAMP + hold) * spc)  # end of the unloading ramp
        for i_s, (name, k0, k1) in enumerate(segs):
            if have(name):
                if i_s == len(segs) - 1 or not have(segs[i_s + 1][0]):
                    load_checkpoint(prob, sdir, tag=f"{pre}_{name}")
                continue
            dumps = [float(grid[k1 - 1]), float(grid[k1])]
            if rest_lo is not None and k0 < k_unl < k1 - 1:
                dumps.append(float(grid[k_unl]))
            res = advance(prob, grid[k0 : k1 + 1], f"{pre}_pre{name}", {**meta, "segment": name, "dump_times": dumps})
            # a skipped (already complete) run returns its record on rank 0 only
            if comm.bcast(res.get("status") if comm.rank == 0 else None, root=0) != "done":
                return
            if abs(prob.t - float(grid[k1])) > 1e-9:
                raise RuntimeError(f"{pre}: record of segment {name} complete but its state is not stored; "
                                   "move the record away and rerun")
            save_checkpoint(prob, sdir, tag=f"{pre}_{name}")
            if comm.rank == 0:
                marker(name).write_text(json.dumps({"t": prob.t, "step": k1, "ranks": comm.size}))
        return

    if role == "mono":
        base = a.get("base", "U")
        k0 = k_of[base]
        prob = build(msh, law, lat, history_wave(float(grid[k0]), cycles, hold, rest_lo, prep))
        advance(prob, grid[: k0 + n_cont + 1], a.get("tag", f"{pre}_mono{base}"), {**meta, "base": base})
        return

    base, rfrom = a.get("base", "U"), a.get("rfrom", a.get("base", "U"))
    k0 = k_of[base]
    tag = a.get("tag", f"{pre}_{base}{rfrom}")
    wave = history_wave(float(grid[k0]), cycles, hold, rest_lo, prep)
    prob = build(msh, law, lat, wave)
    load_checkpoint(prob, sdir, tag=f"{pre}_{base}")
    exchanged = None
    if rfrom != base:
        other = build(msh, law, lat, wave)
        load_checkpoint(other, sdir, tag=f"{pre}_{rfrom}")
        r_new = np.array(other.bridge.regions[0].store.committed_view()["r"], copy=True)
        r_old = np.array(prob.bridge.regions[0].store.committed_view()["r"], copy=True)
        prob.bridge.regions[0].store.set_committed("r", r_new)
        num = comm.allreduce(float(np.sum((r_new - r_old) ** 2)), op=MPI.SUM)
        den = comm.allreduce(float(np.sum(r_old**2)), op=MPI.SUM)
        exchanged = {"field": "r", "from": rfrom, "rel_l2_change_unweighted": float(np.sqrt(num / max(den, 1e-300)))}
        del other
    t0 = float(grid[k0])
    dumps = [float(grid[k0 + 1])] + [t0 + x for x in (0.3, 0.5, 0.6, 1.0, 5.0, 10.0) if x <= cycles + 1e-9]
    if prep is not None:  # end of the preparatory ramp and dwell, then peaks and ends of the cycles
        tp = c.RAMP + prep
        dumps = [float(grid[k0 + 1]), t0 + c.RAMP, t0 + tp]
        dumps += [t0 + tp + k + x for k in range(cycles) for x in (c.RAMP, c.DUTY, c.DUTY + c.RAMP, 1.0)]
    advance(prob, grid[k0 : k0 + n_cont + 1], tag,
            {**meta, "base": base, "rfrom": rfrom, "t_start": t0, "exchanged": exchanged, "dump_times": dumps})


def main() -> None:
    args = dict(kv.split("=", 1) for kv in sys.argv[2:])
    {"cyc": case_cyc, "v06": case_v06, "v06b": case_v06b, "col": case_col, "t6": case_t6,
     "xchg": case_xchg, "hist": case_hist}[sys.argv[1]](args)


if __name__ == "__main__":
    main()
