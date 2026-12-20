"""The single-phase continuous-Galerkin flow model (Prompts 5–6; spec 01 B, H).

Pore pressure H and temperature T as continuous P1 (or the configured degree) fields in the
problem's mixed space; linearised storage, Darcy flow with μ(T), conduction, advection of
sensible heat (optionally SUPG), the optional reversible and dissipation heat terms, and flow and
heat along fault interfaces with the continuous matrix pressure.

The code of :meth:`SinglePhaseCG.residuals` is the former body of the H and T parts of
``THMProblem._residual_forms``, moved without change (R-10). The helpers it calls
(``porosity``, ``darcy_velocity``, ``_interface_hydraulic_terms``) stay on the problem, where
outputs and diagnostics use them too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from geosimux.coupling.flow_models.base import FlowModel

if TYPE_CHECKING:
    from geosimux.coupling.thm_problem import THMProblem


class SinglePhaseCG(FlowModel):
    """Single saturated, slightly compressible fluid; CG pressure and temperature."""

    name = "single_phase_cg"

    def residuals(self, prob: THMProblem, forms: dict[Any, Any]) -> None:
        import ufl

        kin, c, s = prob.kin, prob.coeff, prob.settings
        wgt = kin.weight
        dx, dxs = prob.dx, prob.dx_src
        dt = prob.dt
        u, un = prob.u_, prob.un_
        p, pn = prob.p_, prob.pn_
        temp, temp_n = prob.T_, prob.Tn_
        alpha = c["alpha"]
        dS: Any = prob._dS_measure if prob.interfaces else None
        dvin = prob.bridge.linearised_dvin(u, p, temp)
        if "H" in prob.fields:
            psi = prob.q_
            mech = alpha * kin.divergence(u - un) + (c["alpha_in"] - alpha) * dvin
            rho_w = s.fluid_density
            if rho_w is None:
                storage = c["storage"] * (p - pn) + mech
                if "T" in prob.fields:
                    storage = storage - c["beta_d"] * (temp - temp_n)
            else:
                # exact fluid term φ₀ Δln ρ_w; grains (α − φ₀)(Δp/K_s − β_s ΔT)
                storage = (
                    c["phi0"] * (rho_w.log_density(p, temp) - rho_w.log_density(pn, temp_n))
                    + c["porosity_pressure_coefficient"] * (p - pn)
                    + mech
                )
                if "T" in prob.fields:
                    storage = storage - c["porosity_temperature_coefficient"] * (temp - temp_n)
            prob._fluid_storage = storage
            vD = prob.darcy_velocity()
            R_p = storage * psi * wgt * dx - dt * ufl.dot(vD, ufl.grad(psi)) * wgt * dx
            for src in prob._sources["H"]:
                R_p -= dt * src * psi * wgt * dxs
            for b in prob._natural:
                if b.kind == "fluid_flux":
                    R_p += dt * b.value * psi * wgt * prob.ds(b.boundary)
                elif b.kind == "leaky":
                    R_p += dt * b.extra["c"] * (p - b.value) * psi * wgt * prob.ds(b.boundary)
            for k, iface in enumerate(prob.interfaces):
                if iface.hydraulics is None:
                    continue
                hy = prob._interface_hydraulic_terms(iface)
                cf = 1.0 / prob.coeff["K_f"]("+")
                stor_f = (hy["am"] - hy["am_n"]) + hy["am"] * cf * (p("+") - pn("+"))
                iface.data["fluid_storage"] = stor_f
                R_p += stor_f * psi("+") * dS(k + 1)
                R_p -= dt * ufl.dot(hy["q"], ufl.dot(hy["P"], ufl.grad(psi)("+"))) * dS(k + 1)
            forms["H"] = R_p
        if "T" in prob.fields:
            th = prob.th_
            phi = prob.porosity()
            rc = c.heat_capacity(phi)
            lam = c.conductivity_tensor(phi)
            vD = prob.darcy_velocity()
            adv = c["rho_f0"] * c["c_f"] * vD
            R_T = rc * (temp - temp_n) * th * wgt * dx
            if "H" in prob.fields:
                R_T += dt * ufl.dot(adv, ufl.grad(temp)) * th * wgt * dx
            R_T += dt * ufl.dot(lam * ufl.grad(temp), ufl.grad(th)) * wgt * dx
            heat_src = 0.0
            for src in prob._sources["T"]:
                R_T -= dt * src * th * wgt * dxs
            if s.dissipation_heating:
                R_T -= dt * prob.bridge.q["dint"] * th * wgt * dx
                heat_src = prob.bridge.q["dint"]
            if s.reversible_coupling:
                dv_e = kin.divergence(u - un) - dvin - c["beta_s"] * (temp - temp_n)
                rev = c["t_ref"] * c["beta_s"] * c["bulk_modulus"] * dv_e
                if "H" in prob.fields:
                    rev = rev - c["t_ref"] * c["beta_d"] * (p - pn)
                R_T += rev * th * wgt * dx
            if s.supg and "H" in prob.fields:
                # element length: the smallest edge (the cell diameter, √3 h on a cube, makes τ
                # three times too diffusive; found in B-35)
                h = ufl.MinCellEdgeLength(prob.msh)
                a = adv / rc
                kap = ufl.tr(lam) / prob.kin.dim / rc
                amag = ufl.sqrt(ufl.dot(a, a) + 1e-300)
                tau = dt / ufl.sqrt(4.0 + (2.0 * amag * dt / h) ** 2 + (4.0 * kap * dt / h**2) ** 2)
                r = (temp - temp_n) + dt * ufl.dot(a, ufl.grad(temp)) - dt * heat_src / rc
                for src in prob._sources["T"]:
                    r = r - dt * src / rc
                # SUPG (Brooks & Hughes 1982): the strong residual enters in the units of the
                # energy equation, (ρc)·r. Spec 01 (H.4) divides it by (ρc), which is
                # dimensionally inconsistent (erratum E5, found in B-35).
                R_T += tau * ufl.dot(a, ufl.grad(th)) * rc * r * wgt * dx
            for k, iface in enumerate(prob.interfaces):
                hyd = iface.hydraulics
                if hyd is None or not hyd.include_heat:
                    continue
                hy = prob._interface_hydraulic_terms(iface)
                rcf = prob.coeff["rho_f0"]("+") * prob.coeff["c_f"]("+")
                gT = ufl.dot(hy["P"], ufl.grad(temp)("+"))
                gth = ufl.dot(hy["P"], ufl.grad(th)("+"))
                lam_f = prob.coeff["lambda_f"]("+")
                R_T += rcf * hy["am"] * (temp("+") - temp_n("+")) * th("+") * dS(k + 1)
                R_T += dt * rcf * ufl.dot(hy["q"], gT) * th("+") * dS(k + 1)
                R_T += dt * lam_f * hy["am"] * ufl.dot(gT, gth) * dS(k + 1)
            for b in prob._natural:
                if b.kind == "heat_flux":
                    R_T += dt * b.value * th * wgt * prob.ds(b.boundary)
                elif b.kind == "convective":
                    R_T += dt * b.extra["h"] * (temp - b.value) * th * wgt * prob.ds(b.boundary)
            forms["T"] = R_T
