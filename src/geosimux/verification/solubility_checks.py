"""Verification of the brine, solubility and flash models (MP-A3 … MP-A7, MP-A9).

The criteria are those, fixed before the models were implemented. Each check
returns a JSON-serialisable dictionary with its measured values, tolerances and a pass flag;
characterisation-only items carry no flag. Run all with::

    python -m geosimux.verification.solubility_checks [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from geosimux.fluids import brine, equilibrium, flash, mixture
from geosimux.fluids.catalogue import gas_phase, liquid_water
from geosimux.fluids.constants import GAS_CONSTANT, MOLAR_MASS
from geosimux.fluids.equilibrium import (
    R_BAR,
    ChababH2,
    SpycherPruessCO2,
    co2_saturation_pressure,
    log10_k0,
    rk_fugacity_coefficients,
    rk_volume,
)
from geosimux.fluids.properties import PropertyModel, central_difference

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tests" / "data"


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _stats(rel: np.ndarray) -> dict[str, float]:
    a = np.abs(rel)
    return {"n": int(a.size), "mean_abs": float(a.mean()), "max_abs": float(a.max())}


# ----------------------------------------------------------------------------- MP-A3 brine
def mp_a3() -> dict[str, Any]:
    """Brine: S = 0 identity; BW pure-water polynomial vs IAPWS-95 (reported); salinity trends."""
    out: dict[str, Any] = {}
    water = liquid_water()
    rows = _rows(DATA / "nist_webbook" / "H2O.csv")
    t = np.array([float(r["T_K"]) for r in rows])
    p = np.array([float(r["p_MPa"]) for r in rows]) * 1e6
    keep = water.density.valid_range.inside(p, t) & water.density.cell_valid(p, t)  # type: ignore[attr-defined]
    p, t = p[keep], t[keep]
    d0, v0 = brine.BrineDensity(0.0), brine.BrineViscosity(0.0)
    vr = v0.valid_range.inside(p, t)
    id_rho = np.max(np.abs(d0.evaluate(p, t).value - water.density.evaluate(p, t).value))
    id_mu = np.max(
        np.abs(v0.evaluate(p[vr], t[vr]).value - water.viscosity.evaluate(p[vr], t[vr]).value)
    )
    out["identity_S0"] = {
        "states": int(p.size),
        "max_abs_density_difference": float(id_rho),
        "max_abs_viscosity_difference": float(id_mu),
        "passed": bool(id_rho == 0.0 and id_mu == 0.0),
    }
    rho_bw = 1000.0 * brine.bw_water_density(p * 1e-6, t - 273.15)
    rel = rho_bw / water.density.evaluate(p, t).value - 1.0
    out["bw_eq27a_vs_iapws95"] = {**_stats(rel), "note": "characterisation, no criterion"}
    # salinity trends at a reference state (reported) and monotonicity (checked)
    pm, tm = np.meshgrid(np.linspace(1e6, 6e7, 12), np.linspace(285.0, 420.0, 10))
    pg, tg = pm.ravel(), tm.ravel()
    ms = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    rho = np.array([brine.BrineDensity(m).evaluate(pg, tg).value for m in ms])
    tv = tg <= brine.T_MAX_VISCOSITY
    mu = np.array([brine.BrineViscosity(m).evaluate(pg[tv], tg[tv]).value for m in ms])
    out["monotone_in_salinity"] = {
        "density_increasing": bool(np.all(np.diff(rho, axis=0) > 0.0)),
        "viscosity_increasing": bool(np.all(np.diff(mu, axis=0) > 0.0)),
    }
    out["monotone_in_salinity"]["passed"] = all(out["monotone_in_salinity"].values())
    pr, tr = np.array([1.0e7]), np.array([323.15])
    out["reference_state_10MPa_50C"] = {
        f"m={m:g}": {
            "S": brine.molality_to_mass_fraction(m),
            "density_kg_m3": float(brine.BrineDensity(m).evaluate(pr, tr).value[0]),
            "viscosity_Pa_s": float(brine.BrineViscosity(m).evaluate(pr, tr).value[0]),
        }
        for m in ms
    }
    out["passed"] = bool(out["identity_S0"]["passed"] and out["monotone_in_salinity"]["passed"])
    return out


# ----------------------------------------------------------------------------- MP-A4 CO2
def _table2() -> dict[str, Any]:
    return json.loads((DATA / "spycher2003" / "table1_table2.json").read_text(encoding="utf-8"))


def _near_saturation(p_bar: np.ndarray, t_k: np.ndarray, band_bar: float) -> np.ndarray:
    sub = t_k < equilibrium.T_CRIT_CO2
    psat = np.where(sub, co2_saturation_pressure(np.minimum(t_k, equilibrium.T_CRIT_CO2)), 0.0)
    return sub & (np.abs(p_bar - psat / 1e5) <= band_bar)


def _reference_z(p_pa: np.ndarray, t_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rho = gas_phase("CO2").density
    ok = rho.valid_range.inside(p_pa, t_k) & rho.cell_valid(p_pa, t_k)  # type: ignore[attr-defined]
    z = np.full(p_pa.shape, np.nan)
    z[ok] = (
        p_pa[ok]
        * MOLAR_MASS["CO2"]
        / (rho.evaluate(p_pa[ok], t_k[ok]).value * GAS_CONSTANT * t_k[ok])
    )
    return z, ok


def mp_a4() -> dict[str, Any]:
    out: dict[str, Any] = {}
    ref = _table2()
    # (a) log K0 polynomials vs the Table 2 values
    dev = []
    for species, key in (("h2o", "H2O"), ("co2_g", "CO2_g"), ("co2_l", "CO2_l")):
        for tc, val in ref["table2_logK0"][key].items():
            if val is not None:
                dev.append(float(log10_k0(species, float(tc) + 273.15)) - val)
    dev_a = np.array(dev)
    out["a_logK0"] = {
        "n": int(dev_a.size),
        "max_abs": float(np.abs(dev_a).max()),
        "tolerance": 0.01,
    }
    out["a_logK0"]["passed"] = out["a_logK0"]["max_abs"] <= 0.01
    # (b) a_CO2 vs Table 1
    rel_b = [
        float(equilibrium.a_co2(float(tc) + 273.15)) / v - 1.0
        for tc, v in ref["table1_a_co2"].items()
    ]
    out["b_a_co2"] = {"max_rel": float(np.max(np.abs(rel_b))), "tolerance": 0.01}
    out["b_a_co2"]["passed"] = out["b_a_co2"]["max_rel"] <= 0.01
    # (c) RK compressibility factor vs Span–Wagner
    tg, pg = np.meshgrid(np.arange(283.0, 380.1, 2.5), np.linspace(1.0, 600.0, 240), indexing="ij")
    tg, pg = tg.ravel(), pg.ravel()
    z_ref, ok = _reference_z(pg * 1e5, tg)
    ok &= ~_near_saturation(pg, tg, 5.0)
    z_rk = pg * rk_volume(pg, tg) / (R_BAR * tg)
    rel_c = z_rk[ok] / z_ref[ok] - 1.0
    out["c_rk_z"] = {
        **_stats(rel_c),
        "fraction_within_5pct": float(np.mean(np.abs(rel_c) <= 0.05)),
        "tolerance_mean": 0.015,
        "tolerance_fraction": 0.95,
    }
    out["c_rk_z"]["passed"] = bool(
        out["c_rk_z"]["mean_abs"] <= 0.015 and out["c_rk_z"]["fraction_within_5pct"] >= 0.95
    )
    # (d) RK fugacity coefficient vs Span–Wagner, ln Φ = ∫ (Z − 1) d ln p
    rel_d = []
    for t0 in np.arange(310.0, 380.1, 10.0):
        lnp = np.linspace(np.log(1.0e5), np.log(6.0e7), 4001)
        pp = np.clip(np.exp(lnp), 1.0e5, 6.0e7)
        z, okz = _reference_z(pp, np.full_like(pp, t0))
        if not okz.all():
            raise RuntimeError(f"CO2 table has excluded cells on the {t0} K isotherm")
        # 0 … 1 bar: Z − 1 linear in p, so ∫₀^p₁ (Z − 1)/p dp = Z(p₁) − 1
        f = z - 1.0
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(lnp))])
        lnphi_ref = f[0] + cum
        sel = np.searchsorted(pp, np.linspace(1.0e5, 6.0e7, 120)[1:-1])
        pb = pp[sel] / 1e5
        v = rk_volume(pb, np.full_like(pb, t0))
        _, lnphi_rk = rk_fugacity_coefficients(pb, np.full_like(pb, t0), v)
        rel_d.extend((np.exp(lnphi_rk - lnphi_ref[sel]) - 1.0).tolist())
    rd = np.array(rel_d)
    out["d_rk_phi"] = {**_stats(rd), "tolerance_mean": 0.01, "tolerance_max": 0.025}
    out["d_rk_phi"]["passed"] = bool(
        out["d_rk_phi"]["mean_abs"] <= 0.01 and out["d_rk_phi"]["max_abs"] <= 0.025
    )
    # (e) Appendix A experimental mutual solubilities
    rows = _rows(DATA / "spycher2003" / "appendixA.csv")
    tc = np.array([float(r["T_C"]) for r in rows])
    pb = np.array([float(r["P_bar"]) for r in rows])
    y_d = np.array([float(r["y_H2O_permil"]) / 1e3 if r["y_H2O_permil"] else np.nan for r in rows])
    x_d = np.array(
        [float(r["x_CO2_percent"]) / 1e2 if r["x_CO2_percent"] else np.nan for r in rows]
    )
    tk = tc + 273.15
    use = (tc >= 12.0) & (tc <= 100.0) & (pb <= 600.0) & ~_near_saturation(pb, tk, 3.0)
    st = SpycherPruessCO2(0.0).state(pb[use] * 1e5, tk[use])
    xm, ym = np.asarray(st.x_gas), np.asarray(st.y_water)
    xd, yd = x_d[use], y_d[use]
    hx, hy = ~np.isnan(xd), ~np.isnan(yd)
    out["e_appendixA"] = {
        "rows": len(rows),
        "x_CO2": {**_stats(xm[hx] / xd[hx] - 1.0), "tolerance_mean": 0.03},
        "y_H2O": {**_stats(ym[hy] / yd[hy] - 1.0), "tolerance_mean": 0.08},
        "excluded_near_saturation_or_range": int(np.count_nonzero(~use)),
    }
    out["e_appendixA"]["passed"] = bool(
        out["e_appendixA"]["x_CO2"]["mean_abs"] <= 0.03
        and out["e_appendixA"]["y_H2O"]["mean_abs"] <= 0.08
    )
    # (f) brines: m = 0 identity and monotone salting-out
    tg, pg = np.meshgrid(np.linspace(286.0, 373.0, 12), np.linspace(2.0, 600.0, 40), indexing="ij")
    tg, pg = tg.ravel(), pg.ravel()
    y0, x0, _, _ = SpycherPruessCO2(0.0).pure_water(pg, tg)
    s0 = SpycherPruessCO2(0.0).state(pg * 1e5, tg)
    ident = max(
        float(np.max(np.abs(np.asarray(s0.x_gas) / x0 - 1.0))),
        float(np.max(np.abs(np.asarray(s0.y_water) / y0 - 1.0))),
    )
    xs = np.array(
        [SpycherPruessCO2(m).state(pg * 1e5, tg).x_gas for m in np.arange(0.0, 6.01, 0.5)]
    )
    out["f_brine"] = {
        "max_rel_identity_m0": ident,
        "tolerance": 1e-13,
        "salting_out_monotone": bool(np.all(np.diff(xs, axis=0) < 0.0)),
    }
    out["f_brine"]["passed"] = bool(ident <= 1e-13 and out["f_brine"]["salting_out_monotone"])
    out["passed"] = all(
        out[k]["passed"]
        for k in ("a_logK0", "b_a_co2", "c_rk_z", "d_rk_phi", "e_appendixA", "f_brine")
    )
    return out


# ----------------------------------------------------------------------------- MP-A5 H2
def _chabab_table8() -> tuple[np.ndarray, ...]:
    rows = _rows(DATA / "chabab2020" / "table8_xH2.csv")
    a = np.array(
        [
            [float(r["m_NaCl"]), float(r["T_K"]), float(r["P_bar"]), float(r["x_H2_saltfree"])]
            for r in rows
            if r["x_H2_saltfree"]
        ]
    )
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def _chabab_rel(m: np.ndarray, t: np.ndarray, p: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for mi in np.unique(m):
        s = m == mi
        out[s] = ChababH2(float(mi)).x_saltfree(p[s], t[s]) / x[s] - 1.0
    return out


def mp_a5() -> dict[str, Any]:
    out: dict[str, Any] = {}
    m, t, p, x = _chabab_table8()
    rel = _chabab_rel(m, t, p, x)
    sel_a = (m == 0) & (t >= 298.15) & (t <= 373.15) & (p >= 5) & (p <= 200)
    out["a_pure_water"] = {**_stats(rel[sel_a]), "tolerance_mean": 0.02, "tolerance_max": 0.05}
    out["a_pure_water"]["passed"] = bool(
        out["a_pure_water"]["mean_abs"] <= 0.02 and out["a_pure_water"]["max_abs"] <= 0.05
    )
    sel_b = (m > 0) & (t >= 323.15) & (t <= 373.15) & (p >= 10) & (p <= 200)
    out["b_brine"] = {**_stats(rel[sel_b]), "tolerance_mean": 0.03, "tolerance_max": 0.06}
    out["b_brine"]["by_molality"] = {
        f"m={mi:g}": _stats(rel[sel_b & (m == mi)]) for mi in (1, 3, 5)
    }
    out["b_brine"]["passed"] = bool(
        out["b_brine"]["mean_abs"] <= 0.03 and out["b_brine"]["max_abs"] <= 0.06
    )
    sel_c = (m > 0) & (t == 298.15) & (p >= 10) & (p <= 200)
    out["c_brine_298K"] = {
        **_stats(rel[sel_c]),
        "extend_brine_range_to_298K_if_max_le": 0.06,
        "extend": bool(np.abs(rel[sel_c]).max() <= 0.06),
    }
    sel_o = (t > 373.15) & (p >= 10) & (p <= 200)
    out["out_of_range_398_423K"] = _stats(rel[sel_o])
    # characterisation added after (a) failed, not acceptance criteria:
    sel_a10 = (m == 0) & (t >= 298.15) & (t <= 373.15) & (p >= 10) & (p <= 200)
    out["a_supplement_10_200bar"] = _stats(rel[sel_a10])
    rows4 = _rows(DATA / "chabab2020" / "table4_measured.csv")
    a4 = np.array(
        [[float(r[k]) for k in ("m_NaCl", "T_K", "P_bar", "x_H2_saltfree")] for r in rows4]
    )
    r4 = _chabab_rel(a4[:, 0], a4[:, 1], a4[:, 2], a4[:, 3])
    out["supplement_vs_measured_table4"] = {
        "pure_water": _stats(r4[a4[:, 0] == 0]),
        "brine": _stats(r4[a4[:, 0] > 0]),
        "source_reports_AAD": {"pure_water": 0.005, "brine": 0.02},
        "note": "the source's AADs are against its full fitting data set (IUPAC + Table 4)",
    }
    # (d) water content of the H2-rich phase vs Table 6
    rows = _rows(DATA / "chabab2020" / "table6_yH2O.csv")
    pts = [
        (float(r["P_bar"]), float(k[1:]), float(v))
        for r in rows
        for k, v in r.items()
        if k.startswith("T") and v
    ]
    a = np.array(pts)
    pb, tk, y = a[:, 0], a[:, 1], a[:, 2]
    ym = np.asarray(ChababH2(0.0).state(pb * 1e5, tk).y_water)
    r6 = ym / y - 1.0
    fit = (tk <= 373.15) & (pb >= 10) & (pb <= 200)
    out["d_water_content"] = {**_stats(r6[fit]), "tolerance_max": 0.03}
    out["d_water_content"]["passed"] = out["d_water_content"]["max_abs"] <= 0.03
    out["d_water_content"]["2_to_9_bar"] = _stats(r6[(tk <= 373.15) & (pb < 10)])
    out["d_water_content"]["out_of_sample_398_423K"] = _stats(r6[(tk > 373.15) & (pb >= 10)])
    out["passed"] = all(out[k]["passed"] for k in ("a_pure_water", "b_brine", "d_water_content"))
    return out


# ----------------------------------------------------------------------------- MP-A6 derivatives
def _deriv_check(model: PropertyModel, p: np.ndarray, t: np.ndarray) -> dict[str, float]:
    an = model.evaluate(p, t)
    fd_p, fd_t = central_difference(model, p, t)
    scale_p = np.abs(an.value) / p
    scale_t = np.abs(an.value) / t
    ep = np.max(np.abs(an.dp - fd_p) / np.maximum(np.abs(an.dp), 1e-3 * scale_p))
    et = np.max(np.abs(an.dT - fd_t) / np.maximum(np.abs(an.dT), 1e-3 * scale_t))
    return {"max_rel_dp": float(ep), "max_rel_dT": float(et)}


def mp_a6(seed: int = 7) -> dict[str, Any]:
    """Complex-step derivatives of the new models vs central differences (≤ 1e-6 relative).

    The relative error uses max(|analytic|, 1e-3 |f|/x) as the scale, so derivatives that vanish
    are compared on the scale of the property itself.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    n = 400
    cases: dict[str, tuple[PropertyModel, tuple[float, float], tuple[float, float]]] = {}
    for mol in (0.0, 2.0):
        xl, xg = SpycherPruessCO2(mol).properties()
        # CO2: away from the K0(l) switch (31 °C) and the RK phase change below it
        cases[f"CO2 X_l m={mol:g}"] = (xl, (2e6, 6e7), (306.0, 373.0))
        cases[f"CO2 X_g^w m={mol:g}"] = (xg, (2e6, 6e7), (306.0, 373.0))
        hl, hg = ChababH2(mol).properties()
        rh = ChababH2(mol).valid_range
        pr_h = (float(rh.p_min or 0.0), float(rh.p_max or 0.0))
        tr_h = (float(rh.t_min or 0.0), float(rh.t_max or 0.0))
        cases[f"H2 X_l m={mol:g}"] = (hl, pr_h, tr_h)
        cases[f"H2 X_g^w m={mol:g}"] = (hg, pr_h, tr_h)
        cases[f"brine density m={mol:g}"] = (brine.BrineDensity(mol), (1e6, 6e7), (285.0, 420.0))
        cases[f"brine viscosity m={mol:g}"] = (
            brine.BrineViscosity(mol),
            (1e6, 6e7),
            (285.0, 420.0),
        )
    worst = 0.0
    for name, (model, (p0, p1), (t0, t1)) in cases.items():
        p = np.exp(rng.uniform(np.log(p0 * 1.01), np.log(p1 * 0.99), n))
        t = rng.uniform(t0 + 0.5, t1 - 0.5, n)
        r = _deriv_check(model, p, t)
        out[name] = r
        worst = max(worst, r["max_rel_dp"], r["max_rel_dT"])
    out["worst"] = worst
    out["tolerance"] = 1e-6
    out["passed"] = bool(worst <= 1e-6)
    return out


# ----------------------------------------------------------------------------- MP-A7 bookkeeping
def mp_a7(seed: int = 11, n: int = 10_000) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for system, cls, (p0, p1), (t0, t1), mmax in (
        ("CO2", SpycherPruessCO2, (1e5, 6e7), (285.15, 373.15), 6.0),
        ("H2", ChababH2, (1e6, 2e7), (323.15, 373.15), 5.0),
    ):
        ms = rng.uniform(0.0, mmax, 8)
        res: dict[str, float] = {"balance": 0.0, "sum_x": 0.0, "salt_ratio": 0.0, "threshold": 0.0}
        s_ok = True
        k = n // ms.size
        for mi in ms:
            model = cls(float(mi))
            p = np.exp(rng.uniform(np.log(p0), np.log(p1), k))
            t = rng.uniform(t0, t1, k)
            st = model.state(p, t)
            xl, xg, mg = (np.asarray(a, dtype=float) for a in (st.X_l_gas, st.X_g_water, st.m_gas))
            xs = flash.salt_mass_fraction(float(mi), mg, system)
            u = rng.uniform(0.0, 1.0, k)
            z = u * (1.0 - xg)  # liquid present: z < 1 − X_g^w; part undersaturated
            sp = flash.split(z, xl, xg, xs, np.full(k, 1050.0), np.full(k, 300.0))
            lw, ls, lg = sp.liquid_composition
            gw, gg = sp.gas_composition
            g = 1.0 - sp.liquid
            res["balance"] = max(res["balance"], float(np.max(np.abs(sp.liquid * lg + g * gg - z))))
            res["sum_x"] = max(
                res["sum_x"],
                float(np.max(np.abs(lw + ls + lg - 1.0))),
                float(np.max(np.abs(gw + gg - 1.0))),
            )
            ratio = ls / lw / (mi * MOLAR_MASS["NaCl"]) - 1.0 if mi > 0 else np.zeros(1)
            res["salt_ratio"] = max(res["salt_ratio"], float(np.max(np.abs(ratio))))
            s_ok &= bool(np.all((sp.saturation_gas >= 0.0) & (sp.saturation_gas <= 1.0)))
            at = flash.split(xl, xl, xg, xs, np.full(k, 1050.0), np.full(k, 300.0))
            res["threshold"] = max(res["threshold"], float(np.max(np.abs(at.saturation_gas))))
        out[system] = {**res, "saturation_in_0_1": s_ok}
        out[system]["passed"] = bool(s_ok and max(res.values()) <= 1e-12)
    out["tolerance"] = 1e-12
    out["passed"] = bool(out["CO2"]["passed"] and out["H2"]["passed"])
    return out


# ----------------------------------------------------------------------------- MP-A9 vapour
def mp_a9() -> dict[str, Any]:
    """Effect of the water vapour on the gas density and viscosity at equilibrium (reported).

    The effect is the relative change of the mixture property (:mod:`geosimux.fluids.mixture`)
    against the pure gas at the same (p, T), with the equilibrium water content of the gas.
    """
    out: dict[str, Any] = {}
    for system, cls, (p0, p1), (t0, t1) in (
        ("CO2", SpycherPruessCO2, (1e5, 6e7), (285.15, 373.15)),
        ("H2", ChababH2, (2e5, 2e7), (298.15, 373.15)),
    ):
        tm, pm = np.meshgrid(np.linspace(t0, t1, 30), np.geomspace(p0, p1, 60), indexing="ij")
        tg, pg = tm.ravel(), pm.ravel()
        rho = gas_phase(system).density
        ok = rho.valid_range.inside(pg, tg) & rho.cell_valid(pg, tg)  # type: ignore[attr-defined]
        tg, pg = tg[ok], pg[ok]
        st = cls(0.0).state(pg, tg)
        y, xw = np.asarray(st.y_water), np.asarray(st.X_g_water)
        gm = mixture.GasMixture(system)
        res: dict[str, Any] = {"max_y_H2O": float(y.max())}
        for q, mix, pure in (
            ("density", gm.density, gm.density_pure),
            ("viscosity", gm.viscosity, gm.viscosity_pure),
        ):
            rel = mix(pg, tg, xw) / pure.evaluate(pg, tg).value - 1.0
            big = np.abs(rel) > 0.01
            res[q] = {
                **_stats(rel),
                "fraction_above_1pct": float(np.mean(big)),
                "largest_p_with_effect_above_1pct_Pa": float(pg[big].max()) if big.any() else None,
            }
            hi = pg >= 5.0e6
            res[q]["p_ge_5MPa"] = _stats(rel[hi])
        out[system] = res
    out["neglect_accepted"] = bool(
        all(out[s][q]["max_abs"] <= 0.01 for s in ("CO2", "H2") for q in ("density", "viscosity"))
    )
    # implementation checks of the mixing rules
    gm = mixture.GasMixture("H2")
    pp, tt = np.array([5e6, 2e7]), np.array([320.0, 360.0])
    lim0 = max(
        float(
            np.max(
                np.abs(gm.density(pp, tt, np.zeros(2)) / gm.density_pure.evaluate(pp, tt).value - 1)
            )
        ),
        float(
            np.max(
                np.abs(
                    gm.viscosity(pp, tt, np.zeros(2)) / gm.viscosity_pure.evaluate(pp, tt).value - 1
                )
            )
        ),
    )
    lim1 = float(
        np.max(
            np.abs(
                gm.density(pp, tt, np.ones(2)) / (pp * MOLAR_MASS["H2O"] / (GAS_CONSTANT * tt)) - 1
            )
        )
    )
    same = float(abs(mixture.wilke((0.3, 0.7), (2e-5, 2e-5), (0.018, 0.018)) / 2e-5 - 1.0))
    out["mixing_rule_checks"] = {
        "y0_equals_pure_gas": lim0,
        "y1_equals_ideal_vapour_density": lim1,
        "wilke_identical_components": same,
        "tolerance": 1e-14,
    }
    out["mixing_rule_checks"]["passed"] = bool(max(lim0, lim1, same) <= 1e-14)
    out["passed"] = out["mixing_rule_checks"]["passed"]
    out["note"] = "effects reported; neglect accepted only if all ≤ 1 % (MP-A9)"
    return out


def run_all() -> dict[str, Any]:
    return {
        "MP-A3": mp_a3(),
        "MP-A4": mp_a4(),
        "MP-A5": mp_a5(),
        "MP-A6": mp_a6(),
        "MP-A7": mp_a7(),
        "MP-A9": mp_a9(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    res = run_all()
    text = json.dumps(res, indent=1)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "MP-A3_A9.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if all(v.get("passed", True) for v in res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
