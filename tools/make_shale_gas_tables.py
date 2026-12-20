"""Generate gas-mixture property tables for a resident–injectant pair.

Run in the Docker image (CoolProp)::

    python3 tools/make_shale_gas_tables.py --pair CH4-CO2

For each injectant mass fraction w = 0, 0.1, …, 1 writes ``PropertyTable`` files
``data/gas_tables/<pair>/w<k>_{density,enthalpy}.{npz,json}`` on a (ln p, T) grid with the exact
EOS derivatives (∂/∂p, ∂/∂T, ∂²/∂p∂T) from CoolProp's mixture model (HEOS), and the off-grid
check points of M-2T in ``data/gas_tables/<pair>/check.json``. Phases are not imposed: a node
where CoolProp reports two phases, or fails, is invalid. Above the pair's
``SUPERCRITICAL_T`` the gas phase is imposed (no flash), which is exact there and much faster;
``--w-index`` generates one node (run the nodes in parallel), ``--checks-only`` the check points.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geosimux.fluids.tables import PropertyTable  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from make_shale_fluid_data import COOLPROP_NAMES  # noqa: E402

NAMES = {**COOLPROP_NAMES, "nC10H22": "n-Decane"}
"""CoolProp names; n-decane added for the C8–C12 lump of the rich gas."""

DELUMP = {"CO2": "CO2", "N2-C1": "CH4", "C2-nC4": "C3H8", "iC5-C7": "nC6H14", "C8-C12": "nC10H22"}
"""One CoolProp component per lump of Hamdi et al. (2021) Table 3 for the property tables
."""

BRACKET = ("C2H6", "nC4H10")
"""Replacements of C₃H₈ for the C2–nC4 lump in the M-7 bracket."""

HAMDI_FILE = ROOT / "data/shale/hamdi_duvernay.json"


def hamdi_injectant(kind: str, c2c4: str = "C3H8") -> dict[str, float]:
    """Delumped mole fractions of the lean or rich gas of Hamdi et al. (2021), read from the data
    file (no retyped values)."""
    d = json.loads(HAMDI_FILE.read_text(encoding="utf-8"))["injectants_table3_mol_percent"][kind]
    out: dict[str, float] = {}
    for lump, v in d.items():
        if v <= 0.0:
            continue
        comp = c2c4 if lump == "C2-nC4" else DELUMP[lump]
        out[comp] = out.get(comp, 0.0) + v
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


def associated_gas(c2c4: str = "C3H8") -> dict[str, float]:
    """Delumped associated gas R of the Duvernay oil: the combined separator and stock-tank gas
    of the two-stage flash (lumps without a table component, C13+ at < 1e-7,
    are dropped and the rest renormalised)."""
    from geosimux.fluids.oil_eos import PSI, STANDARD, OilEOS, load_duvernay

    data, z = load_duvernay()
    sep = OilEOS(data).separate(z, [(320.0 * PSI, (66.2 - 32.0) / 1.8 + 273.15), STANDARD])
    out: dict[str, float] = {}
    for lump, v in zip(data.names, sep["y_gas"], strict=True):
        if lump not in DELUMP:
            continue
        comp = c2c4 if lump == "C2-nC4" else DELUMP[lump]
        out[comp] = out.get(comp, 0.0) + float(v)
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


PAIR_DEFS: dict[str, tuple[Any, Any]] = {
    "CH4-CO2": (lambda c: {"CH4": 1.0}, lambda c: {"CO2": 1.0}),
    "CH4-LEAN": (lambda c: {"CH4": 1.0}, lambda c: hamdi_injectant("lean", c)),
    "CH4-RICH": (lambda c: {"CH4": 1.0}, lambda c: hamdi_injectant("rich", c)),
    "R-CO2": (associated_gas, lambda c: {"CO2": 1.0}),
    "R-LEAN": (associated_gas, lambda c: hamdi_injectant("lean", c)),
}
"""Resident and injectant of each pair as functions of the component standing for the C2–nC4
lump."""

PAIRS = list(PAIR_DEFS)

PR_PHASE = {"CH4-LEAN", "CH4-RICH", "R-CO2", "R-LEAN"}
"""Pairs whose phase comes from the Peng–Robinson stability test of the tuned Hamdi et al. (2018)
EOS, with the gas phase then imposed in CoolProp."""

SUPERCRITICAL_T: dict[str, float] = {"CH4-CO2": 310.0}
"""Temperature [K] above which the pair has no two-phase region at any composition, so the
gas phase can be imposed (no flash): the critical temperatures of CH₄–CO₂ mixtures lie between
those of the pure components (≤ 304.13 K). Below it, CoolProp's full flash marks two-phase
nodes invalid."""

N_W = 41
"""w nodes (Δw = 0.025). 11 nodes in the first run failed M-2T at w midpoints."""
W_NODES = np.round(np.linspace(0.0, 1.0, N_W), 10)
P_GRID = np.geomspace(1e6, 80e6, 41)
T_GRID = np.arange(280.0, 440.1, 5.0)
KEYS = {"density": ("Dmass", "kg/m3"), "enthalpy": ("Hmass", "J/kg")}


def _state(x: dict[str, float], impose_gas: bool = False) -> Any:
    import CoolProp

    names = [k for k, v in x.items() if v > 0.0]
    st = CoolProp.AbstractState("HEOS", "&".join(NAMES[k] for k in names))
    if len(names) > 1:
        st.set_mole_fractions([x[k] for k in names])
    if impose_gas:
        st.specify_phase(CoolProp.iphase_gas)
    return st


LUMP_OF = {v: k for k, v in DELUMP.items()} | {c: "C2-nC4" for c in BRACKET}
"""Lump of each table component; the resident CH₄ belongs to N₂–C1."""


def pr_model() -> Any:
    """The tuned Peng–Robinson (1976) model of Hamdi et al. (2018), Tables 2–3, restricted to the
    lumps present in the gases (no C13+), for the stability test (amended).

    The ideal-gas c*_p, the critical volume and the volume shift do not enter the test."""
    from geosimux.fluids.gas_mixture import ComponentData, PengRobinsonMixture

    e = json.loads(HAMDI_FILE.read_text(encoding="utf-8"))["eos_hamdi2018"]
    t2 = e["table2"]
    keep = [k for k, c in enumerate(e["components"]) if c in DELUMP]
    n = len(keep)
    data = ComponentData(
        names=tuple(e["components"][k] for k in keep),
        tc=np.array([t2["tc_K"][k] for k in keep], dtype=np.float64),
        pc=np.array([t2["pc_atm"][k] * 101325.0 for k in keep], dtype=np.float64),
        omega=np.array([t2["omega"][k] for k in keep], dtype=np.float64),
        molar_mass=np.array([t2["mw"][k] * 1e-3 for k in keep], dtype=np.float64),
        vc=np.array([t2["vc_l_per_mol"][k] * 1e-3 for k in keep], dtype=np.float64),
        cp_coeffs=np.zeros((n, 4)),
        shift=np.zeros(n),
        kij=np.array(e["table3_kij"], dtype=np.float64)[np.ix_(keep, keep)],
    )
    return PengRobinsonMixture(data)


def pr_stable(pr: Any, x: dict[str, float], p: float, t: float) -> bool:
    """Stability of the table composition x at (p, T), mapped one-to-one onto the lumps."""
    z = np.zeros(len(pr.data.names))
    for k, v in x.items():
        z[pr.data.names.index(LUMP_OF[k])] += v
    if np.count_nonzero(z) < 2:
        return True
    stable, _ = pr.stability(p, t, z / z.sum())
    return bool(stable)


def pr_phase_node(x: dict[str, float], p: float, t: float, stats: dict[str, int]) -> Any:
    """Values at a node that the PR test found stable (second post hoc change):
    CoolProp's full flash first (it finds the stable root of a dense, liquid-like single phase,
    where the imposed-gas solver can return the vapour-like root: R–CO₂ check point at 282 K,
    44 MPa, 23 % in density); the imposed gas phase only where the flash fails. Both are
    evaluated where possible and their disagreements counted."""
    r_flash = node(_state(x), p, t)
    r_gas = node(_state(x, impose_gas=len(x) > 1), p, t)
    if r_flash is not None and r_gas is not None:
        d = abs(r_gas["density"][0] / r_flash["density"][0] - 1.0)
        if d > 1e-6:
            stats["root_disagreements"] = stats.get("root_disagreements", 0) + 1
    if r_flash is None and r_gas is not None:
        stats["gas_fallback"] = stats.get("gas_fallback", 0) + 1
    return r_flash if r_flash is not None else r_gas


def mole_fractions(res: dict[str, float], inj: dict[str, float], w: float, mm: dict[str, float]):
    m_r = sum(v * mm[k] for k, v in res.items())
    m_i = sum(v * mm[k] for k, v in inj.items())
    nr, ni = (1.0 - w) / m_r, w / m_i
    names = sorted(set(res) | set(inj))
    x = {k: (nr * res.get(k, 0.0) + ni * inj.get(k, 0.0)) / (nr + ni) for k in names}
    return {k: v for k, v in x.items() if v > 0.0}


def node(st: Any, p: float, t: float) -> dict[str, tuple[float, float, float, float]] | None:
    """Values and derivatives at one (p, T).

    Enthalpy derivatives from exact identities in the density derivatives and c_p (CoolProp's
    enthalpy derivatives fail for mixtures in version 8.0):
    ∂h/∂T|p = c_p; ∂h/∂p|T = 1/ρ + T ρ_T/ρ²; ∂²h/∂p∂T = T ρ_TT/ρ² − 2 T ρ_T²/ρ³.
    """
    import CoolProp

    cp = CoolProp
    try:
        st.update(cp.PT_INPUTS, p, t)
        if st.phase() == cp.iphase_twophase:
            return None
        rho = st.rhomass()
        r_p = st.first_partial_deriv(cp.iDmass, cp.iP, cp.iT)
        r_t = st.first_partial_deriv(cp.iDmass, cp.iT, cp.iP)
        r_pt = st.second_partial_deriv(cp.iDmass, cp.iP, cp.iT, cp.iT, cp.iP)
        r_tt = st.second_partial_deriv(cp.iDmass, cp.iT, cp.iP, cp.iT, cp.iP)
        h = st.hmass()
        c_p = st.cpmass()
    except Exception:
        return None
    h_p = 1.0 / rho + t * r_t / rho**2
    h_pt = t * r_tt / rho**2 - 2.0 * t * r_t**2 / rho**3
    out = {
        "density": (rho, r_p, r_t, r_pt),
        "enthalpy": (h, h_p, c_p, h_pt),
        "jt": (-h_p / c_p, 0.0, 0.0, 0.0),
    }
    vals = [v for tup in out.values() for v in tup]
    return out if np.all(np.isfinite(vals)) else None


def main(argv: list[str] | None = None) -> int:
    import CoolProp

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", default="CH4-CO2", choices=sorted(PAIRS))
    ap.add_argument("--out", type=Path, default=ROOT / "data/gas_tables")
    ap.add_argument("--n-check", type=int, default=400)
    ap.add_argument("--w-index", type=int, default=None, help="generate only this w node")
    ap.add_argument("--checks-only", action="store_true")
    a = ap.parse_args(argv)
    t_sc = SUPERCRITICAL_T.get(a.pair, np.inf)
    res_f, inj_f = PAIR_DEFS[a.pair]
    res, inj = res_f("C3H8"), inj_f("C3H8")
    mm = {k: CoolProp.CoolProp.PropsSI("molar_mass", n) for k, n in NAMES.items()}
    pr_phase = a.pair in PR_PHASE
    pr = pr_model() if pr_phase else None
    out = a.out / a.pair
    meta = {
        "generator": "tools/make_shale_gas_tables.py",
        "coolprop_version": CoolProp.__version__,
        "date": _dt.datetime.now(_dt.UTC).isoformat(),
        "pair": a.pair,
        "resident": res,
        "injectant": inj,
        "doc": "" if pr_phase else "",
        "phase": "PR stability, CoolProp flash (gas imposed as fallback)"
        if pr_phase
        else "CoolProp",
    }
    for k, w in enumerate(W_NODES):
        if a.checks_only or (a.w_index is not None and k != a.w_index):
            continue
        x = mole_fractions(res, inj, float(w), mm)
        st_flash, st_gas = _state(x), _state(x, impose_gas=len(x) > 1)
        arr = {q: np.full((4, P_GRID.size, T_GRID.size), np.nan) for q in KEYS}
        valid = np.zeros((P_GRID.size, T_GRID.size), dtype=bool)
        stats: dict[str, int] = {}
        for i, p in enumerate(P_GRID):
            for j, t in enumerate(T_GRID):
                if pr_phase:
                    if not pr_stable(pr, x, float(p), float(t)):
                        continue
                    r = pr_phase_node(x, float(p), float(t), stats)
                else:
                    r = node(st_gas if t >= t_sc else st_flash, float(p), float(t))
                    if r is None:  # retry with a fresh state and the full flash
                        r = node(_state(x), float(p), float(t))
                if r is None:
                    continue
                valid[i, j] = True
                for q in KEYS:
                    arr[q][:, i, j] = r[q]
        for q, (_, units) in KEYS.items():
            v = arr[q]
            tab = PropertyTable(
                quantity=q,
                units=units,
                p=P_GRID,
                t=T_GRID,
                value=np.where(valid, v[0], 0.0),
                dp=np.where(valid, v[1], 0.0),
                dT=np.where(valid, v[2], 0.0),
                dpdT=np.where(valid, v[3], 0.0),
                valid=valid,
                p_axis="log",
                metadata=meta | {"w": float(w), "phase_stats": stats},
            )
            tab.save(out / f"w{k:02d}_{q}")
        print(f"w={w:.1f}: valid {valid.mean():.1%} {stats}", flush=True)
    if a.w_index is not None and not a.checks_only:
        return 0
    # M-2T check points
    rng = np.random.default_rng(54)
    checks = []
    lp = np.log(P_GRID)
    for _ in range(a.n_check):
        if rng.random() < 0.5:  # cell centre in (p, T) at a w node
            w = float(rng.choice(W_NODES))
            i, j = rng.integers(0, P_GRID.size - 1), rng.integers(0, T_GRID.size - 1)
            p = float(np.exp(0.5 * (lp[i] + lp[i + 1])))
            t = float(0.5 * (T_GRID[j] + T_GRID[j + 1]))
        else:  # w midpoint at a grid node
            w = float(rng.choice(W_NODES[:-1]) + 0.5 * (W_NODES[1] - W_NODES[0]))
            p = float(rng.choice(P_GRID))
            t = float(rng.choice(T_GRID))
        xm = mole_fractions(res, inj, w, mm)
        if pr_phase:
            if not pr_stable(pr, xm, p, t):
                continue
            r = pr_phase_node(xm, p, t, {})
        else:
            r = node(_state(xm, impose_gas=len(xm) > 1 and t >= t_sc), p, t)
            if r is None:
                r = node(_state(xm), p, t)
        if r is not None:
            row = [p, t, w, r["density"][0], r["enthalpy"][0], r["jt"][0]]
            if pr_phase:  # M-7 bracket: C₂H₆ and n-C₄H₁₀ for the C2–nC4 lump
                for c2c4 in BRACKET:
                    xb = mole_fractions(res_f(c2c4), inj_f(c2c4), w, mm)
                    rb = node(_state(xb, impose_gas=True), p, t)
                    row += [rb["density"][0], rb["jt"][0]] if rb is not None else [None, None]
            checks.append(row)
    cols = ["p", "T", "w", "density", "enthalpy", "jt"]
    if pr_phase:
        cols += [f"{q}_{c}" for c in BRACKET for q in ("density", "jt")]
    (out / "check.json").write_text(
        json.dumps(meta | {"columns": cols, "points": checks}), encoding="utf-8"
    )
    print(f"check points: {len(checks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
