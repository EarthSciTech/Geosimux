"""Pure-gas solubility tables H_κ(p, T) of the Duvernay stock-tank oil.

Usage::

    python tools/make_oil_solubility_tables.py --gas R --t-index 3 [--out DIR]   # one T column
    python tools/make_oil_solubility_tables.py --assemble [--out DIR]            # merge + checks

For each gas κ and temperature T, the saturation pressure p_sat(α) of the mixture
stock-tank oil + α κ (α: moles of κ per mole of oil) is computed on an α grid with the tuned PR
model (``geosimux.fluids.oil_eos``). Each saturation point is classified as a bubble point
(incipient vapour lighter than the feed) or not. H_κ(p, T) = α M_κ / M_o is then obtained by
monotone interpolation of α against p_sat over the bubble-point branch. Pressures above the
branch are invalid.

Gases: R (associated gas: combined separator and stock-tank gas), CO2, CH4 (the N₂–C1
pseudo-component), LEAN, RICH (Hamdi et al. 2021, Table 3, lumped).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geosimux.fluids.gas_mixture import GasMixtureError  # noqa: E402
from geosimux.fluids.oil_eos import PSI, STANDARD, OilEOS, load_duvernay  # noqa: E402

SEPARATOR = (320.0 * PSI, (66.2 - 32.0) / 1.8 + 273.15)
"""Separator stage."""
T_RES = (230.0 - 32.0) / 1.8 + 273.15
T_GRID = np.arange(300.0, 420.1, 10.0)
ALPHA = np.concatenate([[0.0], np.geomspace(0.02, 30.0, 40)])
P_GRID = np.geomspace(1e6, 60e6, 41)
P_HI = 120e6


def setup() -> tuple[OilEOS, dict[str, Any], dict[str, np.ndarray]]:
    data, z = load_duvernay()
    eos = OilEOS(data)
    sep = eos.separate(z, [SEPARATOR, STANDARD])
    d = json.loads((ROOT / "data/shale/hamdi_duvernay.json").read_text(encoding="utf-8"))
    inj = d["injectants_table3_mol_percent"]
    gases = {
        "R": sep["y_gas"],
        "CO2": eos.composition({"CO2": 1.0}),
        "CH4": eos.composition({"N2-C1": 1.0}),
        "LEAN": eos.composition({k: v for k, v in inj["lean"].items() if v > 0.0}),
        "RICH": eos.composition({k: v for k, v in inj["rich"].items() if v > 0.0}),
    }
    return eos, sep, gases


def saturation(eos: OilEOS, x_o: np.ndarray, y: np.ndarray, alpha: float, t: float):
    """(p_sat, kind) of oil + α gas at T; kind 'bubble', 'dew', 'unclassified' (no converged
    two-phase flash just below p_sat, e.g. near the critical point) or None (no saturation)."""
    z = (x_o + alpha * y) / (1.0 + alpha)
    p = eos.bubble_point(t, z, p_lo=1e5, p_hi=P_HI, rtol=1e-7)
    if p is None:
        return None, None
    mm = eos.data.molar_mass
    for f in (0.999, 0.99, 0.95):  # flash just below p_sat; near-critical points may fail
        try:
            r = eos.flash(f * p, t, z)
        except GasMixtureError:
            continue
        if not r.two_phase:
            continue
        kind = "bubble" if (r.beta < 0.5 and mm @ r.y < mm @ r.x) else "dew"
        return float(p), kind
    return float(p), "unclassified"


def column(gas: str, t_index: int, out: Path) -> None:
    eos, sep, gases = setup()
    t = float(T_GRID[t_index])
    rows = []
    for a in ALPHA[1:]:
        p, kind = saturation(eos, sep["x_oil"], gases[gas], float(a), t)
        rows.append({"alpha": float(a), "p_sat": p, "kind": kind})
        print(f"{gas} T={t:.0f} α={a:.4g}: {p} {kind}", flush=True)
        if kind != "bubble":  # end of the bubble-point branch (h_of_p stops here too)
            break
    out.mkdir(parents=True, exist_ok=True)
    (out / f"col_{gas}_{t_index:02d}.json").write_text(
        json.dumps({"gas": gas, "T": t, "rows": rows}), encoding="utf-8"
    )


def h_of_p(rows: list[dict[str, Any]], m_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """H on P_GRID from the bubble-point branch (α increasing, p_sat increasing); NaN above."""
    br = [(0.0, 0.0)]
    for r in rows:
        if r["kind"] != "bubble" or r["p_sat"] is None:
            break
        if r["p_sat"] <= br[-1][1]:
            break
        br.append((r["alpha"], r["p_sat"]))
    a = np.array([b[0] for b in br])
    p = np.array([b[1] for b in br])
    h = np.where(p[-1] >= P_GRID, np.interp(P_GRID, p, a) * m_ratio, np.nan)
    return h, np.array([p[-1]])


def assemble(out: Path) -> None:
    eos, sep, gases = setup()
    mm = eos.data.molar_mass
    m_o = float(mm @ sep["x_oil"])
    res: dict[str, Any] = {
        "generator": "tools/make_oil_solubility_tables.py",
        "doc": "",
        "units": {"p": "Pa", "T": "K", "H": "kg gas / kg stock-tank oil"},
        "p": P_GRID.tolist(),
        "T": T_GRID.tolist(),
        "stock_tank_oil": {"x": sep["x_oil"].tolist(), "molar_mass": m_o},
        "gases": {},
    }
    for g, y in gases.items():
        m_g = float(mm @ y)
        h = np.full((P_GRID.size, T_GRID.size), np.nan)
        p_max = np.full(T_GRID.size, np.nan)
        kinds: list[list[Any]] = []
        for j in range(T_GRID.size):
            f = out / f"col_{g}_{j:02d}.json"
            if not f.exists():
                kinds.append([])
                continue
            rows = json.loads(f.read_text(encoding="utf-8"))["rows"]
            h[:, j], pm = h_of_p(rows, m_g / m_o)
            p_max[j] = pm[0]
            kinds.append([r["kind"] for r in rows])
        res["gases"][g] = {
            "y": y.tolist(),
            "molar_mass": m_g,
            "H": np.where(np.isfinite(h), h, -1.0).tolist(),
            "valid": np.isfinite(h).tolist(),
            "p_bubble_branch_max": np.where(np.isfinite(p_max), p_max, -1.0).tolist(),
            "kinds": kinds,
        }
    # T-1: recombination identity at T_res (separator gas-oil ratio ↔ bubble point)
    a_res = sep["n_gas"] / sep["n_oil"]
    _, z = load_duvernay()
    pb = eos.bubble_point(T_RES, z, rtol=1e-9)
    res["check_T1"] = {"alpha_separator": a_res, "p_b_reservoir": pb}
    (out / "oil_solubility.json").write_text(json.dumps(res), encoding="utf-8")
    print(json.dumps(res["check_T1"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gas", choices=["R", "CO2", "CH4", "LEAN", "RICH"])
    ap.add_argument("--t-index", type=int)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/oil_tables/duvernay")
    a = ap.parse_args(argv)
    if a.assemble:
        assemble(a.out)
    else:
        column(a.gas, a.t_index, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
