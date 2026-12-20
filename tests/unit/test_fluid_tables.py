"""MP-A1, MP-A2: the committed CoolProp tables against NIST WebBook values."""

from __future__ import annotations

import json

import pytest

from geosimux.verification.fluid_property_checks import TABLES, compare


@pytest.mark.parametrize("fluid", ["CO2", "H2", "H2O"])
def test_tables_against_nist(fluid: str) -> None:
    res = compare(fluid)
    assert res["passed"], json.dumps(res, indent=1)
    assert res["compared"] >= 25


def test_table_provenance_and_midpoint_checks() -> None:
    meta = json.loads((TABLES / "CO2_density.json").read_text(encoding="utf-8"))
    assert meta["source"] == "CoolProp HEOS backend" and meta["source_version"]
    for stem in ("CO2", "H2", "H2O_liquid"):
        for q in ("density", "enthalpy", "viscosity"):
            m = json.loads((TABLES / f"{stem}_{q}.json").read_text(encoding="utf-8"))
            assert m["midpoint_check"]["max_rel_error"] < 1e-4, (stem, q, m["midpoint_check"])
