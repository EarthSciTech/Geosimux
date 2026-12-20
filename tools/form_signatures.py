"""UFL signatures of the coupled residual for a set of cases (regression check R-10).

A refactor that moves code without changing the equations must leave the UFL form signatures
unchanged: equal signatures mean identical generated kernels and bitwise identical assembly.
Usage::

    python tools/form_signatures.py --out build/signatures_before.json
    # ... refactor ...
    python tools/form_signatures.py --out build/signatures_after.json \
        --compare build/signatures_before.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "cube_continuous_creep",
    "block_cyclic_loading",
    "clay_heater",
    "layered_formation",
    "well_injection_L1",
    "well_injection_L2a",
    "faulted_caprock_L1",
    "faulted_caprock_reactivation_L0",
    "faulted_caprock_dwell_L2a",
    # variants switching on terms that no committed case uses
    "clay_heater+allterms",
    "faulted_caprock_L1+thermal",
)
VARIANTS = {
    "allterms": {
        "reversible_coupling": True,
        "dissipation_heating": True,
        "lag_permeability": True,
        "supg": True,
    },
    "thermal": {"fields": ["M", "H", "T"]},
}


def signatures(case: str) -> dict[str, str]:
    import yaml

    from geosimux.driver.fem3d import build_problem

    name, _, variant = case.partition("+")
    path = ROOT / "configs" / "fem3d" / f"{name}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if variant:
        config.setdefault("settings", {}).update(VARIANTS[variant])
    prob, _, _ = build_problem(config, path.parent)
    forms = prob._residual_forms()
    out = {f"field:{k}": v.signature() for k, v in forms.items()}
    parts = list(forms.values())
    residual = sum(parts[1:], parts[0])
    out["residual"] = residual.signature()
    if prob.interfaces and prob.settings.split_cell_integrals:
        out["residual_split"] = prob._split_by_support(residual).signature()
    out["porosity"] = _expr_signature(prob.porosity())
    return out


def _expr_signature(expr: Any) -> str:
    """Signature of a UFL expression (via a form with a unit test function on the mesh)."""
    import ufl

    return (expr * ufl.dx(domain=expr.ufl_domain())).signature()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    args = ap.parse_args()
    res = {c: signatures(c) for c in args.cases}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", args.out)
    if args.compare:
        ref = json.loads(args.compare.read_text(encoding="utf-8"))
        bad = [(c, k) for c in ref for k in ref[c] if c in res and res[c].get(k) != ref[c][k]]
        missing = [c for c in ref if c not in res]
        for c, k in bad:
            print("DIFFERENT", c, k)
        print(
            "compared",
            sum(len(v) for v in ref.values()),
            "signatures;",
            len(bad),
            "differ;",
            len(missing),
            "cases missing",
        )
        sys.exit(1 if bad or missing else 0)


if __name__ == "__main__":
    main()
