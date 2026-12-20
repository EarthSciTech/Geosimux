"""Compare two generations of gas pair tables node by node (Docker batch A-1).

    python3 tools/compare_gas_tables.py <dir_a> <dir_b>

Prints the largest relative difference of value and derivatives at nodes valid in both, and the
counts of nodes valid in only one; exit 0 when the values agree to 1e-12 and the valid sets are
identical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geosimux.fluids.tables import PropertyTable  # noqa: E402


def main(argv: list[str]) -> int:
    a, b = Path(argv[0]), Path(argv[1])
    worst, only_a, only_b = 0.0, 0, 0
    for fa in sorted(a.glob("w??_*.json")):
        ta, tb = PropertyTable.load(a / fa.stem), PropertyTable.load(b / fa.stem)
        both = ta.valid & tb.valid
        only_a += int((ta.valid & ~tb.valid).sum())
        only_b += int((tb.valid & ~ta.valid).sum())
        for name in ("value", "dp", "dT", "dpdT"):
            x, y = getattr(ta, name)[both], getattr(tb, name)[both]
            scale = np.maximum(np.abs(x), 1e-300)
            worst = max(worst, float(np.max(np.abs(x - y) / scale)) if x.size else 0.0)
    print(f"max relative difference {worst:.3e}; valid only in A {only_a}, only in B {only_b}")
    return 0 if worst <= 1e-12 and only_a == only_b == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
