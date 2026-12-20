"""Comparison with laboratory tests, case A2: time-step refinement of the fitted cases (production classes).

Usage: PYTHONPATH=src:cases/creep_test_comparisons python3 cases/creep_test_comparisons/refine_a2.py <results/creep_test_comparisons/A2> <fit.json> <refine> <out.json> [specimen ...]
"""
import json
import sys
from pathlib import Path

import fit_a2 as M

d, fit, refine, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3]), Path(sys.argv[4])
res = []
for sp in (sys.argv[5:] or M.SPECIMENS):
    te = M.load(d, sp, fit["l0_mm"], refine)
    for z in M.score(M.production(fit["parameters"], fit["law"], te, fit["l0_mm"]), te):
        z.pop("curve")
        res.append(z)
        print(fit["law"], refine, sp, z["q_nominal"], "nrmse %.3f ratio %.3f" % (z["nrmse"], z["ratio"]), flush=True)
out.write_text(json.dumps({"law": fit["law"], "refine": refine, "results": res}))
