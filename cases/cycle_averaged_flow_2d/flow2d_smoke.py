
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "creep_consolidation_column"))
import time, numpy as np
from dataclasses import replace
from column_core import Par, law, run_hm
from flow2d_core import *
# 1D limit against the creep-consolidation column (L3, 5 cycles, N = 100)
p = replace(law2(Par(), "L3"), T=5.0)
t0=time.time(); m = Model(p, Geo(nx=3, nz=100, drains=("top",))); cs = run(m, keep="last"); Q2 = sum(c.V[0] for c in cs)
hm = run_hm(replace(p, N=100)); print("1D limit Q 2D", Q2, "column", hm.Q[-1], "rel", abs(Q2-hm.Q[-1])/hm.Q[-1], round(time.time()-t0,1),"s")
for nxz in (16, 24, 32):
    t0=time.time(); m = Model(p, Geo(nx=nxz, nz=nxz)); cs = run(m, keep="last")
    c = cs[-1]; d = decompose(m, c, "top")
    tot = sum(c.V.sum() for c in cs); n=m.g.n
    cons = abs((c.state_end[:n].sum()-m.y0()[:n].sum())*m.g.dx*m.g.dz + tot)
    print(nxz, "time", round(time.time()-t0,1), "s; conservation", cons, d)
