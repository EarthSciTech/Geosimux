"""Time-integration prototype: concentration sweep (stand-in for mesh refinement at a singular point).

For area ratios 0.2, 0.1, 0.05, 0.025 (notch stress 5x ... 40x the bulk stress, notch volume
0.2 % ... 0.025 %): steps and error in the global QoI u for M1, M2, M3 at fixed tolerances.
Usage: proto_sweep.py OUT_DIR
"""
import json, sys, time
from pathlib import Path
import numpy as np
import proto_network as N
from proto_parallel_bars import Load

def main(out: Path):
    ld = Load()
    rows = []
    for ratio in (0.2, 0.1, 0.05, 0.025):
        net = N.make_network(area_ratio=ratio, notch_len=0.01)
        refs = {}
        for lev in (5, 6):
            tr, _ = N.run_fixed(net, ld, 0.0, level=lev)
            refs[lev] = float(tr.U[-1][-1])
        ref = 2 * refs[6] - refs[5]
        for m, tol in (("M1", 1e-4), ("M2", 1e-6), ("M3", 1e-8), ("M3", 3e-8)):
            tr, cnt, est = N.run_adaptive(net, ld, m, tol, qname="u")
            err = abs(ref - float(tr.U[-1][-1]))
            rows.append({"ratio": ratio, "method": m, "tol": tol, "err": err,
                         "accepted": cnt.accepted, "rejected": cnt.rejected,
                         "newton": cnt.newton, "ref_diff_56": refs[6] - refs[5]})
            print(rows[-1], flush=True)
    (out / "proto_sweep.json").write_text(json.dumps(rows, indent=1))

if __name__ == "__main__":
    main(Path(sys.argv[1]))
