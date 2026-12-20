"""Time-integration prototype: sharper stress concentration (area ratio 0.1, notch 0.2 % length).

Same methods and controllers as proto_network.py; QoI u (global) and ec_notch (local).
Usage: proto_contrast.py OUT_DIR
"""
import json, sys, time
from pathlib import Path
import numpy as np
import proto_network as N
from proto_parallel_bars import Load

def main(out: Path):
    net = N.make_network(area_ratio=0.1, notch_len=0.002)
    ld = Load()
    rec = {"network": {"area_ratio": 0.1, "notch_len": 0.002}}
    refs = {}
    for lev in (5, 6, 7):
        tr, cnt = N.run_fixed(net, ld, 0.0, level=lev)
        refs[lev] = {"u": float(tr.U[-1][-1]), "ec_notch": float(tr.ec[-1][1])}
        print(lev, refs[lev], flush=True)
    ref = {q: 2 * refs[7][q] - refs[6][q] for q in ("u", "ec_notch")}
    rec["refs"] = refs
    rows = []
    tols = {"M1": [1e-3, 1e-4, 3e-5], "M2": [3e-6, 1e-6, 3e-7], "M3a": [1e-6, 3e-7, 1e-7],
            "M3": [1e-7, 3e-8, 1e-8]}
    for q in ("u", "ec_notch"):
        for m, tl in tols.items():
            for tol in tl:
                t0 = time.time()
                tr, cnt, est = N.run_adaptive(net, ld, m, tol, qname=q)
                K = len(tr.t) - 1
                err = abs(ref[q] - N.qoi(q, net, tr.U[K], tr.ec[K], tr.r[K])[0])
                rows.append({"qoi": q, "method": m, "tol": tol, "err": err, "accepted": cnt.accepted,
                             "rejected": cnt.rejected, "newton": cnt.newton, "local": cnt.local,
                             "adjoint": cnt.adjoint, "estimate": est, "seconds": time.time() - t0})
                print(rows[-1], flush=True)
        for lev in (0, 1, 2, 3):
            tr, cnt = N.run_fixed(net, ld, 0.0, level=lev)
            err = abs(ref[q] - N.qoi(q, net, tr.U[-1], tr.ec[-1], tr.r[-1])[0])
            rows.append({"qoi": q, "method": "M0", "tol": 2.0 ** -lev, "err": err,
                         "accepted": cnt.accepted, "rejected": 0, "newton": cnt.newton,
                         "local": cnt.local, "adjoint": 0, "estimate": None})
            print(rows[-1], flush=True)
    rec["work_precision"] = rows
    (out / "proto_contrast.json").write_text(json.dumps(rec, indent=1))

if __name__ == "__main__":
    main(Path(sys.argv[1]))
