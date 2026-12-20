"""Column side checks: (a) linear periodic cell problem by Fourier series against the run
(kappa constant, poroelastic); (b) cycle-mean pore pressure at the periodic state for
porosity-dependent permeability (rectification)."""
from __future__ import annotations
import json, sys
from dataclasses import replace
import numpy as np
from column_core import Par, law, run_hm, corners, load_at, kinematic_flux

out = {}
base = law(Par(), "L0")
# (a) Fourier solution of c_s p_t = kappa p_zz + (alpha/M) s_t on 0<z<1, p(0)=0, p_z(1)=0
p = replace(base, m_k=0.0, T=12.0)
hm = run_hm(p)
N, nc = p.N, p.n_out
phi = hm.Y[:, :N]
z0 = 0.30
j = int(z0 * N)
a, b = len(hm.t) - 1 - nc, len(hm.t) - 1
below = phi[a : b + 1, j:].sum(axis=1) / N
path_run = float(np.abs(np.diff(below)).sum())
ts = np.linspace(0, p.t_cyc, 4096, endpoint=False)
sv = load_at(p, ts)
sh = np.fft.rfft(sv) / len(ts)
q = np.zeros_like(ts)
for n in range(1, 400):
    w = 2 * np.pi * n / p.t_cyc
    k = np.sqrt(1j * w * p.cs / p.kappa0)
    # p_n = B s_n [1 - cosh(k(1-z))/cosh(k)],  q_n = -kappa dp/dz = -kappa B s_n k sinh(k(1-z))/cosh(k)
    B = p.alpha / (p.M * p.cs)
    with np.errstate(over="ignore"):
        ratio = (np.exp(k * (1 - z0) - k) - np.exp(-k * (1 - z0) - k)) / (1 + np.exp(-2 * k))
    qn = -p.kappa0 * B * sh[n] * k * ratio
    q += 2 * np.real(qn * np.exp(1j * w * ts))
path_fourier = float(np.sum(np.abs(q)) * (ts[1] - ts[0]))
out["cell_problem"] = dict(path_run=path_run, path_fourier=path_fourier, rel=abs(path_run - path_fourier) / path_fourier)
print(out["cell_problem"], flush=True)

# (b) cycle-mean pressure and porosity at the periodic state
for mk in (0.0, 3.0, 10.0):
    p = replace(base, m_k=mk, T=12.0)
    hm = run_hm(p)
    a, b = len(hm.t) - 1 - nc, len(hm.t) - 1
    P = np.array([hm.f(i)["p"] for i in range(a, b)])
    ph = hm.Y[a:b, :N]
    ph_prev = hm.Y[a - nc : b - nc, :N]
    out[f"rect_mk{mk:g}"] = dict(
        p_amp=float(0.5 * (P.max() - P.min())),
        p_mean_max=float(np.abs(P.mean(axis=0)).max()), p_mean_at=float((np.abs(P.mean(axis=0)).argmax() + 0.5) / N),
        p_mean_signed=float(P.mean(axis=0)[np.abs(P.mean(axis=0)).argmax()]),
        phi_mean_shift=float((ph.mean(axis=0) - (p.phi0 - p.alpha * np.mean(load_at(p, hm.t[a:b])) / p.M)).max()),
        periodicity=float(np.abs(ph - ph_prev).max()),
        net_Q_last_cycle=float(hm.Q[b] - hm.Q[a]),
    )
    print(mk, out[f"rect_mk{mk:g}"], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
