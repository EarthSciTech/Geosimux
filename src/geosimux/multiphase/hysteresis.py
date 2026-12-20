"""Gas trapping and imbibition relative permeability after Land (1968).

Land, C.S. (1968), Calculation of imbibition relative permeability for two- and three-phase flow
from rock properties, SPE J. 8(2), 149–156, doi:10.2118/1942-PA `[EST]`:

* trapped gas after imbibition from the turning-point saturation S_g^max:
  S_gt = S_g^max / (1 + C S_g^max), with 1/S_gt − 1/S_g^max = C a rock constant;
* the mobile ("free") gas saturation on the imbibition path from S_g^max:
  S_gf = ½[(S_g − S_gt) + √((S_g − S_gt)² + (4/C)(S_g − S_gt))], S_gt ≤ S_g ≤ S_g^max,
  with S_gf = S_g^max at S_g = S_g^max and S_gf = 0 at S_g = S_gt;
* the imbibition gas relative permeability is the drainage curve at S_gf.

Here C = 1/S_gt,max − 1/S_g,∞, where S_gt,max is the trapped saturation after imbibition from the
largest gas saturation S_g,∞ = 1 − S_lr `[CHOICE: the constant from one material parameter]`.
On drainage (S_g ≥ S_g^max) the drainage curve applies; the scanning path between S_gt and
S_g^max is reversible. Capillary-pressure hysteresis is not modelled.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def land_constant(s_gt_max: float, s_g_inf: float) -> float:
    """C = 1/S_gt,max − 1/S_g,∞ (> 0 for 0 < S_gt,max < S_g,∞)."""
    if not 0.0 < s_gt_max < s_g_inf <= 1.0:
        raise ValueError("need 0 < s_gt_max < s_g_inf ≤ 1")
    return 1.0 / s_gt_max - 1.0 / s_g_inf


def trapped_saturation(s_g_max: Any, c: float) -> Any:
    """Land's trapped gas saturation for the turning point S_g^max."""
    s = np.asarray(s_g_max, dtype=float)
    return s / (1.0 + c * s)


def free_saturation(s_g: Any, s_g_max: Any, c: float) -> tuple[np.ndarray, np.ndarray]:
    """Mobile gas saturation S_gf and dS_gf/dS_g (fixed history S_g^max).

    Drainage (S_g ≥ S_g^max): S_gf = S_g. Imbibition: Land's expression. Below S_gt: 0."""
    sg = np.asarray(s_g, dtype=float)
    smax = np.asarray(s_g_max, dtype=float)
    sgt = trapped_saturation(smax, c)
    a = np.maximum(sg - sgt, 0.0)
    root = np.sqrt(a * a + 4.0 * a / c)
    sgf = 0.5 * (a + root)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(a > 0.0, 0.5 * (1.0 + (a + 2.0 / c) / root), 0.0)
    drain = sg >= smax
    sgf = np.where(drain, sg, sgf)
    d = np.where(drain, 1.0, d)
    return sgf, d


def imbibition_krg(law: Any, s_g: Any, s_g_max: Any, c: float) -> tuple[np.ndarray, np.ndarray]:
    """k_rg on the Land scanning path and dk_rg/dS_g (history fixed); ``law`` a saturation
    law of :mod:`geosimux.multiphase.saturation` (``relperm_gas`` of S_l)."""
    sgf, dsgf = free_saturation(s_g, s_g_max, c)
    kr, dkr_dsl = law.relperm_gas(1.0 - sgf)
    dkr = np.where(dsgf > 0.0, -np.asarray(dkr_dsl) * dsgf, 0.0)
    return np.asarray(kr), dkr
