"""anisotropic thermal expansion of the skeleton, checks TE-1 … TE-4.

The OPA material of the 3D HE-D model (``configs/materials/clay/opa_hed3d_L2bA.yaml``) with the
skeleton expansion of Gens et al. (2007) Table 5 (α_∥ = 1.7e-5, α_⊥ = 1.1e-5 1/K) and, for
TE-1/2/4, an inclined bedding normal (1, 1, 1)/√3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MATERIAL = ROOT / "configs/materials/clay/opa_hed3d_L2bA.yaml"
ALPHA_PAR, ALPHA_NOR = 1.7e-5, 1.1e-5
D_T = 50.0


def material(axis: tuple[float, float, float], par: float, nor: float) -> Any:
    """The HE-D OPA material with the given bedding normal and skeleton expansion."""
    from geosimux.config.loader import load_material
    from geosimux.config.schema import SkeletonExpansionBlock

    mat = load_material(MATERIAL)
    tr, th0 = mat.elastic.transverse, mat.thermal
    assert tr is not None and th0 is not None
    el = mat.elastic.model_copy(update={"transverse": tr.model_copy(update={"axis": axis})})
    th = th0.model_copy(
        update={"skeleton_linear": SkeletonExpansionBlock(parallel=par, normal=nor)}
    )
    return mat.model_copy(update={"elastic": el, "thermal": th})


def _tensor(axis: tuple[float, float, float], par: float, nor: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    return par * (np.eye(3) - np.outer(a, a)) + nor * np.outer(a, a)


def _update(model: Any, eps: np.ndarray, temp: float, dt: float) -> Any:
    from geosimux.constitutive.base import ConstitutiveInputs

    st = {k: v for k, v in model.initial_state(1).items()}
    return model.update(ConstitutiveInputs(eps[None], np.array([temp]), np.array([0.0]), dt), st)


def material_point_checks() -> dict[str, Any]:
    """TE-1 (free heating), TE-2 (constrained heating and dσ/dT), TE-3 (isotropic limit)."""
    from geosimux.constitutive.registry import build_model

    axis = (1.0, 1.0, 1.0)
    mat = material(axis, ALPHA_PAR, ALPHA_NOR)
    model: Any = build_model(mat)
    th = mat.thermal
    assert th is not None
    t_ref = float(th.T0)
    a_th = _tensor(axis, ALPHA_PAR, ALPHA_NOR)
    c_a = np.einsum("ijkl,kl->ij", model.stiffness, a_th)
    scale = float(np.max(np.abs(c_a * D_T)))
    # TE-1: ε = AΔT is stress-free (unique solution of the free heating)
    r1 = _update(model, a_th * D_T, t_ref + D_T, 3600.0)
    te1 = float(np.max(np.abs(r1.stress[0]))) / scale
    # TE-2: ε = 0 gives σ = −ℂ:AΔT and dσ/dT = −ℂ:A (elastic update)
    r2 = _update(model, np.zeros((3, 3)), t_ref + D_T, 0.0)
    te2_s = float(np.max(np.abs(r2.stress[0] + c_a * D_T))) / scale
    te2_t = float(np.max(np.abs(r2.dstress_dtemperature[0] + c_a))) / float(np.max(np.abs(c_a)))
    # TE-3: α_∥ = α_⊥ = β_s/3 with the HE-D axis (0, 1, 0) equals the scalar path bit for bit
    beta = float(th.beta_s)
    iso_axis = (0.0, 1.0, 0.0)
    m_t = build_model(material(iso_axis, beta / 3.0, beta / 3.0))
    from geosimux.config.loader import load_material

    m_d = build_model(load_material(MATERIAL))
    eps = np.diag([2e-4, -1e-4, -5e-4]) + 1e-4 * np.array([[0, 1, 0], [1, 0, 0.5], [0, 0.5, 0]])
    ra = _update(m_t, eps, t_ref + D_T, 86400.0)
    rb = _update(m_d, eps, t_ref + D_T, 86400.0)
    te3 = float(np.max(np.abs(ra.stress - rb.stress)))
    out = {
        "TE-1_stress_rel": te1,
        "TE-2_stress_rel": te2_s,
        "TE-2_dsdT_rel": te2_t,
        "TE-3_abs_difference": te3,
    }
    out["passed"] = bool(te1 <= 1e-12 and te2_s <= 1e-12 and te2_t <= 1e-12 and te3 == 0.0)
    return out


def fem_check() -> dict[str, Any]:
    """TE-4: a 3D block with u = AΔT x on its boundary, heated by ΔT, is stress-free."""
    from mpi4py import MPI

    from geosimux.constitutive.registry import build_model
    from geosimux.coupling.materials import Region, all_local_cells, properties_from_material
    from geosimux.coupling.thm_problem import THMProblem, THMSettings
    from geosimux.geometry.structured import box

    axis = (1.0, 1.0, 1.0)
    mat = material(axis, ALPHA_PAR, ALPHA_NOR)
    th = mat.thermal
    assert th is not None
    t_ref = float(th.T0)
    a_th = _tensor(axis, ALPHA_PAR, ALPHA_NOR)
    msh = box(MPI.COMM_SELF, (1.0, 1.0, 1.0), (2, 2, 2), cell="hexahedron")
    model: Any = build_model(mat)
    region = Region("rock", all_local_cells(msh), model, properties_from_material(mat))
    prob = THMProblem(msh, [region], THMSettings("three_dimensional", fields=("M", "T")))
    everywhere = lambda x: np.full(x.shape[1], True)  # noqa: E731
    on_boundary = lambda x: (  # noqa: E731
        (np.abs(x[0]) < 1e-12)
        | (np.abs(x[0] - 1) < 1e-12)
        | (np.abs(x[1]) < 1e-12)
        | (np.abs(x[1] - 1) < 1e-12)
        | (np.abs(x[2]) < 1e-12)
        | (np.abs(x[2] - 1) < 1e-12)
    )
    for d in range(3):
        row = a_th[d] * D_T
        prob.add_point_dirichlet(
            "M", on_boundary, lambda x, t, r=row: r[0] * x[0] + r[1] * x[1] + r[2] * x[2], d
        )
    prob.add_point_dirichlet("T", everywhere, t_ref + D_T)
    prob.set_initial_state(stress=np.zeros((3, 3)), pressure=0.0, temperature=t_ref)
    out = prob.try_step(0.0, 3600.0)
    if not out.converged:
        raise RuntimeError(f"TE-4: {out.failure_reason}")
    prob.commit(3600.0)
    sig = prob.bridge.gather_array("sig")["rock"]
    c_a = np.einsum("ijkl,kl->ij", model.stiffness, a_th) * D_T
    rel = float(np.max(np.abs(sig))) / float(np.max(np.abs(c_a)))
    return {"TE-4_stress_rel": rel, "passed": bool(rel <= 1e-10)}
