"""Kinematics of the three modelling hypotheses: plane strain, axisymmetric, 3D.

The coupled solver writes every form through a :class:`Kinematics` object, so the same physics
code runs in 2D and 3D:

=====================  =======================================  ===========================  =======
hypothesis             strain, Mandel vector                    ∇·u                          weight
=====================  =======================================  ===========================  =======
``plane_strain``       [ε_xx, ε_yy, 0, √2 ε_xy]                 ∂_x u_x + ∂_y u_y            1
``axisymmetric``       [ε_rr, ε_zz, u_r/r, √2 ε_rz] (r=x, z=y)  ∂_r u_r + u_r/r + ∂_z u_z    r
``three_dimensional``  [xx, yy, zz, √2 yz, √2 xz, √2 xy]        ∇·u                          1
=====================  =======================================  ===========================  =======

In the axisymmetric case the hoop component θθ occupies the zz slot of the 3 × 3 tensors passed
to the (isotropic, frame-indifferent) constitutive models. Every volume and boundary integrand
is multiplied by :attr:`Kinematics.weight` (r for axisymmetry; integrated totals per radian
must be multiplied by 2π for the full body).
"""

from __future__ import annotations

import math
from typing import Any, Literal

Hypothesis = Literal["plane_strain", "axisymmetric", "three_dimensional"]

_SQRT2 = math.sqrt(2.0)


class Kinematics:
    """Strain, divergence and integration weight for one mesh and modelling hypothesis."""

    def __init__(self, msh: Any, hypothesis: Hypothesis) -> None:
        import ufl

        self.msh = msh
        self.hypothesis = hypothesis
        self.dim = int(msh.geometry.dim)
        if (self.dim == 3) != (hypothesis == "three_dimensional"):
            raise ValueError(f"hypothesis {hypothesis!r} does not match a {self.dim}D mesh")
        self.n_mandel = 6 if self.dim == 3 else 4
        self._x = ufl.SpatialCoordinate(msh)

    @property
    def weight(self) -> Any:
        """Integration weight: r (= x[0]) for axisymmetry, otherwise 1."""
        return self._x[0] if self.hypothesis == "axisymmetric" else 1.0

    @property
    def radius(self) -> Any:
        return self._x[0]

    # ------------------------------------------------------------------ strain
    def strain3(self, u: Any) -> Any:
        """Full 3 × 3 small-strain tensor (UFL)."""
        import ufl

        e = ufl.sym(ufl.grad(u))
        if self.dim == 3:
            return e
        zz = u[0] / self._x[0] if self.hypothesis == "axisymmetric" else 0.0
        return ufl.as_matrix([[e[0, 0], e[0, 1], 0.0], [e[1, 0], e[1, 1], 0.0], [0.0, 0.0, zz]])

    def strain_mandel(self, u: Any) -> Any:
        """Strain as a Mandel vector of length :attr:`n_mandel` (UFL)."""
        return self.to_mandel(self.strain3(u))

    def divergence(self, u: Any) -> Any:
        """Volumetric strain ∇·u (with u_r/r in axisymmetry)."""
        import ufl

        div = ufl.div(u)
        if self.hypothesis == "axisymmetric":
            div = div + u[0] / self._x[0]
        return div

    # ------------------------------------------------------------------ Mandel algebra
    def to_mandel(self, a: Any) -> Any:
        """3 × 3 symmetric UFL tensor → Mandel vector (4 in 2D, 6 in 3D)."""
        import ufl

        if self.n_mandel == 4:
            return ufl.as_vector([a[0, 0], a[1, 1], a[2, 2], _SQRT2 * a[0, 1]])
        return ufl.as_vector(
            [a[0, 0], a[1, 1], a[2, 2], _SQRT2 * a[1, 2], _SQRT2 * a[0, 2], _SQRT2 * a[0, 1]]
        )

    def from_mandel(self, v: Any) -> Any:
        """Mandel vector → symmetric 3 × 3 UFL tensor (xz = yz = 0 in 2D)."""
        import ufl

        if self.n_mandel == 4:
            xy = v[3] / _SQRT2
            return ufl.as_matrix([[v[0], xy, 0.0], [xy, v[1], 0.0], [0.0, 0.0, v[2]]])
        yz, xz, xy = v[3] / _SQRT2, v[4] / _SQRT2, v[5] / _SQRT2
        return ufl.as_matrix([[v[0], xy, xz], [xy, v[1], yz], [xz, yz, v[2]]])

    def in_plane(self, a: Any) -> Any:
        """The dim × dim block of a 3 × 3 tensor (what enters the momentum balance)."""
        import ufl

        return ufl.as_matrix([[a[i, j] for j in range(self.dim)] for i in range(self.dim)])

    def identity_mandel(self) -> Any:
        """Mandel vector of the identity I."""
        import ufl

        return ufl.as_vector([1.0, 1.0, 1.0] + [0.0] * (self.n_mandel - 3))
