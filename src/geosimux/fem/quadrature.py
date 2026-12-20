"""Mirror integration-point state into DOLFINx quadrature functions (docs/02 §3).

The :class:`geosimux.constitutive.state.StateStore` is the single source of truth. Forms read
quadrature ``Function`` objects; :meth:`QuadratureMirror.push` copies the chosen buffer
(trial or committed) into them before assembly. Ordering of store points is (cell, point) over
the *owned* cells; ghost values are filled by ``x.scatter_forward()``.

Tensors (per-point shape ``(3, 3)``) are stored as Mandel vectors whose length depends on the
mesh dimension (:func:`geosimux.core.tensors.to_mandel`): ``[xx, yy, zz, √2·xy]`` in 2D
(plane strain; xz = yz = 0) and ``[xx, yy, zz, √2·yz, √2·xz, √2·xy]`` in 3D.
:meth:`QuadratureMirror.tensor` rebuilds the full 3 × 3 UFL tensor for use in forms.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from geosimux.constitutive.state import StateStore
from geosimux.core.tensors import mandel_size, to_mandel

_SQRT2 = math.sqrt(2.0)


class QuadratureMirror:
    """DOLFINx functions mirroring the variables of one :class:`StateStore`.

    Parameters
    ----------
    store
        The integration-point store; ``store.n_points`` must equal (owned cells) × (points
        per cell).
    msh
        DOLFINx mesh (triangles, tetrahedra, quadrilaterals or hexahedra).
    degree
        Quadrature degree; must equal the ``quadrature_degree`` of every form using the
        mirrored functions.
    """

    def __init__(self, store: StateStore, msh: Any, degree: int) -> None:
        from dolfinx import fem

        from geosimux.fem.spaces import create_quadrature_space, quadrature_points_per_cell

        self.store = store
        self.msh = msh
        self.dim = int(msh.geometry.dim)
        self.n_mandel = mandel_size(self.dim)
        self.n_qp = quadrature_points_per_cell(msh, degree)
        n_owned_cells = msh.topology.index_map(msh.topology.dim).size_local
        if store.n_points != n_owned_cells * self.n_qp:
            raise ValueError(
                f"store has {store.n_points} points; mesh has {n_owned_cells} owned cells "
                f"× {self.n_qp} points"
            )
        self.functions: dict[str, Any] = {}
        self._dofs: dict[str, np.ndarray] = {}
        self._is_tensor: dict[str, bool] = {}
        for var in store.spec.variables:
            is_tensor = var.shape == (3, 3)
            shape = (self.n_mandel,) if is_tensor else var.shape
            space = create_quadrature_space(msh, shape, degree)
            self.functions[var.name] = fem.Function(space, name=var.name)
            self._is_tensor[var.name] = is_tensor
            # dofmap.list: (num_cells, dofs_per_cell); keep owned cells, (cell, point) order
            self._dofs[var.name] = np.asarray(space.dofmap.list)[:n_owned_cells].reshape(-1)

    def push(self, which: Literal["trial", "committed"] = "trial") -> None:
        """Copy the chosen state buffer into the quadrature functions and update ghosts."""
        view = self.store.trial_view() if which == "trial" else self.store.committed_view()
        for name, func in self.functions.items():
            values = np.asarray(view[name])
            if self._is_tensor[name]:
                values = to_mandel(values, self.dim)
            bs = func.function_space.dofmap.bs
            flat = values.reshape(len(self._dofs[name]), bs)
            idx = (self._dofs[name][:, None] * bs + np.arange(bs)[None, :]).reshape(-1)
            func.x.array[idx] = flat.reshape(-1)
            func.x.scatter_forward()

    def tensor(self, name: str) -> Any:
        """Full symmetric 3 × 3 UFL tensor rebuilt from the mirrored Mandel components."""
        import ufl

        if not self._is_tensor.get(name, False):
            raise KeyError(f"'{name}' is not a mirrored tensor variable")
        v = self.functions[name]
        if self.n_mandel == 4:
            xy = v[3] / _SQRT2
            return ufl.as_matrix([[v[0], xy, 0], [xy, v[1], 0], [0, 0, v[2]]])
        yz, xz, xy = v[3] / _SQRT2, v[4] / _SQRT2, v[5] / _SQRT2
        return ufl.as_matrix([[v[0], xy, xz], [xy, v[1], yz], [xz, yz, v[2]]])

    def in_plane(self, name: str) -> Any:
        """The ``dim × dim`` block of :meth:`tensor` (what enters the momentum balance)."""
        import ufl

        full = self.tensor(name)
        return ufl.as_matrix([[full[i, j] for j in range(self.dim)] for i in range(self.dim)])
