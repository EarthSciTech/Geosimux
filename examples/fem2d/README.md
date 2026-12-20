# Initial 2D FEM examples (design status)

The four FEM case files in `configs/cases/` are **validated configurations with
`status: design`**. They fix geometry, boundary conditions, loading and tolerances now, so the
solver phases that run them are judged against a target chosen before the code was
written. No FEM solve exists in the scaffold; running any of them is planned.

| Case file | Processes | Benchmark | Becomes runnable | What it proves |
| --- | --- | --- | --- | --- |
| `fem_lame_quarter_annulus.yaml` | M | B-05 Lamé cylinder | | P2 elasticity, Gmsh tags, rollers, pressure load; observed L² displacement order ≥ 1.9 with the default affine (order-1) boundary, order ≈ 3 only with second-order Gmsh geometry |
| `fem_terzaghi_column.yaml` | M, H | B-08 Terzaghi | | P2–P1 Taylor–Hood consolidation; no pressure oscillation for Δt above the measured Vermeer–Verruijt bound |
| `fem_mandel.yaml` | M, H | **B-09 Mandel — hard gate** | | genuine two-way H↔M coupling: the non-monotonic (Mandel–Cryer) centre pressure |
| `fem_cyclic_caprock_column.yaml` | M, H, T | experiment, not a benchmark | | numerical experiment: identical cycles run with every level of the nested family |

The three benchmark cases use `synthetic_poroelastic.yaml` (level L0), the elastic twin of the
creep material. Their closed forms assume no creep, so a creeping material would contaminate
them; a unit test enforces this.

## Geometry conventions (Gmsh models in `geosimux.geometry.gmsh_models`)

* `rectangle`: domain `[0, width] × [0, height]`; boundaries `left`, `right`, `bottom`, `top`;
  region `domain`; optional local refinement near one boundary.
* `quarter_annulus`: radii `r_inner`, `r_outer` in the first quadrant; boundaries `inner`,
  `outer`, `x_axis` (y = 0) and `y_axis` (x = 0); region `domain`.

The physical-group names are the boundary names used in the case files. Meshes are generated
in memory (`dolfinx.io.gmsh.model_to_mesh`, DOLFINx 0.11); nothing is read from `.msh` files.

## How to check them today

```bash
python -c "from geosimux.config.loader import load_case; print(load_case('configs/cases/fem_mandel.yaml').case.status)"
geosimux-check-env          # inside the container: builds a Gmsh rectangle, spaces, a patch test
```
