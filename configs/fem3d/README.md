# 3D THM-creep example cases

Run one case with `geosimux-thm CASE.yaml --out DIR` (or `python -m geosimux.driver.fem3d`).
All values are SI (Pa, m, s, K, m³/s, W/m³). Materials are the **synthetic** files in
`configs/materials/`; nothing here is calibrated to a real site and no result from these cases
may be presented as field-realistic.

| File | Example | Content |
| --- | --- | --- |
| `cube_continuous_creep.yaml` | 1 | homogeneous cube, constant triaxial load, drained top, L2a caprock |
| `block_cyclic_loading.yaml` | 2 | cyclic lateral (confining) stress and out-of-phase pore-pressure cycling |
| `layered_formation.yaml` | 3 | three layers with different elastic, hydraulic, thermal and creep properties; gravity, geostatic stress with anisotropic K₀, geothermal gradient; pressurisation of the reservoir layer |
| `well_injection_L2a.yaml`, `well_injection_L1.yaml` | 4 | layered quarter-domain with a resolved vertical well, cyclic injection/withdrawal in the reservoir; caprock with (L2a) and without (L1) hardening |
| `clay_heater.yaml` | 5 | clay-rich formation around a heater (thermal and hydraulic disturbance, thermal pressurisation) |

Schema (keys used by `geosimux.driver.fem3d`):

- `geometry`: `{type: box, lengths, cells, cell}` or `{type: well_sector, r_well, r_outer,
  layer_tops, n_r, n_theta, n_z, z_bottom}`.
- `layers`: list of `{name, material, z_min, z_max, overrides}` (regions by elevation;
  `overrides` are `RockProperties` fields, e.g. `k_ratios`, `k_angles_deg`).
- `settings`: `fields`, `gravity`, `supg` (**required near wells**: Galerkin advection oscillates there, see the well cases), `reversible_coupling`, `dissipation_heating`,
  `lag_permeability`, `linear_solver` (`lu` | `fieldsplit`), `max_newton`, `line_search`.
- `initial`: `stress` (`uniform` with `tensor`, or `geostatic` with `z_surface`,
  `overburden_load`, `K0` or `K0_x`/`K0_y`, `azimuth_deg`), `pressure` (`uniform` with `value`,
  or `hydrostatic` with `p_surface`, `rho_f`), `temperature` (`uniform` or `gradient` with
  `T_surface`, `gradient`).
- `boundaries`: `name → {plane: [axis, value]} | {cylinder: radius}` with optional `z_range`.
- `conditions`: list of `{boundary, type, ...}` with `type` ∈ `roller` (`component`), `displacement` (`component`, `value`: number or waveform),
  `normal_load` (`value`: number, waveform or `initial` = traction σ₀·n), `pressure`,
  `temperature` (`value`, or `initial` with an optional uniform `increment` waveform added to the initial field), `fluid_flux`, `well_rate` (`value` = Q [m³/s] for the
  full well, > 0 injection; `r_well`, `open_length`), `heat_flux`, `convective` (`h`,
  `ambient`), `pressure_wall`.
- `sources`: `{type: heat_source, box: [[x0,x1],[y0,y1],[z0,z1]], power_density}` [W/m³], applied to the cells whose centre lies in the box (make the box cover whole cells).
- `time`: `t_end`, `dt_initial`, `dt_min`, `dt_max`, `max_dgamma`, `dt_after_breakpoint`.
- `output`: `fields` (bool), `every` (steps between field writes).
- `probes`: `{name, type: point|boundary_mean, field: M|H|T, component, point|boundary}`;
  `{name, type: state_mean, state, index, layer}` (signed layer mean of one state component)
  and `{name, type: state_vm_mean, state, layer}` (layer mean of the von Mises norm of a
  tensor state, e.g. the back stress X).

Waveforms: a number, or `{type: constant|piecewise|trapezoid|sinusoid, ...}`.
