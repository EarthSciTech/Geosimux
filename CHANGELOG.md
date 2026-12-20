# Changelog

## 2026.1.0 (2026-12-20)

First public release.

- Constitutive family L0–L3 (thermoelasticity, Norton–Perzyna creep, isotropic and kinematic
  hardening with static recovery), Munson–Dawson salt creep, elasto-plastic, creep–plastic
  and damage models, with consistent tangents and a common state commit/rollback.
- Monolithic coupled THM finite element solver (2D, axisymmetric, 3D) on DOLFINx 0.11, with
  adaptive time stepping, wells, heterogeneous anisotropic regions, initial in-situ states,
  balances, checkpoint/restart and MPI.
- Faults and fractures by Heaviside enrichment: contact, friction, dilation, fracture flow
  and fracture–matrix exchange.
- Two-phase and compositional cell-centred flow (brine, CO₂, H₂, CH₄) coupled to mechanics,
  with thermal mode, dissolution, capillarity and liquid disappearance; optional GPU direct
  solver.
- Verification suite and committed benchmark baselines.
- Runnable case sets in `cases/`: porous viscoplastic cylinders under cyclic loading,
  sandstone and rock-salt specimens with two-phase flow through a split, comparisons with
  published laboratory creep tests, field-scale applications (shale fracture stage under
  cyclic gas injection, hydrogen storage in a salt cavern, claystone heater test and disposal
  drifts), and standalone column, 2D-flow, observability, time-integration and
  solute-transport models.
