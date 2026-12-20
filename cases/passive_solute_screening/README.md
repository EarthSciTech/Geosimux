# Passive-solute screening (1D radial)

A one-dimensional radial reduction of the traction-controlled cylinder (`lat=T0` of
`porous_viscoplastic_cylinder`): fields depend on the radius only, the axial strain is uniform
and follows from the axial force balance. It uses the production constitutive classes and the
amended parameters of the cylinder case. The flow solution is stored per step; passive solute
transport (nodal control volumes, implicit upwind advection, diffusion) is then computed for
several diffusivities and boundary conditions. The question is whether the recovery state
changes solute release beyond the extra fluid it expels.

```bash
R=results/passive_solute_screening; mkdir -p $R
D=cases/passive_solute_screening
for b in U M R; do CYL_AMEND=1 python3 -u $D/solute_radial.py flow law=L3 base=$b hw=4e-4 out=$R/L3_$b.npz; done
CYL_AMEND=1 python3 -u $D/solute_radial.py flow law=L2 base=U hw=4e-4 out=$R/L2_U.npz
CYL_AMEND=1 python3 -u $D/solute_radial.py flow law=L0 base=U hw=4e-4 out=$R/L0_U.npz
CYL_AMEND=1 python3 -u $D/solute_radial.py flow law=L3 base=U hw=8e-4 out=$R/L3_U_c.npz
CYL_AMEND=1 python3 -u $D/solute_radial.py flow law=L3 base=R hw=8e-4 out=$R/L3_R_c.npz
CYL_AMEND=1 python3 -u $D/solute_screen.py $R - $R/screen.json
```

`hw` is the first cell at the wall as a fraction of the radius. With `-` in place of the 3D
record, `solute_screen.py` skips the comparison of the radial reduction with the 3D runs and
reports the transport verification and the transport results.
