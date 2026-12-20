# NIST Chemistry WebBook reference values (MP-A1, MP-A2)

Retrieved 2026-11-02 from the NIST Chemistry WebBook, *Thermophysical Properties of Fluid
Systems* (https://webbook.nist.gov/chemistry/fluid/), isotherms at 1–40 MPa in steps of 3 MPa,
6 significant digits, default reference states. URL pattern:

    https://webbook.nist.gov/cgi/fluid.cgi?T=<T>&PLow=1&PHigh=40&PInc=3&Digits=6&ID=<ID>
      &Action=Load&Type=IsoTherm&TUnit=K&PUnit=MPa&DUnit=kg%2Fm3&HUnit=kJ%2Fkg
      &WUnit=m%2Fs&VisUnit=Pa*s&STUnit=N%2Fm&RefState=DEF

IDs: CO₂ C124389, H₂ C1333740, H₂O C7732185. The pages were read through a web tool that
converts them to text; the rows were then copied into these files. Repeated rows (the WebBook
prints a state several times when it is on a phase-label boundary) are kept once; saturation
rows are omitted.

Sources cited by the WebBook pages:
- CO₂: equation of state Span & Wagner (1996); viscosity Laesecke & Muzny (2017,
  J. Phys. Chem. Ref. Data 46, 013107); conductivity Huber, Sykioti, Assael & Perkins (2016,
  J. Phys. Chem. Ref. Data 45, 013102). Enthalpy reference: IIR (h = 200 kJ/kg, saturated liquid
  at 0 °C).
- H₂ (normal hydrogen): equation of state Leachman et al. (2009); viscosity Muzny, Huber &
  Kazakov (2013, J. Chem. Eng. Data 58, 969–979); conductivity Assael et al. (2011, J. Phys.
  Chem. Ref. Data 40, 033101).
- H₂O: IAPWS-95 (Wagner & Pruss 2002, J. Phys. Chem. Ref. Data 31, 387–535); viscosity Huber
  et al. (2009); conductivity Huber et al. (2012).

Because enthalpy reference states differ between sources, enthalpies are compared as
differences from the first row of each isotherm.
