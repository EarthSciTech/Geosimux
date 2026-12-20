# Independent transcriptions ("transcription" criterion)

`stage_a_independent.json`: a second, independent transcription (2026-11-02) of the equations,
coefficients and tables used by `fluids/equilibrium.py` and `fluids/brine.py`, made from page
images (220–300 dpi) of Spycher, Pruess & Ennis-King (2003), Spycher & Pruess (2005),
Batzle & Wang (1992) and Chabab et al. (2020), without access to the implementation. Its
`notes` list the ambiguities found in the sources. `tests/unit/test_fluid_equilibrium.py`
checks that every coefficient in the code equals this transcription.
