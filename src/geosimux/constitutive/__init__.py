"""Constitutive models, integration-point state and the nested model family (spec 01 §D).

Every model implements :class:`geosimux.constitutive.base.ConstitutiveModel`: a pure,
vectorised update from committed state at ``t_n`` to trial state at ``t_{n+1}``. Models never
write to committed state; :class:`geosimux.constitutive.state.StateStore` enforces this.
"""
