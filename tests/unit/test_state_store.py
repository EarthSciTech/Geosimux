import numpy as np
import pytest

from geosimux.constitutive.base import StateSpec, StateVariable
from geosimux.constitutive.state import StateStore
from geosimux.core.errors import StateProtocolError

SPEC = StateSpec(
    (StateVariable("X", (3, 3), "Pa", "back stress"), StateVariable("r", (), "-", "hardening", 0.5))
)


def test_initial_values_and_shapes():
    store = StateStore(SPEC, 4)
    view = store.committed_view()
    assert view["X"].shape == (4, 3, 3)
    assert np.all(view["r"] == 0.5)


def test_committed_arrays_are_read_only():
    store = StateStore(SPEC, 2)
    with pytest.raises(ValueError):
        store.committed_view()["r"][0] = 1.0
    with pytest.raises(TypeError):
        store.committed_view()["r"] = np.zeros(2)  # mapping proxy


def test_commit_and_rollback_protocol():
    store = StateStore(SPEC, 3)
    before = store.checksum()
    store.write_trial({"X": np.ones((3, 3, 3)), "r": np.full(3, 2.0)})
    assert store.checksum() == before  # trial never touches committed
    store.rollback()
    assert store.checksum() == before
    store.write_trial({"X": np.ones((3, 3, 3)), "r": np.full(3, 2.0)})
    store.commit()
    assert np.all(store.committed_view()["r"] == 2.0)
    assert store.checksum() != before


def test_commit_without_trial_is_an_error():
    store = StateStore(SPEC, 1)
    with pytest.raises(StateProtocolError, match="without write_trial"):
        store.commit()


def test_trial_validation():
    store = StateStore(SPEC, 2)
    with pytest.raises(StateProtocolError, match="missing"):
        store.write_trial({"X": np.zeros((2, 3, 3))})
    with pytest.raises(StateProtocolError, match="shape"):
        store.write_trial({"X": np.zeros((2, 3)), "r": np.zeros(2)})
    with pytest.raises(StateProtocolError, match="non-finite"):
        store.write_trial({"X": np.zeros((2, 3, 3)), "r": np.array([0.0, np.nan])})


def test_set_committed_only_before_first_commit():
    store = StateStore(SPEC, 2)
    store.set_committed("r", 0.25)
    assert np.all(store.committed_view()["r"] == 0.25)
    store.write_trial({"X": np.zeros((2, 3, 3)), "r": np.zeros(2)})
    store.commit()
    with pytest.raises(StateProtocolError):
        store.set_committed("r", 1.0)


def test_save_and_load_roundtrip(tmp_path):
    store = StateStore(SPEC, 2)
    store.write_trial({"X": np.arange(18.0).reshape(2, 3, 3), "r": np.array([1.0, 2.0])})
    store.commit()
    store.save(tmp_path / "state.npz")
    other = StateStore(SPEC, 2)
    other.load(tmp_path / "state.npz")
    assert other.checksum() == store.checksum()
