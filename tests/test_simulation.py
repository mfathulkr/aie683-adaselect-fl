"""Integration checks on the real data (skipped if data/ has not been prepared)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "split_manifest.npz").exists(),
                                reason="run scripts/prepare_data.py first")


@pytest.fixture(scope="module")
def sim():
    from adaselect.fl import Simulator
    return Simulator(ROOT / "data")


def test_updates_are_not_aliased_and_methods_differ(sim):
    from adaselect.fl import RunConfig
    a = sim.run(RunConfig(method="M1", attack="clean", seed=5, rounds=2))
    b = sim.run(RunConfig(method="M0", attack="A1", seed=5, rounds=2))
    c = sim.run(RunConfig(method="M1", attack="clean", seed=5, rounds=2))
    assert a.dev_acc == c.dev_acc  # deterministic for a fixed seed
    assert a.dev_acc != b.dev_acc  # method/attack change the trajectory
    assert a.attackers == b.attackers and a.client_sizes == b.client_sizes  # matched across methods


def test_diverged_run_stops_cleanly(sim):
    # An absurd learning rate breaks the global model; AdaSelect must not crash on
    # non-finite updates and the run must still report one accuracy per round.
    from adaselect.fl import RunConfig

    r = sim.run(RunConfig(method="M4", attack="A1", seed=5, rounds=3, lr=1e6))
    assert r.diverged_round is not None
    assert len(r.dev_acc) == 3
