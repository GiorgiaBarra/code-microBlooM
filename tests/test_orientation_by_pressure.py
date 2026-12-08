"""Tests that the type 5 stencil edges can be oriented by the pressures of a first solution."""
import warnings

import numpy as np
import pytest

import source.bloodflowmodel.build_system as build_system_module
from source.bloodflowmodel.build_system import BoundaryType
from source.bloodflowmodel.network_graph import VesselType
from tests.network_factory import build_system, make_network

FIXED_PRESSURE = BoundaryType.FIXED_PRESSURE
FIXED_FLOW_RATE = BoundaryType.FIXED_FLOW_RATE
GRADIENT = BoundaryType.GRADIENT_EXTRAPOLATION
ARTERY, VEIN = VesselType.ARTERY, VesselType.VEIN
CHAIN6 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]

# The artery 5 -> 1 -> 2 -> 3 leaves through the vein 4. The edge (1, 4) is short but almost closed, so the topological
# potential takes node 1 for a node close to the vein, while the pressure of node 1 is in fact the highest one.
MISLEADING_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 4), (1, 5)]


def misleading_network():
    return make_network(
        MISLEADING_EDGES,
        [(0, GRADIENT, 0.0), (4, FIXED_PRESSURE, 1.0), (5, FIXED_FLOW_RATE, 1.0)],
        lengths=[1, 1, 1, 1, 0.1, 1], transmiss=[1, 1, 1, 1, 1e-6, 1], vessel_type=[ARTERY] * 4 + [VEIN, ARTERY])


def chain_network():
    return make_network(CHAIN6, [(0, GRADIENT, 0.0), (6, FIXED_PRESSURE, 0.0)], vessel_type=[ARTERY] * 6 + [VEIN])


def test_orienting_by_pressure_is_off_by_default_and_never_solves_the_system(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the system must not be solved while assembling it")
    monkeypatch.setattr(build_system_module, "spsolve", fail)
    build_system(misleading_network(), max_hops=3)
    build_system(misleading_network(), max_hops=3, orient_by_pressure=False)


def test_topological_orientation_can_contradict_the_pressures():
    matrix, rhs = build_system(misleading_network(), max_hops=3)
    pressure = np.linalg.solve(matrix, rhs)
    assert pressure[0] == pytest.approx(pressure[1])  # the gradient drop cancels out, the exit is not below node 1


def test_orienting_by_pressure_puts_the_exiting_artery_below_its_anchor():
    matrix, rhs = build_system(misleading_network(), max_hops=3, orient_by_pressure=True)
    pressure = np.linalg.solve(matrix, rhs)
    assert pressure[0] < pressure[1] - 0.1


def test_orienting_by_pressure_leaves_a_consistent_network_unchanged():
    plain, plain_rhs = build_system(chain_network(), max_hops=4)
    oriented, oriented_rhs = build_system(chain_network(), max_hops=4, orient_by_pressure=True)
    assert oriented == pytest.approx(plain)
    assert oriented_rhs == pytest.approx(plain_rhs)


def test_orienting_by_pressure_solves_nothing_without_type_5_boundaries(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("no type 5 boundary, nothing to orient")
    monkeypatch.setattr(build_system_module, "spsolve", fail)
    network = make_network(CHAIN6, [(0, FIXED_PRESSURE, 1.0), (6, FIXED_PRESSURE, 0.0)],
                           vessel_type=[ARTERY] * 6 + [VEIN])
    build_system(network, orient_by_pressure=True)


def test_orienting_by_pressure_reports_a_stencil_shortfall_only_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_system(chain_network(), max_hops=2, min_stencil_edges=10, max_hops_limit=4, orient_by_pressure=True)
    assert len([w for w in caught if "stayed below the minimum" in str(w.message)]) == 1


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_orient_by_pressure_must_be_a_boolean(value):
    with pytest.raises(ValueError, match="orient_by_pressure must be True or False"):
        build_system(chain_network(), orient_by_pressure=value)


def count_solves(monkeypatch):
    """Count the solutions made while assembling the system."""
    calls = []
    real_spsolve = build_system_module.spsolve

    def counting(*args, **kwargs):
        calls.append(1)
        return real_spsolve(*args, **kwargs)
    monkeypatch.setattr(build_system_module, "spsolve", counting)
    return calls


def test_orientation_passes_default_to_two(monkeypatch):
    calls = count_solves(monkeypatch)
    build_system(misleading_network(), max_hops=3, orient_by_pressure=True)
    assert len(calls) == 2


@pytest.mark.parametrize("passes", [1, 3, 5])
def test_orientation_passes_sets_the_number_of_solutions(monkeypatch, passes):
    calls = count_solves(monkeypatch)
    build_system(misleading_network(), max_hops=3, orient_by_pressure=True, orientation_passes=passes)
    assert len(calls) == passes


@pytest.mark.parametrize("value", [0, -1, 1.5, "2", True, None])
def test_orientation_passes_must_be_an_integer_of_at_least_one(value):
    with pytest.raises(ValueError, match="orientation_passes must be an integer of at least 1"):
        build_system(chain_network(), orientation_passes=value)
