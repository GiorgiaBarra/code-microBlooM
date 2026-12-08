"""Tests for the direct pressure solver."""
from types import MappingProxyType

import pytest

from source.bloodflowmodel.pressure_flow_solver import PressureFlowSolverSparseDirect
from tests.network_factory import build_system, make_network

CHAIN = [(0, 1), (1, 2), (2, 3), (3, 4)]
FIXED_PRESSURE = 1


def solve_pressure(network, iterative_routine=1):
    """Assemble the system of the network and solve it with the direct solver."""
    build_system(network)
    network.pressure = None
    network.iteration = 0
    PressureFlowSolverSparseDirect(MappingProxyType({"iterative_routine": iterative_routine}))._solve_pressure(network)


def test_network_without_vessel_types_is_solved_silently(capsys):
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 4.0), (4, FIXED_PRESSURE, 0.0)])
    solve_pressure(network)
    assert network.pressure == pytest.approx([4.0, 3.0, 2.0, 1.0, 0.0])
    assert capsys.readouterr().out == ""
