"""Tests of the correction of negative pressures at type 5 boundary nodes."""
import warnings
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from source.bloodflowmodel.negative_pressure_correction import (
    DEFAULT_MAX_CORRECTIONS, DEFAULT_PRESSURE_FLOOR, read_settings, solve_with_pressure_floor, warn_about_corrections,
)
from source.bloodflowmodel.pressure_flow_solver import PressureFlowSolverSparseDirect

GRADIENT = 5
FIXED_PRESSURE = 1


def diagonal_system(rhs):
    """Unit matrix, so that the pressure of every node is its right-hand side."""
    return csc_matrix(np.eye(len(rhs))), np.array(rhs, dtype=float)


def test_a_solution_without_negative_candidates_is_returned_as_it_is():
    matrix, rhs = diagonal_system([3.0, 1.0, 2.0])
    result = solve_with_pressure_floor(matrix, rhs, [0, 1], floor=10.0, max_corrections=5)
    assert result.pressure == pytest.approx([3.0, 1.0, 2.0])
    assert result.corrected == [] and result.remaining == []


def test_a_negative_candidate_is_set_to_the_floor():
    matrix, rhs = diagonal_system([-5.0, 1.0, 2.0])
    result = solve_with_pressure_floor(matrix, rhs, [0], floor=10.0, max_corrections=5)
    assert result.pressure == pytest.approx([10.0, 1.0, 2.0])
    assert result.corrected == [(0, -5.0)]


def test_a_negative_pressure_at_a_node_that_is_not_a_candidate_is_left_alone():
    matrix, rhs = diagonal_system([1.0, -4.0, 2.0])
    result = solve_with_pressure_floor(matrix, rhs, [0], floor=10.0, max_corrections=5)
    assert result.pressure == pytest.approx([1.0, -4.0, 2.0])
    assert result.corrected == [] and result.remaining == []


def test_the_lowest_pressure_is_corrected_first():
    matrix, rhs = diagonal_system([-1.0, -5.0, 2.0])
    result = solve_with_pressure_floor(matrix, rhs, [0, 1], floor=10.0, max_corrections=5)
    assert result.corrected == [(1, -5.0), (0, -1.0)]
    assert result.pressure == pytest.approx([10.0, 10.0, 2.0])


def test_the_matrix_and_the_right_hand_side_of_the_caller_are_not_changed():
    matrix, rhs = diagonal_system([-5.0, 1.0])
    solve_with_pressure_floor(matrix, rhs, [0], floor=10.0, max_corrections=5)
    assert matrix.toarray() == pytest.approx(np.eye(2))
    assert rhs == pytest.approx([-5.0, 1.0])


def test_the_pressure_returned_includes_the_last_correction_when_the_maximum_is_reached():
    matrix, rhs = diagonal_system([-1.0, -5.0, 2.0])
    result = solve_with_pressure_floor(matrix, rhs, [0, 1], floor=10.0, max_corrections=1)
    assert result.pressure == pytest.approx([-1.0, 10.0, 2.0])
    assert result.corrected == [(1, -5.0)]
    assert result.remaining == [0]


def test_corrections_are_reported_in_one_warning_and_the_nodes_left_negative_in_another():
    matrix, rhs = diagonal_system([-1.0, -5.0, 2.0])
    result = solve_with_pressure_floor(matrix, rhs, [0, 1], floor=10.0, max_corrections=1)
    with pytest.warns(UserWarning) as caught:
        warn_about_corrections(result, 10.0, 1)
    messages = [str(w.message) for w in caught]
    assert len(messages) == 2
    assert "1 type 5 boundary node(s) had a negative pressure and were set to 10.0 Pa: 1 (-5.0 Pa)" in messages[0]
    assert "still have a negative pressure after 1 corrections: [0]" in messages[1]


def test_nothing_is_reported_when_nothing_was_corrected():
    matrix, rhs = diagonal_system([1.0, 2.0])
    result = solve_with_pressure_floor(matrix, rhs, [0], floor=10.0, max_corrections=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_about_corrections(result, 10.0, 1)


def test_settings_default_to_the_values_the_solver_always_used():
    settings = read_settings({})
    assert settings.enabled is True
    assert settings.floor == DEFAULT_PRESSURE_FLOOR == 1333.22
    assert settings.max_corrections == DEFAULT_MAX_CORRECTIONS == 20


@pytest.mark.parametrize("parameter, value", [
    ("negative_pressure_correction", "yes"), ("negative_pressure_correction", 1),
    ("pressure_floor", "1333"), ("pressure_floor", float("nan")), ("pressure_floor", float("inf")),
    ("pressure_floor", True), ("pressure_floor", None),
    ("max_pressure_corrections", 0), ("max_pressure_corrections", 2.5), ("max_pressure_corrections", True),
    ("max_pressure_corrections", "20"),
])
def test_invalid_settings_are_rejected(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        read_settings({parameter: value})


def solver_network(rhs):
    """Flow network with the unit system of rhs, where node 0 is a type 5 boundary node."""
    matrix, rhs = diagonal_system(rhs)
    return SimpleNamespace(system_matrix=matrix, rhs=rhs, boundary_vs=np.array([0, 2]),
                           boundary_type=np.array([GRADIENT, FIXED_PRESSURE]), pressure=None, iteration=0)


def solve(network, **parameters):
    PressureFlowSolverSparseDirect(MappingProxyType({"iterative_routine": 1, **parameters}))._solve_pressure(network)
    return network.pressure


def test_the_direct_solver_corrects_a_negative_type_5_pressure_with_a_warning():
    network = solver_network([-5.0, 1.0, 2.0])
    with pytest.warns(UserWarning, match=r"0 \(-5.0 Pa\)"):
        pressure = solve(network)
    assert pressure == pytest.approx([DEFAULT_PRESSURE_FLOOR, 1.0, 2.0])
    assert network.system_matrix.toarray() == pytest.approx(np.eye(3))


def test_the_direct_solver_uses_the_pressure_floor_parameter(recwarn):
    assert solve(solver_network([-5.0, 1.0, 2.0]), pressure_floor=500.0) == pytest.approx([500.0, 1.0, 2.0])


def test_the_direct_solver_leaves_the_pressure_alone_when_the_correction_is_off(recwarn):
    pressure = solve(solver_network([-5.0, 1.0, 2.0]), negative_pressure_correction=False)
    assert pressure == pytest.approx([-5.0, 1.0, 2.0])
    assert len(recwarn) == 0


def test_the_direct_solver_does_not_print(capsys):
    with pytest.warns(UserWarning):
        solve(solver_network([-5.0, 1.0, 2.0]))
    assert capsys.readouterr().out == ""


def test_the_direct_solver_rejects_invalid_settings_when_it_is_created():
    with pytest.raises(ValueError, match="max_pressure_corrections"):
        PressureFlowSolverSparseDirect(MappingProxyType({"iterative_routine": 1, "max_pressure_corrections": 0}))
