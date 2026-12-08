import numpy as np
import pytest

from source.bloodflowmodel.build_system import BoundaryType
from source.bloodflowmodel.topological_bc import DEFAULT_MAX_HOPS
from tests.network_factory import build_system, make_network

CHAIN = [(0, 1), (1, 2), (2, 3), (3, 4)]
FIXED_PRESSURE = BoundaryType.FIXED_PRESSURE
FIXED_FLOW_RATE = BoundaryType.FIXED_FLOW_RATE
WEIGHTED_AVERAGE = BoundaryType.WEIGHTED_AVERAGE


def test_boundary_type_codes_are_the_documented_ones():
    assert [int(t) for t in BoundaryType] == [1, 2, 3, 5]


def test_unknown_boundary_type_is_rejected():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 1.0), (4, 4, 0.0)])
    with pytest.raises(ValueError, match="Unknown boundary_type"):
        build_system(network)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_missing_or_infinite_boundary_value_is_rejected(value):
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, value), (4, FIXED_PRESSURE, 0.0)])
    with pytest.raises(ValueError, match=r"non-finite boundary value at node\(s\) \[0\]"):
        build_system(network)


def test_duplicate_boundary_node_is_rejected():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 1.0), (0, FIXED_FLOW_RATE, 1.0), (4, FIXED_PRESSURE, 0.0)])
    with pytest.raises(ValueError, match="Duplicate boundary node"):
        build_system(network)


def test_nonpositive_edge_length_is_rejected():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 1.0), (4, FIXED_PRESSURE, 0.0)], lengths=[1, 0, 1, 1])
    with pytest.raises(ValueError, match="length <= 0"):
        build_system(network)


def test_nonfinite_transmissibility_is_rejected():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 1.0), (4, FIXED_PRESSURE, 0.0)],
                           transmiss=[1, np.inf, 1, 1])
    with pytest.raises(ValueError, match="non-finite transmissibility"):
        build_system(network)


def test_fixed_pressure_row_is_a_unit_row():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 3.0), (4, FIXED_PRESSURE, 1.0)])
    matrix, rhs = build_system(network)
    assert matrix[4].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert rhs[4] == 1.0


def test_fixed_flow_rate_keeps_the_conservation_row():
    network = make_network(CHAIN, [(0, FIXED_FLOW_RATE, 2.5), (4, FIXED_PRESSURE, 0.0)])
    matrix, rhs = build_system(network)
    assert matrix[0].tolist() == [1.0, -1.0, 0.0, 0.0, 0.0]
    assert rhs[0] == 2.5


def test_weighted_average_row_averages_the_reference_nodes_within_max_hops():
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 7.0), (4, FIXED_PRESSURE, 1.0)])
    matrix, rhs = build_system(network, max_hops=2)
    assert matrix[0].tolist() == [1.0, -0.5, -0.5, 0.0, 0.0]
    assert rhs[0] == 7.0


def test_max_hops_defaults_to_the_documented_value():
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 0.0), (4, FIXED_PRESSURE, 1.0)])
    matrix, _ = build_system(network)
    assert DEFAULT_MAX_HOPS == 5
    assert matrix[0] == pytest.approx([1.0, -1 / 3, -1 / 3, -1 / 3, 0.0])


def test_reference_nodes_are_the_non_boundary_nodes():
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 0.0), (4, FIXED_PRESSURE, 1.0)])
    build_system(network)
    assert network.subset_nodes.tolist() == [1, 2, 3]


def test_reference_nodes_are_not_computed_without_topological_boundaries():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 1.0), (4, FIXED_PRESSURE, 0.0)])
    build_system(network)
    assert network.subset_nodes is None
