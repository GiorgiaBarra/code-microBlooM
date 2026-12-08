from types import MappingProxyType

import numpy as np
import pytest

from source.bloodflowmodel.build_system import BoundaryType, BuildSystemSparseCsc, _SparseRows
from tests.network_factory import build_system, make_network

CHAIN = [(0, 1), (1, 2), (2, 3), (3, 4)]
FIXED_PRESSURE = BoundaryType.FIXED_PRESSURE
FIXED_FLOW_RATE = BoundaryType.FIXED_FLOW_RATE
WEIGHTED_AVERAGE = BoundaryType.WEIGHTED_AVERAGE


def test_sparse_rows_returns_the_triplets_in_insertion_order():
    rows = _SparseRows()
    rows.add(3, 3, 1.0)
    rows.add(3, 1, -0.5)
    row, col, data = rows.arrays()
    assert row.tolist() == [3, 3]
    assert col.tolist() == [3, 1]
    assert data.tolist() == [1.0, -0.5]


def test_empty_sparse_rows_give_empty_arrays():
    row, col, data = _SparseRows().arrays()
    assert row.size == col.size == data.size == 0


def test_conservation_rows_of_interior_nodes_are_the_laplacian_rows():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 3.0), (4, FIXED_PRESSURE, 1.0)])
    matrix, rhs = build_system(network)
    assert matrix[1].tolist() == [-1.0, 2.0, -1.0, 0.0, 0.0]
    assert matrix[3].tolist() == [0.0, 0.0, -1.0, 2.0, -1.0]
    assert rhs.tolist() == [3.0, 0.0, 0.0, 0.0, 1.0]


def test_transmissibility_scales_the_conservation_rows():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 3.0), (4, FIXED_PRESSURE, 1.0)], transmiss=[2, 4, 4, 2])
    matrix, _ = build_system(network)
    assert matrix[1].tolist() == [-2.0, 6.0, -4.0, 0.0, 0.0]


def test_each_boundary_type_builds_its_own_row():
    network = make_network(CHAIN, [(0, FIXED_FLOW_RATE, 2.0), (2, WEIGHTED_AVERAGE, 0.5), (4, FIXED_PRESSURE, 1.0)])
    matrix, rhs = build_system(network)
    assert matrix[0].tolist() == [1.0, -1.0, 0.0, 0.0, 0.0]
    assert matrix[2].tolist() == [0.0, -0.5, 1.0, -0.5, 0.0]
    assert matrix[4].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert rhs.tolist() == [2.0, 0.0, 0.5, 0.0, 1.0]


def test_provided_reference_nodes_are_not_overwritten():
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 0.0), (4, FIXED_PRESSURE, 1.0)])
    network.subset_nodes = np.array([2, 3])
    matrix, _ = build_system(network)
    assert matrix[0].tolist() == [1.0, 0.0, -0.5, -0.5, 0.0]
    assert network.subset_nodes.tolist() == [2, 3]


def test_weighted_average_without_reference_nodes_is_rejected():
    network = make_network([(0, 1)], [(0, WEIGHTED_AVERAGE, 0.0), (1, FIXED_PRESSURE, 1.0)])
    with pytest.raises(ValueError, match="no subset nodes found"):
        build_system(network)


def test_inverse_distance_weights_favour_close_reference_nodes():
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 0.0), (4, FIXED_PRESSURE, 1.0)])
    matrix, _ = build_system(network, weight_type="inverse_distance")
    assert matrix[0] == pytest.approx([1.0, -6 / 11, -3 / 11, -2 / 11, 0.0])


def test_unknown_weight_type_is_rejected():
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 0.0), (4, FIXED_PRESSURE, 1.0)])
    with pytest.raises(ValueError, match="not recognized"):
        build_system(network, weight_type="bogus")


def test_unknown_weight_type_is_rejected_when_the_build_system_is_created():
    with pytest.raises(ValueError, match="not recognized"):
        BuildSystemSparseCsc(MappingProxyType({"weight_type": "bogus"}))


def test_network_without_a_fixed_pressure_node_is_rejected():
    network = make_network(CHAIN, [(0, FIXED_FLOW_RATE, 1.0), (4, WEIGHTED_AVERAGE, 0.0)])
    with pytest.raises(ValueError, match="no Type 1"):
        build_system(network)


def test_component_without_a_fixed_pressure_node_is_reported_with_its_size_and_nodes():
    network = make_network(CHAIN + [(5, 6), (6, 7)], [(0, FIXED_PRESSURE, 1.0), (4, FIXED_PRESSURE, 0.0)])
    with pytest.raises(ValueError, match=r"1 connected component\(s\) \(sizes: \[3\]\).*\[5, 6, 7\]"):
        build_system(network)


def test_edges_without_transmissibility_do_not_connect_a_component_to_its_anchor():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 1.0)], transmiss=[1, 0, 1, 1])
    with pytest.raises(ValueError, match=r"sizes: \[3\].*\[2, 3, 4\]"):
        build_system(network)


def test_every_component_with_a_fixed_pressure_node_is_accepted():
    network = make_network(CHAIN + [(5, 6)], [(0, FIXED_PRESSURE, 1.0), (6, FIXED_PRESSURE, 0.0)])
    build_system(network)


def test_weighted_average_is_widened_until_it_has_the_minimum_reference_nodes():
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 0.0), (4, FIXED_PRESSURE, 1.0)])
    matrix, _ = build_system(network, max_hops=1, min_reference_nodes=3, max_hops_limit=5)
    assert matrix[0] == pytest.approx([1.0, -1 / 3, -1 / 3, -1 / 3, 0.0])


def test_weighted_average_below_the_minimum_at_the_limit_uses_what_it_has_and_warns():
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 0.0), (4, FIXED_PRESSURE, 1.0)])
    with pytest.warns(UserWarning, match=r"within 2 hops: node 0: 2 reference nodes \(minimum 5\)"):
        matrix, _ = build_system(network, max_hops=1, min_reference_nodes=5, max_hops_limit=2)
    assert matrix[0] == pytest.approx([1.0, -0.5, -0.5, 0.0, 0.0])


def test_all_nodes_below_a_minimum_are_reported_in_one_warning():
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 0.0), (2, FIXED_PRESSURE, 1.0), (4, WEIGHTED_AVERAGE, 0.0)])
    with pytest.warns(UserWarning, match=r"2 boundary node\(s\)") as warning_list:
        build_system(network, max_hops=1, min_reference_nodes=2)
    assert len(warning_list) == 1


def test_no_warning_is_raised_when_the_minimum_is_reached(recwarn):
    network = make_network(CHAIN, [(0, WEIGHTED_AVERAGE, 0.0), (4, FIXED_PRESSURE, 1.0)])
    build_system(network, max_hops=2, min_reference_nodes=2)
    assert len(recwarn) == 0
