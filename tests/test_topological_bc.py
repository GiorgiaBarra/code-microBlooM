import numpy as np
import pytest

from source.bloodflowmodel.network_graph import GraphContext, VesselType
from source.bloodflowmodel.topological_bc import TopologicalBoundaryBuilder, _Anchor
from tests.network_factory import make_network

ARTERY, CAPILLARY, VEIN = VesselType.ARTERY, VesselType.CAPILLARY, VesselType.VEIN
ANY_BOUNDARY = [(0, 1, 0.0)]
CHAIN5 = [(0, 1), (1, 2), (2, 3), (3, 4)]
CHAIN6 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]


class RowRecorder:
    """Stand-in for the matrix assembly: keeps the rows handed to the builder as {row: {column: value}}."""

    def __init__(self):
        self.rows = {}

    def add(self, row, col, value):
        self.rows.setdefault(row, {})[col] = value


def test_weights_follow_the_configured_kernel():
    assert TopologicalBoundaryBuilder(weight_type="uniform")._compute_weight_by_dist(4.0) == 1.0
    inverse = TopologicalBoundaryBuilder(weight_type="inverse_distance")
    assert inverse._compute_weight_by_dist(4.0) == 0.25
    assert inverse._compute_weight_by_dist(0.0) == 1.0
    gaussian = TopologicalBoundaryBuilder(weight_type="gaussian_euclidean", gaussian_sigma=2.0)
    assert gaussian._compute_weight_by_dist(2.0) == pytest.approx(np.exp(-0.5))


def test_unknown_weight_type_is_rejected_when_the_builder_is_created():
    with pytest.raises(ValueError, match="not recognized"):
        TopologicalBoundaryBuilder(weight_type="bogus")


def test_missing_weight_type_in_the_parameters_means_uniform():
    for parameters in ({}, {"weight_type": None}):
        assert TopologicalBoundaryBuilder.from_parameters(parameters)._compute_weight_by_dist(3.0) == 1.0


def test_parameters_set_the_search_radius_and_the_kernel():
    network = make_network(CHAIN5, ANY_BOUNDARY)
    network.subset_nodes = np.array([1, 2, 3])
    builder = TopologicalBoundaryBuilder.from_parameters({"max_hops": 2, "weight_type": "inverse_distance"})
    recorder = RowRecorder()
    builder.add_weighted_average_rows(network, [0], [0.0], GraphContext(network), recorder, np.zeros(5))
    assert recorder.rows[0] == pytest.approx({0: 1.0, 1: -2 / 3, 2: -1 / 3})


def test_weighted_average_rows_are_written_through_the_row_interface():
    network = make_network(CHAIN5, ANY_BOUNDARY)
    network.subset_nodes = np.array([1, 2, 3])
    recorder, rhs = RowRecorder(), np.zeros(5)
    TopologicalBoundaryBuilder(max_hops=2).add_weighted_average_rows(
        network, [0], [7.0], GraphContext(network), recorder, rhs)
    assert recorder.rows == {0: {0: 1.0, 1: -0.5, 2: -0.5}}
    assert rhs[0] == 7.0


def test_gradient_rows_are_written_through_the_row_interface():
    network = make_network(CHAIN6, [(6, 1, 0.0)], vessel_type=[ARTERY] * 6 + [VEIN])
    network.subset_nodes = np.array([1, 2, 3, 4, 5])
    recorder, rhs = RowRecorder(), np.zeros(7)
    TopologicalBoundaryBuilder(max_hops=4).add_gradient_rows(
        network, [0], [3.0], GraphContext(network), recorder, rhs)
    assert recorder.rows == {0: {0: 1.0, 1: pytest.approx(-2 / 3), 4: pytest.approx(-1 / 3)}}
    assert rhs[0] == 3.0


def test_gradient_rows_need_no_vessel_types_when_there_is_no_type_5_node():
    network = make_network(CHAIN5, ANY_BOUNDARY)
    recorder = RowRecorder()
    TopologicalBoundaryBuilder().add_gradient_rows(network, [], [], GraphContext(network), recorder, np.zeros(5))
    assert recorder.rows == {}


def test_edge_between_different_vessel_types_is_oriented_by_the_hierarchy():
    vessel_types = np.array([CAPILLARY, ARTERY])
    potential = np.array([10.0, -10.0])
    assert TopologicalBoundaryBuilder._orient_edge(0, 1, vessel_types, potential) == (0, 1)


def test_edge_between_equal_vessel_types_is_oriented_by_the_potential():
    vessel_types = np.array([ARTERY, ARTERY])
    assert TopologicalBoundaryBuilder._orient_edge(0, 1, vessel_types, np.array([1.0, 2.0])) == (0, 1)
    assert TopologicalBoundaryBuilder._orient_edge(0, 1, vessel_types, np.array([2.0, 1.0])) == (1, 0)


def test_anchor_is_the_widest_neighbour_of_the_same_vessel_type():
    network = make_network([(0, 1), (0, 2), (0, 3)], ANY_BOUNDARY, diameters=[1, 5, 9], lengths=[2, 3, 4])
    vessel_types = np.array([ARTERY, ARTERY, ARTERY, VEIN])
    anchor = TopologicalBoundaryBuilder._find_anchor(network, 0, vessel_types, GraphContext(network))
    assert anchor == _Anchor(node=2, edge_index=1, length=3.0)


def test_there_is_no_anchor_without_a_neighbour_of_the_same_vessel_type():
    network = make_network([(0, 1)], ANY_BOUNDARY)
    vessel_types = np.array([ARTERY, CAPILLARY])
    assert TopologicalBoundaryBuilder._find_anchor(network, 0, vessel_types, GraphContext(network)) is None


@pytest.mark.parametrize("parameters, message", [
    ({"min_reference_nodes": 0}, "at least 1"),
    ({"min_stencil_edges": 0}, "at least 1"),
    ({"max_hops": 4, "max_hops_limit": 3}, "must not be smaller than max_hops"),
])
def test_invalid_minimums_or_hops_limit_are_rejected(parameters, message):
    with pytest.raises(ValueError, match=message):
        TopologicalBoundaryBuilder.from_parameters(parameters)


def test_edge_between_nodes_at_the_same_pressure_keeps_the_topological_order():
    vessel_types = np.array([ARTERY, ARTERY])
    pressure, topological = np.array([5.0, 5.0 + 1e-12]), np.array([2.0, 1.0])
    assert TopologicalBoundaryBuilder._orient_edge(0, 1, vessel_types, pressure) == (0, 1)
    assert TopologicalBoundaryBuilder._orient_edge(0, 1, vessel_types, pressure, topological, 1e-9) == (1, 0)


def test_edge_between_nodes_at_different_pressures_ignores_the_topological_order():
    vessel_types = np.array([ARTERY, ARTERY])
    pressure, topological = np.array([5.0, 6.0]), np.array([2.0, 1.0])
    assert TopologicalBoundaryBuilder._orient_edge(0, 1, vessel_types, pressure, topological, 1e-9) == (0, 1)
