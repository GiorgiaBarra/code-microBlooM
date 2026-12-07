import numpy as np
import pytest

from source.bloodflowmodel.network_graph import (
    DEFAULT_PRESSURE_RANK, PRESSURE_RANK, GraphContext, VesselType, compute_pressure_potential, dijkstra,
    nodes_within_hops, pressure_rank, validate_vessel_types,
)
from tests.network_factory import make_network

ARTERY, CAPILLARY, VEIN = VesselType.ARTERY, VesselType.CAPILLARY, VesselType.VEIN
CHAIN = [(0, 1), (1, 2), (2, 3), (3, 4)]
ANY_BOUNDARY = [(0, 1, 0.0)]


def test_dijkstra_measures_path_length_from_the_nearest_source():
    network = make_network([(0, 1), (1, 2), (2, 3)], ANY_BOUNDARY, lengths=[1, 2, 3])
    ctx = GraphContext(network)
    assert dijkstra(ctx, [0]).tolist() == [0.0, 1.0, 3.0, 6.0]
    assert dijkstra(ctx, [0, 3]).tolist() == [0.0, 1.0, 3.0, 0.0]


def test_dijkstra_gives_infinity_to_unreachable_nodes():
    network = make_network([(0, 1), (2, 3)], ANY_BOUNDARY)
    assert dijkstra(GraphContext(network), [0]).tolist() == [0.0, 1.0, np.inf, np.inf]


def test_distances_from_a_node_are_memoized_and_read_only():
    ctx = GraphContext(make_network([(0, 1), (1, 2)], ANY_BOUNDARY, lengths=[1, 2]))
    distances = ctx.distances_from(0)
    assert distances.tolist() == [0.0, 1.0, 3.0]
    assert ctx.distances_from(0) is distances
    with pytest.raises(ValueError, match="read-only"):
        distances[0] = 5.0


def test_neighbour_lists_follow_the_edge_order():
    ctx = GraphContext(make_network([(0, 1), (2, 0), (0, 3)], ANY_BOUNDARY))
    assert ctx.neighbors[0] == [1, 2, 3]


def test_nodes_within_hops_returns_subset_nodes_with_their_hop_distance():
    ctx = GraphContext(make_network(CHAIN, ANY_BOUNDARY))
    nodes, hops = nodes_within_hops(ctx, [1, 2, 3, 4], 0, 2)
    assert nodes.tolist() == [1, 2]
    assert hops.tolist() == [1, 2]


def test_nodes_within_hops_leaves_out_nodes_outside_the_subset():
    ctx = GraphContext(make_network(CHAIN, ANY_BOUNDARY))
    nodes, _ = nodes_within_hops(ctx, [2, 4], 0, 3)
    assert nodes.tolist() == [2]


def test_nodes_within_hops_finds_nothing_beyond_max_hops():
    ctx = GraphContext(make_network(CHAIN, ANY_BOUNDARY))
    nodes, _ = nodes_within_hops(ctx, [4], 0, 2)
    assert nodes.size == 0


def test_unknown_vessel_types_rank_as_capillaries():
    vessel_types = np.array([ARTERY, VEIN, 9])
    assert [pressure_rank(vessel_types, n) for n in range(3)] == [PRESSURE_RANK[ARTERY], PRESSURE_RANK[VEIN],
                                                                  DEFAULT_PRESSURE_RANK]


def test_pressure_potential_grows_towards_the_arteries():
    network = make_network([(0, 1), (1, 2), (2, 3)], ANY_BOUNDARY)
    potential = compute_pressure_potential(np.array([ARTERY, CAPILLARY, CAPILLARY, VEIN]), GraphContext(network))
    assert potential.tolist() == [3.0, 1.0, -1.0, -3.0]


def test_a_complete_vessel_type_encoding_is_accepted():
    validate_vessel_types(make_network(CHAIN, ANY_BOUNDARY, vessel_type=[ARTERY, CAPILLARY, CAPILLARY, VEIN, VEIN]))


def test_vessel_type_codes_outside_the_encoding_are_rejected():
    network = make_network(CHAIN, ANY_BOUNDARY, vessel_type=[ARTERY, 7, CAPILLARY, VEIN, VEIN])
    with pytest.raises(ValueError, match="Unknown vessel type code"):
        validate_vessel_types(network)


def test_vessel_types_indexed_by_edge_instead_of_by_node_are_rejected():
    network = make_network(CHAIN, ANY_BOUNDARY, vessel_type=[ARTERY, CAPILLARY, CAPILLARY, VEIN])
    with pytest.raises(ValueError, match="indexed by edge instead of by node"):
        validate_vessel_types(network)
