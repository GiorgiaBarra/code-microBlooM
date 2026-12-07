import numpy as np
import pytest

from source.bloodflowmodel.build_system import (
    BoundaryType, BuildSystemSparseCsc, DEFAULT_PRESSURE_RANK, PRESSURE_RANK, VesselType, _Anchor, _dijkstra,
    _GraphContext, _pressure_rank,
)
from tests.network_factory import build_system, make_network

FIXED_PRESSURE = BoundaryType.FIXED_PRESSURE
GRADIENT = BoundaryType.GRADIENT_EXTRAPOLATION
ARTERY, CAPILLARY, VEIN = VesselType.ARTERY, VesselType.CAPILLARY, VesselType.VEIN
CHAIN6 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]


def test_dijkstra_measures_path_length_from_the_nearest_source():
    network = make_network([(0, 1), (1, 2), (2, 3)], [(0, FIXED_PRESSURE, 0.0)], lengths=[1, 2, 3])
    ctx = _GraphContext(network)
    assert _dijkstra(ctx, [0]).tolist() == [0.0, 1.0, 3.0, 6.0]
    assert _dijkstra(ctx, [0, 3]).tolist() == [0.0, 1.0, 3.0, 0.0]


def test_dijkstra_gives_infinity_to_unreachable_nodes():
    network = make_network([(0, 1), (2, 3)], [(0, FIXED_PRESSURE, 0.0)])
    assert _dijkstra(_GraphContext(network), [0]).tolist() == [0.0, 1.0, np.inf, np.inf]


def test_unknown_vessel_types_rank_as_capillaries():
    vessel_types = np.array([ARTERY, VEIN, 9])
    assert [_pressure_rank(vessel_types, n) for n in range(3)] == [PRESSURE_RANK[ARTERY], PRESSURE_RANK[VEIN],
                                                                   DEFAULT_PRESSURE_RANK]


def test_edge_between_different_vessel_types_is_oriented_by_the_hierarchy():
    vessel_types = np.array([CAPILLARY, ARTERY])
    potential = np.array([10.0, -10.0])
    assert BuildSystemSparseCsc._orient_edge(0, 1, vessel_types, potential) == (0, 1)


def test_edge_between_equal_vessel_types_is_oriented_by_the_potential():
    vessel_types = np.array([ARTERY, ARTERY])
    assert BuildSystemSparseCsc._orient_edge(0, 1, vessel_types, np.array([1.0, 2.0])) == (0, 1)
    assert BuildSystemSparseCsc._orient_edge(0, 1, vessel_types, np.array([2.0, 1.0])) == (1, 0)


def test_anchor_is_the_widest_neighbour_of_the_same_vessel_type():
    network = make_network([(0, 1), (0, 2), (0, 3)], [(1, FIXED_PRESSURE, 0.0)], diameters=[1, 5, 9],
                           lengths=[2, 3, 4])
    vessel_types = np.array([ARTERY, ARTERY, ARTERY, VEIN])
    anchor = BuildSystemSparseCsc._find_anchor(network, 0, vessel_types, _GraphContext(network))
    assert anchor == _Anchor(node=2, edge_index=1, length=3.0)


def test_there_is_no_anchor_without_a_neighbour_of_the_same_vessel_type():
    network = make_network([(0, 1)], [(1, FIXED_PRESSURE, 0.0)])
    vessel_types = np.array([ARTERY, CAPILLARY])
    assert BuildSystemSparseCsc._find_anchor(network, 0, vessel_types, _GraphContext(network)) is None


def test_arterial_gradient_row_extrapolates_the_mean_pressure_drop_beyond_the_anchor():
    # P0 = P1 - mean of the drops P2-P3 and P3-P4, both oriented downstream, away from the artery end.
    network = make_network(CHAIN6, [(0, GRADIENT, 0.0), (6, FIXED_PRESSURE, 0.0)],
                           vessel_type=[ARTERY] * 6 + [VEIN])
    matrix, _ = build_system(network, max_hops=4)
    assert matrix[0].tolist() == [1.0, -1.0, 0.5, 0.0, -0.5, 0.0, 0.0]


def test_venous_gradient_row_has_the_opposite_sign():
    network = make_network(CHAIN6, [(0, FIXED_PRESSURE, 0.0), (6, GRADIENT, 0.0)],
                           vessel_type=[ARTERY, ARTERY] + [VEIN] * 5)
    matrix, _ = build_system(network, max_hops=4)
    assert matrix[6].tolist() == [0.0, 0.0, -0.5, 0.0, 0.5, -1.0, 1.0]


def test_gradient_row_keeps_epsilon_on_the_right_hand_side():
    network = make_network(CHAIN6, [(0, GRADIENT, 12.5), (6, FIXED_PRESSURE, 0.0)],
                           vessel_type=[ARTERY] * 6 + [VEIN])
    _, rhs = build_system(network, max_hops=4)
    assert rhs[0] == 12.5


def test_gradient_boundary_without_an_anchor_falls_back_to_the_weighted_average():
    network = make_network([(0, 1), (1, 2), (2, 3), (3, 4)], [(0, GRADIENT, 2.0), (4, FIXED_PRESSURE, 0.0)],
                           vessel_type=[ARTERY, CAPILLARY, CAPILLARY, VEIN, VEIN])
    matrix, rhs = build_system(network)
    assert matrix[0] == pytest.approx([1.0, -1 / 3, -1 / 3, -1 / 3, 0.0])
    assert rhs[0] == 2.0


def test_gradient_boundary_requires_vessel_types():
    network = make_network(CHAIN6, [(0, GRADIENT, 0.0), (6, FIXED_PRESSURE, 0.0)])
    with pytest.raises(ValueError, match="requires flownetwork.vessel_type"):
        build_system(network)


def test_gradient_boundary_requires_both_an_artery_and_a_vein():
    network = make_network(CHAIN6, [(0, GRADIENT, 0.0), (6, FIXED_PRESSURE, 0.0)], vessel_type=[ARTERY] * 7)
    with pytest.raises(ValueError, match="No VEIN node"):
        build_system(network)


@pytest.mark.filterwarnings("ignore:invalid value encountered in subtract")
def test_gradient_boundary_rejects_networks_with_parts_unreachable_from_arteries_or_veins():
    network = make_network(CHAIN6 + [(7, 8)], [(0, GRADIENT, 0.0), (6, FIXED_PRESSURE, 0.0)],
                           vessel_type=[ARTERY] * 6 + [VEIN, CAPILLARY, CAPILLARY])
    with pytest.raises(ValueError, match="Pressure potential is non-finite"):
        build_system(network)
