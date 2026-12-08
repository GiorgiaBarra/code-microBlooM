import pytest

from source.bloodflowmodel.build_system import BoundaryType
from source.bloodflowmodel.network_graph import VesselType
from tests.network_factory import build_system, make_network

FIXED_PRESSURE = BoundaryType.FIXED_PRESSURE
GRADIENT = BoundaryType.GRADIENT_EXTRAPOLATION
ARTERY, CAPILLARY, VEIN = VesselType.ARTERY, VesselType.CAPILLARY, VesselType.VEIN
CHAIN6 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]


def test_arterial_gradient_row_extrapolates_the_mean_pressure_drop_from_the_anchor_on():
    # P0 = P1 - mean of the drops P1-P2, P2-P3 and P3-P4, all oriented downstream, away from the artery end.
    network = make_network(CHAIN6, [(0, GRADIENT, 0.0), (6, FIXED_PRESSURE, 0.0)],
                           vessel_type=[ARTERY] * 6 + [VEIN])
    matrix, _ = build_system(network, max_hops=4)
    assert matrix[0] == pytest.approx([1.0, -2 / 3, 0.0, 0.0, -1 / 3, 0.0, 0.0])


def test_venous_gradient_row_has_the_opposite_sign():
    network = make_network(CHAIN6, [(0, FIXED_PRESSURE, 0.0), (6, GRADIENT, 0.0)],
                           vessel_type=[ARTERY, ARTERY] + [VEIN] * 5)
    matrix, _ = build_system(network, max_hops=4)
    assert matrix[6] == pytest.approx([0.0, 0.0, -1 / 3, 0.0, 0.0, -2 / 3, 1.0])


def gradient_network():
    return make_network(CHAIN6, [(0, GRADIENT, 0.0), (6, FIXED_PRESSURE, 0.0)], vessel_type=[ARTERY] * 6 + [VEIN])


def test_gradient_stencil_is_widened_until_it_has_the_minimum_edges():
    narrow, _ = build_system(gradient_network(), max_hops=2)
    widened, _ = build_system(gradient_network(), max_hops=2, min_stencil_edges=3, max_hops_limit=4)
    assert narrow[0] == pytest.approx([1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    assert widened[0] == pytest.approx([1.0, -2 / 3, 0.0, 0.0, -1 / 3, 0.0, 0.0])


def test_gradient_below_the_minimum_edges_at_the_limit_uses_what_it_has_and_warns():
    with pytest.warns(UserWarning, match=r"within 4 hops: node 0: 3 stencil edges \(minimum 10\)"):
        matrix, _ = build_system(gradient_network(), max_hops=2, min_stencil_edges=10, max_hops_limit=4)
    assert matrix[0] == pytest.approx([1.0, -2 / 3, 0.0, 0.0, -1 / 3, 0.0, 0.0])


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
    network = make_network(CHAIN6 + [(7, 8)], [(0, GRADIENT, 0.0), (6, FIXED_PRESSURE, 0.0), (8, FIXED_PRESSURE, 0.0)],
                           vessel_type=[ARTERY] * 6 + [VEIN, CAPILLARY, CAPILLARY])
    with pytest.raises(ValueError, match="Pressure potential is non-finite"):
        build_system(network)
