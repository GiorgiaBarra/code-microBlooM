import numpy as np
import pytest

from source.bloodflowmodel.boundary_flow_check import FlowDirection, check_boundary_flow_direction, expected_direction
from source.bloodflowmodel.build_system import BoundaryType
from source.bloodflowmodel.network_graph import VesselType
from tests.network_factory import make_network

CHAIN = [(0, 1), (1, 2), (2, 3), (3, 4)]
ARTERY_TO_VEIN = [VesselType.ARTERY, VesselType.ARTERY, VesselType.CAPILLARY, VesselType.VEIN, VesselType.VEIN]
FALLING = np.array([4.0, 3.0, 2.0, 1.0, 0.0])
RISING = FALLING[::-1]
FIXED_PRESSURE = BoundaryType.FIXED_PRESSURE
FIXED_FLOW_RATE = BoundaryType.FIXED_FLOW_RATE
WEIGHTED_AVERAGE = BoundaryType.WEIGHTED_AVERAGE
GRADIENT = BoundaryType.GRADIENT_EXTRAPOLATION
INFLOW = FlowDirection.INFLOW
OUTFLOW = FlowDirection.OUTFLOW


def chain(boundary):
    return make_network(CHAIN, boundary, vessel_type=ARTERY_TO_VEIN)


@pytest.mark.parametrize("boundary_type, vessel_type, expected", [
    (FIXED_PRESSURE, VesselType.ARTERY, INFLOW),
    (FIXED_FLOW_RATE, VesselType.ARTERY, INFLOW),
    (FIXED_PRESSURE, VesselType.VEIN, OUTFLOW),
    (FIXED_FLOW_RATE, VesselType.VEIN, OUTFLOW),
    (GRADIENT, VesselType.ARTERY, OUTFLOW),
    (GRADIENT, VesselType.VEIN, INFLOW),
    (FIXED_PRESSURE, VesselType.CAPILLARY, None),
    (GRADIENT, VesselType.CAPILLARY, None),
    (WEIGHTED_AVERAGE, VesselType.CAPILLARY, None),
    (WEIGHTED_AVERAGE, VesselType.ARTERY, None),
])
def test_expected_direction(boundary_type, vessel_type, expected):
    assert expected_direction(boundary_type, vessel_type) is expected


def test_fixed_pressure_at_both_ends_is_checked_by_vessel_type():
    report = check_boundary_flow_direction(chain([(0, FIXED_PRESSURE, 4.0), (4, FIXED_PRESSURE, 0.0)]), FALLING)
    assert report.summary() == {FIXED_PRESSURE: (2, 2)}


def test_fixed_flow_rate_is_checked_like_fixed_pressure():
    report = check_boundary_flow_direction(chain([(0, FIXED_FLOW_RATE, 1.0), (4, FIXED_PRESSURE, 0.0)]), FALLING)
    assert report.summary() == {FIXED_FLOW_RATE: (1, 1), FIXED_PRESSURE: (1, 1)}


def test_reversed_pressure_is_flagged():
    report = check_boundary_flow_direction(chain([(0, FIXED_PRESSURE, 0.0), (4, FIXED_PRESSURE, 4.0)]), RISING)
    assert [check.node for check in report.checks if not check.correct] == [0, 4]


def test_gradient_boundaries_expect_the_opposite_direction():
    network = chain([(0, GRADIENT, 0.0), (4, GRADIENT, 0.0)])
    assert check_boundary_flow_direction(network, RISING).summary() == {GRADIENT: (2, 2)}
    assert check_boundary_flow_direction(network, FALLING).summary() == {GRADIENT: (0, 2)}


def test_nodes_without_an_expected_direction_are_reported_apart():
    network = chain([(0, FIXED_PRESSURE, 4.0), (2, WEIGHTED_AVERAGE, 0.0), (4, FIXED_PRESSURE, 0.0)])
    report = check_boundary_flow_direction(network, FALLING)
    assert report.unchecked == [2]
    assert [check.node for check in report.checks] == [0, 4]


def test_check_records_the_pressure_difference_with_the_neighbor():
    report = check_boundary_flow_direction(chain([(0, FIXED_PRESSURE, 4.0)]), FALLING)
    assert report.checks[0].neighbor == 1
    assert report.checks[0].pressure_difference == 1.0


def test_equal_pressures_count_as_incorrect():
    report = check_boundary_flow_direction(chain([(0, FIXED_PRESSURE, 4.0)]), np.ones(5))
    assert report.summary() == {FIXED_PRESSURE: (0, 1)}


def test_pressure_defaults_to_the_one_of_the_network():
    network = chain([(0, FIXED_PRESSURE, 4.0)])
    network.pressure = FALLING
    assert check_boundary_flow_direction(network).summary() == {FIXED_PRESSURE: (1, 1)}


STAR = [(0, 1), (0, 2), (0, 3)]


@pytest.mark.parametrize("vessel_type, neighbor", [
    ([VesselType.ARTERY, VesselType.ARTERY, VesselType.CAPILLARY, VesselType.ARTERY], 3),
    ([VesselType.ARTERY, VesselType.VEIN, VesselType.CAPILLARY, VesselType.VEIN], 2),
])
def test_reference_neighbor_is_the_widest_edge_of_the_own_vessel_type_else_of_any_type(vessel_type, neighbor):
    network = make_network(STAR, [(0, FIXED_PRESSURE, 1.0)], diameters=[1.0, 5.0, 2.0], vessel_type=vessel_type)
    report = check_boundary_flow_direction(network, np.zeros(4))
    assert report.checks[0].neighbor == neighbor


def test_missing_vessel_type_is_rejected():
    network = make_network(CHAIN, [(0, FIXED_PRESSURE, 1.0)])
    with pytest.raises(ValueError, match="vessel_type"):
        check_boundary_flow_direction(network, FALLING)
