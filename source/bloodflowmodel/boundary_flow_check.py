"""
Post-solve check that the flow enters or leaves the network at each boundary node in the direction its vessel
type calls for.

The check reads the solved pressure only, so it can be run on any network after a solve and does not print anything.
"""
from enum import Enum
from types import MappingProxyType
from typing import NamedTuple

from source.bloodflowmodel.build_system import BoundaryType
from source.bloodflowmodel.network_graph import GraphContext, VesselType


class FlowDirection(Enum):
    """Direction of the flow through a boundary node, seen from the network."""
    INFLOW = "inflow"
    OUTFLOW = "outflow"


# Conditions that impose a value (type 1 and 2) are free to be used on any vessel: arteries feed the network and
# veins drain it, whichever of the two types prescribes the value.
_IMPOSED_VALUE_DIRECTION = MappingProxyType({
    VesselType.ARTERY: FlowDirection.INFLOW,
    VesselType.VEIN: FlowDirection.OUTFLOW,
})

# Type 5 sits on vessels cut where the data stop, so the flow runs the other way round.
_CUT_VESSEL_DIRECTION = MappingProxyType({
    VesselType.ARTERY: FlowDirection.OUTFLOW,
    VesselType.VEIN: FlowDirection.INFLOW,
})

# Expected direction by boundary type and vessel type. A pair that is absent has no expected direction
# (type 3 and capillaries).
EXPECTED_DIRECTION = MappingProxyType({
    BoundaryType.FIXED_PRESSURE: _IMPOSED_VALUE_DIRECTION,
    BoundaryType.FIXED_FLOW_RATE: _IMPOSED_VALUE_DIRECTION,
    BoundaryType.GRADIENT_EXTRAPOLATION: _CUT_VESSEL_DIRECTION,
})


class NodeCheck(NamedTuple):
    """Outcome of the check at one boundary node. pressure_difference is P[node] - P[neighbor]."""
    node: int
    boundary_type: BoundaryType
    vessel_type: int
    neighbor: int
    expected: FlowDirection
    pressure_difference: float
    correct: bool


class BoundaryFlowReport(NamedTuple):
    """Checks made, and the boundary nodes left unchecked because no direction is expected there."""
    checks: list
    unchecked: list

    def summary(self):
        """Return {boundary_type: (number of correct checks, number of checks)}."""
        summary = {}
        for check in self.checks:
            correct, total = summary.get(check.boundary_type, (0, 0))
            summary[check.boundary_type] = (correct + check.correct, total + 1)
        return summary


def expected_direction(boundary_type, vessel_type):
    """Return the FlowDirection expected at a boundary node, or None when the pair has no expected direction."""
    return EXPECTED_DIRECTION.get(int(boundary_type), {}).get(int(vessel_type))


def _reference_neighbor(flownetwork, ctx, vertex_id):
    """
    Return the neighbour across the widest incident edge, looking first at neighbours of the node's own vessel type.
    Return None when the node has no neighbour.
    """
    vessel_type = flownetwork.vessel_type
    neighbors = ctx.neighbors.get(vertex_id, [])
    same_type = [n for n in neighbors if vessel_type[n] == vessel_type[vertex_id]]
    return max(same_type or neighbors, key=lambda n: flownetwork.diameter[ctx.edge_index_map[(vertex_id, n)]],
               default=None)


def check_boundary_flow_direction(flownetwork, pressure=None):
    """
    Check, at every boundary node, that the pressure drops in the direction its vessel type calls for.

    The flow enters the network at a node when its pressure is above the one of the reference neighbour, and leaves
    it when it is below. A node whose pressure equals its neighbour's carries no flow and counts as incorrect.

    :param flownetwork: flow network with vessel_type, boundary_vs, boundary_type and, unless given, pressure
    :param pressure: pressure per node, flownetwork.pressure if omitted
    :return: BoundaryFlowReport
    """
    if flownetwork.vessel_type is None:
        raise ValueError("The boundary flow check requires flownetwork.vessel_type, which is None.")

    pressure = flownetwork.pressure if pressure is None else pressure
    ctx = GraphContext(flownetwork)
    checks, unchecked = [], []
    for vertex_id, boundary_type in zip(flownetwork.boundary_vs, flownetwork.boundary_type):
        vertex_id = int(vertex_id)
        vessel_type = int(flownetwork.vessel_type[vertex_id])
        expected = expected_direction(boundary_type, vessel_type)
        neighbor = _reference_neighbor(flownetwork, ctx, vertex_id)
        if expected is None or neighbor is None:
            unchecked.append(vertex_id)
            continue

        difference = float(pressure[vertex_id] - pressure[neighbor])
        correct = difference > 0 if expected is FlowDirection.INFLOW else difference < 0
        checks.append(NodeCheck(vertex_id, BoundaryType(boundary_type), vessel_type, neighbor, expected,
                                difference, correct))
    return BoundaryFlowReport(checks, unchecked)
