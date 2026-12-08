from abc import ABC, abstractmethod
from types import MappingProxyType
from collections import deque
import numpy as np
from scipy.sparse import csc_matrix
from enum import IntEnum

from source.bloodflowmodel.network_graph import GraphContext
from source.bloodflowmodel.topological_bc import TopologicalBoundaryBuilder


class BuildSystem(ABC):
    """
    Abstract base class for the implementations related to building the linear system of equations
    """

    def __init__(self, PARAMETERS: MappingProxyType):
        """
        Constructor of BuildSystem.
        :param PARAMETERS: Global simulation parameters stored in an immutable dictionary.
        :type PARAMETERS: MappingProxyType (basically an immutable dictionary).
        """
        self._PARAMETERS = PARAMETERS

    @abstractmethod
    def build_linear_system(self, flownetwork):
        """
        Build a linear system of equations for the pressure and update the system matrix and right hand side in
        flownetwork.
        :param flownetwork: flow network object
        :type flownetwork: source.flow_network.FlowNetwork
        """


class BoundaryType(IntEnum):
    """
    Boundary condition code as stored in flownetwork.boundary_type.

    These codes are unrelated to VesselType, despite the overlapping numbers.
    Code 4 belonged to a discarded approach and is deliberately absent: it is
    rejected as an unknown boundary type.
    """
    FIXED_PRESSURE = 1
    FIXED_FLOW_RATE = 2
    WEIGHTED_AVERAGE = 3
    GRADIENT_EXTRAPOLATION = 5


# Boundary types whose value is estimated from nearby nodes (subset_nodes).
TOPOLOGICAL_BOUNDARY_TYPES = (BoundaryType.WEIGHTED_AVERAGE, BoundaryType.GRADIENT_EXTRAPOLATION)


class _SparseRows:
    """Accumulates the (row, column, value) triplets of the matrix rows that replace conservation rows."""

    def __init__(self):
        self._rows = []
        self._cols = []
        self._data = []

    def add(self, row, col, value):
        self._rows.append(row)
        self._cols.append(col)
        self._data.append(value)

    def arrays(self):
        """Return the accumulated triplets as (rows, columns, values) numpy arrays."""
        return np.array(self._rows, dtype=int), np.array(self._cols, dtype=int), np.array(self._data)


def _boundaries_of_type(flownetwork, boundary_type):
    """Return the vertex ids and the values of the boundary nodes that carry the given boundary type."""
    selected = flownetwork.boundary_type == boundary_type
    return flownetwork.boundary_vs[selected], flownetwork.boundary_val[selected]


class BuildSystemSparseCsc(BuildSystem):
    """
    Class for building a sparse linear system of equations (csc_matrix).
    """

    def __init__(self, PARAMETERS: MappingProxyType):
        """
        Constructor of BuildSystemSparseCsc.
        :param PARAMETERS: Global simulation parameters stored in an immutable dictionary.
        :type PARAMETERS: MappingProxyType (basically an immutable dictionary).
        :raises ValueError: if the weight_type parameter is not a known distance kernel.
        """
        super().__init__(PARAMETERS)
        self._topological = TopologicalBoundaryBuilder.from_parameters(PARAMETERS)

    def _check_type1_anchor_per_component(self, flownetwork, ctx, vs_type_1):
        """
        Raise if any connected component (built from edges with transmiss > 0)
        contains no Type 1 (fixed pressure) node. Without such an anchor, the
        component's pressure level is undetermined and the system matrix
        becomes singular.
        """
        transmiss = flownetwork.transmiss
        edge_list = flownetwork.edge_list

        adjacency = {}
        for i, e in enumerate(edge_list):
            if transmiss[i] <= 0:
                continue
            u, v = int(e[0]), int(e[1])
            adjacency.setdefault(u, []).append(v)
            adjacency.setdefault(v, []).append(u)

        anchored = set(int(v) for v in vs_type_1)
        visited = np.zeros(ctx.n_nodes, dtype=bool)
        unanchored_components = []

        for start in range(ctx.n_nodes):
            if visited[start]:
                continue
            component = []
            queue = deque([start])
            visited[start] = True
            while queue:
                node = queue.popleft()
                component.append(node)
                for neighbor in adjacency.get(node, []):
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)

            if len(component) > 1 and not any(n in anchored for n in component):
                unanchored_components.append(component)

        if unanchored_components:
            sizes = [len(c) for c in unanchored_components]
            example = unanchored_components[0][:5]
            raise ValueError(
                f"Found {len(unanchored_components)} connected component(s) "
                f"(sizes: {sizes}) with no Type 1 (fixed pressure) node. "
                f"The system matrix would be singular. Example node(s) from "
                f"one such component: {example}."
            )

    @staticmethod
    def _validate_boundary_data(flownetwork):
        """Raise ValueError if boundary_type holds an unknown code or a node carries more than one boundary."""
        boundary_types = flownetwork.boundary_type
        boundary_vertices = flownetwork.boundary_vs

        unknown = set(np.unique(boundary_types).tolist()) - {int(t) for t in BoundaryType}
        if unknown:
            raise ValueError(f"Unknown boundary_type(s) {sorted(unknown)} found.")

        _, counts = np.unique(boundary_vertices, return_counts=True)
        if np.any(counts > 1):
            dup_nodes = np.unique(boundary_vertices)[counts > 1]
            raise ValueError(
                f"Duplicate boundary node(s) found in boundary_vs: "
                f"{dup_nodes.tolist()}. Each node must have exactly one boundary_type."
            )

    @staticmethod
    def _validate_edge_data(flownetwork):
        """Raise ValueError if an edge has a non-positive length or a non-finite transmissibility."""
        if np.any(flownetwork.length <= 0):
            bad_edges = np.flatnonzero(flownetwork.length <= 0)
            raise ValueError(
                f"Found edge(s) with length <= 0 at index/indices {bad_edges.tolist()}."
            )

        if not np.all(np.isfinite(flownetwork.transmiss)):
            bad_edges = np.flatnonzero(~np.isfinite(flownetwork.transmiss))
            raise ValueError(
                f"Found non-finite transmissibility at edge index/indices "
                f"{bad_edges.tolist()}."
            )

    @staticmethod
    def _ensure_subset_nodes(flownetwork):
        """
        Default subset_nodes to all non-boundary nodes when a type 3 or type 5
        boundary needs reference nodes and none were provided.
        """
        needs_subset = np.any(np.isin(flownetwork.boundary_type, TOPOLOGICAL_BOUNDARY_TYPES))
        if needs_subset and flownetwork.subset_nodes is None:
            boundary_set = set(flownetwork.boundary_vs)
            flownetwork.subset_nodes = np.array(
                [n for n in range(flownetwork.nr_of_vs) if n not in boundary_set]
            )

    @staticmethod
    def _assemble_laplacian(flownetwork):
        """
        Return the (row, column, value) triplets of the flow-conservation matrix:
        every edge adds +transmiss to the two diagonal entries and -transmiss to the two off-diagonal ones.
        """
        edge_list = flownetwork.edge_list
        row = np.concatenate((edge_list, edge_list), axis=1).reshape(-1)
        col = np.concatenate((np.roll(edge_list, 1, axis=1), edge_list), axis=1).reshape(-1)
        data = np.vstack([flownetwork.transmiss] * 4).transpose()
        data[:, :2] *= -1
        return row, col, data.reshape(-1)

    @staticmethod
    def _add_fixed_pressure_rows(flownetwork, constraint_rows, rhs):
        """Type 1: replace the row of each node by the unit row of P[node] = value."""
        vertices, values = _boundaries_of_type(flownetwork, BoundaryType.FIXED_PRESSURE)
        for vid in vertices:
            constraint_rows.add(vid, vid, 1.0)
        rhs[vertices] = values

    @staticmethod
    def _set_flow_rates(flownetwork, rhs):
        """Type 2: keep the conservation row of each node and impose its net flow on the right-hand side."""
        vertices, values = _boundaries_of_type(flownetwork, BoundaryType.FIXED_FLOW_RATE)
        rhs[vertices] = values

    def _add_topological_rows(self, flownetwork, ctx, constraint_rows, rhs):
        """Types 3 and 5: replace the row of each node by a constraint estimated from the nearby network."""
        vertices, values = _boundaries_of_type(flownetwork, BoundaryType.WEIGHTED_AVERAGE)
        self._topological.add_weighted_average_rows(flownetwork, vertices, values, ctx, constraint_rows, rhs)
        vertices, values = _boundaries_of_type(flownetwork, BoundaryType.GRADIENT_EXTRAPOLATION)
        self._topological.add_gradient_rows(flownetwork, vertices, values, ctx, constraint_rows, rhs)

    def build_linear_system(self, flownetwork):
        """
        Build a linear system of equations Ax = b for the pressure.

        Boundary condition types:
            Type 1: Fixed pressure
            Type 2: Fixed flow rate
            Type 3: Weighted average of nearby pressures + epsilon
            Type 5: Path gradient extrapolation + epsilon
        """
        ctx = GraphContext(flownetwork)
        self._validate_boundary_data(flownetwork)
        self._validate_edge_data(flownetwork)
        self._ensure_subset_nodes(flownetwork)

        row, col, data = self._assemble_laplacian(flownetwork)
        rhs = np.zeros(flownetwork.nr_of_vs)

        # Every boundary node but the fixed-flow ones has its conservation row replaced by a constraint.
        replaced_vertices = flownetwork.boundary_vs[flownetwork.boundary_type != BoundaryType.FIXED_FLOW_RATE]
        data[np.isin(row, replaced_vertices)] = 0.0

        constraint_rows = _SparseRows()
        self._add_fixed_pressure_rows(flownetwork, constraint_rows, rhs)
        self._set_flow_rates(flownetwork, rhs)
        self._add_topological_rows(flownetwork, ctx, constraint_rows, rhs)

        constraint_row, constraint_col, constraint_data = constraint_rows.arrays()
        flownetwork.system_matrix = csc_matrix(
            (np.append(data, constraint_data), (np.append(row, constraint_row), np.append(col, constraint_col))),
            shape=(flownetwork.nr_of_vs, flownetwork.nr_of_vs),
        )
        flownetwork.rhs = rhs
