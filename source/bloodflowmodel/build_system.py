from abc import ABC, abstractmethod
from types import MappingProxyType
from collections import deque
import numpy as np
from scipy.sparse import csc_matrix
import heapq
from enum import IntEnum
from typing import NamedTuple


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



class VesselType(IntEnum):
    """
    Node type as stored in flownetwork.vessel_type.

    NOTE: despite the name, this array is indexed by NODE id (length
    nr_of_vs), not by edge id.
    """
    CAPILLARY = 2
    ARTERY = 3
    VEIN = 4


# Relative pressure ranking used to orient the gradient stencil:
# artery (high pressure) > capillary > vein (low pressure).
# Keys are vessel types, values are ranks: do not confuse the two.
PRESSURE_RANK = MappingProxyType({
    VesselType.ARTERY:    3,
    VesselType.CAPILLARY: 2,
    VesselType.VEIN:      1,
})

# Nodes whose type is not in PRESSURE_RANK are treated as capillaries.
DEFAULT_PRESSURE_RANK = PRESSURE_RANK[VesselType.CAPILLARY]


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

# Default BFS radius, in edges, used to collect the reference nodes of type 3 and type 5 boundaries.
DEFAULT_MAX_HOPS = 5

# Number of edges of the boundary's own vessel type below which the type 5 stencil also accepts other vessel types.
MIN_SAME_TYPE_STENCIL_EDGES = 5

# Bounds on L_b / L_e, which rescales the pressure drop of a stencil edge to the length of the boundary edge.
STENCIL_LENGTH_RATIO_BOUNDS = (0.2, 2.0)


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


class _Anchor(NamedTuple):
    """The neighbour v1 of a type 5 boundary node that the gradient is extrapolated from, and the edge joining them."""
    node: int
    edge_index: int
    length: float


def _pressure_rank(vessel_types, node):
    """Relative pressure rank of a node (artery > capillary > vein); unknown vessel types count as capillaries."""
    return PRESSURE_RANK.get(int(vessel_types[node]), DEFAULT_PRESSURE_RANK)


class _GraphContext:
    """
    Read-only view of the network topology, built once per
    build_linear_system() call and shared by all helper routines.

    IMPORTANT: the neighbour lists are built by iterating edge_list in its
    original order and appending (u->v) before (v->u) for each edge. Several
    routines (BFS discovery order, tie-breaking on vessel diameter) depend on
    this ordering, so it must not be changed (no sorting, no sets, no CSR).
    """

    __slots__ = ("n_nodes", "neighbors", "weighted_neighbors", "edge_index_map",
                 "dist_cache")

    def __init__(self, flownetwork):
        edge_list = flownetwork.edge_list
        length = flownetwork.length

        self.n_nodes = len(flownetwork.xyz)
        self.neighbors = {}           # {u: [v, ...]}
        self.weighted_neighbors = {}  # {u: [(v, L), ...]}
        self.edge_index_map = {}      # {(u, v): edge_index}

        for i, e in enumerate(edge_list):
            u, v = int(e[0]), int(e[1])
            L = float(length[i])

            self.neighbors.setdefault(u, []).append(v)
            self.neighbors.setdefault(v, []).append(u)

            self.weighted_neighbors.setdefault(u, []).append((v, L))
            self.weighted_neighbors.setdefault(v, []).append((u, L))

            # For parallel edges the LAST occurrence wins (unchanged behaviour).
            self.edge_index_map[(u, v)] = i
            self.edge_index_map[(v, u)] = i

        self.dist_cache = {}


def _dijkstra(ctx, sources):
    """Shortest-path length from the nearest source node to every node, inf where none can be reached."""
    dist = np.full(ctx.n_nodes, np.inf)
    heap = []
    for source in sources:
        dist[source] = 0.0
        heapq.heappush(heap, (0.0, source))

    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in ctx.weighted_neighbors.get(u, []):
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))

    return dist


class BuildSystemSparseCsc(BuildSystem):
    """
    Class for building a sparse linear system of equations (csc_matrix).
    """

    def _get_nodes_within_hops(self, flownetwork, vertex_id, max_hops, ctx):
        """
        Breadth-First Search from vertex_id. Returns all nodes belonging
        to subset S that are reachable within max_hops edges, together
        with their topological (hop) distance.

        :param ctx: _GraphContext with the precomputed adjacency
        :return: (neighbors, hop_distances)
        """
        subset = set(flownetwork.subset_nodes)
        vertex_id = int(vertex_id)

        visited = {vertex_id: 0}
        queue = deque([vertex_id])

        while queue:
            current = queue.popleft()
            current_dist = visited[current]

            if current_dist >= max_hops:
                continue

            for neighbor in ctx.neighbors.get(current, []):
                if neighbor not in visited:
                    visited[neighbor] = current_dist + 1
                    queue.append(neighbor)

        result_nodes = []
        result_dists = []
        for node, dist in visited.items():
            if node != vertex_id and node in subset:
                result_nodes.append(node)
                result_dists.append(dist)

        return np.array(result_nodes), np.array(result_dists)

    def _compute_dist_from_vid(self, vid, ctx):
        """
        Dijkstra: shortest-path distance from vid to every node.

        Results are memoized in ctx.dist_cache, as the same source node is
        queried by several boundary-condition routines. The returned array is
        read-only: callers must not modify it in place.
        """
        vid = int(vid)

        cached = ctx.dist_cache.get(vid)
        if cached is not None:
            return cached

        dist = _dijkstra(ctx, [vid])
        dist.setflags(write=False)
        ctx.dist_cache[vid] = dist
        return dist

    def _compute_weight_by_dist(self, path_length):
        weight_type = self._PARAMETERS.get("weight_type") or "uniform"

        if weight_type == "uniform":
            return 1.0

        elif weight_type == "inverse_distance":
            if path_length <= 0:
                return 1.0
            return 1.0 / path_length

        elif weight_type == "gaussian_euclidean":
            sigma = self._PARAMETERS.get("gaussian_sigma", 1.0)
            return np.exp(-path_length ** 2 / (2 * sigma ** 2))

        else:
            raise ValueError(
                f"Weight type '{weight_type}' not recognized!")

    def _weighted_average_row(self, flownetwork, vid, val, max_hops, ctx, constraint_rows, rhs, strict):
        """
        Add the matrix row enforcing  P[vid] = sum_n (w_n / W) * P[n] + val,
        i.e. vid is the weighted average of the subset nodes within max_hops.

        Used both by the type 3 BC and as fallback for type 5 when no gradient
        stencil can be built.

        :param constraint_rows: _SparseRows collecting the rows that replace conservation rows
        :param strict: if True, raise when no neighbour is found or when the
                       weights sum to zero; if False, return False and leave
                       the row untouched (legacy type 5 fallback behaviour).
        :return: True if a row was added, False otherwise.
        """
        vid = int(vid)

        neighbors, _ = self._get_nodes_within_hops(flownetwork, vid, max_hops, ctx)

        if len(neighbors) == 0:
            if strict:
                raise ValueError(
                    f"Node {vid} (type 3): no subset nodes found "
                    f"within {max_hops} hops!"
                )
            return False

        dist_from_vid = self._compute_dist_from_vid(vid, ctx)

        weights = np.array([
            self._compute_weight_by_dist(dist_from_vid[int(n)])
            for n in neighbors
        ])
        W = np.sum(weights)

        if W == 0:
            if strict:
                raise ValueError(
                    f"Node {vid} (type 3): sum of weights is zero!"
                )
            return False

        constraint_rows.add(vid, vid, 1.0)
        for neighbor, w in zip(neighbors, weights):
            constraint_rows.add(vid, int(neighbor), -w / W)

        rhs[vid] = val
        return True

    def _validate_vessel_types(self, flownetwork):
        """
        Fail loudly if flownetwork.vessel_type does not match the VesselType
        encoding. Only called when at least one type 5 BC is present, since
        that is the only consumer of vessel_type.
        """
        vt = getattr(flownetwork, "vessel_type", None)
        if vt is None:
            raise ValueError(
                "Type 5 BC requires flownetwork.vessel_type, which is None."
            )

        vt = np.asarray(vt)

        if vt.size != flownetwork.nr_of_vs:
            raise ValueError(
                f"vessel_type has length {vt.size} but the network has "
                f"{flownetwork.nr_of_vs} nodes "
                f"({len(flownetwork.edge_list)} edges): is it indexed by "
                f"edge instead of by node?"
            )

        present = {int(t) for t in np.unique(vt)}
        known = {int(t) for t in VesselType}

        unknown = present - known
        if unknown:
            raise ValueError(
                f"Unknown vessel type code(s) {sorted(unknown)} in the data; "
                f"VesselType declares {sorted(known)}. Update VesselType and "
                f"PRESSURE_RANK to match your encoding."
            )

        for required in (VesselType.ARTERY, VesselType.VEIN):
            if int(required) not in present:
                raise ValueError(
                    f"No {required.name} node (code {int(required)}) found "
                    f"in vessel_type: the pressure potential would be "
                    f"undefined (inf - inf = nan)."
                )


    @staticmethod
    def _compute_pressure_potential(vessel_types, ctx):
        """
        Pressure potential of every node:
            potential[node] = dist_to_vein[node] - dist_to_artery[node]

        High potential = close to an ARTERY node, far from a VEIN node
                         -> high pressure
        Low  potential = far from an ARTERY node, close to a VEIN node
                         -> low pressure

        Used to orient the gradient stencil between nodes of equal rank.

        :return: array of shape (n_nodes,), one value per node
        """
        dist_to_artery = _dijkstra(ctx, np.flatnonzero(vessel_types == VesselType.ARTERY).tolist())
        dist_to_vein = _dijkstra(ctx, np.flatnonzero(vessel_types == VesselType.VEIN).tolist())

        potential = dist_to_vein - dist_to_artery

        bad = ~np.isfinite(potential)
        if np.any(bad):
            idx = np.flatnonzero(bad)
            raise ValueError(
                f"Pressure potential is non-finite on {idx.size} node(s) "
                f"(e.g. {idx[:10].tolist()}): these nodes cannot reach an "
                f"artery and/or a vein, i.e. the network has disconnected "
                f"components."
            )

        return potential

    @staticmethod
    def _find_anchor(flownetwork, vid, vessel_types, ctx):
        """
        Find the anchor of the gradient extrapolation: among the neighbours of vid with its own vessel type,
        the one reached through the widest vessel.

        :return: _Anchor, or None when vid has no neighbour of its vessel type or the edge to it is unusable
        """
        candidates = [n for n in ctx.neighbors.get(vid, []) if vessel_types[int(n)] == vessel_types[vid]]
        if not candidates:
            return None

        anchor_node = candidates[0]
        widest = 0
        for n in candidates:
            edge_index = ctx.edge_index_map.get((vid, int(n)))
            if edge_index is not None:
                diameter = float(flownetwork.diameter[edge_index])
                if diameter > widest:
                    widest = diameter
                    anchor_node = n
        anchor_node = int(anchor_node)

        edge_index = ctx.edge_index_map.get((vid, anchor_node))
        if edge_index is None:
            return None
        length = float(flownetwork.length[edge_index])
        if length <= 0:
            return None
        return _Anchor(anchor_node, edge_index, length)

    @staticmethod
    def _stencil_edge_indices(flownetwork, anchor, stencil_nodes):
        """
        Indices of the edges joining two stencil nodes, leaving out the boundary edge itself and
        the edges touching the anchor.
        """
        indices = []
        for i, (u, v) in enumerate(flownetwork.edge_list):
            u, v = int(u), int(v)
            if i == anchor.edge_index or anchor.node in (u, v):
                continue
            if u not in stencil_nodes or v not in stencil_nodes:
                continue
            if float(flownetwork.length[i]) <= 0:
                continue
            indices.append(i)
        return indices

    @staticmethod
    def _orient_edge(u, v, vessel_types, potential):
        """
        Order the end nodes of an edge by pressure. The vessel hierarchy decides when the two vessel types
        differ, the pressure potential when they are equal.

        :return: (close_node, far_node), far_node being the one at higher pressure
        """
        rank_u = _pressure_rank(vessel_types, u)
        rank_v = _pressure_rank(vessel_types, v)
        u_is_far = rank_u > rank_v if rank_u != rank_v else potential[u] >= potential[v]
        return (v, u) if u_is_far else (u, v)

    def _stencil_edges(self, flownetwork, edge_indices, vessel_types, potential, dist_from_vid, only_vessel_type):
        """
        Oriented, weighted stencil edges as (close_node, far_node, edge_length, weight) tuples.

        :param only_vessel_type: keep only the edges whose two end nodes have this vessel type, or all if None
        """
        edges = []
        for i in edge_indices:
            u, v = int(flownetwork.edge_list[i][0]), int(flownetwork.edge_list[i][1])
            if only_vessel_type is not None and (
                    vessel_types[u] != only_vessel_type or vessel_types[v] != only_vessel_type):
                continue

            close_node, far_node = self._orient_edge(u, v, vessel_types, potential)
            weight_u = self._compute_weight_by_dist(dist_from_vid[u])
            weight_v = self._compute_weight_by_dist(dist_from_vid[v])
            edges.append((close_node, far_node, float(flownetwork.length[i]), (weight_u + weight_v) / 2.0))
        return edges

    @staticmethod
    def _gradient_coefficients(vid, anchor, edges, is_vein):
        """
        Coefficients of the matrix row  P[vid] - P[anchor] -+ sum_e c_e * (P[far_e] - P[close_e]),
        where c_e is the weight share of edge e, rescaled by the ratio of the boundary edge length to
        the length of e. The sign is flipped for veins, whose pressure rises towards the boundary.

        :return: {node: coefficient}, or None when the stencil weights sum to zero
        """
        total_weight = sum(weight for _, _, _, weight in edges)
        if total_weight == 0:
            return None

        coeffs = {vid: 1.0}
        coeffs[anchor.node] = coeffs.get(anchor.node, 0.0) - 1.0

        sign = -1.0 if is_vein else 1.0
        for close_node, far_node, edge_length, weight in edges:
            ratio = np.clip(anchor.length / edge_length, *STENCIL_LENGTH_RATIO_BOUNDS)
            c = ratio * weight / total_weight
            coeffs[far_node] = coeffs.get(far_node, 0.0) + sign * c
            coeffs[close_node] = coeffs.get(close_node, 0.0) - sign * c

        return coeffs

    def _compute_hierarchical_gradient_coeffs(self, flownetwork, vid, max_hops, pressure_potential, vessel_types,
                                              ctx):
        """
        Row of the type 5 constraint of vid: its pressure is the pressure of its anchor extrapolated by the
        local pressure drop, estimated from the edges between the reference nodes within max_hops.

        Edges of vid's own vessel type are preferred; other types are used when there are too few of them.

        :param vessel_types: integer vessel type per node, already validated
        :return: {node: coefficient}, or None when no stencil can be built
        """
        vid = int(vid)

        anchor = self._find_anchor(flownetwork, vid, vessel_types, ctx)
        if anchor is None:
            return None

        neighbors, _ = self._get_nodes_within_hops(flownetwork, vid, max_hops, ctx)
        if len(neighbors) < 2:
            return None
        stencil_nodes = {int(n) for n in neighbors} | {anchor.node}

        edge_indices = self._stencil_edge_indices(flownetwork, anchor, stencil_nodes)
        dist_from_vid = self._compute_dist_from_vid(vid, ctx)

        edges = self._stencil_edges(flownetwork, edge_indices, vessel_types, pressure_potential, dist_from_vid,
                                    only_vessel_type=vessel_types[vid])
        if len(edges) < MIN_SAME_TYPE_STENCIL_EDGES:
            edges = self._stencil_edges(flownetwork, edge_indices, vessel_types, pressure_potential, dist_from_vid,
                                        only_vessel_type=None)
        if len(edges) == 0:
            return None

        return self._gradient_coefficients(vid, anchor, edges, is_vein=vessel_types[vid] == VesselType.VEIN)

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

    def _add_weighted_average_rows(self, flownetwork, ctx, constraint_rows, rhs):
        """Type 3: replace the row of each node by the weighted average of its reference nodes."""
        max_hops = self._PARAMETERS.get("max_hops", DEFAULT_MAX_HOPS)
        vertices, values = _boundaries_of_type(flownetwork, BoundaryType.WEIGHTED_AVERAGE)
        for vid, val in zip(vertices, values):
            self._weighted_average_row(flownetwork, vid, val, max_hops, ctx, constraint_rows, rhs, strict=True)

    def _add_gradient_rows(self, flownetwork, ctx, constraint_rows, rhs):
        """
        Type 5: replace the row of each node by its extrapolated gradient constraint, or by the weighted
        average of its reference nodes when no gradient stencil can be built.
        """
        vertices, values = _boundaries_of_type(flownetwork, BoundaryType.GRADIENT_EXTRAPOLATION)
        if len(vertices) == 0:
            return

        self._validate_vessel_types(flownetwork)
        vessel_types = np.asarray(flownetwork.vessel_type).astype(int)
        pressure_potential = self._compute_pressure_potential(vessel_types, ctx)
        max_hops = self._PARAMETERS.get("max_hops", DEFAULT_MAX_HOPS)

        for vid, val in zip(vertices, values):
            vid = int(vid)
            coeffs = self._compute_hierarchical_gradient_coeffs(
                flownetwork, vid, max_hops, pressure_potential, vessel_types, ctx
            )
            if coeffs is None:
                self._add_weighted_average_fallback(flownetwork, vid, val, max_hops, ctx, constraint_rows, rhs)
                continue

            for node_id, coeff in coeffs.items():
                if coeff != 0.0:
                    constraint_rows.add(vid, int(node_id), coeff)
            rhs[vid] = val

    def _add_weighted_average_fallback(self, flownetwork, vid, val, max_hops, ctx, constraint_rows, rhs):
        """Replace a type 5 row by the type 3 weighted average, raising if even that cannot be built."""
        appended = self._weighted_average_row(
            flownetwork, vid, val, max_hops, ctx, constraint_rows, rhs, strict=False
        )
        if not appended:
            raise ValueError(
                f"Node {vid} (type 5): neither a gradient stencil "
                f"nor a weighted-average fallback could be built "
                f"(no subset node within {max_hops} hops, or all "
                f"weights are zero). Its matrix row would be "
                f"empty, making the system singular."
            )

    def build_linear_system(self, flownetwork):
        """
        Build a linear system of equations Ax = b for the pressure.

        Boundary condition types:
            Type 1: Fixed pressure
            Type 2: Fixed flow rate
            Type 3: Weighted average of nearby pressures + epsilon
            Type 5: Path gradient extrapolation + epsilon
        """
        ctx = _GraphContext(flownetwork)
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
        self._add_weighted_average_rows(flownetwork, ctx, constraint_rows, rhs)
        self._add_gradient_rows(flownetwork, ctx, constraint_rows, rhs)

        constraint_row, constraint_col, constraint_data = constraint_rows.arrays()
        flownetwork.system_matrix = csc_matrix(
            (np.append(data, constraint_data), (np.append(row, constraint_row), np.append(col, constraint_col))),
            shape=(flownetwork.nr_of_vs, flownetwork.nr_of_vs),
        )
        flownetwork.rhs = rhs
