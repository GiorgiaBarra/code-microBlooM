"""
Boundary conditions whose pressure is not known but estimated from the nearby network:
type 3 (weighted average of nearby pressures) and type 5 (extrapolation of the local pressure gradient).
"""
import warnings
from typing import NamedTuple

import numpy as np

from source.bloodflowmodel.network_graph import (
    VesselType, compute_pressure_potential, nodes_within_hops, pressure_rank, validate_vessel_types,
)

# Default BFS radius, in edges, used to collect the reference nodes of type 3 and type 5 boundaries.
DEFAULT_MAX_HOPS = 5

# Distance kernels that weight the reference nodes of a boundary node.
WEIGHT_TYPES = ("uniform", "inverse_distance", "gaussian_euclidean")

# Number of edges of the boundary's own vessel type below which the type 5 stencil also accepts other vessel types.
MIN_SAME_TYPE_STENCIL_EDGES = 5

# Bounds on L_b / L_e, which rescales the pressure drop of a stencil edge to the length of the boundary edge.
STENCIL_LENGTH_RATIO_BOUNDS = (0.2, 2.0)

# Two end nodes of a stencil edge count as equal when their pressures differ by less than this fraction of the
# pressure range, and the topological potential then orders them instead (only used with a given pressure_potential).
PRESSURE_TIE_TOLERANCE = 1e-9


class _Anchor(NamedTuple):
    """The neighbour v1 of a type 5 boundary node that the gradient is extrapolated from, and the edge joining them."""
    node: int
    edge_index: int
    length: float


class TopologicalBoundaryBuilder:
    """
    Builds the matrix rows of the type 3 and type 5 boundary conditions.

    The rows replace the flow-conservation rows of the boundary nodes and are written into any object that
    exposes add(row, col, value), so this module does not depend on how the system matrix is assembled.
    """

    def __init__(self, max_hops=DEFAULT_MAX_HOPS, weight_type="uniform", gaussian_sigma=1.0,
                 min_reference_nodes=1, min_stencil_edges=1, max_hops_limit=None):
        """
        :param max_hops: BFS radius, in edges, used to collect the reference nodes of a boundary node
        :param weight_type: distance kernel of the reference nodes, one of WEIGHT_TYPES
        :param gaussian_sigma: sigma of the "gaussian_euclidean" kernel
        :param min_reference_nodes: reference nodes a weighted average should rest on
        :param min_stencil_edges: edges a type 5 gradient estimate should rest on
        :param max_hops_limit: largest BFS radius the search is widened to while a minimum is not reached,
                               max_hops if omitted (no widening)
        :raises ValueError: if weight_type is not one of WEIGHT_TYPES, a minimum is below 1 or max_hops_limit is
                            smaller than max_hops
        """
        if weight_type not in WEIGHT_TYPES:
            raise ValueError(f"Weight type '{weight_type}' not recognized! Choose one of {list(WEIGHT_TYPES)}.")
        max_hops_limit = max_hops if max_hops_limit is None else max_hops_limit
        if max_hops_limit < max_hops:
            raise ValueError(f"max_hops_limit ({max_hops_limit}) must not be smaller than max_hops ({max_hops}).")
        if min_reference_nodes < 1 or min_stencil_edges < 1:
            raise ValueError("min_reference_nodes and min_stencil_edges must be at least 1.")
        self._max_hops = max_hops
        self._max_hops_limit = max_hops_limit
        self._weight_type = weight_type
        self._gaussian_sigma = gaussian_sigma
        self._min_reference_nodes = min_reference_nodes
        self._min_stencil_edges = min_stencil_edges
        self._shortfalls = []  # (node, what was short, found, minimum) of the boundary nodes of the current call
        self._tie_potential = None  # topological potential that orders end nodes of equal pressure, current call
        self._tie_tolerance = 0.0

    @classmethod
    def from_parameters(cls, parameters):
        """
        Create the builder from the global simulation parameters (max_hops, weight_type, gaussian_sigma,
        min_reference_nodes, min_stencil_edges, max_hops_limit).
        """
        return cls(parameters.get("max_hops", DEFAULT_MAX_HOPS), parameters.get("weight_type") or "uniform",
                   parameters.get("gaussian_sigma", 1.0), parameters.get("min_reference_nodes", 1),
                   parameters.get("min_stencil_edges", 1), parameters.get("max_hops_limit"))

    def add_weighted_average_rows(self, flownetwork, vertices, values, ctx, constraint_rows, rhs):
        """
        Type 3: replace the row of each node by the weighted average of its reference nodes.

        :param vertices: ids of the type 3 boundary nodes
        :param values: epsilon of each node, added to the weighted average
        :param ctx: GraphContext of the network
        :param constraint_rows: collects the replacement rows, through add(row, col, value)
        :param rhs: right-hand side, updated in place
        """
        for vid, val in zip(vertices, values):
            self._weighted_average_row(flownetwork, vid, val, ctx, constraint_rows, rhs, strict=True)
        self._warn_about_shortfalls()

    def add_gradient_rows(self, flownetwork, vertices, values, ctx, constraint_rows, rhs, pressure_potential=None):
        """
        Type 5: replace the row of each node by its extrapolated gradient constraint, or by the weighted
        average of its reference nodes when no gradient stencil can be built.

        :param vertices: ids of the type 5 boundary nodes
        :param values: epsilon of each node, added to the extrapolated pressure
        :param ctx: GraphContext of the network
        :param constraint_rows: collects the replacement rows, through add(row, col, value)
        :param rhs: right-hand side, updated in place
        :param pressure_potential: value per node that orders the two ends of an edge between vessels of the same
                                   type, the higher end being at the higher pressure. The topological potential
                                   (distance to veins minus distance to arteries) if omitted; the pressures of an
                                   earlier solution can be given instead
        """
        if len(vertices) == 0:
            return

        validate_vessel_types(flownetwork)
        vessel_types = np.asarray(flownetwork.vessel_type).astype(int)
        topological_potential = compute_pressure_potential(vessel_types, ctx)
        if pressure_potential is None:
            pressure_potential = topological_potential
            self._tie_potential, self._tie_tolerance = None, 0.0
        else:
            self._tie_potential = topological_potential
            self._tie_tolerance = PRESSURE_TIE_TOLERANCE * float(np.ptp(pressure_potential))

        for vid, val in zip(vertices, values):
            vid = int(vid)
            coeffs = self._compute_hierarchical_gradient_coeffs(flownetwork, vid, pressure_potential, vessel_types, ctx)
            if coeffs is None:
                self._add_weighted_average_fallback(flownetwork, vid, val, ctx, constraint_rows, rhs)
                continue

            for node_id, coeff in coeffs.items():
                if coeff != 0.0:
                    constraint_rows.add(vid, int(node_id), coeff)
            rhs[vid] = val
        self._warn_about_shortfalls()

    def _compute_weight_by_dist(self, path_length):
        """Weight of a reference node at the given path length from the boundary node, by the configured kernel."""
        if self._weight_type == "uniform":
            return 1.0

        if self._weight_type == "inverse_distance":
            if path_length <= 0:
                return 1.0
            return 1.0 / path_length

        # "gaussian_euclidean", the only kernel left once the weight type has been validated
        return np.exp(-path_length ** 2 / (2 * self._gaussian_sigma ** 2))

    def _weighted_average_row(self, flownetwork, vid, val, ctx, constraint_rows, rhs, strict):
        """
        Add the matrix row enforcing  P[vid] = sum_n (w_n / W) * P[n] + val,
        i.e. vid is the weighted average of the subset nodes within max_hops, or within the wider radius
        needed to reach min_reference_nodes, up to max_hops_limit.

        Used both by the type 3 BC and as fallback for type 5 when no gradient
        stencil can be built.

        :param constraint_rows: collects the rows that replace conservation rows, through add(row, col, value)
        :param strict: if True, raise when no neighbour is found or when the
                       weights sum to zero; if False, return False and leave
                       the row untouched (legacy type 5 fallback behaviour).
        :return: True if a row was added, False otherwise.
        """
        vid = int(vid)

        neighbors = self._reference_nodes(flownetwork, vid, ctx)

        if len(neighbors) == 0:
            if strict:
                raise ValueError(
                    f"Node {vid} (type 3): no subset nodes found "
                    f"within {self._max_hops_limit} hops!"
                )
            return False
        if len(neighbors) < self._min_reference_nodes:
            self._shortfalls.append((vid, "reference nodes", len(neighbors), self._min_reference_nodes))

        dist_from_vid = ctx.distances_from(vid)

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

    def _add_weighted_average_fallback(self, flownetwork, vid, val, ctx, constraint_rows, rhs):
        """Replace a type 5 row by the type 3 weighted average, raising if even that cannot be built."""
        appended = self._weighted_average_row(
            flownetwork, vid, val, ctx, constraint_rows, rhs, strict=False
        )
        if not appended:
            raise ValueError(
                f"Node {vid} (type 5): neither a gradient stencil "
                f"nor a weighted-average fallback could be built "
                f"(no subset node within {self._max_hops_limit} hops, or all "
                f"weights are zero). Its matrix row would be "
                f"empty, making the system singular."
            )

    def _reference_nodes(self, flownetwork, vid, ctx):
        """
        Subset nodes within max_hops of vid, searched up to max_hops_limit hops while there are fewer than
        min_reference_nodes of them.
        """
        for hops in range(int(self._max_hops), int(self._max_hops_limit) + 1):
            neighbors, _ = nodes_within_hops(ctx, flownetwork.subset_nodes, vid, hops)
            if len(neighbors) >= self._min_reference_nodes:
                break
        return neighbors

    def _warn_about_shortfalls(self):
        """Warn once about the boundary nodes that stayed below a minimum even at max_hops_limit, and forget them."""
        if not self._shortfalls:
            return
        listed = "; ".join(f"node {vid}: {found} {what} (minimum {minimum})"
                           for vid, what, found, minimum in self._shortfalls[:10])
        more = "" if len(self._shortfalls) <= 10 else f"; and {len(self._shortfalls) - 10} more"
        warnings.warn(f"{len(self._shortfalls)} boundary node(s) stayed below the minimum within "
                      f"{self._max_hops_limit} hops: {listed}{more}.", stacklevel=3)
        self._shortfalls = []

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
        """Indices of the edges joining two stencil nodes, leaving out the boundary edge itself."""
        indices = []
        for i, (u, v) in enumerate(flownetwork.edge_list):
            u, v = int(u), int(v)
            if i == anchor.edge_index:
                continue
            if u not in stencil_nodes or v not in stencil_nodes:
                continue
            if float(flownetwork.length[i]) <= 0:
                continue
            indices.append(i)
        return indices

    @staticmethod
    def _orient_edge(u, v, vessel_types, potential, tie_potential=None, tie_tolerance=0.0):
        """
        Order the end nodes of an edge by pressure. The vessel hierarchy decides when the two vessel types
        differ, the pressure potential when they are equal.

        :param tie_potential: potential that orders the end nodes when their values of potential differ by no more
                              than tie_tolerance, so that nodes at the same pressure keep their topological order
        :return: (close_node, far_node), far_node being the one at higher pressure
        """
        rank_u = pressure_rank(vessel_types, u)
        rank_v = pressure_rank(vessel_types, v)
        if rank_u != rank_v:
            u_is_far = rank_u > rank_v
        else:
            difference = potential[u] - potential[v]
            if tie_potential is not None and abs(difference) <= tie_tolerance:
                difference = tie_potential[u] - tie_potential[v]
            u_is_far = difference >= 0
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

            close_node, far_node = self._orient_edge(u, v, vessel_types, potential, self._tie_potential,
                                                     self._tie_tolerance)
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

    def _stencil_edges_within(self, flownetwork, vid, anchor, hops, pressure_potential, vessel_types, ctx):
        """
        Oriented edges of the gradient stencil of vid made of the reference nodes within the given number of hops.
        Edges of vid's own vessel type are preferred; other types are used when there are too few of them.
        Return an empty list when there are fewer than two reference nodes or no usable edge.
        """
        neighbors, _ = nodes_within_hops(ctx, flownetwork.subset_nodes, vid, hops)
        if len(neighbors) < 2:
            return []
        stencil_nodes = {int(n) for n in neighbors} | {anchor.node}

        edge_indices = self._stencil_edge_indices(flownetwork, anchor, stencil_nodes)
        dist_from_vid = ctx.distances_from(vid)
        edges = self._stencil_edges(flownetwork, edge_indices, vessel_types, pressure_potential, dist_from_vid,
                                    only_vessel_type=vessel_types[vid])
        if len(edges) < MIN_SAME_TYPE_STENCIL_EDGES:
            edges = self._stencil_edges(flownetwork, edge_indices, vessel_types, pressure_potential, dist_from_vid,
                                        only_vessel_type=None)
        return edges

    def _compute_hierarchical_gradient_coeffs(self, flownetwork, vid, pressure_potential, vessel_types, ctx):
        """
        Row of the type 5 constraint of vid: its pressure is the pressure of its anchor extrapolated by the
        local pressure drop, estimated from the edges between the reference nodes within max_hops, or within the
        wider radius needed to reach min_stencil_edges, up to max_hops_limit.

        :param vessel_types: integer vessel type per node, already validated
        :return: {node: coefficient}, or None when no stencil can be built
        """
        vid = int(vid)

        anchor = self._find_anchor(flownetwork, vid, vessel_types, ctx)
        if anchor is None:
            return None

        edges = []
        for hops in range(int(self._max_hops), int(self._max_hops_limit) + 1):
            edges = self._stencil_edges_within(flownetwork, vid, anchor, hops, pressure_potential, vessel_types, ctx)
            if len(edges) >= self._min_stencil_edges:
                break
        if len(edges) == 0:
            return None
        if len(edges) < self._min_stencil_edges:
            self._shortfalls.append((vid, "stencil edges", len(edges), self._min_stencil_edges))

        return self._gradient_coefficients(vid, anchor, edges, is_vein=vessel_types[vid] == VesselType.VEIN)
