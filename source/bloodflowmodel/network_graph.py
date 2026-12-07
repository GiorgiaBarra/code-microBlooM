"""Network topology and vessel hierarchy helpers shared by the topological boundary conditions."""
import heapq
from collections import deque
from enum import IntEnum
from types import MappingProxyType

import numpy as np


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


def pressure_rank(vessel_types, node):
    """Relative pressure rank of a node (artery > capillary > vein); unknown vessel types count as capillaries."""
    return PRESSURE_RANK.get(int(vessel_types[node]), DEFAULT_PRESSURE_RANK)


def dijkstra(ctx, sources):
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


class GraphContext:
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

    def distances_from(self, vid):
        """
        Shortest-path distance from vid to every node (Dijkstra).

        Results are memoized, as the same source node is queried by several boundary-condition routines.
        The returned array is read-only: callers must not modify it in place.
        """
        vid = int(vid)

        cached = self.dist_cache.get(vid)
        if cached is not None:
            return cached

        dist = dijkstra(self, [vid])
        dist.setflags(write=False)
        self.dist_cache[vid] = dist
        return dist


def nodes_within_hops(ctx, subset_nodes, vertex_id, max_hops):
    """
    Breadth-First Search from vertex_id. Returns all nodes belonging
    to subset S that are reachable within max_hops edges, together
    with their topological (hop) distance.

    :param ctx: GraphContext with the precomputed adjacency
    :param subset_nodes: the nodes that make up subset S
    :return: (neighbors, hop_distances)
    """
    subset = set(subset_nodes)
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


def validate_vessel_types(flownetwork):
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


def compute_pressure_potential(vessel_types, ctx):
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
    dist_to_artery = dijkstra(ctx, np.flatnonzero(vessel_types == VesselType.ARTERY).tolist())
    dist_to_vein = dijkstra(ctx, np.flatnonzero(vessel_types == VesselType.VEIN).tolist())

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
