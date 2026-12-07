"""Minimal flow networks for testing BuildSystemSparseCsc without the full simulation setup."""
from types import MappingProxyType, SimpleNamespace

import numpy as np

from source.bloodflowmodel.build_system import BuildSystemSparseCsc


def make_network(edges, boundary, lengths=None, diameters=None, transmiss=None, vessel_type=None):
    """
    Build the part of a FlowNetwork that BuildSystemSparseCsc reads.

    :param edges: list of (u, v) node index pairs
    :param boundary: list of (node, boundary_type, value) triples
    :param lengths: edge lengths, 1 for every edge if omitted
    :param diameters: edge diameters, 1 for every edge if omitted
    :param transmiss: edge transmissibilities, 1 for every edge if omitted
    :param vessel_type: vessel type code per node, None if omitted
    :return: SimpleNamespace with the FlowNetwork attributes used to assemble the system
    """
    edge_list = np.array(edges, dtype=int)
    n_edges = len(edge_list)
    boundary_vs, boundary_type, boundary_val = zip(*boundary)

    def per_edge(values):
        return np.ones(n_edges) if values is None else np.array(values, dtype=float)

    return SimpleNamespace(
        nr_of_vs=int(edge_list.max()) + 1,
        xyz=np.zeros((int(edge_list.max()) + 1, 3)),
        edge_list=edge_list,
        length=per_edge(lengths),
        diameter=per_edge(diameters),
        transmiss=per_edge(transmiss),
        vessel_type=None if vessel_type is None else np.array(vessel_type, dtype=int),
        boundary_vs=np.array(boundary_vs, dtype=int),
        boundary_type=np.array(boundary_type, dtype=int),
        boundary_val=np.array(boundary_val, dtype=float),
        subset_nodes=None,
    )


def build_system(network, **parameters):
    """Run build_linear_system on the network and return the dense system matrix and right-hand side."""
    BuildSystemSparseCsc(MappingProxyType(parameters)).build_linear_system(network)
    return network.system_matrix.toarray(), network.rhs
