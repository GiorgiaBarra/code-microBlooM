"""Tests that the csv and igraph readers deliver the boundary types 3 and 5 and the vessel types of a network."""
from types import MappingProxyType, SimpleNamespace

import igraph
import numpy as np
import pytest

from source.bloodflowmodel.build_system import BoundaryType
from source.fileio.read_network import ReadNetworkCsv, ReadNetworkIgraph
from tests.network_factory import build_system

FIXED_PRESSURE = BoundaryType.FIXED_PRESSURE
FIXED_FLOW_RATE = BoundaryType.FIXED_FLOW_RATE
WEIGHTED_AVERAGE = BoundaryType.WEIGHTED_AVERAGE
GRADIENT = BoundaryType.GRADIENT_EXTRAPOLATION
CHAIN = [(0, 1), (1, 2), (2, 3), (3, 4)]
VESSEL_TYPES = [3, 3, 2, 4, 4]

CSV_PARAMETERS = {
    "csv_diameter": "D", "csv_length": "L", "csv_edgelist_v1": "n1", "csv_edgelist_v2": "n2",
    "csv_coord_x": "x", "csv_coord_y": "y", "csv_coord_z": "z",
    "csv_boundary_vs": "nodeId", "csv_boundary_type": "boundaryType", "csv_boundary_value": "boundaryValue",
}
IGRAPH_PARAMETERS = {
    "ig_diameter": "diameter", "ig_length": "length", "ig_coord_xyz": "coords",
    "ig_boundary_type": "boundaryType", "ig_boundary_value": "boundaryValue",
}


def read_csv_network(tmp_path, vessel_type_column, boundary_rows=("0,1,4", "2,3,0", "4,5,0")):
    """Write a five-node chain to csv files and read it back."""
    vertex_lines = ["x,y,z" + (",vessel_type" if vessel_type_column else "")]
    for node, vessel_type in enumerate(VESSEL_TYPES):
        vertex_lines.append(f"{node},0,0" + (f",{vessel_type}" if vessel_type_column else ""))
    (tmp_path / "vertices.csv").write_text("\n".join(vertex_lines))
    (tmp_path / "edges.csv").write_text("n1,n2,D,L\n" + "\n".join(f"{u},{v},1,1" for u, v in CHAIN))
    (tmp_path / "boundaries.csv").write_text("nodeId,boundaryType,boundaryValue\n" + "\n".join(boundary_rows))
    parameters = dict(CSV_PARAMETERS, csv_path_vertex_data=str(tmp_path / "vertices.csv"),
                      csv_path_edge_data=str(tmp_path / "edges.csv"),
                      csv_path_boundary_data=str(tmp_path / "boundaries.csv"))
    network = SimpleNamespace(vessel_type=None)
    ReadNetworkCsv(MappingProxyType(parameters)).read(network)
    return network


def read_igraph_network(tmp_path, boundary_types, boundary_values=None, vessel_type=VESSEL_TYPES):
    """Write a five-node chain to an igraph pickle with the given vertex attributes and read it back."""
    graph = igraph.Graph(edges=CHAIN)
    graph.vs["coords"] = [[node, 0.0, 0.0] for node in range(5)]
    graph.vs["boundaryType"] = boundary_types
    graph.vs["boundaryValue"] = [None if t is None else 0.0 for t in boundary_types] \
        if boundary_values is None else boundary_values
    graph.es["diameter"] = [1.0] * len(CHAIN)
    graph.es["length"] = [1.0] * len(CHAIN)
    if vessel_type is not None:
        graph.vs["vessel_type"] = vessel_type
    path = tmp_path / "network.pkl"
    graph.write_pickle(str(path))
    network = SimpleNamespace(vessel_type=None)
    ReadNetworkIgraph(MappingProxyType(dict(IGRAPH_PARAMETERS, pkl_path_igraph=str(path)))).read(network)
    return network


def test_csv_reader_delivers_the_topological_boundary_types_and_the_vessel_types(tmp_path):
    network = read_csv_network(tmp_path, vessel_type_column=True)
    assert network.boundary_vs.tolist() == [0, 2, 4]
    assert network.boundary_type.tolist() == [FIXED_PRESSURE, WEIGHTED_AVERAGE, GRADIENT]
    assert network.vessel_type.tolist() == VESSEL_TYPES


def test_csv_reader_keeps_the_boundary_nodes_in_file_order(tmp_path):
    network = read_csv_network(tmp_path, vessel_type_column=False, boundary_rows=("4,5,0", "0,1,4"))
    assert network.boundary_vs.tolist() == [4, 0]
    assert network.boundary_type.tolist() == [GRADIENT, FIXED_PRESSURE]


def test_csv_reader_leaves_the_vessel_type_unset_without_its_column(tmp_path):
    assert read_csv_network(tmp_path, vessel_type_column=False).vessel_type is None


def test_igraph_reader_delivers_the_topological_boundary_types(tmp_path):
    network = read_igraph_network(tmp_path, [FIXED_PRESSURE, None, WEIGHTED_AVERAGE, None, GRADIENT])
    assert network.boundary_vs.tolist() == [0, 2, 4]
    assert network.boundary_type.tolist() == [FIXED_PRESSURE, WEIGHTED_AVERAGE, GRADIENT]
    assert network.boundary_val.tolist() == [0.0, 0.0, 0.0]


def test_igraph_reader_delivers_integer_types_and_float_values(tmp_path):
    network = read_igraph_network(tmp_path, [FIXED_PRESSURE, None, None, None, FIXED_FLOW_RATE],
                                  boundary_values=[4, None, None, None, 1])
    assert network.boundary_type.dtype.kind == "i"
    assert network.boundary_val.dtype.kind == "f"
    assert network.boundary_val.tolist() == [4.0, 1.0]


def test_igraph_reader_ignores_vertices_without_a_known_boundary_code(tmp_path):
    network = read_igraph_network(tmp_path, [FIXED_PRESSURE, 0, 4, None, FIXED_FLOW_RATE])
    assert network.boundary_vs.tolist() == [0, 4]


def test_igraph_reader_delivers_the_vessel_types(tmp_path):
    network = read_igraph_network(tmp_path, [FIXED_PRESSURE, None, None, None, None])
    assert network.vessel_type.tolist() == VESSEL_TYPES


def test_igraph_reader_leaves_the_vessel_type_unset_without_its_attribute(tmp_path):
    network = read_igraph_network(tmp_path, [FIXED_PRESSURE, None, None, None, None], vessel_type=None)
    assert network.vessel_type is None


def test_network_read_from_an_igraph_file_builds_a_system_with_type_3_and_type_5_rows(tmp_path):
    network = read_igraph_network(tmp_path, [FIXED_PRESSURE, None, WEIGHTED_AVERAGE, None, GRADIENT])
    network.transmiss = np.ones(len(CHAIN))
    network.subset_nodes = None
    matrix, rhs = build_system(network)
    assert matrix[0].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert matrix[2, 2] == 1.0 and matrix[2].sum() == pytest.approx(0.0)
    assert matrix[4, 4] != 0.0 and matrix[4].sum() == pytest.approx(0.0)
