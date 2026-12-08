"""Correction of the negative pressures that a type 5 (gradient extrapolation) boundary node can end up with."""
import warnings
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

# Pressure, in Pa, that a corrected node is set to (about 10 mmHg).
DEFAULT_PRESSURE_FLOOR = 1333.22

# Largest number of nodes that are corrected, one after the other.
DEFAULT_MAX_CORRECTIONS = 20


class CorrectionSettings(NamedTuple):
    """Settings of the correction, read from the simulation parameters."""
    enabled: bool
    floor: float
    max_corrections: int


class CorrectedPressure(NamedTuple):
    """
    Result of solve_with_pressure_floor.

    pressure: nodal pressure of the last solution, which includes every correction made
    corrected: (node, its negative pressure before the correction), in the order of the corrections
    remaining: nodes that still have a negative pressure when the maximum number of corrections is reached
    """
    pressure: np.ndarray
    corrected: list
    remaining: list


def read_settings(parameters):
    """
    Read negative_pressure_correction, pressure_floor and max_pressure_corrections from the simulation parameters.

    :raises ValueError: if negative_pressure_correction is not a boolean, pressure_floor is not a finite number or
                        max_pressure_corrections is not an integer of at least 1
    """
    enabled = parameters.get("negative_pressure_correction", True)
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError(f"negative_pressure_correction must be True or False, got {enabled!r}.")

    floor = parameters.get("pressure_floor", DEFAULT_PRESSURE_FLOOR)
    if isinstance(floor, (bool, np.bool_)) or not isinstance(floor, (int, float, np.integer, np.floating)) \
            or not np.isfinite(floor):
        raise ValueError(f"pressure_floor must be a finite number, got {floor!r}.")

    max_corrections = parameters.get("max_pressure_corrections", DEFAULT_MAX_CORRECTIONS)
    if isinstance(max_corrections, (bool, np.bool_)) or not isinstance(max_corrections, (int, np.integer)) \
            or max_corrections < 1:
        raise ValueError(f"max_pressure_corrections must be an integer of at least 1, got {max_corrections!r}.")
    return CorrectionSettings(bool(enabled), float(floor), int(max_corrections))


def solve_with_pressure_floor(matrix, rhs, candidate_nodes, floor, max_corrections):
    """
    Solve  matrix @ pressure = rhs  and, while one of the candidate nodes has a negative pressure, set the node with
    the lowest pressure to floor, by replacing its row with the unit row of  P[node] = floor, and solve again.

    The matrix and the right-hand side of the caller are not changed.

    :param matrix: sparse system matrix
    :param rhs: right-hand side
    :param candidate_nodes: nodes that may be corrected
    :param floor: pressure the corrected nodes are set to
    :param max_corrections: largest number of nodes to correct
    :return: CorrectedPressure
    """
    rows = matrix.tolil()
    rhs = np.array(rhs, dtype=float)
    candidates = [int(node) for node in candidate_nodes]
    corrected = []

    pressure = spsolve(csr_matrix(rows), rhs)
    while True:
        done = {node for node, _ in corrected}
        negative = [(node, float(pressure[node])) for node in candidates if pressure[node] < 0 and node not in done]
        if not negative:
            return CorrectedPressure(pressure, corrected, [])
        if len(corrected) >= max_corrections:
            return CorrectedPressure(pressure, corrected, [node for node, _ in negative])

        worst_node, worst_pressure = min(negative, key=lambda item: item[1])
        corrected.append((worst_node, worst_pressure))
        rows[worst_node, :] = 0
        rows[worst_node, worst_node] = 1.0
        rhs[worst_node] = floor
        pressure = spsolve(csr_matrix(rows), rhs)


def warn_about_corrections(result, floor, max_corrections, stacklevel=2):
    """Warn about the nodes that were corrected and about the ones that still have a negative pressure."""
    if result.corrected:
        listed = ", ".join(f"{node} ({value:.1f} Pa)" for node, value in result.corrected[:10])
        more = "" if len(result.corrected) <= 10 else f" and {len(result.corrected) - 10} more"
        warnings.warn(f"{len(result.corrected)} type 5 boundary node(s) had a negative pressure and were set to "
                      f"{floor:.1f} Pa: {listed}{more}.", stacklevel=stacklevel)
    if result.remaining:
        warnings.warn(f"{len(result.remaining)} type 5 boundary node(s) still have a negative pressure after "
                      f"{max_corrections} corrections: {result.remaining[:10]}.", stacklevel=stacklevel)
