import sys
from abc import ABC, abstractmethod
from types import MappingProxyType

import numpy as np
from scipy.sparse.linalg import spsolve

from pyamg import smoothed_aggregation_solver
from scipy.sparse import csr_matrix


class PressureFlowSolver(ABC):
    """
    Abstract base class for the implementations related to the linear solver for the blood flow model.
    """

    def __init__(self, PARAMETERS: MappingProxyType):
        """
        Constructor of PressureFlowSolver.
        :param PARAMETERS: Global simulation parameters stored in an immutable dictionary.
        :type PARAMETERS: MappingProxyType (basically an immutable dictionary).
        """
        self._PARAMETERS = PARAMETERS

    @abstractmethod
    def _solve_pressure(self, flownetwork):
        """
        Solve the linear system of equations for the pressure and update the pressure in flownetwork.
        :param flownetwork: flow network object
        :type flownetwork: source.flow_network.FlowNetwork
        """

    def update_pressure_flow(self, flownetwork):
        """
        Call the functions that solve for the pressures and flow rates.
        :param flownetwork: flow network object
        :type flownetwork: source.flow_network.FlowNetwork
        """
        self._solve_pressure(flownetwork)
        self._solve_flow(flownetwork)

    def _solve_flow(self, flownetwork):
        """
        Solve for the flow rates and update the flow rates in flownetwork. Note that negative flow rates correspond
        to a flow in negative edge direction.
        :param flownetwork: flow network object
        :type flownetwork: source.flow_network.FlowNetwork
        """
        edge_list = flownetwork.edge_list
        transmiss = flownetwork.transmiss
        pressure = flownetwork.pressure
        nr_of_es = flownetwork.nr_of_es

        # Compute the flow rates based on the transmissibility and pressure.
        pressure_0 = pressure[edge_list[:, 0]]
        pressure_1 = pressure[edge_list[:, 1]]
        flow_rate = transmiss * (pressure_0 - pressure_1)

        if flownetwork.zeroFlowThreshold is not None:
            # in case we want to exclude the unrealistic lower values in the iterative model
            flow_rate = _update_low_flow(flownetwork, flow_rate)

        # if we are in the iterative case of Berg
        if self._PARAMETERS["iterative_routine"] == 3:
            if flownetwork.iteration == 0:
                flownetwork.flow_convergence_criteria_berg = None
            else:
                flownetwork.flow_convergence_criteria_berg = flow_berg(flownetwork, flow_rate)

        # if we are in the iterative case of Rasmussen
        if self._PARAMETERS["iterative_routine"] == 4:
            # at the first iteration is necessary to set the flow_threshold criteria
            if flownetwork.iteration == 1:
                flownetwork.rasmussen_flow_threshold = 1 * 10 ** (int("{:e}".format(flownetwork.flow_convergence_criteria).split('e')[1]) - 8)
            flownetwork.flow_convergence_criteria = max(abs(abs(flow_rate) - abs(flownetwork.flow_rate)))

        flownetwork.flow_rate = flow_rate


def flow_berg(flownetwork, flow_rate):
    # ||Q^n - Q^n-1||
    flow_norm = np.linalg.norm(abs(abs(flow_rate) - abs(flownetwork.flow_rate)))
    # Q_i^n implemented as the sum pressure inlet
    # inflow: are all the inflow values sum
    return flow_norm / flownetwork.inflow


def pressure_berg(flownetwork, pressure):
    # ||P^n - P^n-1||
    pressure_norm = np.linalg.norm(abs(pressure - flownetwork.pressure))
    # P_i^n implemented as the average pressure inlet
    # inflow_pressure_node: are all the inflow node
    average_inlet_pressure = np.average(flownetwork.pressure[flownetwork.inflow_pressure_node])
    flownetwork.average_inlet_pressure.append(average_inlet_pressure)
    return pressure_norm / average_inlet_pressure


def _berg_assistance(flownetwork):
    from source.bloodflowmodel.flow_balance import dict_for_families_total
    inflow_pressure_node, inflow = [], 0
    # find the parent and daughters of every node
    families_dict = dict_for_families_total(flownetwork)
    for key, values in families_dict.items():
        if key in flownetwork.boundary_vs:
            if values['dgs']:
                # for the flow is necessary to do a bit more preprocessing
                # if par = [ ] it means that is a boundary node and the flow is exact the one needed
                if values['par'] == []:
                    inflow += sum(abs(flownetwork.flow_rate[key]) for key in values['dgs'])
                    inflow_pressure_node.append(key)

                else:
                    # if the par vessel exists, it is possible that our inflow is smaller
                    # that the one this goes to the daughters one
                    flow_par = sum(abs(flownetwork.flow_rate[key]) for key in values['par'])
                    flow_dgs = sum(abs(flownetwork.flow_rate[key]) for key in values['dgs'])
                    if flow_dgs > flow_par:
                        inflow += abs(flow_dgs - flow_par)
                        inflow_pressure_node.append(key)
    flownetwork.inflow_pressure_node, flownetwork.inflow = inflow_pressure_node, inflow


def _update_low_flow(flownetwork, flow_rate):
    # Update flow rate based on the zero-flow threshold
    flow_rate = np.where(np.abs(flow_rate) < flownetwork.zeroFlowThreshold, 0, flow_rate)
    return flow_rate


def set_low_flow_threshold(flownetwork, local_balance):
    # max of the mass balance error for the internal nodes
    flownetwork.zeroFlowThreshold = np.max(local_balance)
    # Convert the number to scientific notation
    scientific_notation = "{:e}".format(np.max(local_balance))
    # Extract the magnitude based on the exponent
    flownetwork.zeroFlowThresholdMagnitude = abs(int(scientific_notation.split('e')[1]))

    # check how the flow it will change
    # Print to display the percentage of Zero flow vessel
    print(f"Percentage of zero flow vessel {np.round((len(flownetwork.flow_rate[flownetwork.flow_rate == 0]) / flownetwork.nr_of_es) * 100, decimals=2)}%")
    # Print to display the percentage of Zero flow vessel
    print(f"Min flow rate = {np.min(np.abs(flownetwork.flow_rate[flownetwork.flow_rate != 0]))} and max flow_rate = {np.max(np.abs(flownetwork.flow_rate))}")

    # print to check the value of the threshold
    print("Tolerance :" + str(flownetwork.zeroFlowThreshold))
    # update the flow rate
    return _update_low_flow(flownetwork, flownetwork.flow_rate)


class PressureFlowSolverSparseDirect(PressureFlowSolver):
    """
    Class for calculating the pressure with a sparse direct solver.
    """

    def _solve_pressure(self, flownetwork):
        """
        Solve the linear system of equations for the pressure and update the pressure in flownetwork.
        :param flownetwork: flow network object
        :type flownetwork: source.flow_network.FlowNetwork
        """
        A_original = flownetwork.system_matrix.copy()
        b_original = flownetwork.rhs.copy()

        A = A_original.tolil()
        b = b_original.copy()

        P_min = 1333.22  # ~10 mmHg
        max_fix_iterations = 20
        fixed_nodes = []

        for fix_iter in range(max_fix_iterations):
            pressure = spsolve(csr_matrix(A), b)

            # Check only boundary nodes with negative pressure
            boundary_vs = flownetwork.boundary_vs
            boundary_types = flownetwork.boundary_type

            # Only consider type 5 (gradient BC) nodes
            type5_mask = boundary_types == 5
            type5_vids = boundary_vs[type5_mask]

            negative_bc = [(int(vid), pressure[int(vid)])
                           for vid in type5_vids
                           if pressure[int(vid)] < 0
                           and int(vid) not in fixed_nodes]

            if len(negative_bc) == 0:
                break

            # Fix the WORST one only
            worst_vid, worst_p = min(negative_bc, key=lambda x: x[1])
            fixed_nodes.append(worst_vid)

            print(f"  Fix iter {fix_iter}: node {worst_vid} "
                  f"P={worst_p:.1f} → {P_min:.1f} Pa "
                  f"(total fixed: {len(fixed_nodes)})")

            # Modify system: Dirichlet BC for this node
            A[worst_vid, :] = 0
            A[worst_vid, worst_vid] = 1.0
            b[worst_vid] = P_min

        if len(fixed_nodes) > 0:
            print(f"  Fixed {len(fixed_nodes)} nodes. "
                  f"Final min_P={pressure.min():.1f} Pa")

        flownetwork.pressure = pressure

        if self._PARAMETERS['iterative_routine'] == 3:
            if flownetwork.iteration == 0:
                flownetwork.pressure_convergence_criteria_berg = None
            else:
                _berg_assistance(flownetwork)
                flownetwork.pressure_convergence_criteria_berg = pressure_berg(flownetwork, pressure)

        flownetwork.pressure = pressure

        # ─── DEBUG: check Type 5 flow direction ───
        boundary_vs = flownetwork.boundary_vs
        boundary_types = flownetwork.boundary_type
        edge_list = flownetwork.edge_list

        type5_vids = boundary_vs[boundary_types == 5]

        n_correct_t5 = 0
        n_total_t5 = 0

        print(f"\n  Type 5 flow direction:")
        for vid in type5_vids:
            vid = int(vid)
            vtype = int(flownetwork.vessel_type[vid])

            if vtype == 2:
                continue

            neighbor = None
            best_diam = 0

            mask = (edge_list[:, 0] == vid) | (edge_list[:, 1] == vid)
            edge_indices = np.where(mask)[0]

            for ei in edge_indices:
                u, v = int(edge_list[ei, 0]), int(edge_list[ei, 1])
                nb = v if u == vid else u

                if int(flownetwork.vessel_type[nb]) == vtype:
                    d = float(flownetwork.diameter[ei])
                    if d > best_diam:
                        best_diam = d
                        neighbor = nb

            if neighbor is None:
                continue

            n_total_t5 += 1

            dp = pressure[neighbor] - pressure[vid]

            if vtype == 3:
                correct = dp > 0
                direction = "OUT" if dp > 0 else "IN"
            elif vtype == 4:
                correct = dp < 0
                direction = "IN" if dp < 0 else "OUT"
            else:
                continue

            if correct:
                n_correct_t5 += 1

            symbol = "✅" if correct else "❌"
            print(f"    Node {vid}(type={vtype}): "
                  f"P_vid={pressure[vid]:.2f}, "
                  f"P_neighbor={pressure[neighbor]:.2f}, "
                  f"ΔP={dp:.4f}, {direction} {symbol}")

        print(f"\n  Correct Type 5: {n_correct_t5}/{n_total_t5} "
              f"({100 * n_correct_t5 / max(n_total_t5, 1):.1f}%)")

        # ─── DEBUG: check Type 1 (outflow) and Type 2 (inflow) boundary nodes ───
        n_correct_t1 = 0
        n_total_t1 = 0
        n_correct_t2 = 0
        n_total_t2 = 0

        print(f"\n  Type 1 (outflow) & Type 2 (inflow) check:")

        for idx, vid in enumerate(boundary_vs):
            vid = int(vid)
            btype = int(boundary_types[idx])

            if btype not in (1, 2):
                continue

            vtype = int(flownetwork.vessel_type[vid])

            # Find edges connected to this boundary node
            mask = (edge_list[:, 0] == vid) | (edge_list[:, 1] == vid)
            edge_indices = np.where(mask)[0]

            # Select representative edge
            if len(edge_indices) == 1:
                ei = edge_indices[0]
            else:
                best_ei = None
                best_diam = -1
                for ei_candidate in edge_indices:
                    u, v = int(edge_list[ei_candidate, 0]), int(edge_list[ei_candidate, 1])
                    nb = v if u == vid else u
                    if int(flownetwork.vessel_type[nb]) == vtype:
                        d = float(flownetwork.diameter[ei_candidate])
                        if d > best_diam:
                            best_diam = d
                            best_ei = ei_candidate

                if best_ei is None:
                    best_diam = -1
                    for ei_candidate in edge_indices:
                        d = float(flownetwork.diameter[ei_candidate])
                        if d > best_diam:
                            best_diam = d
                            best_ei = ei_candidate

                ei = best_ei

            u, v = int(edge_list[ei, 0]), int(edge_list[ei, 1])
            nb_node = v if vid == u else u

            p_vid = pressure[vid]
            p_nb = pressure[nb_node]
            dp = p_nb - p_vid

            if btype == 1:
                # Outflow: interior pushes toward boundary → P_nb > P_vid
                correct = dp > 0
                expected = "OUTFLOW"
                n_total_t1 += 1
                if correct:
                    n_correct_t1 += 1
            elif btype == 2:
                # Inflow: boundary pushes into interior → P_vid > P_nb
                correct = dp < 0
                expected = "INFLOW"
                n_total_t2 += 1
                if correct:
                    n_correct_t2 += 1

            symbol = "✅" if correct else "❌"
            print(f"    Node {vid}(btype={btype}, vtype={vtype}): "
                  f"edge {ei}, neighbor={nb_node}(vtype={int(flownetwork.vessel_type[nb_node])}), "
                  f"D={flownetwork.diameter[ei]:.2f}, "
                  f"P_vid={p_vid:.4f}, P_nb={p_nb:.4f}, ΔP={dp:.4f} {expected} {symbol}")

        # ─── Summary ───
        print(f"\n  ── Per-type summary ──")
        print(f"  Type 1 (outflow): {n_correct_t1}/{n_total_t1} "
              f"({100 * n_correct_t1 / max(n_total_t1, 1):.1f}%)")
        print(f"  Type 2 (inflow):  {n_correct_t2}/{n_total_t2} "
              f"({100 * n_correct_t2 / max(n_total_t2, 1):.1f}%)")
        print(f"  Type 5 (gradient):{n_correct_t5}/{n_total_t5} "
              f"({100 * n_correct_t5 / max(n_total_t5, 1):.1f}%)")

        n_total_all = n_total_t1 + n_total_t2 + n_total_t5
        n_correct_all = n_correct_t1 + n_correct_t2 + n_correct_t5

        print(f"\n  ── Grand total (all BCs) ──")
        print(f"  Correct: {n_correct_all}/{n_total_all} "
              f"({100 * n_correct_all / max(n_total_all, 1):.1f}%)\n")

        # ─── Pressure statistics ───
        flow = flownetwork.flow_rate  # adatta il nome
        pcts = [0, 1, 5, 25, 50, 75, 95, 99, 100]

        print(f"\n  ── Pressure statistics (Pa) ──")
        p_percentiles = np.percentile(pressure, pcts)
        for p, val in zip(pcts, p_percentiles):
            label = "min" if p == 0 else "max" if p == 100 else f"p{p}"
            print(f"    {label:>5s}: {val:.4f}")
        print(f"    mean:  {pressure.mean():.4f}")
        print(f"    std:   {pressure.std():.4f}")


class PressureFlowSolverPyAMG(PressureFlowSolver):
    """
    Class for calculating the pressure with an algebraic multigrid (AMG) solver.
    """

    def _solve_pressure(self, flownetwork, tol=1.00E-14):
        """
        Solve the linear system of equations for the pressure and update the pressure in flownetwork.
        :param flownetwork: flow network object
        :type flownetwork: source.flow_network.FlowNetwork
        """
        A = csr_matrix(flownetwork.system_matrix)
        b = flownetwork.rhs
        # Create solver
        ml = smoothed_aggregation_solver(A, strength=('symmetric', {'theta': 0.0}),
                                         smooth=('energy', {'krylov': 'cg', 'maxiter': 2, 'degree': 1, 'weighting': 'local'}),
                                         improve_candidates=[
                                             ('block_gauss_seidel', {'sweep': 'symmetric', 'iterations': 4}), None,
                                             None, None, None, None, None, None, None, None, None, None, None, None,
                                             None],
                                         aggregate="standard",
                                         presmoother=('block_gauss_seidel', {'sweep': 'symmetric', 'iterations': 1}),
                                         postsmoother=('block_gauss_seidel', {'sweep': 'symmetric', 'iterations': 1}),
                                         max_levels=15,
                                         max_coarse=500,
                                         coarse_solver="pinv")
        # Solve system
        tol_solver = np.abs(np.min(flownetwork.system_matrix)) * tol  # tolerance

        # x0 is the initial guess for the pressure field.
        # For the blood flow model and the first iteration of the inverse model, we have to initialise the x0 array
        # based on boundary conditions. Otherwise, in case of the inverse model, x0 should be the previous solution.
        # Initialisation: In case of only pressure boundary conditions, x0 should be an array with values between
        # inlet and outlet pressure values. In case of pressure and flow rate boundary conditions, x0 should be an
        # array with values +/-50% of the pressure boundary value.
        res = []

        if flownetwork.pressure is None:
            if (1 in flownetwork.boundary_type) and not (2 in flownetwork.boundary_type):  # only pressure boundaries
                boundary_inlet = np.max(flownetwork.boundary_val)
                boundary_outlet = np.min(flownetwork.boundary_val)
                x0 = boundary_inlet - np.arange(0.001, 1, 0.999 / flownetwork.nr_of_vs) * (boundary_inlet - boundary_outlet)
                x0[flownetwork.boundary_vs] = flownetwork.boundary_val
            elif (1 in flownetwork.boundary_type) and (2 in flownetwork.boundary_type):
                boundary_pressure_vs = flownetwork.boundary_vs[flownetwork.boundary_type == 1]
                boundary_pressure_val = flownetwork.boundary_val[flownetwork.boundary_type == 1]
                x0 = np.arange(0.5, 1.5, 1 / flownetwork.nr_of_vs) * np.max(boundary_pressure_val)
                x0[boundary_pressure_vs] = boundary_pressure_val
            else:
                sys.exit("Warning Message: only flow boundary conditions were assigned! Define new boundary conditions,"
                         " including at least one pressure boundary condition!")
            flownetwork.pressure, info = ml.solve(b, x0=x0, tol=tol_solver, residuals=res, accel="cg", maxiter=600,
                                                  cycle="V", return_info=True)
        else:
            x0 = flownetwork.pressure
            flownetwork.pressure, info = ml.solve(b, x0=x0, tol=tol_solver, residuals=res, accel="cg", maxiter=600,
                                                  cycle="V", return_info=True)

        # Provides convergence information
        if not info == 0:  # if info is zero, successful exit from the iterative solver
            print("ERROR in Solving the Matrix")
