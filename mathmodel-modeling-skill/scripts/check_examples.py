"""Verify selected teaching examples, not solve a competition problem.

Requires Python 3.10+, NumPy and SciPy. Does not read competition data or write
files unless --output is supplied. Any failed invariant exits with an error.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.interpolate import BarycentricInterpolator
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import NegativeCycleError, shortest_path
from scipy.stats import rankdata, spearmanr


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_e1() -> dict:
    weights = np.array([0.5, 0.3, 0.2])
    pairwise = weights[:, None] / weights[None, :]
    values, vectors = np.linalg.eig(pairwise)
    index = np.argmax(values.real)
    recovered = vectors[:, index].real
    recovered /= recovered.sum()
    assert_allclose(recovered, weights, atol=1e-12)
    assert_allclose(values[index].real, 3.0, atol=1e-12)
    assert_allclose(pairwise * pairwise.T, np.ones((3, 3)))

    # A, B, C: price (lower is better), quality (higher is better).
    raw = np.array([[10.0, 8.0], [12.0, 9.0], [8.0, 7.0]])
    positive = np.column_stack((raw[:, 0].max() - raw[:, 0], raw[:, 1]))
    z = positive / np.linalg.norm(positive, axis=0)
    scenarios = []
    for price_weight in (0.2, 0.4, 0.6):
        w = np.array([price_weight, 1 - price_weight])
        d_plus = np.sqrt(((z - z.max(axis=0)) ** 2 * w).sum(axis=1))
        d_minus = np.sqrt(((z - z.min(axis=0)) ** 2 * w).sum(axis=1))
        scores = d_minus / (d_plus + d_minus)
        # Independent geometric representation: scale by sqrt(weight).
        scaled = z * np.sqrt(w)
        other_plus = np.linalg.norm(scaled - scaled.max(axis=0), axis=1)
        other_minus = np.linalg.norm(scaled - scaled.min(axis=0), axis=1)
        assert_allclose(scores, other_minus / (other_plus + other_minus))
        require(bool(np.all((scores >= 0) & (scores <= 1))), "TOPSIS range")
        rank = ["ABC"[i] for i in np.argsort(-scores)]
        scenarios.append({"price_weight": price_weight,
                          "scores_A_B_C": scores.tolist(), "ranking": rank})
    return {"ahp_weights": recovered.tolist(), "ahp_CI": 0.0,
            "topsis_scenarios": scenarios}


def check_e2() -> dict:
    interpolator = BarycentricInterpolator([0.0, 1.0, 2.0], [1.0, 3.0, 5.0])
    value = float(interpolator(1.5))
    assert_allclose(value, 4.0)
    assert_allclose(interpolator([0.0, 1.0, 2.0]), [1.0, 3.0, 5.0])
    x = np.arange(4.0)
    y = np.array([1.0, 2.0, 2.0, 4.0])
    design = np.column_stack((np.ones(4), x))
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coefficients
    assert_allclose(coefficients, [0.9, 0.9], atol=1e-12)
    assert_allclose(design.T @ residual, [0.0, 0.0], atol=1e-12)
    assert_allclose(residual @ residual, 0.7)
    return {"interpolation_at_1_5": value,
            "OLS_intercept_slope": coefficients.tolist(),
            "training_SSE": float(residual @ residual)}


def check_e3() -> dict:
    x = [1, 2, 2, 4]
    y = [4, 1, 1, 2]
    coefficient = float(spearmanr(x, y).statistic)
    rank_correlation = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
    assert_allclose(coefficient, rank_correlation)
    assert_allclose(coefficient, -1 / 3)
    return {"tied_spearman": coefficient, "p_value_interpreted": False}


def check_e4() -> dict:
    observations = np.array([10.0, 12.0, 11.0, 13.0])
    alpha = 0.5
    level = observations[0]
    for value in observations[1:]:
        level = alpha * value + (1 - alpha) * level
    # Explicit exponential weights, including the initial level's weight.
    closed_form = (0.125 * 10 + 0.125 * 12 + 0.25 * 11 + 0.5 * 13)
    assert_allclose(level, closed_form)
    assert_allclose(level, 12.0)
    return {"alpha": alpha, "last_level": float(level),
            "three_step_point_forecast": [float(level)] * 3,
            "forecast_accuracy_evaluated": False}


def check_e5() -> dict:
    objective = np.array([4.0, 3.0])
    matrix = np.array([[2.0, 1.0], [1.0, 1.0], [0.0, 1.0]])
    limits = np.array([10.0, 8.0, 7.0])
    result = linprog(-objective, A_ub=matrix, b_ub=limits,
                     bounds=[(0, None), (0, None)], method="highs")
    require(result.success, f"LP failed: {result.message}")
    assert_allclose(result.x, [2.0, 6.0])
    require(bool(np.all(matrix @ result.x <= limits + 1e-9)), "LP feasibility")
    dual = np.array([1.0, 2.0, 0.0])
    assert_allclose(matrix.T @ dual, objective)
    assert_allclose(dual @ limits, objective @ result.x)
    assert_allclose(objective @ result.x, 26.0)
    return {"x": result.x.tolist(), "profit_thousand_yuan": 26.0,
            "dual_upper_bound": float(dual @ limits), "solver_status": int(result.status)}


def check_e6() -> dict:
    relaxation = linprog([1.0, 1.0], A_eq=[[2.0, 4.0]], b_eq=[5.0],
                         bounds=[(0, None), (0, None)], method="highs")
    require(relaxation.success, "LP relaxation should be feasible")
    assert_allclose(relaxation.fun, 1.25)
    result = milp([1.0, 1.0], integrality=[1, 1], bounds=Bounds(0, np.inf),
                  constraints=LinearConstraint([[2.0, 4.0]], [5.0], [5.0]))
    require(result.status == 2 and result.x is None, "Integer problem must be infeasible")
    # Independent parity proof: even*integer + even*integer cannot equal 5.
    require(5 % 2 == 1, "Parity certificate")
    feasible = [(x, y) for x in range(3) for y in range(2) if 2*x + 4*y == 5]
    require(not feasible, "Bounded exhaustive feasibility check")
    return {"LP_relaxation_objective": float(relaxation.fun),
            "MILP_status": int(result.status), "integer_feasible": False}


def check_e7() -> dict:
    graph = np.array([[0, 2, 5, 0], [0, 0, 0, 2],
                      [0, -4, 0, 3], [0, 0, 0, 0]], dtype=float)
    distances, predecessors = shortest_path(csr_matrix(graph), directed=True,
                                            method="BF", indices=0,
                                            return_predecessors=True)
    path = [3]
    while path[-1] != 0:
        previous = int(predecessors[path[-1]])
        require(previous >= 0 and previous not in path, "Invalid predecessor path")
        path.append(previous)
    path.reverse()
    assert_allclose(distances[3], 3.0)
    require(path == [0, 2, 1, 3], "Wrong shortest path")
    path_cost = sum(graph[u, v] for u, v in zip(path[:-1], path[1:]))
    assert_allclose(path_cost, distances[3])
    simple_costs = []
    for count in range(3):
        for middle in itertools.permutations([1, 2], count):
            candidate = [0, *middle, 3]
            edges = list(zip(candidate[:-1], candidate[1:]))
            if all(graph[u, v] != 0 for u, v in edges):
                simple_costs.append(sum(graph[u, v] for u, v in edges))
    assert_allclose(min(simple_costs), distances[3])
    graph[1, 2] = 1.0  # B -> C -> B is reachable and has cost -3.
    try:
        shortest_path(csr_matrix(graph), directed=True, method="BF", indices=0)
    except NegativeCycleError:
        negative_cycle_detected = True
    else:
        negative_cycle_detected = False
    require(negative_cycle_detected, "Negative cycle was not detected")
    return {"path": ["ABCD"[i] for i in path], "cost": float(path_cost),
            "negative_cycle_detected": negative_cycle_detected}


def check_e8() -> dict:
    def derivative(_time: float, state: np.ndarray) -> list[float]:
        outflow = 0.02 * state[0]
        return [-outflow, outflow]  # Remaining mass and cumulative mass out.

    times = np.linspace(0, 50, 101)
    errors = []
    for tolerance in (1e-6, 1e-9):
        solution = solve_ivp(derivative, (0, 50), [10.0, 0.0], t_eval=times,
                             rtol=tolerance, atol=tolerance * 0.01)
        require(solution.success, solution.message)
        exact = 10 * np.exp(-0.02 * times)
        errors.append(float(np.max(np.abs(solution.y[0] - exact))))
        assert_allclose(solution.y.sum(axis=0), 10.0, atol=1e-10)
        require(bool(np.all(solution.y >= -1e-10)), "Negative mass")
    require(errors[-1] < 1e-7 and errors[-1] < errors[0], "ODE accuracy check")
    return {"mass_at_50_minutes_g": float(solution.y[0, -1]),
            "analytic_mass_g": float(10 * np.exp(-1)),
            "max_errors_loose_tight": errors, "mass_conservation_checked": True}


def check_e10() -> dict:
    demand = [2, 3, 2, 4]
    capacity = 6
    frontier = {0: (0.0, [])}
    for requirement in demand:
        updated = {}
        for stock, (cost, path) in frontier.items():
            for production in range(capacity + 1):
                end_stock = stock + production - requirement
                if end_stock < 0:
                    continue
                total = cost + production + 3 * (production > 0) + 0.5 * end_stock
                if end_stock not in updated or total < updated[end_stock][0]:
                    updated[end_stock] = (total, [*path, production])
        frontier = updated
    best, plan = frontier[0]
    # Independent full enumeration of all 7^4 production plans.
    enumerated = []
    for candidate in itertools.product(range(capacity + 1), repeat=4):
        stock = 0
        cost = 0.0
        for production, requirement in zip(candidate, demand):
            stock += production - requirement
            if stock < 0:
                break
            cost += production + 3 * (production > 0) + 0.5 * stock
        else:
            if stock == 0:
                enumerated.append((cost, candidate))
    exact = min(cost for cost, _ in enumerated)
    assert_allclose(best, exact)
    require(tuple(plan) in [p for c, p in enumerated if c == exact], "DP plan not optimal")
    # Original source does not require production in whole thousands. Enumerate
    # only the 16 startup patterns, solving a continuous LP for each pattern.
    cumulative = np.tril(np.ones((4, 4)))
    cumulative_demand = np.cumsum(demand)
    production_cost = np.ones(4) + 0.5 * cumulative.sum(axis=0)
    inventory_constant = 0.5 * cumulative_demand.sum()
    continuous_costs = []
    for startup in itertools.product([0, 1], repeat=4):
        result = linprog(production_cost, A_ub=-cumulative,
                         b_ub=-cumulative_demand, A_eq=[np.ones(4)],
                         b_eq=[sum(demand)],
                         bounds=[(0, capacity * active) for active in startup],
                         method="highs")
        if result.success:
            continuous_costs.append(result.fun - inventory_constant + 3 * sum(startup))
        else:
            require(result.status == 2, "Unexpected production LP solver failure")
    continuous_best = min(continuous_costs)
    assert_allclose(best, continuous_best)
    stocks = np.cumsum(np.array(plan) - demand)
    require(bool(np.all(stocks >= 0) and stocks[-1] == 0), "Inventory balance")
    return {"demand": demand, "production_plan": plan, "ending_inventories": stocks.tolist(),
            "minimum_cost": best, "optimal_plans": [list(p) for c, p in enumerated if c == exact],
            "all_plans_enumerated": 7 ** 4,
            "continuous_optimum_through_16_startup_patterns": float(continuous_best)}


def check_e12() -> dict:
    arrival, service = 4.0, 5.0
    rho = arrival / service
    require(rho < 1, "M/M/1 infinite-capacity steady state does not exist")
    W = 1 / (service - arrival)
    Wq = W - 1 / service
    L = arrival * W
    Lq = arrival * Wq
    # Independent stationary geometric distribution for number in system.
    n = np.arange(1000)
    probabilities = (1 - rho) * rho ** n
    assert_allclose(probabilities.sum(), 1.0)
    assert_allclose(n @ probabilities, L)
    assert_allclose(np.maximum(n - 1, 0) @ probabilities, Lq)
    assert_allclose([W, Wq, L, Lq], [1.0, 0.8, 4.0, 3.2])
    return {"rho": rho, "W_hours": W, "Wq_hours": Wq,
            "L": L, "Lq": Lq, "simulation_executed": False}


CHECKS = {"E1": check_e1, "E2": check_e2, "E3": check_e3, "E4": check_e4,
          "E5": check_e5, "E6": check_e6, "E7": check_e7, "E8": check_e8,
          "E10": check_e10, "E12": check_e12}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional UTF-8 JSON evidence file")
    args = parser.parse_args()
    report = {"purpose": "Teaching-example numerical checks; not agent behavior evaluation",
              "environment": {"python": platform.python_version(),
                              "numpy": np.__version__, "scipy": scipy.__version__},
              "checks": {name: function() for name, function in CHECKS.items()},
              "passed": len(CHECKS)}
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
