"""TreeFrame-style delayed column generation for finite slab inventories.

The pricing problem is an unbounded guillotine slicing dynamic program.  It
creates columns only when their LP reduced cost is negative, avoiding the
large all-pattern pool used by the exhaustive solver.
"""

from __future__ import annotations

from bisect import bisect_right
from math import ceil
import os
from time import perf_counter
from typing import Any, Callable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


TOL = 1e-8


def _normal_coordinates(dimensions: list[float], extent: float) -> list[float]:
    reached = {0.0}
    pending = [0.0]
    while pending:
        coordinate = pending.pop()
        for dimension in dimensions:
            value = round(coordinate + dimension, 10)
            if value <= extent + TOL and value not in reached:
                reached.add(value)
                pending.append(value)
    return sorted(reached | {extent})


class GuillotinePricer:
    """Find the highest dual-valued slicing pattern for one stock group."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        length_m: float,
        depth_m: float,
        kerf_m: float,
    ) -> None:
        self.items = items
        self.length_m = length_m
        self.depth_m = depth_m
        # TreeFrameMatching has zero kerf.  Padding both dimensions provides
        # physically valid layouts for this workflow's non-zero saw kerf; it
        # is deliberately conservative and therefore not an exact kerf model.
        self.effective = [
            (float(item["length_m"]) + kerf_m, float(item["depth_m"]) + kerf_m)
            for item in items
        ]
        self.xs = _normal_coordinates([length for length, _ in self.effective], length_m)
        self.uniform_depth = len({round(depth, 10) for _, depth in self.effective}) == 1
        if self.uniform_depth:
            self.rows = int((depth_m + TOL) // self.effective[0][1])
            self.steps = [
                np.searchsorted(self.xs, np.asarray(self.xs) - length + TOL, side="right") - 1
                for length, _ in self.effective
            ]
        else:
            self.ys = _normal_coordinates([depth for _, depth in self.effective], depth_m)
            self.xcuts = self._cuts(self.xs)
            self.ycuts = self._cuts(self.ys)

    @staticmethod
    def _cuts(coordinates: list[float]) -> list[list[tuple[int, int]]]:
        return [
            [
                (index, min(last - 1, bisect_right(coordinates, value - coordinates[index] + TOL) - 1))
                for index in range(1, last)
                if coordinates[index] <= value / 2 + TOL
            ]
            for last, value in enumerate(coordinates)
        ]

    def price(self, prices: np.ndarray) -> tuple[float, tuple[int, ...], list[dict[str, Any]]]:
        if self.uniform_depth:
            return self._price_rows(prices)
        values = np.zeros((len(self.xs), len(self.ys)))
        choices: dict[tuple[int, int], tuple[Any, ...] | None] = {}
        for x_index, length in enumerate(self.xs[1:], 1):
            for y_index, depth in enumerate(self.ys[1:], 1):
                best, choice = 0.0, None
                for item_index, (item_length, item_depth) in enumerate(self.effective):
                    if item_length <= length + TOL and item_depth <= depth + TOL and prices[item_index] > best:
                        best, choice = float(prices[item_index]), ("item", item_index)
                for split, remaining in self.xcuts[x_index]:
                    value = values[split, y_index] + values[remaining, y_index]
                    if value > best + 1e-12:
                        best, choice = value, ("x", split, remaining)
                for split, remaining in self.ycuts[y_index]:
                    value = values[x_index, split] + values[x_index, remaining]
                    if value > best + 1e-12:
                        best, choice = value, ("y", split, remaining)
                values[x_index, y_index], choices[x_index, y_index] = best, choice

        pieces: list[dict[str, Any]] = []

        def unpack(x_index: int, y_index: int, x_m: float, y_m: float) -> None:
            choice = choices.get((x_index, y_index))
            if choice is None:
                return
            if choice[0] == "item":
                item = self.items[choice[1]]
                pieces.append({
                    "type_id": item["type_id"], "x_m": x_m, "y_m": y_m,
                    "length_m": float(item["length_m"]), "depth_m": float(item["depth_m"]),
                })
            elif choice[0] == "x":
                _, split, remaining = choice
                unpack(split, y_index, x_m, y_m)
                unpack(remaining, y_index, x_m + self.xs[split], y_m)
            else:
                _, split, remaining = choice
                unpack(x_index, split, x_m, y_m)
                unpack(x_index, remaining, x_m, y_m + self.ys[split])

        unpack(len(self.xs) - 1, len(self.ys) - 1, 0.0, 0.0)
        counts = tuple(sum(piece["type_id"] == item["type_id"] for piece in pieces) for item in self.items)
        return float(np.dot(prices, counts)), counts, pieces

    def _price_rows(self, prices: np.ndarray) -> tuple[float, tuple[int, ...], list[dict[str, Any]]]:
        values = np.zeros(len(self.xs))
        choices = np.full(len(self.xs), -1, dtype=int)
        for index in range(1, len(self.xs)):
            for item_index, steps in enumerate(self.steps):
                remaining = int(steps[index])
                if 0 <= remaining < index:
                    value = prices[item_index] + values[remaining]
                    if value > values[index] + 1e-12:
                        values[index], choices[index] = value, item_index
        row: list[tuple[int, float]] = []
        index, x_m = len(self.xs) - 1, 0.0
        while choices[index] >= 0:
            item_index = int(choices[index])
            row.append((item_index, x_m))
            x_m += self.effective[item_index][0]
            index = int(self.steps[item_index][index])
        pieces = []
        for row_index in range(self.rows):
            for item_index, x_m in row:
                item = self.items[item_index]
                pieces.append({
                    "type_id": item["type_id"], "x_m": x_m,
                    "y_m": row_index * self.effective[item_index][1],
                    "length_m": float(item["length_m"]), "depth_m": float(item["depth_m"]),
                })
        counts = tuple(sum(piece["type_id"] == item["type_id"] for piece in pieces) for item in self.items)
        return float(np.dot(prices, counts)), counts, pieces


def _build_columns(
    blank_types: list[dict[str, Any]], stock_groups: list[dict[str, Any]], kerf_m: float
) -> tuple[list[dict[str, Any]], list[GuillotinePricer]]:
    columns: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    pricers: list[GuillotinePricer] = []
    global_ids = [item["type_id"] for item in blank_types]
    for group in stock_groups:
        permitted = [item for item in blank_types if item["type_id"] in group["eligible_type_ids"]]
        if not permitted:
            continue
        group["item_indices"] = [global_ids.index(item["type_id"]) for item in permitted]
        pricers.append(GuillotinePricer(permitted, group["length_m"], group["depth_m"], kerf_m))
        for local_index, item in enumerate(permitted):
            counts = [0] * len(blank_types)
            counts[group["item_indices"][local_index]] = 1
            key = (group["stock_group_id"], tuple(counts))
            if key not in seen:
                seen.add(key)
                columns.append({
                    "stock_group_id": group["stock_group_id"], "counts": tuple(counts),
                    "layout": [{"type_id": item["type_id"], "x_m": 0.0, "y_m": 0.0,
                                "length_m": item["length_m"], "depth_m": item["depth_m"]}],
                })
    return columns, pricers


def solve_fixed_count(
    blank_types: list[dict[str, Any]], stock_groups: list[dict[str, Any]], truss_count: int,
    *, kerf_m: float, time_limit_s: float | None,
) -> dict[str, Any]:
    """TreeFrame's Phase-I/Phase-II column generation at a fixed truss count."""
    started = perf_counter()
    # Sensitivity studies can elect to limit the restricted column pool while
    # retaining only physically feasible cutting plans.  The unset default
    # preserves the full column-generation workflow used by production runs.
    iteration_limit = int(os.environ.get("TREEFRAME_MAX_COLUMN_ITERATIONS", "0")) or None
    demand = np.asarray([truss_count * int(item["quantity_per_truss"]) for item in blank_types], dtype=float)
    columns, pricers = _build_columns(blank_types, stock_groups, kerf_m)
    if not columns:
        return {"status": "infeasible_precheck", "has_incumbent": False, "infeasibility_certified": True,
                "selected_patterns": [], "generated_columns": 0, "solve_seconds": perf_counter() - started}
    group_index = {group["stock_group_id"]: index for index, group in enumerate(stock_groups)}
    capacity = np.asarray([len(group["board_ids"]) for group in stock_groups], dtype=float)
    history: list[dict[str, Any]] = []
    lp_seconds = pricing_seconds = 0.0
    lp_certified = False
    phase_one_infeasible = False

    def matrices() -> tuple[np.ndarray, np.ndarray]:
        items = np.asarray([column["counts"] for column in columns], dtype=float).T
        boards = np.zeros((len(stock_groups), len(columns)))
        for index, column in enumerate(columns):
            boards[group_index[column["stock_group_id"]], index] = 1.0
        return items, boards

    for phase in (1, 2):
        while True:
            items, boards = matrices()
            cost = 0.0 if phase == 1 else 1.0
            equality = np.column_stack((items, np.eye(len(blank_types)))) if phase == 1 else items
            inequality = np.column_stack((boards, np.zeros((len(stock_groups), len(blank_types))))) if phase == 1 else boards
            objective = np.r_[np.zeros(len(columns)), np.ones(len(blank_types))] if phase == 1 else np.ones(len(columns))
            tick = perf_counter()
            lp = linprog(objective, A_ub=inequality, b_ub=capacity, A_eq=equality, b_eq=demand,
                         bounds=(0, None), method="highs")
            lp_seconds += perf_counter() - tick
            if not lp.success:
                raise RuntimeError(f"Restricted master LP failed: {lp.message}")
            tick = perf_counter()
            added, reduced_costs = 0, []
            for group, pricer in zip(stock_groups, pricers):
                local_prices = lp.eqlin.marginals[group["item_indices"]]
                value, local_counts, layout = pricer.price(local_prices)
                counts = [0] * len(blank_types)
                for global_index, quantity in zip(group["item_indices"], local_counts):
                    counts[global_index] = quantity
                reduced = cost - value - lp.ineqlin.marginals[group_index[group["stock_group_id"]]]
                reduced_costs.append(float(reduced))
                key = (group["stock_group_id"], tuple(counts))
                if reduced < -TOL and any(counts) and key not in {(c["stock_group_id"], c["counts"]) for c in columns}:
                    columns.append({"stock_group_id": group["stock_group_id"], "counts": tuple(counts), "layout": layout})
                    added += 1
            pricing_seconds += perf_counter() - tick
            history.append({"phase": phase, "objective": float(lp.fun), "added": added, "columns": len(columns),
                            "min_reduced_cost": min(reduced_costs, default=0.0)})
            # Phase I must run to convergence so an infeasible restricted
            # master cannot be mistaken for an infeasible cutting problem.
            if phase == 2 and iteration_limit is not None and len(history) >= iteration_limit:
                break
            if added:
                continue
            if phase == 1 and lp.fun > 1e-7:
                phase_one_infeasible = True
            else:
                lp_certified = phase == 2
                lp_lower_bound = float(np.dot(demand, lp.eqlin.marginals) + np.dot(capacity, lp.ineqlin.marginals + np.minimum(0, reduced_costs)))
            break
        if phase_one_infeasible:
            break

    result: dict[str, Any] = {"generated_columns": len(columns), "iterations": history, "lp_solve_seconds": lp_seconds,
                              "pricing_seconds": pricing_seconds, "lp_certified": lp_certified,
                              "infeasibility_certified": phase_one_infeasible,
                              "has_incumbent": False, "selected_patterns": []}
    if phase_one_infeasible:
        result.update(status="infeasible", message="Full pricing LP infeasible", solve_seconds=perf_counter() - started)
        return result
    items, boards = matrices()
    options = {"mip_rel_gap": 0.0}
    if time_limit_s is not None:
        options["time_limit"] = time_limit_s
    tick = perf_counter()
    mip = milp(np.ones(len(columns)), integrality=np.ones(len(columns)), bounds=Bounds(0, np.inf),
               constraints=LinearConstraint(np.vstack((items, boards)), np.r_[demand, np.zeros(len(stock_groups))],
                                            np.r_[np.full(len(blank_types), np.inf), capacity]), options=options)
    result["integer_solve_seconds"] = perf_counter() - tick
    if mip.x is not None:
        remaining = demand.astype(int).copy()
        assigned = {group["stock_group_id"]: 0 for group in stock_groups}
        selected = []
        for copies, column in zip(np.rint(mip.x).astype(int), columns):
            group = stock_groups[group_index[column["stock_group_id"]]]
            for _ in range(max(0, copies)):
                kept = []
                for piece in column["layout"]:
                    index = next(i for i, item in enumerate(blank_types) if item["type_id"] == piece["type_id"])
                    if remaining[index] > 0:
                        kept.append(piece)
                        remaining[index] -= 1
                if kept:
                    board_id = group["board_ids"][assigned[group["stock_group_id"]]]
                    assigned[group["stock_group_id"]] += 1
                    selected.append({"board_id": board_id, "stock_group_id": group["stock_group_id"],
                                     "type_counts": {item["type_id"]: sum(p["type_id"] == item["type_id"] for p in kept) for item in blank_types if any(p["type_id"] == item["type_id"] for p in kept)},
                                     "layout": kept})
        integer_lower = ceil(lp_lower_bound - 1e-7) if lp_certified else None
        result.update(status="optimal" if int(mip.status) == 0 else "time_limit_or_iteration_limit", has_incumbent=True,
                      selected_patterns=selected, boards_used=len(selected), integer_lower_bound=integer_lower,
                      integer_optimal=integer_lower is not None and len(selected) == integer_lower,
                      message="Integer optimal (matches full LP bound)" if integer_lower is not None and len(selected) == integer_lower else "Feasible restricted-master plan; global integer optimality unresolved")
    else:
        result.update(status="no_integer_incumbent", message="No integer plan in generated column pool")
    result["solve_seconds"] = perf_counter() - started
    return result


def solve_maximum(
    blank_types: list[dict[str, Any]], stock_groups: list[dict[str, Any]], *, kerf_m: float,
    area_upper_bound: int, maximum_trusses: int | None, time_limit_s: float | None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """TreeFrame's monotone binary search around fixed-demand solves."""
    upper = min(area_upper_bound, maximum_trusses) if maximum_trusses is not None else area_upper_bound
    lower, best, probes = 0, None, []
    while lower < upper:
        count = (lower + upper + 1) // 2
        if progress:
            progress(f"testing {count} trusses ({lower}–{upper})")
        probe = solve_fixed_count(blank_types, stock_groups, count, kerf_m=kerf_m, time_limit_s=time_limit_s)
        probe["truss_count"] = count
        probes.append(probe)
        if probe["has_incumbent"]:
            lower, best = count, probe
        elif probe["infeasibility_certified"]:
            upper = count - 1
        else:
            break
    return {"truss_count": lower, "best": best, "runs": probes, "frame_lower_bound": lower,
            "frame_upper_bound": upper, "maximum_proven": lower == upper,
            "search_upper_bound_trusses": min(area_upper_bound, maximum_trusses) if maximum_trusses is not None else area_upper_bound}
