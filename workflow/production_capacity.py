"""Estimate repeated-truss capacity from a finite slab inventory.

The active solver follows TreeFrameMatching: LP dual prices drive a guillotine
dynamic-programming pricer, then a restricted integer master is solved at
successive binary-search frame counts.  It avoids constructing an exhaustive
layout pool.  The older exhaustive helper functions remain below for backwards
compatible imports, but are not used by :func:`evaluate_production_capacity`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .cutting_assignment import make_member_blanks, shelf_pack
from .column_generation import solve_maximum as solve_column_generation
from .guillotine_patterns import exact_tree_matching_guillotine_patterns


DEFAULT_COMPATIBILITY_DIR = Path("outputs/models/current/compatibility")
def make_blank_types(compatibility: dict[str, Any]) -> list[dict[str, Any]]:
    """Group members requiring the same length × structural-depth blank."""
    thickness_m = float(compatibility["boards"][0]["thickness_m"])
    # Compatibility v2 groups repeated members before this stage. Each demand
    # type is a conservative governing envelope for its member IDs.
    if compatibility.get("demand_types"):
        from .cutting_assignment import minimum_cut_depth_m

        screening_values = compatibility.get("material_screening_values_MPa")
        if screening_values is None:
            screening_values = compatibility["material_design_values_MPa"]
        material = {
            name: float(value)
            for name, value in screening_values.items()
        }
        structural_blanks = []
        for demand_type in compatibility["demand_types"]:
            depth = minimum_cut_depth_m(
                demand_type,
                material,
                thickness_m=thickness_m,
                effective_length_factor=float(
                    compatibility["assumptions"]["effective_length_factor"]
                ),
            )
            optimizer_depth = float(
                demand_type.get("minimum_in_plane_depth_m", 0.0)
            )
            required_depth = max(depth["required_depth_m"], optimizer_depth)
            length_m = float(demand_type["required_board_length_m"])
            structural_blanks.append(
                {
                    "demand_type_id": demand_type["demand_type_id"],
                    "length_m": length_m,
                    "depth_m": required_depth,
                    "thickness_m": thickness_m,
                    "area_m2": length_m * required_depth,
                    "depth_requirements_m": {
                        **depth,
                        "depth_from_karamba_optimizer_m": optimizer_depth,
                        "required_depth_m": required_depth,
                    },
                    "quantity_per_truss": int(demand_type["quantity"]),
                    "member_ids": demand_type["member_ids"],
                }
            )
        # Structural types that resolve to the same physical blank are one
        # cutting-stock item, just as in TreeMatching's item catalogue.
        grouped: dict[tuple[float, float], list[dict[str, Any]]] = {}
        for blank in structural_blanks:
            key = (
                round(float(blank["length_m"]), 9),
                round(float(blank["depth_m"]), 9),
            )
            grouped.setdefault(key, []).append(blank)
        types = []
        for index, ((length_m, depth_m), blanks) in enumerate(sorted(grouped.items()), 1):
            types.append(
                {
                    "type_id": f"T{index:02d}",
                    "length_m": length_m,
                    "depth_m": depth_m,
                    "thickness_m": thickness_m,
                    "area_m2": length_m * depth_m,
                    "quantity_per_truss": sum(int(blank["quantity_per_truss"]) for blank in blanks),
                    "member_ids": [member_id for blank in blanks for member_id in blank["member_ids"]],
                    "demand_type_ids": [blank["demand_type_id"] for blank in blanks],
                }
            )
        return types

    groups: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for blank in make_member_blanks(compatibility):
        key = (round(float(blank["length_m"]), 9), round(float(blank["depth_m"]), 9))
        groups.setdefault(key, []).append(blank)

    types = []
    for index, ((length_m, depth_m), members) in enumerate(sorted(groups.items()), 1):
        types.append(
            {
                "type_id": f"T{index:02d}",
                "length_m": length_m,
                "depth_m": depth_m,
                "thickness_m": thickness_m,
                "area_m2": length_m * depth_m,
                "quantity_per_truss": len(members),
                "member_ids": [member["member_id"] for member in members],
            }
        )
    return types


def generate_repeated_patterns_for_board(
    board: dict[str, Any],
    blank_types: list[dict[str, Any]],
    *,
    kerf_m: float,
    max_patterns: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Enumerate valid shelf patterns with repeated blank-type copies."""
    board_length = float(board["length_m"])
    board_depth = float(board["width_m"])
    board_area = board_length * board_depth
    eligible = [
        item for item in blank_types
        if item["length_m"] <= board_length + 1e-9
        and item["depth_m"] <= board_depth + 1e-9
    ]
    patterns: list[dict[str, Any]] = []
    truncated = False

    def visit(first_index: int, selected: list[dict[str, Any]], used_area: float) -> None:
        nonlocal truncated
        if truncated:
            return
        for index in range(first_index, len(eligible)):
            blank = eligible[index]
            next_area = used_area + float(blank["area_m2"])
            if next_area > board_area + 1e-9:
                continue
            candidate = selected + [blank]
            layout = shelf_pack(board, candidate, kerf_m=kerf_m)
            if layout is None:
                continue
            patterns.append(
                {
                    "board_id": board["board_id"],
                    "type_counts": dict(Counter(piece["type_id"] for piece in layout)),
                    "layout": layout,
                    "used_area_m2": next_area,
                    "unused_area_m2": board_area - next_area,
                }
            )
            if len(patterns) >= max_patterns:
                truncated = True
                return
            # Reuse this index to permit another copy of the same type.
            visit(index, candidate, next_area)
            if truncated:
                return

    # Register every feasible singleton first. This makes the precheck robust
    # if the later repeated-pattern recursion hits its per-board pattern cap.
    for index, blank in enumerate(eligible):
        layout = shelf_pack(board, [blank], kerf_m=kerf_m)
        if layout is None:
            continue
        patterns.append(
            {
                "board_id": board["board_id"],
                "type_counts": {blank["type_id"]: 1},
                "layout": layout,
                "used_area_m2": float(blank["area_m2"]),
                "unused_area_m2": board_area - float(blank["area_m2"]),
            }
        )
        if len(patterns) >= max_patterns:
            return patterns, False

    # Continue from each singleton. This permits repeated copies while avoiding
    # duplicate singleton patterns.
    for index, blank in enumerate(eligible):
        visit(index, [blank], float(blank["area_m2"]))
        if truncated:
            break
    return patterns, not truncated


def generate_pattern_pool(
    compatibility: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Generate the complete TreeMatching-style guillotine pattern pool."""
    blank_types = make_blank_types(compatibility)
    milling = compatibility.get("milling", {})
    # A missing kerf receives the workflow default. An explicit 0.0 is kept:
    # it is required for the published TreeMatching comparison case.
    kerf_m = float(milling["kerf_mm"]) / 1000.0 if "kerf_mm" in milling else 0.003175

    total_board_area = sum(
        float(board["length_m"]) * float(board["width_m"])
        for board in compatibility["boards"]
    )
    one_truss_blank_area = sum(
        item["area_m2"] * item["quantity_per_truss"] for item in blank_types
    )
    maximum_trusses_by_area = max(1, int(total_board_area // one_truss_blank_area))

    if compatibility.get("type_assignments"):
        stock_type_for_board = {
            board_id: stock_type["stock_type_id"]
            for stock_type in compatibility["stock_types"]
            for board_id in stock_type["board_ids"]
        }
        feasible_type_ids_by_stock_type = {
            stock_type["stock_type_id"]: {
                assignment["demand_type_id"]
                for assignment in compatibility["type_assignments"]
                if assignment["stock_type_id"] == stock_type["stock_type_id"]
                and assignment["feasible"]
            }
            for stock_type in compatibility["stock_types"]
        }
        feasible_type_ids_by_board = {
            board["board_id"]: feasible_type_ids_by_stock_type[
                stock_type_for_board[board["board_id"]]
            ]
            for board in compatibility["boards"]
        }
    else:
        feasible_type_ids_by_board = {
            board["board_id"]: {
                blank_type["type_id"]
                for blank_type in blank_types
                if set(blank_type["member_ids"]).issubset({
                    assignment["member_id"]
                    for assignment in compatibility["assignments"]
                    if assignment["board_id"] == board["board_id"] and assignment["feasible"]
                })
            }
            for board in compatibility["boards"]
        }

    # TreeMatching-style stock groups: physically interchangeable slabs share
    # one pattern pool and one integer availability constraint.  Keeping one
    # column per physical slab creates an unnecessarily huge MILP.
    stock_groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for board in compatibility["boards"]:
        eligible_types = [
            blank_type
            for blank_type in blank_types
            if set(blank_type.get("demand_type_ids", [blank_type["type_id"]])).issubset(
                feasible_type_ids_by_board[board["board_id"]]
            )
        ]
        # A selected pattern cannot contain more of a lumber-board type than the
        # total demand at the global area upper bound. This is a safe exact
        # pruning bound because the master MILP enforces equality, not surplus.
        limits = [
            maximum_trusses_by_area * int(blank_type["quantity_per_truss"])
            for blank_type in eligible_types
        ]
        key = (
            round(float(board["length_m"]), 9),
            round(float(board["width_m"]), 9),
            tuple(blank_type["type_id"] for blank_type in eligible_types),
            tuple(limits),
        )
        if key not in stock_groups:
            stock_groups[key] = {
                "stock_group_id": f"S{len(stock_groups) + 1:03d}",
                "length_m": float(board["length_m"]),
                "depth_m": float(board["width_m"]),
                "eligible_types": eligible_types,
                "limits": limits,
                "board_ids": [],
            }
        stock_groups[key]["board_ids"].append(board["board_id"])

    patterns: list[dict[str, Any]] = []
    cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for key, group in stock_groups.items():
        eligible_types = group["eligible_types"]
        if key not in cache:
            cache[key] = exact_tree_matching_guillotine_patterns(
                eligible_types,
                board_length_m=group["length_m"],
                board_depth_m=group["depth_m"],
                kerf_m=kerf_m,
                limits=group["limits"],
            )
        cached_patterns = cache[key]
        patterns.extend(
            {
                **pattern,
                "stock_group_id": group["stock_group_id"],
                "stock_group_board_ids": group["board_ids"],
                "stock_group_board_area_m2": group["length_m"] * group["depth_m"],
            }
            for pattern in cached_patterns
        )
    return patterns, blank_types, kerf_m


def build_column_stock_groups(
    compatibility: dict[str, Any],
    blank_types: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group interchangeable boards, retaining their structural eligibility."""
    if compatibility.get("type_assignments"):
        stock_type_for_board = {
            board_id: stock_type["stock_type_id"]
            for stock_type in compatibility["stock_types"]
            for board_id in stock_type["board_ids"]
        }
        eligible_demands = {
            stock_type["stock_type_id"]: {
                assignment["demand_type_id"]
                for assignment in compatibility["type_assignments"]
                if assignment["stock_type_id"] == stock_type["stock_type_id"]
                and assignment["feasible"]
            }
            for stock_type in compatibility["stock_types"]
        }
        eligible_for_board = {
            board["board_id"]: eligible_demands[stock_type_for_board[board["board_id"]]]
            for board in compatibility["boards"]
        }
    else:
        eligible_for_board = {
            board["board_id"]: {
                blank["type_id"] for blank in blank_types
                if set(blank["member_ids"]).issubset({
                    assignment["member_id"] for assignment in compatibility["assignments"]
                    if assignment["board_id"] == board["board_id"] and assignment["feasible"]
                })
            }
            for board in compatibility["boards"]
        }

    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for board in compatibility["boards"]:
        eligible_ids = tuple(
            blank["type_id"] for blank in blank_types
            if set(blank.get("demand_type_ids", [blank["type_id"]])).issubset(
                eligible_for_board[board["board_id"]]
            )
        )
        if not eligible_ids:
            continue
        key = (round(float(board["length_m"]), 9), round(float(board["width_m"]), 9), eligible_ids)
        if key not in groups:
            groups[key] = {
                "stock_group_id": f"S{len(groups) + 1:03d}",
                "length_m": float(board["length_m"]),
                "depth_m": float(board["width_m"]),
                "eligible_type_ids": eligible_ids,
                "board_ids": [],
            }
        groups[key]["board_ids"].append(board["board_id"])
    return list(groups.values())


def solve_for_truss_count(
    compatibility: dict[str, Any],
    patterns: list[dict[str, Any]],
    blank_types: list[dict[str, Any]],
    truss_count: int,
    *,
    time_limit_s: float | None,
) -> dict[str, Any]:
    """Choose unique-board patterns supplying the requested truss count."""
    type_ids = [item["type_id"] for item in blank_types]
    type_index = {type_id: index for index, type_id in enumerate(type_ids)}
    stock_groups = {
        pattern["stock_group_id"]: {
            "board_ids": pattern["stock_group_board_ids"],
            "board_area_m2": float(pattern["stock_group_board_area_m2"]),
        }
        for pattern in patterns
    }
    stock_group_ids = list(stock_groups)
    stock_group_index = {group_id: index for index, group_id in enumerate(stock_group_ids)}
    missing = [
        blank_type["type_id"] for blank_type in blank_types
        if not any(pattern["type_counts"].get(blank_type["type_id"], 0) for pattern in patterns)
    ]
    if missing:
        return {
            "status": "infeasible_precheck",
            "truss_count": truss_count,
            "blank_types_without_pattern": missing,
            "selected_patterns": [],
        }

    matrix = lil_matrix((len(type_ids) + len(stock_group_ids), len(patterns)))
    objective = np.empty(len(patterns))
    variable_upper = np.empty(len(patterns))
    for index, pattern in enumerate(patterns):
        for type_id, quantity in pattern["type_counts"].items():
            matrix[type_index[type_id], index] = quantity
        group = stock_groups[pattern["stock_group_id"]]
        matrix[len(type_ids) + stock_group_index[pattern["stock_group_id"]], index] = 1.0
        objective[index] = group["board_area_m2"]
        variable_upper[index] = len(group["board_ids"])

    required = np.array(
        [truss_count * int(item["quantity_per_truss"]) for item in blank_types],
        dtype=float,
    )
    lower = np.concatenate((required, np.zeros(len(stock_group_ids))))
    # Exact demand is important for production capacity: surplus cuts consume
    # finite stock and should not masquerade as part of a truss solution.
    upper = np.concatenate((
        required,
        np.array([len(stock_groups[group_id]["board_ids"]) for group_id in stock_group_ids]),
    ))
    options = {} if time_limit_s is None else {"time_limit": time_limit_s}
    result = milp(
        c=objective,
        integrality=np.ones(len(patterns)),
        bounds=Bounds(0.0, variable_upper),
        constraints=LinearConstraint(matrix.tocsr(), lower, upper),
        options=options,
    )
    names = {0: "optimal", 1: "time_limit_or_iteration_limit", 2: "infeasible", 3: "unbounded", 4: "solver_error"}
    selected: list[dict[str, Any]] = []
    if result.x is not None:
        next_board_index = {group_id: 0 for group_id in stock_group_ids}
        for pattern, value in zip(patterns, result.x):
            copies = int(round(value))
            if copies <= 0:
                continue
            group_id = pattern["stock_group_id"]
            board_ids = stock_groups[group_id]["board_ids"]
            for _ in range(copies):
                board_id = board_ids[next_board_index[group_id]]
                next_board_index[group_id] += 1
                selected.append({
                    **pattern,
                    "board_id": board_id,
                })
    return {
        "status": names.get(int(result.status), "unknown"),
        "solver_message": result.message,
        "truss_count": truss_count,
        "objective_opened_board_area_m2": float(result.fun) if result.fun is not None else None,
        "selected_patterns": selected,
    }


def solve_maximum_truss_count(
    patterns: list[dict[str, Any]],
    blank_types: list[dict[str, Any]],
    *,
    maximum_trusses: int,
    time_limit_s: float | None,
) -> dict[str, Any]:
    """Maximize complete trusses in one pattern-oriented integer program."""
    type_ids = [item["type_id"] for item in blank_types]
    type_index = {type_id: index for index, type_id in enumerate(type_ids)}
    stock_groups = {
        pattern["stock_group_id"]: {
            "board_ids": pattern["stock_group_board_ids"],
        }
        for pattern in patterns
    }
    stock_group_ids = list(stock_groups)
    stock_group_index = {
        group_id: index for index, group_id in enumerate(stock_group_ids)
    }
    missing = [
        blank_type["type_id"] for blank_type in blank_types
        if not any(
            pattern["type_counts"].get(blank_type["type_id"], 0)
            for pattern in patterns
        )
    ]
    if missing:
        return {
            "status": "infeasible_precheck",
            "solver_message": "At least one lumber-board type has no cutting pattern.",
            "truss_count": 0,
            "blank_types_without_pattern": missing,
            "maximum_proven": True,
            "reached_search_ceiling": False,
        }

    pattern_count = len(patterns)
    truss_variable = pattern_count
    matrix = lil_matrix(
        (len(type_ids) + len(stock_group_ids), pattern_count + 1)
    )
    variable_upper = np.empty(pattern_count + 1)
    for index, pattern in enumerate(patterns):
        for type_id, quantity in pattern["type_counts"].items():
            matrix[type_index[type_id], index] = quantity
        group_id = pattern["stock_group_id"]
        matrix[len(type_ids) + stock_group_index[group_id], index] = 1.0
        variable_upper[index] = len(stock_groups[group_id]["board_ids"])

    for blank_type in blank_types:
        matrix[type_index[blank_type["type_id"]], truss_variable] = -int(
            blank_type["quantity_per_truss"]
        )
    variable_upper[truss_variable] = maximum_trusses

    lower = np.zeros(len(type_ids) + len(stock_group_ids))
    upper = np.concatenate((
        np.zeros(len(type_ids)),
        np.array([
            len(stock_groups[group_id]["board_ids"])
            for group_id in stock_group_ids
        ]),
    ))
    objective = np.zeros(pattern_count + 1)
    objective[truss_variable] = -1.0
    options = {} if time_limit_s is None else {"time_limit": time_limit_s}
    result = milp(
        c=objective,
        integrality=np.ones(pattern_count + 1),
        bounds=Bounds(0.0, variable_upper),
        constraints=LinearConstraint(matrix.tocsr(), lower, upper),
        options=options,
    )
    names = {
        0: "optimal",
        1: "time_limit_or_iteration_limit",
        2: "infeasible",
        3: "unbounded",
        4: "solver_error",
    }
    truss_count = (
        max(0, int(round(float(result.x[truss_variable]))))
        if result.x is not None
        else 0
    )
    selected: list[dict[str, Any]] = []
    if result.x is not None:
        next_board_index = {group_id: 0 for group_id in stock_group_ids}
        for pattern, value in zip(patterns, result.x[:pattern_count]):
            copies = int(round(value))
            if copies <= 0:
                continue
            group_id = pattern["stock_group_id"]
            board_ids = stock_groups[group_id]["board_ids"]
            for _ in range(copies):
                board_id = board_ids[next_board_index[group_id]]
                next_board_index[group_id] += 1
                selected.append({**pattern, "board_id": board_id})
    reached_ceiling = truss_count >= maximum_trusses
    return {
        "status": names.get(int(result.status), "unknown"),
        "solver_message": result.message,
        "truss_count": truss_count,
        "search_upper_bound_trusses": maximum_trusses,
        "maximum_proven": int(result.status) == 0 or reached_ceiling,
        "reached_search_ceiling": reached_ceiling,
        "mip_gap": (
            float(result.mip_gap)
            if getattr(result, "mip_gap", None) is not None
            else None
        ),
        "mip_dual_bound": (
            float(result.mip_dual_bound)
            if getattr(result, "mip_dual_bound", None) is not None
            else None
        ),
        "selected_patterns": selected,
    }


def evaluate_production_capacity(
    compatibility: dict[str, Any],
    *,
    time_limit_s: float | None = None,
    maximum_trusses: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Find capacity with TreeFrame-style delayed column generation.

    Zero kerf follows TreeFrameMatching exactly.  For the workflow's usual
    non-zero kerf, the pricer pads both lumber-board dimensions by the kerf so every
    reported layout is physically safe; that conservative adaptation is a
    lower bound for the true kerf-aware capacity.
    """
    started = perf_counter()
    blank_types = make_blank_types(compatibility)
    milling = compatibility.get("milling", {})
    kerf_m = float(milling["kerf_mm"]) / 1000.0 if "kerf_mm" in milling else 0.003175
    stock_groups = build_column_stock_groups(compatibility, blank_types)
    total_board_area = sum(
        float(board["length_m"]) * float(board["width_m"])
        for board in compatibility["boards"]
    )
    one_truss_blank_area = sum(
        item["area_m2"] * item["quantity_per_truss"] for item in blank_types
    )
    area_upper_bound = int(total_board_area // one_truss_blank_area)
    search_limit = (
        min(maximum_trusses, area_upper_bound)
        if maximum_trusses is not None
        else area_upper_bound
    )
    if progress:
        progress(f"column generation / binary search (upper bound {search_limit})")
    result = solve_column_generation(
        blank_types, stock_groups, kerf_m=kerf_m, area_upper_bound=area_upper_bound,
        maximum_trusses=maximum_trusses, time_limit_s=time_limit_s, progress=progress,
    )
    best = result["best"]
    # The pure TreeFrame method is exact only at zero kerf and only if the
    # binary interval closes.  The padded-kerf adaptation remains useful but
    # must be reported as a feasible lower bound for the real saw model.
    global_maximum_proven = bool(result["maximum_proven"] and kerf_m <= 1e-12 and search_limit >= area_upper_bound)
    return {
        "schema": "truss_production_capacity_v5",
        "terminology": {
            "inventory_item": "slab",
            "truss_member_piece": "lumber board",
            "legacy_field_note": "The established blank_types and board_id JSON keys are retained for backward compatibility; they refer to lumber-board types and source slabs.",
        },
        "topology": compatibility.get("topology"),
        "status": "completed" if best is not None else "no_feasible_truss_found",
        "capacity_type": (
            "exact_maximum_under_zero_kerf_guillotine_cutting_model"
            if global_maximum_proven
            else "feasible_lower_bound_under_column_generation_model"
        ),
        "assumptions": {
            "packing_model": "TreeFrameMatching-style delayed column generation with guillotine pricing",
            "member_multiplicity": "patterns allow repeated copies of every lumber-board type",
            "optimization": "binary search on truss count; each probe uses Phase-I/Phase-II LP column generation then a restricted integer master",
            "cut_kerf_m": kerf_m,
            "kerf_treatment": "exact TreeFrame formulation when zero; non-zero kerf uses conservative padding of both lumber-board dimensions",
            "scope": "Finite slab inventory, listed lumber-board types, fixed orientation, and guillotine cuts. The integer master is not branch-and-price; inspect the certification fields before treating a result as globally optimal.",
        },
        "pattern_enumeration_complete_for_guillotine_pool": False,
        "blank_types": blank_types,
        "summary": {
            "physical_slabs": len(compatibility["boards"]),
            "physical_boards": len(compatibility["boards"]),
            "stock_groups": len(stock_groups),
            "lumber_board_types_per_truss": len(blank_types),
            "blank_types_per_truss": len(blank_types),
            "lumber_boards_per_truss": sum(item["quantity_per_truss"] for item in blank_types),
            "member_blanks_per_truss": sum(item["quantity_per_truss"] for item in blank_types),
            "generated_patterns": sum(run.get("generated_columns", 0) for run in result["runs"]),
            "total_board_area_m2": total_board_area,
            "one_truss_blank_area_m2": one_truss_blank_area,
            "area_upper_bound_trusses": area_upper_bound,
            "proved_feasible_truss_count": result["truss_count"],
            "maximum_truss_count_proven": global_maximum_proven,
            "maximum_within_search_bound_proven": result["maximum_proven"],
            "capacity_search_lower_bound_trusses": result["frame_lower_bound"],
            "capacity_search_upper_bound_trusses": result["frame_upper_bound"],
            "production_capacity_seconds": perf_counter() - started,
        },
        "runs": result["runs"],
        "best_solution": ({**best, "truss_count": result["truss_count"]} if best else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate repeated-truss inventory capacity.")
    parser.add_argument("--topology", required=True)
    parser.add_argument("--compatibility-dir", type=Path, default=DEFAULT_COMPATIBILITY_DIR)
    parser.add_argument("--time-limit-s", type=float, default=None)
    parser.add_argument("--maximum-trusses", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    compatibility = json.loads((args.compatibility_dir / f"{args.topology}.json").read_text(encoding="utf-8"))
    report = evaluate_production_capacity(
        compatibility,
        time_limit_s=args.time_limit_s,
        maximum_trusses=args.maximum_trusses,
    )
    output = args.output or args.compatibility_dir / f"{args.topology}_production_capacity.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {output.resolve()} - feasible production count: {report['summary']['proved_feasible_truss_count']}")


if __name__ == "__main__":
    main()
