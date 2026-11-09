"""Estimate repeated-truss capacity from a finite board inventory.

Geometrically identical member blanks are grouped, and each board pattern can
contain repeated copies of a blank type. SciPy/HiGHS maximizes the number of
complete trusses directly, then minimizes opened stock at that count.

Patterns are exhaustively enumerated TreeMatching-style guillotine layouts.
The reported count is therefore exact for the stated finite inventory, kerf,
fixed-orientation, guillotine-cutting model when the master MILP is optimal.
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

    # TreeMatching-style stock groups: physically interchangeable boards share
    # one pattern pool and one integer availability constraint.  Keeping one
    # column per physical board creates an unnecessarily huge MILP.
    stock_groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for board in compatibility["boards"]:
        eligible_types = [
            blank_type
            for blank_type in blank_types
            if set(blank_type.get("demand_type_ids", [blank_type["type_id"]])).issubset(
                feasible_type_ids_by_board[board["board_id"]]
            )
        ]
        # A selected pattern cannot contain more of a blank type than the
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
            "solver_message": "At least one blank type has no cutting pattern.",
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
    """Find the exact maximum under the finite guillotine-cutting model."""
    started = perf_counter()
    patterns, blank_types, kerf_m = generate_pattern_pool(compatibility)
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
    runs: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    if progress:
        progress(f"maximizing complete trusses (upper bound {search_limit})")
    maximum_started = perf_counter()
    maximum_run = solve_maximum_truss_count(
        patterns,
        blank_types,
        maximum_trusses=search_limit,
        time_limit_s=time_limit_s,
    )
    maximum_seconds = perf_counter() - maximum_started
    maximum_run["solve_seconds"] = maximum_seconds
    runs.append({
        "stage": "maximize_truss_count",
        **{
            key: value
            for key, value in maximum_run.items()
            if key != "selected_patterns"
        },
    })
    if progress:
        proof = "proven" if maximum_run["maximum_proven"] else "incumbent"
        progress(
            f"maximum-count solve: {maximum_run['status']}; "
            f"{maximum_run['truss_count']} trusses "
            f"({proof}, {maximum_seconds:.1f} s)"
        )

    if maximum_run["truss_count"] > 0:
        # The maximum-count incumbent is already a valid cutting plan. The
        # second solve only improves its opened-stock objective.
        best = maximum_run
        if progress:
            progress(
                f"minimizing opened area for {maximum_run['truss_count']} trusses"
            )
        refinement_started = perf_counter()
        fixed_run = solve_for_truss_count(
            compatibility,
            patterns,
            blank_types,
            maximum_run["truss_count"],
            time_limit_s=time_limit_s,
        )
        refinement_seconds = perf_counter() - refinement_started
        runs.append({
            "stage": "minimize_opened_board_area",
            "solve_seconds": refinement_seconds,
            **{
                key: value
                for key, value in fixed_run.items()
                if key != "selected_patterns"
            },
        })
        if fixed_run["selected_patterns"]:
            best = fixed_run
        if progress:
            progress(
                f"opened-area solve: {fixed_run['status']} "
                f"({refinement_seconds:.1f} s)"
            )

    global_maximum_proven = (
        maximum_run["maximum_proven"] and search_limit >= area_upper_bound
    )
    return {
        "schema": "truss_production_capacity_v4",
        "topology": compatibility.get("topology"),
        "status": "completed" if best else "no_feasible_truss_found",
        "capacity_type": (
            "exact_maximum_under_guillotine_cutting_model"
            if global_maximum_proven
            else "feasible_lower_bound_under_guillotine_cutting_model"
        ),
        "assumptions": {
            "packing_model": "exhaustive TreeMatching-style guillotine patterns",
            "member_multiplicity": "patterns allow repeated copies of every blank type",
            "optimization": "one MILP maximizes complete trusses; a second MILP minimizes opened-board area at that count",
            "cut_kerf_m": kerf_m,
            "scope": "Exact for the finite inventory, listed blank types, fixed orientation, and guillotine cuts. It does not claim optimality for unrestricted non-guillotine packing.",
        },
        "pattern_enumeration_complete_for_guillotine_pool": True,
        "blank_types": blank_types,
        "summary": {
            "physical_boards": len(compatibility["boards"]),
            "stock_groups": len({pattern["stock_group_id"] for pattern in patterns}),
            "blank_types_per_truss": len(blank_types),
            "member_blanks_per_truss": sum(item["quantity_per_truss"] for item in blank_types),
            "generated_patterns": len(patterns),
            "total_board_area_m2": total_board_area,
            "one_truss_blank_area_m2": one_truss_blank_area,
            "area_upper_bound_trusses": area_upper_bound,
            "proved_feasible_truss_count": maximum_run["truss_count"],
            "maximum_truss_count_proven": global_maximum_proven,
            "maximum_within_search_bound_proven": maximum_run["maximum_proven"],
            "capacity_search_status": maximum_run["status"],
            "capacity_search_upper_bound_trusses": search_limit,
            "capacity_search_seconds": maximum_seconds,
            "production_capacity_seconds": perf_counter() - started,
        },
        "runs": runs,
        "best_solution": best,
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
