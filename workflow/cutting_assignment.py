"""Assign cut member blanks to finite boards with a restricted cutting-stock MILP.

Each member is represented by a rectangular blank: its grain-direction length
plus trim allowance and its minimum in-plane depth required by the preliminary
axial, bending, shear, and Euler-buckling screen.  For each physical board,
valid shelf/guillotine layouts are generated, then SciPy/HiGHS selects at most
one layout per board while covering every truss member exactly once.

The shelf-pattern pool is intentionally a valid restricted subset of all 2D
layouts.  A reported solution is geometrically valid; an infeasible result is
not yet a proof that unrestricted 2D packing is impossible.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


DEFAULT_COMPATIBILITY_DIR = Path("outputs/models/current/compatibility")
DEFAULT_MAX_PATTERNS_PER_BOARD = 20_000


def minimum_cut_depth_m(
    requirement: dict[str, Any],
    material_values_mpa: dict[str, float],
    *,
    thickness_m: float,
    effective_length_factor: float,
) -> dict[str, float]:
    """Calculate the minimum in-plane rectangular depth for one member blank.

    The fixed board thickness is its out-of-plane breadth.  The returned depth
    satisfies the same preliminary checks used in ``member_compatibility``.
    """
    tension = float(requirement["axial_tension_demand_kN"])
    compression = float(requirement["axial_compression_demand_kN"])
    bending = float(requirement["max_abs_bending_moment_demand_kNm"])
    shear = float(requirement["max_abs_shear_demand_kN"])
    length_m = float(requirement["member_length_m"])
    breadth = thickness_m

    depth_tension = tension / (material_values_mpa["Ft_tension_parallel"] * 1_000.0 * breadth)
    depth_crushing = compression / (material_values_mpa["Fc_compression_parallel"] * 1_000.0 * breadth)
    depth_bending = math.sqrt(
        6.0 * bending / (material_values_mpa["Fb_bending"] * 1_000.0 * breadth)
    )
    depth_shear = 1.5 * shear / (material_values_mpa["Fv_shear_parallel"] * 1_000.0 * breadth)

    effective_length = effective_length_factor * length_m
    # With depth >= breadth, weak-axis I = depth * breadth³ / 12.
    depth_euler = (
        compression
        * effective_length**2
        * 12.0
        / (math.pi**2 * material_values_mpa["E"] * 1_000.0 * breadth**3)
    )
    required_depth = max(
        breadth,
        depth_tension,
        depth_crushing,
        depth_bending,
        depth_shear,
        depth_euler,
    )
    return {
        "required_depth_m": required_depth,
        "depth_from_tension_m": depth_tension,
        "depth_from_compression_crushing_m": depth_crushing,
        "depth_from_compression_euler_m": depth_euler,
        "depth_from_bending_m": depth_bending,
        "depth_from_shear_m": depth_shear,
    }


def make_member_blanks(compatibility: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert structural requirements to fixed-size cutting blanks."""
    screening_values = compatibility.get("material_screening_values_MPa")
    if screening_values is None:
        screening_values = compatibility["material_design_values_MPa"]
    material = {
        name: float(value)
        for name, value in screening_values.items()
    }
    thicknesses = {float(board["thickness_m"]) for board in compatibility["boards"]}
    if len(thicknesses) != 1:
        raise ValueError(
            "This initial cutting model requires a single board thickness. "
            "Use the later mixed-thickness extension for a varied inventory."
        )
    thickness_m = thicknesses.pop()
    effective_length_factor = float(
        compatibility["assumptions"]["effective_length_factor"]
    )
    blanks = []
    for requirement in compatibility["requirements"]:
        depth = minimum_cut_depth_m(
            requirement,
            material,
            thickness_m=thickness_m,
            effective_length_factor=effective_length_factor,
        )
        optimizer_depth = float(requirement.get("minimum_in_plane_depth_m", 0.0))
        required_depth = max(depth["required_depth_m"], optimizer_depth)
        blanks.append(
            {
                "member_id": requirement["member_id"],
                "length_m": float(requirement["required_board_length_m"]),
                "depth_m": required_depth,
                "area_m2": float(requirement["required_board_length_m"])
                * required_depth,
                "depth_requirements_m": {
                    **depth,
                    "depth_from_karamba_optimizer_m": optimizer_depth,
                    "required_depth_m": required_depth,
                },
            }
        )
    return blanks


def shelf_pack(
    board: dict[str, Any],
    pieces: list[dict[str, Any]],
    *,
    kerf_m: float,
) -> list[dict[str, Any]] | None:
    """Pack fixed-orientation pieces in valid depth-first shelf rows.

    The resulting layout is guillotine-compatible: first rip horizontal shelves
    from the board, then crosscut the member blanks within each shelf.  It is a
    sufficient feasibility test, not a complete unrestricted-packing test.
    """
    board_length = float(board["length_m"])
    board_depth = float(board["width_m"])
    shelves: list[dict[str, Any]] = []
    used_depth = 0.0

    for piece in sorted(
        pieces,
        key=lambda item: (
            -item["depth_m"],
            -item["length_m"],
            item.get("member_id", item.get("type_id", "")),
        ),
    ):
        if piece["length_m"] > board_length + 1e-9 or piece["depth_m"] > board_depth + 1e-9:
            return None

        placed = False
        for shelf in shelves:
            extra_length = piece["length_m"] + (kerf_m if shelf["pieces"] else 0.0)
            if piece["depth_m"] <= shelf["depth_m"] + 1e-9 and shelf["used_length_m"] + extra_length <= board_length + 1e-9:
                x = shelf["used_length_m"] + (kerf_m if shelf["pieces"] else 0.0)
                shelf["pieces"].append({**piece, "x_m": x, "y_m": shelf["y_m"]})
                shelf["used_length_m"] = x + piece["length_m"]
                placed = True
                break

        if placed:
            continue

        y = used_depth + (kerf_m if shelves else 0.0)
        if y + piece["depth_m"] > board_depth + 1e-9:
            return None
        shelf = {
            "y_m": y,
            "depth_m": piece["depth_m"],
            "used_length_m": piece["length_m"],
            "pieces": [{**piece, "x_m": 0.0, "y_m": y}],
        }
        shelves.append(shelf)
        used_depth = y + piece["depth_m"]

    return [piece for shelf in shelves for piece in shelf["pieces"]]


def generate_patterns_for_board(
    board: dict[str, Any],
    blanks: list[dict[str, Any]],
    *,
    kerf_m: float,
    max_patterns: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Enumerate valid shelf patterns for one board from member-blank subsets."""
    eligible = [
        blank
        for blank in blanks
        if blank["length_m"] <= float(board["length_m"]) + 1e-9
        and blank["depth_m"] <= float(board["width_m"]) + 1e-9
    ]
    board_area = float(board["length_m"]) * float(board["width_m"])
    patterns = []
    complete = True

    for subset_size in range(1, len(eligible) + 1):
        for subset in combinations(eligible, subset_size):
            if sum(piece["area_m2"] for piece in subset) > board_area + 1e-9:
                continue
            layout = shelf_pack(board, list(subset), kerf_m=kerf_m)
            if layout is None:
                continue
            used_area = sum(piece["area_m2"] for piece in layout)
            patterns.append(
                {
                    "board_id": board["board_id"],
                    "member_ids": [piece["member_id"] for piece in layout],
                    "layout": layout,
                    "used_area_m2": used_area,
                    "unused_area_m2": board_area - used_area,
                }
            )
            if len(patterns) >= max_patterns:
                complete = False
                return patterns, complete
    return patterns, complete


def solve_cutting_assignment(
    compatibility: dict[str, Any],
    *,
    max_patterns_per_board: int = DEFAULT_MAX_PATTERNS_PER_BOARD,
    time_limit_s: float = 60.0,
) -> dict[str, Any]:
    """Generate shelf patterns and select finite-board patterns with HiGHS."""
    if max_patterns_per_board <= 0:
        raise ValueError("max_patterns_per_board must be positive")
    blanks = make_member_blanks(compatibility)
    boards = compatibility["boards"]
    kerf_m = float(compatibility.get("milling", {}).get("kerf_mm", 0.0)) / 1000.0
    # Compatibility reports written before v1.1 do not contain milling. The
    # project default is retained as a deliberate, conservative fallback.
    if kerf_m == 0.0:
        kerf_m = 0.003175

    patterns: list[dict[str, Any]] = []
    pattern_pool_complete = True
    board_pattern_counts: dict[str, int] = {}
    for board in boards:
        board_patterns, complete = generate_patterns_for_board(
            board,
            blanks,
            kerf_m=kerf_m,
            max_patterns=max_patterns_per_board,
        )
        patterns.extend(board_patterns)
        board_pattern_counts[board["board_id"]] = len(board_patterns)
        pattern_pool_complete = pattern_pool_complete and complete

    member_ids = [blank["member_id"] for blank in blanks]
    member_index = {member_id: index for index, member_id in enumerate(member_ids)}
    board_ids = [board["board_id"] for board in boards]
    board_index = {board_id: index for index, board_id in enumerate(board_ids)}
    candidates_per_member = {
        member_id: sum(member_id in pattern["member_ids"] for pattern in patterns)
        for member_id in member_ids
    }
    missing_members = [
        member_id
        for member_id, count in candidates_per_member.items()
        if count == 0
    ]
    if missing_members:
        return {
            "schema": "truss_cutting_assignment_v1",
            "topology": compatibility.get("topology"),
            "status": "infeasible_precheck",
            "reason": "At least one member blank fits no physical board.",
            "members_without_candidate_blank": missing_members,
            "pattern_pool_complete": pattern_pool_complete,
            "blanks": blanks,
            "summary": {
                "members": len(member_ids),
                "physical_boards": len(boards),
                "generated_patterns": len(patterns),
            },
            "selected_patterns": [],
        }

    if not patterns:
        raise RuntimeError("No cutting patterns were generated")

    constraints = lil_matrix((len(member_ids) + len(board_ids), len(patterns)))
    objective = np.empty(len(patterns))
    for index, pattern in enumerate(patterns):
        for member_id in pattern["member_ids"]:
            constraints[member_index[member_id], index] = 1.0
        constraints[len(member_ids) + board_index[pattern["board_id"]], index] = 1.0
        # Exact member coverage makes total blank area constant. Thus this
        # equivalent objective minimizes the area of physical boards opened.
        board = next(item for item in boards if item["board_id"] == pattern["board_id"])
        objective[index] = float(board["length_m"]) * float(board["width_m"])

    lower = np.concatenate((np.ones(len(member_ids)), np.zeros(len(board_ids))))
    upper = np.ones(len(member_ids) + len(board_ids))
    result = milp(
        c=objective,
        integrality=np.ones(len(patterns)),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(constraints.tocsr(), lower, upper),
        options={"time_limit": time_limit_s},
    )
    status_names = {
        0: "optimal",
        1: "time_limit_or_iteration_limit",
        2: "infeasible",
        3: "unbounded",
        4: "solver_error",
    }
    status = status_names.get(int(result.status), "unknown")
    selected_patterns = []
    if result.x is not None:
        selected_patterns = [
            pattern for pattern, value in zip(patterns, result.x) if value > 0.5
        ]

    used_board_ids = {pattern["board_id"] for pattern in selected_patterns}
    used_area = sum(pattern["used_area_m2"] for pattern in selected_patterns)
    opened_area = sum(
        float(board["length_m"]) * float(board["width_m"])
        for board in boards
        if board["board_id"] in used_board_ids
    )
    return {
        "schema": "truss_cutting_assignment_v1",
        "topology": compatibility.get("topology"),
        "status": status,
        "solver_message": result.message,
        "pattern_pool_complete": pattern_pool_complete,
        "assumptions": {
            "packing_model": "restricted depth-first shelf layouts; grain direction follows member length",
            "cut_kerf_m": kerf_m,
            "warning": "A feasible solution is valid for this shelf/guillotine model. Infeasibility does not rule out unrestricted 2D packing until the pattern pool is made complete.",
        },
        "blanks": blanks,
        "board_pattern_counts": board_pattern_counts,
        "summary": {
            "members": len(member_ids),
            "physical_boards": len(boards),
            "generated_patterns": len(patterns),
            "opened_boards": len(used_board_ids),
            "opened_board_area_m2": opened_area,
            "member_blank_area_m2": used_area,
            "unused_opened_area_m2": opened_area - used_area,
        },
        "selected_patterns": selected_patterns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve a restricted cutting-stock assignment using SciPy/HiGHS."
    )
    parser.add_argument("--topology", required=True)
    parser.add_argument(
        "--compatibility-dir", type=Path, default=DEFAULT_COMPATIBILITY_DIR
    )
    parser.add_argument("--max-patterns-per-board", type=int, default=DEFAULT_MAX_PATTERNS_PER_BOARD)
    parser.add_argument("--time-limit-s", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    input_path = args.compatibility_dir / f"{args.topology}.json"
    compatibility = json.loads(input_path.read_text(encoding="utf-8"))
    result = solve_cutting_assignment(
        compatibility,
        max_patterns_per_board=args.max_patterns_per_board,
        time_limit_s=args.time_limit_s,
    )
    output = args.output or args.compatibility_dir / f"{args.topology}_cutting.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {output.resolve()} — cutting assignment status: {result['status']}")


if __name__ == "__main__":
    main()
