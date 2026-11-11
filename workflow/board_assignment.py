"""Solve a one-slab-per-member assignment MILP with SciPy/HiGHS.

This is deliberately the first, simple assignment model: one complete physical
slab is allocated to one structural member, and each slab can be allocated
once.  It does not yet cut multiple members from one slab; that is the next
TreeMatching-style cutting-pattern layer.

Example:
    python board_assignment.py --topology fan
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


DEFAULT_COMPATIBILITY_DIR = Path("outputs/models/current/compatibility")


def utilization(demand: float, capacity: float) -> float:
    """Return a non-negative demand/capacity ratio for assignment reporting."""
    return demand / capacity if capacity > 0 else float("inf")


def solve_assignment(
    compatibility: dict[str, Any],
    *,
    time_limit_s: float = 60.0,
) -> dict[str, Any]:
    """Assign unique feasible physical slabs to all members using HiGHS."""
    requirements = compatibility["requirements"]
    boards = {board["board_id"]: board for board in compatibility["boards"]}
    feasible_pairs = [
        pair for pair in compatibility["assignments"] if pair["feasible"]
    ]
    member_ids = [requirement["member_id"] for requirement in requirements]
    member_index = {member_id: index for index, member_id in enumerate(member_ids)}
    board_ids = list(boards)
    board_index = {board_id: index for index, board_id in enumerate(board_ids)}
    requirement_by_id = {
        requirement["member_id"]: requirement for requirement in requirements
    }

    candidate_count = {
        member_id: sum(pair["member_id"] == member_id for pair in feasible_pairs)
        for member_id in member_ids
    }
    missing_members = [
        member_id for member_id, count in candidate_count.items() if count == 0
    ]
    if missing_members:
        return {
            "schema": "truss_board_assignment_v1",
            "topology": compatibility.get("topology"),
            "status": "infeasible_precheck",
            "reason": "One or more members have no individually compatible physical slab.",
            "members_without_candidates": missing_members,
            "summary": {
                "members": len(member_ids),
                "physical_boards": len(board_ids),
                "feasible_candidate_pairs": len(feasible_pairs),
            },
            "assignments": [],
        }

    # One binary variable x[i] per feasible (member, board) pair.
    variable_count = len(feasible_pairs)
    constraints = lil_matrix((len(member_ids) + len(board_ids), variable_count))
    objective = np.empty(variable_count)

    for variable, pair in enumerate(feasible_pairs):
        member_id = pair["member_id"]
        board_id = pair["board_id"]
        constraints[member_index[member_id], variable] = 1.0
        constraints[len(member_ids) + board_index[board_id], variable] = 1.0
        # Whole boards are consumed in this first model; minimizing their
        # volume favours smaller stock and preserves larger pieces for later.
        objective[variable] = float(boards[board_id]["volume_m3"])

    lower = np.concatenate((np.ones(len(member_ids)), np.zeros(len(board_ids))))
    upper = np.ones(len(member_ids) + len(board_ids))
    result = milp(
        c=objective,
        integrality=np.ones(variable_count),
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
    if result.x is None:
        return {
            "schema": "truss_board_assignment_v1",
            "topology": compatibility.get("topology"),
            "status": status,
            "solver_message": result.message,
            "summary": {
                "members": len(member_ids),
                "physical_boards": len(board_ids),
                "feasible_candidate_pairs": len(feasible_pairs),
            },
            "assignments": [],
        }

    selected_pairs = [
        pair for pair, value in zip(feasible_pairs, result.x) if value > 0.5
    ]
    if len(selected_pairs) != len(member_ids):
        raise RuntimeError(
            "HiGHS returned a candidate solution that does not assign one slab to every member."
        )
    selected_board_ids = [pair["board_id"] for pair in selected_pairs]
    if len(set(selected_board_ids)) != len(selected_board_ids):
        raise RuntimeError("HiGHS reused a physical slab despite the uniqueness constraint.")

    assignments = []
    for pair in sorted(selected_pairs, key=lambda item: member_index[item["member_id"]]):
        requirement = requirement_by_id[pair["member_id"]]
        board = boards[pair["board_id"]]
        capacities = pair["capacities"]
        assignments.append(
            {
                "member_id": pair["member_id"],
                "board_id": pair["board_id"],
                "source_log_id": board["source_log_id"],
                "member_length_m": requirement["member_length_m"],
                "required_board_length_m": requirement["required_board_length_m"],
                "board_length_m": board["length_m"],
                "unused_length_m": board["length_m"] - requirement["required_board_length_m"],
                "section": {
                    "in_plane_depth_m": board["width_m"],
                    "out_of_plane_breadth_m": board["thickness_m"],
                },
                "board_volume_m3": board["volume_m3"],
                "capacities": capacities,
                "utilization": {
                    "axial_tension": utilization(
                        requirement["axial_tension_demand_kN"],
                        capacities["tension_capacity_kN"],
                    ),
                    "axial_compression": utilization(
                        requirement["axial_compression_demand_kN"],
                        capacities["compression_capacity_kN"],
                    ),
                    "bending": utilization(
                        requirement["max_abs_bending_moment_demand_kNm"],
                        capacities["bending_capacity_kNm"],
                    ),
                    "shear": utilization(
                        requirement["max_abs_shear_demand_kN"],
                        capacities["shear_capacity_kN"],
                    ),
                },
            }
        )

    return {
        "schema": "truss_board_assignment_v1",
        "terminology": {
            "inventory_item": "slab",
            "truss_member_piece": "lumber board",
            "legacy_field_note": "The established board_* JSON keys identify physical slabs and are retained for backward compatibility.",
        },
        "topology": compatibility.get("topology"),
        "status": status,
        "solver_message": result.message,
        "objective": {
            "name": "minimum_total_allocated_board_volume_m3",
            "value": float(result.fun),
        },
        "assumptions": {
            "assignment_model": "one whole physical slab per member; each physical slab used at most once",
            "next_stage": "allow multiple lumber boards to be cut from a slab with TreeMatching-style cutting patterns",
            "compatibility_report": compatibility.get("schema"),
        },
        "summary": {
            "members": len(member_ids),
            "physical_slabs": len(board_ids),
            "physical_boards": len(board_ids),
            "feasible_candidate_pairs": len(feasible_pairs),
            "assigned_slabs": len(assignments),
            "assigned_boards": len(assignments),
            "allocated_board_volume_m3": sum(
                item["board_volume_m3"] for item in assignments
            ),
            "maximum_utilization": max(
                value
                for assignment in assignments
                for value in assignment["utilization"].values()
            ),
        },
        "assignments": assignments,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assign unique physical slabs to truss members using SciPy/HiGHS."
    )
    parser.add_argument("--topology", required=True)
    parser.add_argument(
        "--compatibility-dir", type=Path, default=DEFAULT_COMPATIBILITY_DIR
    )
    parser.add_argument("--time-limit-s", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    input_path = args.compatibility_dir / f"{args.topology}.json"
    compatibility = json.loads(input_path.read_text(encoding="utf-8"))
    assignment = solve_assignment(compatibility, time_limit_s=args.time_limit_s)
    output = args.output or args.compatibility_dir / f"{args.topology}_assignment.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(assignment, indent=2), encoding="utf-8")
    print(
        f"Wrote {output.resolve()} — assignment status: {assignment['status']}"
    )


if __name__ == "__main__":
    main()
