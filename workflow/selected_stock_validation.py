"""Validate a one-board-per-member assignment with selected Karamba sections."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .member_compatibility import board_capacities, maximum_absolute


def representative_blank_assignment(production: dict[str, Any]) -> dict[str, Any]:
    """Allocate actual selected-pattern pieces to one complete truss's members."""
    solution = production.get("best_solution") or {}
    pieces_by_type: dict[str, list[dict[str, Any]]] = {}
    for pattern in solution.get("selected_patterns", []):
        for piece in pattern.get("layout", []):
            pieces_by_type.setdefault(piece["type_id"], []).append({
                "board_id": pattern["board_id"],
                "x_m": piece["x_m"], "y_m": piece["y_m"],
                **piece,
            })
    assignments = []
    for blank_type in production.get("blank_types", []):
        members = list(blank_type["member_ids"])
        pieces = pieces_by_type.get(blank_type["type_id"], [])
        if len(pieces) < len(members):
            raise ValueError(f"Selected patterns do not contain one complete truss of {blank_type['type_id']}.")
        for member_id, piece in zip(members, pieces):
            assignments.append({
                "member_id": member_id,
                "board_id": piece["board_id"],
                "blank_type_id": blank_type["type_id"],
                "cut_location_m": {"x": piece["x_m"], "y": piece["y_m"]},
                "section": {"in_plane_depth_m": float(piece["depth_m"]), "out_of_plane_breadth_m": float(blank_type["thickness_m"])},
            })
    return {"schema": "production_pattern_blank_assignment_v1", "assignments": assignments}


def selected_stock_model(model: dict[str, Any], assignment: dict[str, Any]) -> dict[str, Any]:
    """Build a Karamba model with one stock section per assigned member."""
    selected = deepcopy(model)
    material = dict(model["reference_properties"]["material"])
    by_member = {item["member_id"]: item for item in assignment["assignments"]}
    if set(by_member) != {member["id"] for member in model["members"]}:
        raise ValueError("Assignment does not provide exactly one board for every model member.")
    stock_items = []
    for member in selected["members"]:
        item = by_member[member["id"]]
        stock_id = f"selected_{member['id']}"
        section = item["section"]
        stock_items.append({
            "id": stock_id,
            "section": {
                "shape": "filled_rectangular",
                "width_cm": float(section["out_of_plane_breadth_m"]) * 100.0,
                "depth_cm": float(section["in_plane_depth_m"]) * 100.0,
            },
            "material": material,
        })
        member["stock_item_id"] = stock_id
    selected["stock_items"] = stock_items
    selected["selected_stock_validation"] = {
        "assignment_schema": assignment.get("schema"),
        "section_source": "representative production-pattern blank assignment",
    }
    return selected


def validate_selected_stock(
    model: dict[str, Any], assignment: dict[str, Any], compatibility: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """Check Karamba displacement and member capacities using selected sections."""
    values = compatibility.get("material_screening_values_MPa")
    if values is None:
        values = compatibility["material_design_values_MPa"]
    values = {name: float(value) for name, value in values.items()}
    demand_by_member = {item["member_id"]: item for item in result["member_demands"]}
    nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
    member_by_id = {member["id"]: member for member in model["members"]}
    checks = []
    for item in assignment["assignments"]:
        member = member_by_id[item["member_id"]]
        demand = demand_by_member[item["member_id"]]
        length = sum((a - b) ** 2 for a, b in zip(nodes[member["start_node"]], nodes[member["end_node"]])) ** .5
        capacities = board_capacities(
            {"thickness_m": item["section"]["out_of_plane_breadth_m"], "width_m": item["section"]["in_plane_depth_m"]},
            member_length_m=length,
            values_mpa=values,
            effective_length_factor=float(compatibility["assumptions"]["effective_length_factor"]),
        )
        tension, compression = max(float(demand["axial_force_kN"]), 0.0), max(-float(demand["axial_force_kN"]), 0.0)
        bending, shear = maximum_absolute(demand, "bending_moment_kNm_samples"), maximum_absolute(demand, "shear_force_kN_samples")
        ratios = {
            "axial_tension": tension / capacities["tension_capacity_kN"] if capacities["tension_capacity_kN"] else float("inf"),
            "axial_compression": compression / capacities["compression_capacity_kN"] if capacities["compression_capacity_kN"] else float("inf"),
            "bending": bending / capacities["bending_capacity_kNm"] if capacities["bending_capacity_kNm"] else float("inf"),
            "shear": shear / capacities["shear_capacity_kN"] if capacities["shear_capacity_kN"] else float("inf"),
        }
        checks.append({"member_id": item["member_id"], "board_id": item["board_id"], "section": item["section"], "capacities": capacities, "utilization": ratios, "passes": max(ratios.values()) <= 1.0})
    span = float(model["geometry"]["span_m"])
    displacement_m = float(result["max_displacement_cm"]) / 100.0
    limit_m = span / 180.0
    return {
        "schema": "selected_stock_validation_v1",
        "status": "passed" if displacement_m <= limit_m and all(item["passes"] for item in checks) else "failed",
        "deflection": {"maximum_m": displacement_m, "limit_m": limit_m, "limit": "span / 180", "passes": displacement_m <= limit_m},
        "members": checks,
        "summary": {"maximum_member_utilization": max(max(item["utilization"].values()) for item in checks), "members_passing": sum(item["passes"] for item in checks), "members": len(checks)},
    }
