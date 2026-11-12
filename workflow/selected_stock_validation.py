"""Validate a one-slab-per-member assignment with selected Karamba sections."""

from __future__ import annotations

from copy import deepcopy
from math import floor
from typing import Any

from .member_compatibility import board_capacities, maximum_absolute


def _nearest_mm(value_m: float) -> int:
    """Round a non-negative deflection to the nearest whole millimetre."""
    return int(floor(value_m * 1000.0 + .5))


def _rounded_deflection_check(maximum_m: float, limit_m: float) -> dict[str, Any]:
    """Return the selected-stock L/180 decision using whole-millimetre values."""
    maximum_mm = _nearest_mm(maximum_m)
    limit_mm = _nearest_mm(limit_m)
    return {
        "maximum_m": maximum_m,
        "limit_m": limit_m,
        "maximum_mm_rounded": maximum_mm,
        "limit_mm_rounded": limit_mm,
        "limit": "span / 180",
        "comparison_basis": "nearest whole millimetre",
        "passes": maximum_mm <= limit_mm,
    }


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
        raise ValueError("Assignment does not provide exactly one slab for every model member.")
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
        "section_source": "representative production-pattern lumber-board assignment",
    }
    return selected


def verify_selected_stock_equivalence(
    model: dict[str, Any],
    assignment: dict[str, Any],
    compatibility: dict[str, Any],
) -> dict[str, Any]:
    """Verify that selected lumber boards meet the first Karamba sizing solution.

    The initial sizing analysis and final selected-stock model have identical
    topology, supports, loads, element types, and material.  For the linear
    elastic reference model, selected rectangular sections that meet or exceed
    the optimized in-plane depth and out-of-plane breadth cannot be less stiff
    than the sizing solution in the checked directions.  This is a fast audit
    replacement for rerunning Karamba; an explicit Karamba audit remains
    available when requested.
    """
    tolerance_m = 1e-9
    by_member = {item["member_id"]: item for item in assignment["assignments"]}
    expected_members = {member["id"] for member in model["members"]}
    if set(by_member) != expected_members:
        raise ValueError("Assignment does not provide exactly one selected lumber board per model member.")

    requirements = {
        member_id: demand_type
        for demand_type in compatibility.get("demand_types", [])
        for member_id in demand_type.get("member_ids", [])
    }
    missing_requirements = sorted(expected_members.difference(requirements))
    if missing_requirements:
        raise ValueError(
            "Compatibility report has no optimized-section requirement for: "
            + ", ".join(missing_requirements)
        )

    material_id = model.get("reference_properties", {}).get("id")
    inventory_material_id = compatibility.get("source", {}).get("material_id")
    material_matches = bool(material_id and material_id == inventory_material_id)
    sizing_deflection = compatibility.get("sizing_deflection")
    rounded_deflection = (
        _rounded_deflection_check(
            float(sizing_deflection["maximum_m"]),
            float(sizing_deflection["limit_m"]),
        )
        if sizing_deflection
        else None
    )
    sizing_passes = bool(rounded_deflection and rounded_deflection["passes"])
    checks = []
    for member_id in sorted(expected_members):
        selected = by_member[member_id]
        required = requirements[member_id]
        selected_depth = float(selected["section"]["in_plane_depth_m"])
        selected_breadth = float(selected["section"]["out_of_plane_breadth_m"])
        minimum_depth = float(required["minimum_in_plane_depth_m"])
        minimum_breadth = float(required["minimum_out_of_plane_breadth_m"])
        depth_passes = selected_depth + tolerance_m >= minimum_depth
        breadth_passes = selected_breadth + tolerance_m >= minimum_breadth
        checks.append({
            "member_id": member_id,
            "board_id": selected["board_id"],
            "selected_section": selected["section"],
            "optimized_minimum_section": {
                "in_plane_depth_m": minimum_depth,
                "out_of_plane_breadth_m": minimum_breadth,
            },
            "depth_passes": depth_passes,
            "breadth_passes": breadth_passes,
            "passes": depth_passes and breadth_passes,
        })
    sections_pass = all(item["passes"] for item in checks)
    return {
        "schema": "selected_stock_validation_v2",
        "validation_method": "selected_section_equivalence_to_karamba_sizing",
        "status": "passed" if material_matches and sizing_passes and sections_pass else "failed",
        "material": {
            "sizing_material_id": material_id,
            "selected_stock_material_id": inventory_material_id,
            "matches": material_matches,
        },
        "deflection": {
            **(sizing_deflection or {}),
            **(rounded_deflection or {}),
            "passes": sizing_passes,
            "basis": "Initial Karamba Optimize Cross Section sizing run; selected-section L/180 comparison rounded to nearest whole millimetre; no second Karamba solve.",
        },
        "members": checks,
        "summary": {
            "members": len(checks),
            "members_passing": sum(item["passes"] for item in checks),
            "optimized_sections_met": sections_pass,
            "material_matches": material_matches,
            "initial_sizing_deflection_passes": sizing_passes,
        },
    }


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
    deflection = _rounded_deflection_check(displacement_m, limit_m)
    return {
        "schema": "selected_stock_validation_v1",
        "status": "passed" if deflection["passes"] and all(item["passes"] for item in checks) else "failed",
        "deflection": deflection,
        "members": checks,
        "summary": {"maximum_member_utilization": max(max(item["utilization"].values()) for item in checks), "members_passing": sum(item["passes"] for item in checks), "members": len(checks)},
    }
