"""Create slab-to-member feasibility data for the future assignment MILP.

This is a preliminary structural screen, not a construction-ready wood design.
It combines Karamba reference demands with physical slab dimensions and the
project's provisional material record.  The resulting compatibility matrix is
the input to the later HiGHS assignment model.

Example:
    python member_compatibility.py --topology fan
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_MODEL_DIR = Path("outputs/models/current")
DEFAULT_INVENTORY = Path("outputs/inventory/current/white_pine_sampled_inventory.json")
DEFAULT_TRIM_ALLOWANCE_M = 0.05
DEFAULT_EFFECTIVE_LENGTH_FACTOR = 1.0


def member_length_m(member: dict[str, Any], nodes: dict[str, list[float]]) -> float:
    """Return the straight member length from its two model nodes."""
    start = nodes[member["start_node"]]
    end = nodes[member["end_node"]]
    return math.dist(start, end)


def maximum_absolute(demand: dict[str, Any], key: str) -> float:
    """Read sampled demand data without treating an absent result as zero."""
    if key not in demand:
        raise ValueError(
            f"Member {demand.get('member_id', '<unknown>')!r} has no {key!r} data. "
            "Rerun Karamba after connecting the result-export input."
        )
    samples = demand[key]
    if not samples:
        raise ValueError(
            f"Member {demand.get('member_id', '<unknown>')!r} has an empty {key!r} list."
        )
    return max(abs(float(value)) for value in samples)


def material_screening_values(inventory: dict[str, Any]) -> dict[str, float]:
    """Load the currently selected material record in MPa (N/mm²)."""
    values = inventory.get("material", {}).get("clear_wood_screening_values_MPa", {})
    required = {
        "Fb_bending",
        "Ft_tension_parallel",
        "Fv_shear_parallel",
        "Fc_compression_parallel",
        "E",
    }
    missing = sorted(required.difference(values))
    if missing:
        raise ValueError(
            "Inventory material record is missing Wood Handbook screening values: "
            + ", ".join(missing)
        )
    return {name: float(values[name]) for name in required}


def board_capacities(
    board: dict[str, Any],
    *,
    member_length_m: float,
    values_mpa: dict[str, float],
    effective_length_factor: float,
) -> dict[str, float]:
    """Return preliminary strong-axis slab capacities in kN and kN·m.

    The slab's milled width is used as its in-plane depth and its thickness as
    the out-of-plane breadth. Compression uses the lesser of crushing capacity
    and Euler buckling about the board's weaker centroidal axis, assuming a
    pin-ended unbraced member (K = 1 by default).
    """
    breadth_m = float(board["thickness_m"])
    depth_m = float(board["width_m"])
    area_m2 = breadth_m * depth_m
    section_modulus_m3 = breadth_m * depth_m**2 / 6.0
    inertia_strong_m4 = breadth_m * depth_m**3 / 12.0
    inertia_weak_m4 = depth_m * breadth_m**3 / 12.0
    inertia_min_m4 = min(inertia_strong_m4, inertia_weak_m4)
    effective_length_m = effective_length_factor * member_length_m

    tension_kN = values_mpa["Ft_tension_parallel"] * 1_000.0 * area_m2
    crushing_kN = values_mpa["Fc_compression_parallel"] * 1_000.0 * area_m2
    euler_kN = (
        math.pi**2
        * values_mpa["E"]
        * 1_000.0
        * inertia_min_m4
        / effective_length_m**2
    )
    bending_kNm = values_mpa["Fb_bending"] * 1_000.0 * section_modulus_m3
    # For a rectangle, tau_max = 1.5 V / A.
    shear_kN = values_mpa["Fv_shear_parallel"] * 1_000.0 * area_m2 / 1.5

    return {
        "area_m2": area_m2,
        "section_modulus_m3": section_modulus_m3,
        "inertia_strong_m4": inertia_strong_m4,
        "inertia_weak_m4": inertia_weak_m4,
        "tension_capacity_kN": tension_kN,
        "compression_crushing_capacity_kN": crushing_kN,
        "compression_euler_capacity_kN": euler_kN,
        "compression_capacity_kN": min(crushing_kN, euler_kN),
        "bending_capacity_kNm": bending_kNm,
        "shear_capacity_kN": shear_kN,
    }


def member_requirement(
    member: dict[str, Any],
    demand: dict[str, Any],
    optimized_section: dict[str, Any],
    nodes: dict[str, list[float]],
    *,
    trim_allowance_m: float,
) -> dict[str, Any]:
    """Collect force demands and the optimizer-selected minimum section."""
    axial = float(demand["axial_force_kN"])
    length_m = member_length_m(member, nodes)
    width_cm = float(optimized_section["width_cm"])
    depth_cm = float(optimized_section["depth_cm"])
    if width_cm <= 0 or depth_cm <= 0:
        raise ValueError(
            f"Optimized section for {member['id']!r} must have positive width and depth."
        )
    return {
        "member_id": member["id"],
        "group": member.get("group"),
        "element_type": member.get("element_type"),
        "member_length_m": length_m,
        "required_board_length_m": length_m + trim_allowance_m,
        # Karamba's rectangular section convention is preserved throughout the
        # workflow: width is out of plane, depth is the in-plane board width.
        "minimum_out_of_plane_breadth_m": width_cm / 100.0,
        "minimum_in_plane_depth_m": depth_cm / 100.0,
        "optimized_section": {
            "width_cm": width_cm,
            "depth_cm": depth_cm,
            "section_name": optimized_section.get("section_name"),
            "section_family": optimized_section.get("section_family"),
        },
        "axial_tension_demand_kN": max(axial, 0.0),
        "axial_compression_demand_kN": max(-axial, 0.0),
        "max_abs_bending_moment_demand_kNm": maximum_absolute(
            demand, "bending_moment_kNm_samples"
        ),
        "max_abs_shear_demand_kN": maximum_absolute(
            demand, "shear_force_kN_samples"
        ),
    }


def compatibility_for_board(
    board: dict[str, Any],
    requirement: dict[str, Any],
    values_mpa: dict[str, float],
    *,
    effective_length_factor: float,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Evaluate one physical slab against one truss-member requirement."""
    capacities = board_capacities(
        board,
        member_length_m=float(requirement["member_length_m"]),
        values_mpa=values_mpa,
        effective_length_factor=effective_length_factor,
    )
    checks = {
        "length": float(board["length_m"]) + tolerance
        >= float(requirement["required_board_length_m"]),
        "optimized_in_plane_depth": float(board["width_m"]) + tolerance
        >= float(requirement["minimum_in_plane_depth_m"]),
        "optimized_out_of_plane_breadth": float(board["thickness_m"]) + tolerance
        >= float(requirement["minimum_out_of_plane_breadth_m"]),
        "axial_tension": capacities["tension_capacity_kN"] + tolerance
        >= float(requirement["axial_tension_demand_kN"]),
        "axial_compression": capacities["compression_capacity_kN"] + tolerance
        >= float(requirement["axial_compression_demand_kN"]),
        "bending": capacities["bending_capacity_kNm"] + tolerance
        >= float(requirement["max_abs_bending_moment_demand_kNm"]),
        "shear": capacities["shear_capacity_kN"] + tolerance
        >= float(requirement["max_abs_shear_demand_kN"]),
    }
    return {
        "board_id": board["id"],
        "member_id": requirement["member_id"],
        "feasible": all(checks.values()),
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "checks": checks,
        "capacities": capacities,
    }


def build_demand_types(requirements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create conservative repeated-member demand types for cutting optimization.

    Members only share a type when their role, element behaviour, unbraced
    length, and demand vector agree to engineering precision. The stored
    envelope remains safe, without unnecessarily upgrading a lightly loaded
    member to the demand of a different member in the same chord.
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for requirement in requirements:
        key = (
            requirement.get("group"),
            requirement.get("element_type"),
            round(float(requirement["member_length_m"]), 6),
            round(float(requirement["axial_tension_demand_kN"]), 6),
            round(float(requirement["axial_compression_demand_kN"]), 6),
            round(float(requirement["max_abs_bending_moment_demand_kNm"]), 6),
            round(float(requirement["max_abs_shear_demand_kN"]), 6),
            round(float(requirement["minimum_in_plane_depth_m"]), 6),
            round(float(requirement["minimum_out_of_plane_breadth_m"]), 6),
        )
        groups.setdefault(key, []).append(requirement)

    demand_types = []
    envelope_keys = (
        "required_board_length_m",
        "axial_tension_demand_kN",
        "axial_compression_demand_kN",
        "max_abs_bending_moment_demand_kNm",
        "max_abs_shear_demand_kN",
        "minimum_in_plane_depth_m",
        "minimum_out_of_plane_breadth_m",
    )
    for index, (key, members) in enumerate(sorted(groups.items(), key=lambda item: str(item[0])), 1):
        first = members[0]
        demand_types.append(
            {
                "demand_type_id": f"D{index:02d}",
                "group": first.get("group"),
                "element_type": first.get("element_type"),
                "member_length_m": max(float(item["member_length_m"]) for item in members),
                **{
                    name: max(float(item[name]) for item in members)
                    for name in envelope_keys
                },
                "quantity": len(members),
                "member_ids": [item["member_id"] for item in members],
            }
        )
    return demand_types


def build_stock_types(boards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group physically interchangeable inventory slabs for type screening."""
    groups: dict[tuple[float, float, float], list[dict[str, Any]]] = {}
    for board in boards:
        key = (
            round(float(board["length_m"]), 9),
            round(float(board["width_m"]), 9),
            round(float(board["thickness_m"]), 9),
        )
        groups.setdefault(key, []).append(board)
    return [
        {
            "stock_type_id": f"S{index:03d}",
            "length_m": key[0],
            "width_m": key[1],
            "thickness_m": key[2],
            "quantity": len(items),
            "board_ids": [item["id"] for item in items],
        }
        for index, (key, items) in enumerate(sorted(groups.items()), 1)
    ]


def build_compatibility_report(
    model: dict[str, Any],
    analysis: dict[str, Any],
    inventory: dict[str, Any],
    *,
    trim_allowance_m: float = DEFAULT_TRIM_ALLOWANCE_M,
    effective_length_factor: float = DEFAULT_EFFECTIVE_LENGTH_FACTOR,
) -> dict[str, Any]:
    """Build a complete physical-slab by structural-member compatibility matrix."""
    if trim_allowance_m < 0:
        raise ValueError("trim allowance must not be negative")
    if effective_length_factor <= 0:
        raise ValueError("effective length factor must be positive")
    if analysis.get("analysis_type") != "cross_section_sizing":
        raise ValueError(
            "Compatibility requires a cross-section sizing analysis; rerun "
            "the Karamba section optimizer."
        )

    nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
    demands = {
        item["member_id"]: item for item in analysis.get("member_demands", [])
    }
    missing = [member["id"] for member in model["members"] if member["id"] not in demands]
    if missing:
        raise ValueError("Analysis has no demand record for: " + ", ".join(missing))

    optimized_section_items = list(analysis.get("optimized_sections", []))
    optimized_section_ids = [item.get("member_id") for item in optimized_section_items]
    duplicate_sections = sorted({
        member_id for member_id in optimized_section_ids
        if optimized_section_ids.count(member_id) > 1
    })
    if duplicate_sections:
        raise ValueError(
            "Section-sizing analysis contains duplicate optimized sections for: "
            + ", ".join(str(member_id) for member_id in duplicate_sections)
        )
    optimized_sections = {
        item["member_id"]: item
        for item in optimized_section_items
    }
    missing_sections = [
        member["id"] for member in model["members"]
        if member["id"] not in optimized_sections
    ]
    if missing_sections:
        raise ValueError(
            "Section-sizing analysis has no optimized section for: "
            + ", ".join(missing_sections)
        )

    values_mpa = material_screening_values(inventory)
    requirements = [
        member_requirement(
            member,
            demands[member["id"]],
            optimized_sections[member["id"]],
            nodes,
            trim_allowance_m=trim_allowance_m,
        )
        for member in model["members"]
    ]
    boards = inventory.get("boards", [])
    if not boards:
        raise ValueError("Inventory has no retained physical slabs")

    demand_types = build_demand_types(requirements)
    stock_types = build_stock_types(boards)
    board_by_id = {board["id"]: board for board in boards}
    type_assignments = []
    for stock_type in stock_types:
        representative = board_by_id[stock_type["board_ids"][0]]
        for demand_type in demand_types:
            check = compatibility_for_board(
                representative,
                {**demand_type, "member_id": demand_type["demand_type_id"]},
                values_mpa,
                effective_length_factor=effective_length_factor,
            )
            type_assignments.append(
                {
                    **check,
                    "stock_type_id": stock_type["stock_type_id"],
                    "demand_type_id": demand_type["demand_type_id"],
                }
            )

    type_check_by_pair = {
        (item["stock_type_id"], item["demand_type_id"]): item
        for item in type_assignments
    }
    stock_type_by_board_id = {
        board_id: stock_type
        for stock_type in stock_types
        for board_id in stock_type["board_ids"]
    }
    assignments = [
        {
            **type_check_by_pair[(stock_type_by_board_id[board["id"]]["stock_type_id"], demand_type["demand_type_id"])],
            "board_id": board["id"],
            "member_id": member_id,
        }
        for demand_type in demand_types
        for member_id in demand_type["member_ids"]
        for board in boards
    ]
    feasible_by_member = {
        requirement["member_id"]: [
            assignment["board_id"]
            for assignment in assignments
            if assignment["member_id"] == requirement["member_id"]
            and assignment["feasible"]
        ]
        for requirement in requirements
    }

    return {
        "schema": "truss_board_compatibility_v3",
        "terminology": {
            "inventory_item": "slab",
            "truss_member_piece": "lumber board",
            "legacy_field_note": "The established boards/board_* and blank_* JSON keys are retained for backward compatibility; they respectively refer to slabs and lumber boards.",
        },
        "status": "preliminary_screening_only",
        "topology": model.get("topology"),
        "source": {
            "material_id": inventory["material"]["id"],
            "material_name": inventory["material"]["name"],
            "inventory_species": inventory["source"]["tree_species"],
        },
        "material_screening_values_MPa": values_mpa,
        "milling": inventory.get("milling", {}),
        "assumptions": {
            "section_orientation": "milled slab width is in-plane depth; slab thickness is out-of-plane breadth",
            "sizing_source": "Karamba Optimize Cross Section; optimized section dimensions are minimum lumber-board dimensions before Wood Handbook screening.",
            "trim_allowance_m": trim_allowance_m,
            "compression_model": "minimum of parallel-to-grain crushing and Euler buckling about weaker axis",
            "effective_length_factor": effective_length_factor,
            "column_end_condition": "pin-ended screening assumption",
            "warning": "Uses Wood Handbook clear-wood values at approximately 12% moisture content, including MOR as a preliminary tension-parallel proxy. This is not a graded-lumber or code-design check; deflection, connections, moisture, duration, defects, and stability adjustments remain for later verification.",
        },
        "requirements": requirements,
        "demand_types": demand_types,
        "stock_types": stock_types,
        "boards": [
            {
                "board_id": board["id"],
                "source_log_id": board["source_log_id"],
                "length_m": float(board["length_m"]),
                "width_m": float(board["width_m"]),
                "thickness_m": float(board["thickness_m"]),
                "volume_m3": float(board["volume_m3"]),
            }
            for board in boards
        ],
        "assignments": assignments,
        "type_assignments": type_assignments,
        "feasible_board_ids_by_member": feasible_by_member,
        "summary": {
            "members": len(requirements),
            "demand_types": len(demand_types),
            "physical_slabs": len(boards),
            "physical_boards": len(boards),
            "stock_types": len(stock_types),
            "candidate_pairs": len(assignments),
            "feasible_pairs": sum(item["feasible"] for item in assignments),
            "members_with_at_least_one_candidate": sum(
                bool(board_ids) for board_ids in feasible_by_member.values()
            ),
            "members_without_candidates": [
                member_id
                for member_id, board_ids in feasible_by_member.items()
                if not board_ids
            ],
        },
    }


def load_successful_analysis(results_path: Path, topology: str) -> dict[str, Any]:
    """Read one successful topology result from main.py's batch-results JSON."""
    batch = json.loads(results_path.read_text(encoding="utf-8"))
    entry = batch.get(topology)
    if not entry:
        raise KeyError(f"Topology {topology!r} was not found in {results_path}")
    if not entry.get("success"):
        raise ValueError(f"Topology {topology!r} did not analyse successfully: {entry.get('error')}")
    return entry["result"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build preliminary slab-to-member compatibility data for one topology."
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--topology", required=True)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--trim-allowance-m", type=float, default=DEFAULT_TRIM_ALLOWANCE_M)
    parser.add_argument(
        "--effective-length-factor",
        type=float,
        default=DEFAULT_EFFECTIVE_LENGTH_FACTOR,
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    model_path = args.model_dir / f"{args.topology}.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    analysis = load_successful_analysis(args.model_dir / "analysis_results.json", args.topology)
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    report = build_compatibility_report(
        model,
        analysis,
        inventory,
        trim_allowance_m=args.trim_allowance_m,
        effective_length_factor=args.effective_length_factor,
    )
    output = args.output or args.model_dir / "compatibility" / f"{args.topology}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = report["summary"]
    print(
        f"Wrote {output.resolve()} — {summary['feasible_pairs']}/"
        f"{summary['candidate_pairs']} feasible slab-member pairs; "
        f"{summary['members_with_at_least_one_candidate']}/"
        f"{summary['members']} members have at least one candidate."
    )


if __name__ == "__main__":
    main()
