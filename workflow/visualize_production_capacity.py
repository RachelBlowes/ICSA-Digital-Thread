"""Render a tree-to-truss production-capacity dashboard.

Example:
    python visualize_production_capacity.py
"""

from __future__ import annotations

import argparse
import json
import re
from math import ceil, hypot
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle


# Paul Tol, Muted qualitative palette. Neutrals are intentionally restrained
# so the lumber-board-type colours remain legible in dense cutting layouts.
INK = "#332288"       # indigo
TEAL = "#44AA99"      # teal
RUST = "#CC6677"      # rose
MUTED = "#667075"
PALE = "#E8EEF0"
CREAM = "#F5F1E8"
TYPE_COLORS = (
    "#332288",  # indigo
    "#88CCEE",  # cyan
    "#44AA99",  # teal
    "#117733",  # green
    "#999933",  # olive
    "#DDCC77",  # sand
    "#CC6677",  # rose
    "#882255",  # wine
    "#AA4499",  # purple
    "#000000",  # black
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def board_label(board_id: str) -> str:
    """Return a compact, globally unambiguous physical-slab label."""
    match = re.search(r"log_(\d+)_board_(\d+)$", board_id, flags=re.IGNORECASE)
    if match:
        return f"Log {int(match.group(1))}_Slab {int(match.group(2))}"
    return board_id


def _unit_vector(delta_x: float, delta_z: float) -> tuple[float, float]:
    """Return a unit vector in the planar truss view."""
    length = hypot(delta_x, delta_z)
    if length <= 1e-12:
        raise ValueError("Truss member has zero length")
    return delta_x / length, delta_z / length


def _chord_miter_normal(
    member: dict[str, Any],
    node_id: str,
    nodes: dict[str, list[float]],
    members: list[dict[str, Any]],
) -> tuple[float, float]:
    """Return a chord-end miter-face normal, or a square-cut fallback."""
    other_id = (
        member["end_node"] if member["start_node"] == node_id
        else member["start_node"]
    )
    node, other = nodes[node_id], nodes[other_id]
    outward_x, outward_z = _unit_vector(other[0] - node[0], other[2] - node[2])
    neighbours = [
        candidate for candidate in members
        if candidate["id"] != member["id"]
        and candidate["group"] == member["group"]
        and node_id in {candidate["start_node"], candidate["end_node"]}
    ]
    if len(neighbours) != 1:
        return outward_x, outward_z

    neighbour = neighbours[0]
    neighbour_other_id = (
        neighbour["end_node"] if neighbour["start_node"] == node_id
        else neighbour["start_node"]
    )
    neighbour_other = nodes[neighbour_other_id]
    neighbour_x, neighbour_z = _unit_vector(
        neighbour_other[0] - node[0], neighbour_other[2] - node[2]
    )
    # The bisecting cut face separates two chord centre lines at their joint.
    normal_x, normal_z = outward_x - neighbour_x, outward_z - neighbour_z
    if hypot(normal_x, normal_z) <= 1e-12:
        return outward_x, outward_z
    return _unit_vector(normal_x, normal_z)


def _mitered_member_profile(
    member: dict[str, Any],
    nodes: dict[str, list[float]],
    members: list[dict[str, Any]],
    depth_m: float,
) -> list[tuple[float, float]]:
    """Return a physical-depth board profile with chord joints mitered."""
    start, end = nodes[member["start_node"]], nodes[member["end_node"]]
    direction_x, direction_z = _unit_vector(end[0] - start[0], end[2] - start[2])
    normal_x, normal_z = -direction_z, direction_x
    start_cut = _chord_miter_normal(member, member["start_node"], nodes, members)
    end_cut = _chord_miter_normal(member, member["end_node"], nodes, members)
    half_depth = depth_m / 2.0

    def cut_corner(point: list[float], side: float, cut_normal: tuple[float, float]) -> tuple[float, float]:
        offset_x, offset_z = side * half_depth * normal_x, side * half_depth * normal_z
        denominator = direction_x * cut_normal[0] + direction_z * cut_normal[1]
        if abs(denominator) <= 1e-12:
            # A face parallel to the member cannot define an end cut; retain
            # the square-cut location in that degenerate case.
            return point[0] + offset_x, point[2] + offset_z
        shift = -(offset_x * cut_normal[0] + offset_z * cut_normal[1]) / denominator
        return (
            point[0] + offset_x + shift * direction_x,
            point[2] + offset_z + shift * direction_z,
        )

    return [
        cut_corner(start, 1.0, start_cut),
        cut_corner(end, 1.0, end_cut),
        cut_corner(end, -1.0, end_cut),
        cut_corner(start, -1.0, start_cut),
    ]


def _display_member_order(members: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Draw web members first so chord boards visually cap their ends."""
    priority = {"top_chord": 2, "bottom_chord": 2}
    return sorted(members, key=lambda member: priority.get(member["group"], 1))


def draw_stem(axis: Any, inventory: dict[str, Any]) -> None:
    """Draw the usable stem broken into its logged segments."""
    logs = inventory["logs"]
    scale = 2.4
    max_radius = max(log["butt_diameter_cm"] / 200.0 for log in logs) * scale
    for index, log in enumerate(logs):
        color = TYPE_COLORS[index % len(TYPE_COLORS)]
        start, end = log["start_height_m"], log["end_height_m"]
        butt = log["butt_diameter_cm"] / 200.0 * scale
        tip = log["tip_diameter_cm"] / 200.0 * scale
        axis.add_patch(
            Polygon(
                [(-butt, start), (butt, start), (tip, end), (-tip, end)],
                closed=True,
                fill=False,
                edgecolor=color,
                linewidth=1.8,
            )
        )
        axis.text(max_radius + 0.06, (start + end) / 2, f"{log['id']}\n{log['length_m']:.2f} m", color=color, fontsize=8, va="center")
    crown = inventory["tree"]["sampled_dimensions"]["crown_base_m"]
    axis.axhline(crown, color="#AA4499", linestyle=(0, (3, 3)), linewidth=1)
    axis.text(-max_radius - 0.05, crown, "crown base", color="#AA4499", fontsize=7, ha="right", va="center")
    axis.set_xlim(-max_radius - 0.55, max_radius + 0.55)
    axis.set_ylim(-0.2, inventory["usable_sawing_height_m"] + 0.3)
    axis.axis("off")
    axis.set_title("01  USABLE STEM / LOG BREAKDOWN", loc="left", fontsize=10, color=INK, fontweight="bold", pad=10)


def draw_milled_inventory(axis: Any, inventory: dict[str, Any]) -> None:
    """Draw every physical inventory slab to a shared geometric scale."""
    boards = inventory["boards"]
    max_length = max(board["length_m"] for board in boards)
    y = 0.0
    log_colors = {
        log["id"]: TYPE_COLORS[index % len(TYPE_COLORS)]
        for index, log in enumerate(inventory["logs"])
    }
    for board in sorted(boards, key=lambda item: (item["source_log_id"], -item["width_m"])):
        height = max(board["width_m"], 0.018)
        axis.add_patch(
            Rectangle(
                (0, y), board["length_m"], height,
                facecolor=log_colors[board["source_log_id"]], alpha=0.28,
                edgecolor=log_colors[board["source_log_id"]], linewidth=0.8,
            )
        )
        axis.text(board["length_m"] + 0.05, y + height / 2, board["id"].split("_")[-1], fontsize=6.5, color=MUTED, va="center")
        y += height + 0.035
    axis.set_xlim(0, max_length + 0.5)
    axis.set_ylim(y + 0.04, -0.06)
    axis.set_xlabel("length (m)", fontsize=8, color=MUTED)
    axis.set_yticks([])
    axis.grid(axis="x", color=PALE, linewidth=0.6)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("02  MILLED SLAB INVENTORY", loc="left", fontsize=10, color=INK, fontweight="bold", pad=10)


def draw_cutting_plan(axis: Any, inventory: dict[str, Any], reports: dict[str, dict[str, Any]]) -> None:
    """Show selected layouts for the topology with the greatest capacity."""
    boards = {board["id"]: board for board in inventory["boards"]}
    feasible = [
        report for report in reports.values()
        if report.get("summary", {}).get("proved_feasible_truss_count", 0) > 0
        and report.get("best_solution")
        and all(
            pattern["board_id"] in boards
            for pattern in report["best_solution"].get("selected_patterns", [])
        )
    ]
    if not feasible:
        axis.text(0.5, 0.5, "No feasible cutting plan\nfor the current inventory", ha="center", va="center", color=MUTED, fontsize=11)
        axis.axis("off")
        return

    report = max(feasible, key=lambda item: item["summary"]["proved_feasible_truss_count"])
    type_colors = {
        blank_type["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)]
        for index, blank_type in enumerate(report["blank_types"])
    }
    patterns = report["best_solution"]["selected_patterns"]
    max_length = max(boards[pattern["board_id"]]["length_m"] for pattern in patterns)
    row_height = 1.15

    for row, pattern in enumerate(patterns):
        board = boards[pattern["board_id"]]
        y = (len(patterns) - row - 1) * row_height
        axis.add_patch(
            Rectangle((0, y), board["length_m"], board["width_m"], fill=False, edgecolor=INK, linewidth=1.1)
        )
        for piece in pattern["layout"]:
            color = type_colors[piece["type_id"]]
            axis.add_patch(
                Rectangle(
                    (piece["x_m"], y + piece["y_m"]),
                    piece["length_m"],
                    piece["depth_m"],
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.6,
                    alpha=0.88,
                )
            )
            if piece["length_m"] > 0.9:
                axis.text(piece["x_m"] + piece["length_m"] / 2, y + piece["y_m"] + piece["depth_m"] / 2, piece["type_id"], ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
        axis.text(board["length_m"] + 0.05, y + board["width_m"] / 2, board["id"].split("_")[-1], fontsize=7, color=MUTED, va="center")

    topology = report["topology"].replace("_", " ").title()
    capacity = report["summary"]["proved_feasible_truss_count"]
    axis.set_xlim(0, max_length + 0.65)
    axis.set_ylim(-0.08, len(patterns) * row_height)
    axis.set_yticks([])
    axis.set_xlabel("grain-direction length (m)", fontsize=8, color=MUTED)
    axis.grid(axis="x", color=PALE, linewidth=0.6)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(f"03  SELECTED CUTTING PLAN — {topology.upper()} / {capacity} TRUSS", loc="left", fontsize=10, color=INK, fontweight="bold", pad=10)


def draw_topology_capacity(
    axis: Any,
    model: dict[str, Any],
    report: dict[str, Any],
    validation: dict[str, Any] | None = None,
    *,
    compact: bool = False,
) -> None:
    """Draw topology geometry with physical in-plane board-depth profiles."""
    nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
    members = model["members"]
    blank_types = report.get("blank_types", [])
    type_by_member = {
        member_id: blank_type
        for blank_type in blank_types
        for member_id in blank_type["member_ids"]
    }
    type_colors = {
        blank_type["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)]
        for index, blank_type in enumerate(blank_types)
    }

    for member in _display_member_order(members):
        start = nodes[member["start_node"]]
        end = nodes[member["end_node"]]
        blank_type = type_by_member.get(member["id"])
        if blank_type:
            depth = float(blank_type["depth_m"])
            color = type_colors[blank_type["type_id"]]
            profile = _mitered_member_profile(member, nodes, members, depth)
            axis.add_patch(
                Polygon(profile, closed=True, facecolor=color, edgecolor=color,
                        linewidth=.28, zorder=2)
            )
        else:
            color = PALE
            axis.plot(
                [start[0], end[0]], [start[2], end[2]], color=color,
                linewidth=1.0, solid_capstyle="round", zorder=2,
            )
        if blank_type:
            midpoint_x = (start[0] + end[0]) / 2.0
            midpoint_z = (start[2] + end[2]) / 2.0
            axis.text(
                midpoint_x,
                midpoint_z,
                blank_type["type_id"],
                ha="center",
                va="center",
                fontsize=5.5,
                color="white",
                fontweight="bold",
                zorder=3,
            )
    axis.autoscale_view()
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")
    capacity = report.get("summary", {}).get("proved_feasible_truss_count", 0)
    elapsed_seconds = report.get("summary", {}).get("production_capacity_seconds")
    status = report.get("status", "not evaluated")
    maximum_proven = report.get("summary", {}).get(
        "maximum_truss_count_proven", False
    )
    name = model["topology"].replace("_", " ").title()
    accent = TEAL if capacity > 0 else RUST
    if compact:
        axis.text(
            0.02, 1.02,
            f"{name}  |  {capacity} truss{'es' if capacity != 1 else ''}",
            transform=axis.transAxes, color=INK, fontsize=9, fontweight="bold",
            va="bottom",
        )
        # The dedicated schedule directly below this axis carries the member
        # information; keeping this geometry panel annotation-free prevents
        # text from obscuring short bottom-chord members.
        return

    axis.text(0.02, 1.05, name, transform=axis.transAxes, color=INK, fontsize=10, fontweight="bold", va="bottom")
    axis.text(0.02, -0.14, f"capacity: {capacity} truss{'es' if capacity != 1 else ''}", transform=axis.transAxes, color=accent, fontsize=12, fontweight="bold")
    proof_label = (
        "exact zero-kerf guillotine maximum"
        if report.get("capacity_type") == "exact_maximum_under_zero_kerf_guillotine_cutting_model"
        else "maximum proven" if maximum_proven else "feasible lower bound"
    )
    if status != "completed":
        proof_label = status.replace("_", " ")
    metadata_y = -0.30
    axis.text(.02, metadata_y, proof_label, transform=axis.transAxes, color=MUTED, fontsize=7.5, va="bottom")
    timing = "time: not recorded" if elapsed_seconds is None else f"time: {float(elapsed_seconds):.1f} s"
    axis.text(.02, metadata_y - .12, timing, transform=axis.transAxes, color=MUTED, fontsize=7.5, va="bottom")
    validation = validation or {}
    validation_status = validation.get("status")
    if validation_status == "failed":
        failed_checks = []
        if not validation.get("deflection", {}).get("passes", True):
            failed_checks.append("deflection")
        if validation.get("summary", {}).get("members_passing") != validation.get("summary", {}).get("members"):
            failed_checks.append("member capacity")
        axis.text(
            .02,
            -0.56,
            "STRUCTURALLY INFEASIBLE\nselected-stock validation: " + ", ".join(failed_checks or ["failed"]),
            transform=axis.transAxes,
            color=RUST,
            fontsize=7.2,
            fontweight="bold",
            va="top",
        )
    elif validation_status == "passed":
        method = validation.get("validation_method")
        label = (
            "selected-section equivalence: passed"
            if method == "selected_section_equivalence_to_karamba_sizing"
            else "selected-stock Karamba audit: passed"
            if method == "selected_stock_karamba_audit"
            else "selected-stock validation: passed"
        )
        axis.text(.02, -0.56, label, transform=axis.transAxes, color=TEAL, fontsize=7.2, fontweight="bold")
    elif validation_status == "error":
        axis.text(.02, -0.56, "selected-stock validation: analysis error", transform=axis.transAxes, color=RUST, fontsize=7.2, fontweight="bold")


def draw_compact_lumber_schedule(axis: Any, report: dict[str, Any]) -> None:
    """Show every required lumber-board type for one alternative topology."""
    axis.axis("off")
    blanks = report.get("blank_types", [])
    axis.text(0, .98, "Required lumber boards / one truss", color=INK, fontsize=6.7, fontweight="bold", va="top")
    if not blanks:
        axis.text(0, .60, "No production-capacity report available.", color=RUST, fontsize=6.2, va="center")
        return

    rows = (len(blanks) + 1) // 2
    for index, blank in enumerate(blanks):
        column, row = divmod(index, rows)
        x = .02 + .50 * column
        y = .82 - row * (.72 / max(rows, 1))
        depth_mm = float(blank["depth_m"]) * 1000
        thickness_mm = float(blank["thickness_m"]) * 1000
        axis.add_patch(Rectangle((x, y - .034), .018, .018, transform=axis.transAxes, facecolor=TYPE_COLORS[index % len(TYPE_COLORS)], edgecolor="none"))
        axis.text(
            x + .026, y,
            f"{blank['type_id']}  {blank['quantity_per_truss']} × {blank['length_m']:.2f} m × {depth_mm:.0f} × {thickness_mm:.0f} mm",
            transform=axis.transAxes, color=INK, fontsize=4.55, va="top",
        )
    axis.text(0, .02, "Type colours are local to this topology.", color=MUTED, fontsize=5.2, va="bottom")


def selected_report(reports: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Return the structurally accepted report with the largest capacity."""
    candidates = [
        report for report in reports.values()
        if report.get("best_solution")
        and int(report.get("summary", {}).get("proved_feasible_truss_count", 0)) > 0
    ]
    return max(candidates, key=lambda item: item["summary"]["proved_feasible_truss_count"]) if candidates else None


def draw_primary_truss(axis: Any, model: dict[str, Any], report: dict[str, Any]) -> None:
    """Draw the selected truss with actual in-plane board depths in metres."""
    nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
    by_member = {
        member_id: blank
        for blank in report.get("blank_types", [])
        for member_id in blank["member_ids"]
    }
    blanks = report.get("blank_types", [])
    colors = {blank["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)] for index, blank in enumerate(blanks)}
    members = model["members"]
    for member in _display_member_order(members):
        start, end = nodes[member["start_node"]], nodes[member["end_node"]]
        blank = by_member.get(member["id"])
        color = colors.get(blank["type_id"], PALE) if blank else PALE
        if blank:
            depth = float(blank["depth_m"])
            profile = _mitered_member_profile(member, nodes, members, depth)
            axis.add_patch(
                Polygon(profile, closed=True, facecolor=color, edgecolor=color,
                        linewidth=.35, zorder=2)
            )
        else:
            axis.plot([start[0], end[0]], [start[2], end[2]], color=color, linewidth=1.0, solid_capstyle="round", zorder=2)
        if blank:
            axis.text((start[0] + end[0]) / 2, (start[2] + end[2]) / 2, blank["type_id"], color="white", fontsize=7, fontweight="bold", ha="center", va="center")
    # Polygons contribute their actual depth to the data limits before the
    # equal-aspect transformation is applied.
    axis.autoscale_view()
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")
    geometry = model["geometry"]
    axis.set_title(f"{model['topology'].replace('_', ' ').title()} truss", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
    axis.text(.5, -.10, f"{geometry['span_m']:.2f} m span  |  {geometry['rise_m']:.2f} m rise", transform=axis.transAxes, ha="center", color=MUTED, fontsize=8)


def draw_blank_schedule(axis: Any, report: dict[str, Any]) -> None:
    """List the lumber-board catalogue required for one leading truss."""
    blanks = report.get("blank_types", [])
    axis.axis("off")
    axis.set_title("Required lumber boards / one truss", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
    y = .92
    for index, blank in enumerate(blanks):
        color = TYPE_COLORS[index % len(TYPE_COLORS)]
        depth = float(blank["depth_m"]) * 1000
        thickness = float(blank["thickness_m"]) * 1000
        axis.add_patch(Rectangle((.01, y - .035), .026, .026, transform=axis.transAxes, facecolor=color, edgecolor="none"))
        axis.text(.05, y, f"{blank['type_id']}   {blank['quantity_per_truss']} x {blank['length_m']:.2f} m x {depth:.0f} x {thickness:.0f} mm", transform=axis.transAxes, color=INK, fontsize=8.3, va="top")
        members = ", ".join(blank["member_ids"])
        axis.text(.05, y - .045, members, transform=axis.transAxes, color=MUTED, fontsize=6.8, va="top")
        y -= .13
        if y < .06:
            break
    axis.text(.01, .02, "Colours identify lumber-board types; labels are local to this topology.", transform=axis.transAxes, color=MUTED, fontsize=6.8)


def draw_log_schematic(axis: Any, inventory: dict[str, Any]) -> None:
    """Sweep the taper-model profile into capped volumes at retained log cuts."""
    logs = inventory["logs"]
    total = sum(float(log["length_m"]) for log in logs)
    diameter_factor = float(
        inventory.get("milling", {}).get("outside_bark_diameter_factor", 1.0)
    )
    stations = sorted(
        inventory["tree"].get("stem_stations", []),
        key=lambda station: float(station["height_m"]),
    )
    axial_scale = .74
    radius_scale = 2.0
    cap_depth = .16
    cut_gap = .14

    def radius_at(height_m: float) -> float:
        """Linearly interpolate a radius from the stored taper-model stations."""
        if not stations:
            raise ValueError("Tree taper model has no stem stations to sweep")
        if height_m <= float(stations[0]["height_m"]):
            return diameter_factor * float(stations[0]["radius_m"])
        for lower, upper in zip(stations, stations[1:]):
            lower_height = float(lower["height_m"])
            upper_height = float(upper["height_m"])
            if lower_height <= height_m <= upper_height:
                fraction = (height_m - lower_height) / max(upper_height - lower_height, 1e-12)
                return diameter_factor * (float(lower["radius_m"]) + fraction * (
                    float(upper["radius_m"]) - float(lower["radius_m"])
                ))
        return diameter_factor * float(stations[-1]["radius_m"])

    x = 0.0
    for index, log in enumerate(logs):
        length = float(log["length_m"])
        start = float(log["start_height_m"])
        end = float(log["end_height_m"])
        segment_stations = [
            (start, radius_at(start)),
            *[
                (float(station["height_m"]), float(station["radius_m"]))
                for station in stations
                if start < float(station["height_m"]) < end
            ],
            (end, radius_at(end)),
        ]
        profile = [
            (x + (height - start) * axial_scale, radius * radius_scale)
            for height, radius in segment_stations
        ]
        visual_length = length * axial_scale
        butt_radius = profile[0][1]
        tip_radius = profile[-1][1]
        color = TYPE_COLORS[index % len(TYPE_COLORS)]

        # The front face follows every stored taper station. Its top and lower
        # outlines are the swept axisymmetric profile, not a simple frustum.
        axis.add_patch(Polygon(
            [(x_value, radius) for x_value, radius in profile]
            + [(x_value, -radius) for x_value, radius in reversed(profile)],
            closed=True, facecolor=CREAM, edgecolor=color, linewidth=1.0,
        ))
        # Do not draw an offset top face: it obscures the taper profile at this
        # scale and adds a visually misleading planar surface.
        # Elliptical cut faces explicitly cap every 6 m log segment.
        axis.add_patch(Ellipse((profile[0][0], 0), cap_depth * .72, 2 * butt_radius,
                               facecolor="#F8F6F0", edgecolor=color, linewidth=.9, zorder=3))
        axis.add_patch(Ellipse((profile[-1][0], 0), cap_depth * .72, 2 * tip_radius,
                               facecolor="#F8F6F0", edgecolor=color, linewidth=.9, zorder=3))
        axis.text(x + visual_length / 2, -max(butt_radius, tip_radius) - .16, f"{length:.2f} m", ha="center", va="top", fontsize=7.5, color=INK)
        axis.text(x + visual_length / 2, max(butt_radius, tip_radius) + .19, log["id"].replace("sampled_", ""), ha="center", va="bottom", fontsize=7, color=MUTED)
        x += visual_length + cut_gap
        if index < len(logs) - 1:
            axis.text(x - cut_gap / 2, .04, f"{end:.2f} m cut", color=MUTED, fontsize=5.8, ha="center", va="bottom", rotation=90)
    species = inventory["source"]["tree_species"]
    axis.set_xlim(-.1, x - cut_gap + cap_depth + .15)
    maximum_radius = diameter_factor * max(
        float(station["radius_m"]) for station in stations
    ) * radius_scale
    axis.set_ylim(-maximum_radius - .42, maximum_radius + .60)
    axis.axis("off")
    axis.set_title("Taper-model stem segmented into capped logs", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
    axis.text((x - cut_gap) / 2, maximum_radius + .38, f"{species}  |  {total:.2f} m usable stem  |  swept from stored taper stations", ha="center", color=MUTED, fontsize=7.4)


def _slab_grid_dimensions(inventory: dict[str, Any]) -> tuple[float, float, float, list[str]]:
    """Return the common physical grid used by the inventory and cut-plan views."""
    slabs = inventory["boards"]
    maximum_length = max(float(slab["length_m"]) for slab in slabs)
    maximum_depth = max(float(slab["width_m"]) for slab in slabs)
    gap = max(.12, maximum_length * .035)
    log_ids = [str(log["id"]) for log in inventory["logs"]]
    return maximum_length, maximum_depth, gap, log_ids


def _slab_grid_position(
    column: int,
    row: int,
    rows: int,
    *,
    maximum_length: float,
    maximum_depth: float,
    gap: float,
) -> tuple[float, float]:
    """Position a physical slab in its source-log column without rescaling it."""
    x0 = column * (maximum_length + gap)
    y0 = (rows - row - 1) * (maximum_depth + 2 * gap)
    return x0, y0


def _set_shared_slab_grid_view(
    axis: Any,
    *,
    maximum_length: float,
    maximum_depth: float,
    gap: float,
    log_ids: list[str],
    lower_y: float,
    upper_y: float,
) -> None:
    """Use equal physical units and a common horizontal extent for slab views."""
    axis.set_xlim(-gap, len(log_ids) * (maximum_length + gap) - gap)
    axis.set_ylim(lower_y, upper_y)
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")


def _shared_slab_grid_y_limits(
    inventory: dict[str, Any], report: dict[str, Any],
    *, maximum_depth: float, gap: float, log_ids: list[str],
) -> tuple[float, float]:
    """Return identical vertical extents for the two physical slab panels."""
    by_id = {slab["id"]: slab for slab in inventory["boards"]}
    patterns = report.get("best_solution", {}).get("selected_patterns", [])
    used_ids = {pattern["board_id"] for pattern in patterns}
    inventory_rows = max(
        sum(slab["source_log_id"] == log_id for slab in by_id.values())
        for log_id in log_ids
    )
    pattern_rows = max(
        sum(by_id[pattern["board_id"]]["source_log_id"] == log_id for pattern in patterns)
        for log_id in log_ids
    )
    pitch = maximum_depth + 2 * gap
    # The selected plan deliberately plots only opened/used slabs.  Unused
    # stock is reported as a count rather than stacked underneath, so both
    # panels retain a readable common scale.
    return -1.8 * gap, max(inventory_rows, pattern_rows, 1) * pitch + gap


def draw_inventory_grid(axis: Any, inventory: dict[str, Any], report: dict[str, Any]) -> None:
    """Show physical slabs at the same scale used by the cutting-plan grid."""
    selected_ids = {
        pattern["board_id"]
        for pattern in report.get("best_solution", {}).get("selected_patterns", [])
    }
    maximum_length, maximum_depth, gap, log_ids = _slab_grid_dimensions(inventory)
    slabs_by_log = {
        log_id: sorted(
            (slab for slab in inventory["boards"] if slab["source_log_id"] == log_id),
            key=lambda slab: (-float(slab["width_m"]), slab["id"]),
        )
        for log_id in log_ids
    }
    rows = max(1, max(len(slabs) for slabs in slabs_by_log.values()))
    lower_y, upper_y = _shared_slab_grid_y_limits(
        inventory, report, maximum_depth=maximum_depth, gap=gap, log_ids=log_ids,
    )
    for column, log_id in enumerate(log_ids):
        for row, slab in enumerate(slabs_by_log[log_id]):
            x0, y0 = _slab_grid_position(
                column, row, rows, maximum_length=maximum_length,
                maximum_depth=maximum_depth, gap=gap,
            )
            selected = slab["id"] in selected_ids
            axis.add_patch(Rectangle(
                (x0, y0), float(slab["length_m"]), float(slab["width_m"]),
                facecolor="#E6F2EC" if selected else CREAM,
                edgecolor=TEAL if selected else "#999933",
                linewidth=1.0 if selected else .55,
            ))
            axis.text(
                x0 + float(slab["length_m"]) / 2,
                y0 + float(slab["width_m"]) / 2,
                board_label(slab["id"]), ha="center", va="center", fontsize=5.5,
                color=INK if selected else MUTED,
                fontweight="bold" if selected else "normal",
            )
        axis.text(
            column * (maximum_length + gap) + maximum_length / 2,
            rows * (maximum_depth + 2 * gap) - gap * .2,
            log_id.replace("sampled_", "").replace("_", " ").title(),
            ha="center", va="bottom", color=INK, fontsize=7.2, fontweight="bold",
        )
    _set_shared_slab_grid_view(
        axis, maximum_length=maximum_length, maximum_depth=maximum_depth,
        gap=gap, log_ids=log_ids, lower_y=lower_y, upper_y=upper_y,
    )
    area = sum(float(slab["length_m"]) * float(slab["width_m"]) for slab in inventory["boards"])
    axis.set_title(f"Milled slab inventory  |  {len(inventory['boards'])} slabs  |  {area:.2f} m2", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
    axis.text(0, -.13, "True slab proportions. The enlarged cutting plan retains the same length-to-depth aspect ratio. Teal outline = slab used in the selected plan.", transform=axis.transAxes, color=MUTED, fontsize=6.4)


def draw_capacity_comparison(axis: Any, reports: dict[str, dict[str, Any]], validations: dict[str, dict[str, Any]]) -> None:
    """Compact capacity comparison; validation status is encoded by colour."""
    names = sorted(reports)
    values = [int(reports[name].get("summary", {}).get("proved_feasible_truss_count", 0)) for name in names]
    colors = [
        TEAL if validations.get(name, {}).get("status") == "passed"
        else RUST if validations.get(name, {}).get("status") == "failed"
        else "#999933" if value else PALE
        for name, value in zip(names, values)
    ]
    axis.barh(range(len(names)), values, color=colors, height=.62)
    for row, value in enumerate(values):
        axis.text(value + max(0.15, max(values, default=1) * .012), row, str(value), va="center", fontsize=8, color=INK)
    axis.set_yticks(range(len(names)), [name.replace("_", " ").title() for name in names], fontsize=8)
    axis.invert_yaxis()
    axis.grid(axis="x", color=PALE, linewidth=.65)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xlabel("reported complete trusses  (teal: accepted; rose: failed; olive: unchecked)", fontsize=7.5, color=MUTED)
    axis.set_title("Topology capacity comparison", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)


def draw_mass_comparison(
    axis: Any,
    reports: dict[str, dict[str, Any]],
    analysis_results: dict[str, dict[str, Any]],
    validations: dict[str, dict[str, Any]],
) -> None:
    """Compare Karamba optimized-reference masses for the reported topologies."""
    names = sorted(reports)
    masses: list[float | None] = []
    for name in names:
        analysis = analysis_results.get(name, {})
        result = analysis.get("result", analysis)
        mass = result.get("mass_kg") if isinstance(result, dict) else None
        masses.append(float(mass) if mass is not None else None)

    available = [mass for mass in masses if mass is not None]
    if not available:
        axis.text(.5, .5, "No Karamba mass results available", ha="center", va="center", color=MUTED, fontsize=8)
        axis.axis("off")
        return

    positions = list(range(len(names)))
    axis.barh(positions, [mass or 0.0 for mass in masses], color=RUST, height=.62)
    label_offset = max(available) * .025
    for row, mass in enumerate(masses):
        axis.text((mass or 0.0) + label_offset, row, f"{mass:.1f}" if mass is not None else "n/a", va="center", fontsize=7.3, color=INK)
    axis.set_yticks(positions, [name.replace("_", " ").title() for name in names], fontsize=7)
    axis.invert_yaxis()
    axis.grid(axis="x", color=PALE, linewidth=.65)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xlabel("kg / optimized reference truss", fontsize=7.5, color=MUTED)
    axis.set_title("Karamba optimized truss mass", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
    axis.text(0, 1.01, "Initial FEA / optimized cross-section sizing", transform=axis.transAxes, color=MUTED, fontsize=6.6, va="bottom")


def draw_solver_summary(axis: Any, report: dict[str, Any], validation: dict[str, Any] | None) -> None:
    """Put the primary optimization result in the visual centre of the sheet."""
    axis.axis("off")
    summary = report["summary"]
    capacity = int(summary["proved_feasible_truss_count"])
    elapsed = float(summary.get("production_capacity_seconds", 0.0))
    runs = report.get("runs", [])
    lp = sum(float(run.get("lp_solve_seconds", 0.0)) for run in runs)
    pricing = sum(float(run.get("pricing_seconds", 0.0)) for run in runs)
    integer = sum(float(run.get("integer_solve_seconds", 0.0)) for run in runs)
    method = (validation or {}).get("validation_method", "")
    audit = "Selected-section equivalence: passed" if method == "selected_section_equivalence_to_karamba_sizing" else "Selected-stock check: " + str((validation or {}).get("status", "not run"))
    axis.text(.5, .76, f"Maximum complete trusses: {capacity}", ha="center", color=INK, fontsize=20, fontweight="bold")
    axis.text(.5, .48, f"TOTAL OPTIMIZATION WALL TIME: {elapsed:.2f} s", ha="center", color="#117733", fontsize=13, fontweight="bold", bbox={"boxstyle": "round,pad=.45", "facecolor": "#E6F2EC", "edgecolor": TEAL})
    axis.text(.5, .23, f"LP {lp:.2f} s  |  pricing {pricing:.2f} s  |  integer master {integer:.2f} s  |  {summary.get('generated_patterns', 0)} generated columns", ha="center", color=INK, fontsize=8.5)
    slab_count = summary.get("physical_slabs", summary.get("physical_boards", 0))
    axis.text(.5, .06, f"{slab_count} physical slabs  |  area bound {summary.get('area_upper_bound_trusses', 0)} trusses  |  {audit}", ha="center", color=MUTED, fontsize=8)


def draw_cutting_layout_grid(
    axis: Any,
    inventory: dict[str, Any],
    report: dict[str, Any],
    *,
    display_scale: float = 2.0,
) -> None:
    """Draw an enlarged, full-width cutting-plan sheet with true slab proportions."""
    by_id = {board["id"]: board for board in inventory["boards"]}
    patterns = report.get("best_solution", {}).get("selected_patterns", [])
    pattern_by_board = {pattern["board_id"]: pattern for pattern in patterns}
    blanks = report.get("blank_types", [])
    colors = {blank["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)] for index, blank in enumerate(blanks)}
    maximum_length, maximum_depth, base_gap, _ = _slab_grid_dimensions(inventory)
    gap = base_gap * display_scale

    # Opened slabs lead the sheet; intact slabs follow.  Unlike the inventory,
    # this is a compact plan layout rather than one column per source log.
    ordered_ids = [pattern["board_id"] for pattern in patterns]
    ordered_ids.extend(
        slab["id"] for slab in sorted(
            (slab for slab in by_id.values() if slab["id"] not in pattern_by_board),
            key=lambda slab: (slab["source_log_id"], -float(slab["width_m"]), slab["id"]),
        )
    )
    # Prefer fewer columns so each enlarged slab remains legible.  The upper
    # cap still lets inventories from larger trees flow onto additional columns.
    columns = max(2, min(5, ceil(len(ordered_ids) / 10)))
    rows = max(1, ceil(len(ordered_ids) / columns))
    pitch_x = display_scale * maximum_length + gap
    pitch_y = display_scale * maximum_depth + 2 * gap

    for index, board_id in enumerate(ordered_ids):
        column, row = index % columns, index // columns
        x0 = column * pitch_x
        y0 = (rows - row - 1) * pitch_y
        board = by_id[board_id]
        pattern = pattern_by_board.get(board_id)
        opened = pattern is not None
        axis.add_patch(Rectangle(
            (x0, y0), display_scale * float(board["length_m"]),
            display_scale * float(board["width_m"]), facecolor="white",
            edgecolor=INK if opened else MUTED, linewidth=.8 if opened else .65,
        ))
        if pattern:
            for piece in pattern.get("layout", []):
                axis.add_patch(Rectangle(
                    (x0 + display_scale * float(piece["x_m"]),
                     y0 + display_scale * float(piece["y_m"])),
                    display_scale * float(piece["length_m"]),
                    display_scale * float(piece["depth_m"]),
                    facecolor=colors.get(piece["type_id"], PALE),
                    edgecolor="white", linewidth=.28,
                ))
        axis.text(
            x0, y0 + display_scale * float(board["width_m"]) + gap * .22,
            board_label(board_id), fontsize=6.4, color=MUTED,
        )

    intact_count = len(by_id) - len(pattern_by_board)
    axis.set_xlim(-gap, columns * pitch_x - gap)
    axis.set_ylim(-1.7 * gap, rows * pitch_y + gap)
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")
    axis.text(0, -gap * .65, f"{display_scale:g}× display scale  |  remaining intact slabs: {intact_count}  |  grey outline = intact / no boards assigned", color=MUTED, fontsize=7.7, va="top")
    axis.set_title("Selected guillotine slab cutting plan", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)


def draw_topology_metadata(
    axis: Any,
    report: dict[str, Any],
    validation: dict[str, Any] | None,
) -> None:
    """Report capacity, run time, and structural-validation status for one topology."""
    axis.axis("off")
    summary = report.get("summary", {})
    capacity = int(summary.get("proved_feasible_truss_count", 0))
    seconds = summary.get("production_capacity_seconds")
    timing = "not recorded" if seconds is None else f"{float(seconds):.1f} s"
    validation_status = (validation or {}).get("status", "not checked")
    if validation_status == "passed":
        validation_text, validation_color = "structurally validated", TEAL
    elif validation_status == "failed":
        validation_text, validation_color = "structurally infeasible", RUST
    else:
        validation_text, validation_color = f"validation: {validation_status.replace('_', ' ')}", "#999933"
    capacity_type = report.get("capacity_type", "")
    capacity_text = (
        "maximum under zero-kerf model"
        if capacity_type == "exact_maximum_under_zero_kerf_guillotine_cutting_model"
        else "conservative padded-kerf capacity"
    )
    axis.text(.01, .78, f"Capacity: {capacity} truss{'es' if capacity != 1 else ''}", color=INK, fontsize=7.1, fontweight="bold", va="top")
    axis.text(.01, .47, f"Optimization: {timing}", color=MUTED, fontsize=6.4, va="top")
    axis.text(.01, .18, validation_text, color=validation_color, fontsize=6.5, fontweight="bold", va="top")
    axis.text(.52, .47, capacity_text, color=MUTED, fontsize=5.7, va="top")


def draw_log_cross_sections(axis: Any, inventory: dict[str, Any]) -> None:
    """Draw every retained log with its taper-derived slab slicing at the large end."""
    logs = inventory["logs"]
    boards_by_log: dict[str, list[dict[str, Any]]] = {}
    for board in inventory["boards"]:
        boards_by_log.setdefault(board["source_log_id"], []).append(board)

    axis.axis("off")
    axis.set_title("Log slicing cross-sections", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
    for index, log in enumerate(logs):
        inset = axis.inset_axes((index / len(logs) + .03, .08, .88 / len(logs), .78))
        radius = float(log["butt_diameter_cm"]) / 200.0
        small_radius = float(log["tip_diameter_cm"]) / 200.0
        inset.add_patch(Circle((0, 0), radius, facecolor=CREAM, edgecolor=INK, linewidth=1.0))
        inset.add_patch(Circle((0, 0), small_radius, fill=False, edgecolor=MUTED, linestyle=(0, (3, 2)), linewidth=.8))
        for slab in boards_by_log.get(log["id"], []):
            band = slab["saw_band"]
            inset.add_patch(Rectangle(
                (-float(slab["width_m"]) / 2, float(band["lower_y_m"])),
                float(slab["width_m"]),
                float(band["upper_y_m"]) - float(band["lower_y_m"]),
                facecolor=TYPE_COLORS[index % len(TYPE_COLORS)], edgecolor=TYPE_COLORS[index % len(TYPE_COLORS)],
                alpha=.28, linewidth=.55,
            ))
        inset.set_aspect("equal")
        inset.set_xlim(-radius * 1.24, radius * 1.24)
        inset.set_ylim(-radius * 1.35, radius * 1.35)
        inset.axis("off")
        inset.set_title(
            f"{log['id']}  |  {len(boards_by_log.get(log['id'], []))} slabs\n"
            f"Ø {float(log['butt_diameter_cm']) * 10:.0f} → {float(log['tip_diameter_cm']) * 10:.0f} mm",
            fontsize=6.3, color=INK, pad=2,
        )
def render_summary(
    inventory: dict[str, Any],
    reports: dict[str, dict[str, Any]],
    models: dict[str, dict[str, Any]],
    output: Path,
    validation_reports: dict[str, dict[str, Any]] | None = None,
    analysis_results: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Render the all-topology capacity, schedule, and validation summary."""
    validation_reports = validation_reports or {}
    analysis_results = analysis_results or {}
    if not reports:
        figure, axis = plt.subplots(figsize=(12, 7), facecolor="white")
        axis.text(.5, .5, "No production-capacity reports available", ha="center", va="center", color=MUTED, fontsize=16)
        axis.axis("off")
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=180, facecolor="white")
        plt.close(figure)
        return

    dimensions = inventory["tree"]["sampled_dimensions"]
    # Each topology consumes an 11-row card (geometry, schedule, metadata).
    # Six default topologies are arranged as a compact 3 × 2 grid.
    topology_columns = 3
    topology_card_rows = ceil(len(models) / topology_columns)
    grid_rows = 6 + topology_card_rows * 11
    figure = plt.figure(
        figsize=(17, max(22, 6 + topology_card_rows * 8)), facecolor="white"
    )
    grid = figure.add_gridspec(grid_rows, 12, left=.055, right=.96, bottom=.035, top=.90, hspace=1.05, wspace=.92)
    figure.text(.5, .958, f"{inventory['source']['tree_species']} sampled tree / topology capacity summary", ha="center", fontsize=18, color=INK, fontweight="bold")
    figure.text(.5, .938, f"DBH {dimensions['dbh_cm']:.1f} cm  |  height {dimensions['total_height_m']:.2f} m  |  crown base {dimensions['crown_base_m']:.2f} m", ha="center", fontsize=9.5, color=MUTED)
    figure.text(.5, .920, "Each topology is independently sized, stock-screened, and optimized against the same slab inventory. Profiles use actual in-plane board depth relative to span. Capacity colours: teal = validated, rose = infeasible, olive = unchecked; mass is rose.", ha="center", fontsize=8.2, color=MUTED)

    capacity_axis = figure.add_subplot(grid[0:5, 0:6])
    mass_axis = figure.add_subplot(grid[0:5, 7:12])
    draw_capacity_comparison(capacity_axis, reports, validation_reports)
    draw_mass_comparison(mass_axis, reports, analysis_results, validation_reports)

    for index, name in enumerate(sorted(models)):
        row, column = divmod(index, topology_columns)
        topology_axis = figure.add_subplot(
            grid[6 + row * 11:11 + row * 11, column * 4:(column + 1) * 4]
        )
        schedule_axis = figure.add_subplot(
            grid[11 + row * 11:15 + row * 11, column * 4:(column + 1) * 4]
        )
        metadata_axis = figure.add_subplot(
            grid[15 + row * 11:17 + row * 11, column * 4:(column + 1) * 4]
        )
        draw_topology_capacity(
            topology_axis,
            models[name],
            reports.get(name, {}),
            validation_reports.get(name),
            compact=True,
        )
        draw_compact_lumber_schedule(schedule_axis, reports.get(name, {}))
        draw_topology_metadata(metadata_axis, reports.get(name, {}), validation_reports.get(name))

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def render_selected_topology(
    inventory: dict[str, Any],
    reports: dict[str, dict[str, Any]],
    models: dict[str, dict[str, Any]],
    output: Path,
    validation_reports: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Render the inventory and slicing sheet for the highest-capacity topology."""
    validation_reports = validation_reports or {}
    primary = selected_report(reports)
    if primary is None:
        figure, axis = plt.subplots(figsize=(12, 7), facecolor="white")
        axis.text(.5, .5, "No feasible production plan for the current inventory", ha="center", va="center", color=MUTED, fontsize=16)
        axis.axis("off")
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=180, facecolor="white")
        plt.close(figure)
        return

    topology = primary["topology"]
    dimensions = inventory["tree"]["sampled_dimensions"]
    figure = plt.figure(figsize=(22, 36), facecolor="white")
    grid = figure.add_gridspec(56, 12, left=.045, right=.97, bottom=.025, top=.90, hspace=.92, wspace=.52)
    figure.text(.5, .958, f"{inventory['source']['tree_species']} sampled tree / selected {topology.replace('_', ' ').title()} production sheet", ha="center", fontsize=18, color=INK, fontweight="bold")
    figure.text(.5, .938, f"DBH {dimensions['dbh_cm']:.1f} cm  |  height {dimensions['total_height_m']:.2f} m  |  crown base {dimensions['crown_base_m']:.2f} m  |  guillotine cutting / delayed column generation", ha="center", fontsize=9.5, color=MUTED)
    figure.text(.5, .920, "Colours: required lumber-board types  |  shaded rectangles: milled slabs  |  all dimensions are metric", ha="center", fontsize=8.5, color=MUTED)

    # Row 1: truss and its required lumber-board schedule.
    truss_axis = figure.add_subplot(grid[0:7, 0:5])
    schedule_axis = figure.add_subplot(grid[0:7, 5:12])
    # Row 2: a compact stem view over its log slices, beside the inventory.
    # The stem uses half of its former vertical allocation.
    stem_axis = figure.add_subplot(grid[8:13, 0:3])
    slicing_axis = figure.add_subplot(grid[13:21, 0:3])
    inventory_axis = figure.add_subplot(grid[8:21, 3:12])
    # Row 3: full-width enlarged cutting plan.
    cutting_plan_axis = figure.add_subplot(grid[22:52, 0:12])
    summary_axis = figure.add_subplot(grid[54:56, 0:12])

    draw_primary_truss(truss_axis, models[topology], primary)
    draw_blank_schedule(schedule_axis, primary)
    draw_log_schematic(stem_axis, inventory)
    draw_log_cross_sections(slicing_axis, inventory)
    draw_inventory_grid(inventory_axis, inventory, primary)
    draw_cutting_layout_grid(cutting_plan_axis, inventory, primary, display_scale=15.0)
    draw_solver_summary(summary_axis, primary, validation_reports.get(topology))

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def render(
    inventory: dict[str, Any],
    reports: dict[str, dict[str, Any]],
    models: dict[str, dict[str, Any]],
    output: Path,
    validation_reports: dict[str, dict[str, Any]] | None = None,
    selected_topology_output: Path | None = None,
    analysis_results: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Write the topology summary and the selected-topology inventory sheet."""
    selected_topology_output = selected_topology_output or output.with_name(
        "production_capacity_selected_topology.svg"
    )
    render_summary(
        inventory, reports, models, output, validation_reports, analysis_results
    )
    render_selected_topology(
        inventory, reports, models, selected_topology_output, validation_reports
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render tree-to-truss production capacity.")
    parser.add_argument("--inventory", type=Path, default=Path("outputs/inventory/current/white_pine_sampled_inventory.json"))
    parser.add_argument("--production-dir", type=Path, default=Path("outputs/models/current/production_capacity"))
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/models/current"))
    parser.add_argument("--selected-stock-validation-dir", type=Path, default=Path("outputs/models/current/selected_stock_validation"))
    parser.add_argument("--output", type=Path, default=Path("outputs/visualizations/production_capacity_summary.svg"), help="All-topology summary SVG")
    parser.add_argument("--selected-topology-output", type=Path, default=Path("outputs/visualizations/production_capacity_selected_topology.svg"), help="Highest-capacity topology inventory/slicing SVG")
    args = parser.parse_args()

    inventory = load_json(args.inventory)
    reports = {
        path.stem: load_json(path)
        for path in args.production_dir.glob("*.json")
        if path.name != "summary.json"
    }
    models = {
        path.stem: load_json(path)
        for path in args.model_dir.glob("*.json")
        if path.name not in {"analysis_results.json", "manifest.json"}
    }
    validations = {
        path.stem: load_json(path)
        for path in args.selected_stock_validation_dir.glob("*.json")
        if path.name != "summary.json"
    }
    manifest_path = args.model_dir / "manifest.json"
    if manifest_path.is_file():
        active_topologies = {
            str(entry["topology"])
            for entry in load_json(manifest_path).get("models", [])
        }
        if active_topologies:
            # Output directories may retain reports from prior runs. The
            # manifest is the authoritative current topology set.
            models = {
                name: model for name, model in models.items()
                if name in active_topologies
            }
            reports = {
                name: report for name, report in reports.items()
                if name in active_topologies
            }
            validations = {
                name: validation for name, validation in validations.items()
                if name in active_topologies
            }
    analysis_results_path = args.model_dir / "analysis_results.json"
    analysis_results = (
        load_json(analysis_results_path) if analysis_results_path.is_file() else {}
    )
    render(
        inventory, reports, models, args.output, validations,
        args.selected_topology_output, analysis_results,
    )
    print(f"Wrote {args.output.resolve()}")
    print(f"Wrote {args.selected_topology_output.resolve()}")


if __name__ == "__main__":
    main()
