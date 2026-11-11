"""Render a tree-to-truss production-capacity dashboard.

Example:
    python visualize_production_capacity.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle


# Paul Tol, Muted qualitative palette. Neutrals are intentionally restrained
# so the blank-type colours remain legible in dense cutting layouts.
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
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def board_label(board_id: str) -> str:
    """Return a compact, globally unambiguous physical-slab label."""
    match = re.search(r"log_(\d+)_board_(\d+)$", board_id, flags=re.IGNORECASE)
    if match:
        return f"Log {int(match.group(1))}_Slab {int(match.group(2))}"
    return board_id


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
    """Draw every physical inventory board to a shared geometric scale."""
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
    axis.set_title("02  MILLED PHYSICAL INVENTORY", loc="left", fontsize=10, color=INK, fontweight="bold", pad=10)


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
) -> None:
    """Draw topology geometry with member blank-section assignments."""
    nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
    members = model["members"]
    blank_types = report.get("blank_types", [])
    type_by_member = {
        member_id: blank_type
        for blank_type in blank_types
        for member_id in blank_type["member_ids"]
    }
    max_depth = max(
        (float(blank_type["depth_m"]) for blank_type in blank_types),
        default=1.0,
    )
    type_colors = {
        blank_type["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)]
        for index, blank_type in enumerate(blank_types)
    }

    for member in members:
        start = nodes[member["start_node"]]
        end = nodes[member["end_node"]]
        blank_type = type_by_member.get(member["id"])
        if blank_type:
            depth = float(blank_type["depth_m"])
            color = type_colors[blank_type["type_id"]]
            line_width = 1.1 + 6.2 * depth / max_depth
        else:
            color = PALE
            line_width = 1.0
        axis.plot(
            [start[0], end[0]],
            [start[2], end[2]],
            color=color,
            linewidth=line_width,
            solid_capstyle="round",
            zorder=2,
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
    axis.text(0.02, 1.05, name, transform=axis.transAxes, color=INK, fontsize=10, fontweight="bold", va="bottom")
    axis.text(0.02, -0.14, f"capacity: {capacity} truss{'es' if capacity != 1 else ''}", transform=axis.transAxes, color=accent, fontsize=12, fontweight="bold")
    proof_label = (
        "exact zero-kerf guillotine maximum"
        if report.get("capacity_type") == "exact_maximum_under_zero_kerf_guillotine_cutting_model"
        else "maximum proven" if maximum_proven else "feasible lower bound"
    )
    if status != "completed":
        proof_label = status.replace("_", " ")
    axis.text(0.02, -0.30, proof_label, transform=axis.transAxes, color=MUTED, fontsize=7.5)
    timing = "time: not recorded" if elapsed_seconds is None else f"time: {float(elapsed_seconds):.1f} s"
    axis.text(0.02, -0.42, timing, transform=axis.transAxes, color=MUTED, fontsize=7.5)
    validation = validation or {}
    validation_status = validation.get("status")
    if validation_status == "failed":
        failed_checks = []
        if not validation.get("deflection", {}).get("passes", True):
            failed_checks.append("deflection")
        if validation.get("summary", {}).get("members_passing") != validation.get("summary", {}).get("members"):
            failed_checks.append("member capacity")
        axis.text(
            0.02,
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
        axis.text(0.02, -0.56, label, transform=axis.transAxes, color=TEAL, fontsize=7.2, fontweight="bold")
    elif validation_status == "error":
        axis.text(0.02, -0.56, "selected-stock validation: analysis error", transform=axis.transAxes, color=RUST, fontsize=7.2, fontweight="bold")


def selected_report(reports: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Return the structurally accepted report with the largest capacity."""
    candidates = [
        report for report in reports.values()
        if report.get("best_solution")
        and int(report.get("summary", {}).get("proved_feasible_truss_count", 0)) > 0
    ]
    return max(candidates, key=lambda item: item["summary"]["proved_feasible_truss_count"]) if candidates else None


def draw_primary_truss(axis: Any, model: dict[str, Any], report: dict[str, Any]) -> None:
    """Draw the selected leading topology without dashboard annotations."""
    nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
    by_member = {
        member_id: blank
        for blank in report.get("blank_types", [])
        for member_id in blank["member_ids"]
    }
    blanks = report.get("blank_types", [])
    maximum_depth = max((float(blank["depth_m"]) for blank in blanks), default=1.0)
    colors = {blank["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)] for index, blank in enumerate(blanks)}
    for member in model["members"]:
        start, end = nodes[member["start_node"]], nodes[member["end_node"]]
        blank = by_member.get(member["id"])
        color = colors.get(blank["type_id"], PALE) if blank else PALE
        width = 1.4 + (5.0 * float(blank["depth_m"]) / maximum_depth if blank else 0.0)
        axis.plot([start[0], end[0]], [start[2], end[2]], color=color, linewidth=width, solid_capstyle="round")
        if blank:
            axis.text((start[0] + end[0]) / 2, (start[2] + end[2]) / 2, blank["type_id"], color="white", fontsize=7, fontweight="bold", ha="center", va="center")
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")
    geometry = model["geometry"]
    axis.set_title(f"{model['topology'].replace('_', ' ').title()} truss", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
    axis.text(.5, -.10, f"{geometry['span_m']:.2f} m span  |  {geometry['rise_m']:.2f} m rise", transform=axis.transAxes, ha="center", color=MUTED, fontsize=8)


def draw_blank_schedule(axis: Any, report: dict[str, Any]) -> None:
    """List the cut blank catalogue required for one leading truss."""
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
    """Draw retained logs in sequence, styled like the reference production sheet."""
    logs = inventory["logs"]
    total = sum(float(log["length_m"]) for log in logs)
    x = 0.0
    for index, log in enumerate(logs):
        length = float(log["length_m"])
        diameter = float(log["butt_diameter_cm"]) / 100.0
        height = max(.22, min(.65, diameter))
        axis.add_patch(Rectangle((x, -.5 * height), length, height, facecolor=CREAM, edgecolor="#999933", linewidth=1.0))
        axis.text(x + length / 2, -.5 * height - .12, f"{length:.2f} m", ha="center", va="top", fontsize=7.5, color=INK)
        axis.text(x + length / 2, .5 * height + .10, log["id"].replace("sampled_", ""), ha="center", va="bottom", fontsize=7, color=MUTED)
        x += length
        if index < len(logs) - 1:
            axis.axvline(x, ymin=.34, ymax=.66, color="#999933", linewidth=1.2)
    species = inventory["source"]["tree_species"]
    axis.set_xlim(-.1, total + .1)
    axis.set_ylim(-.75, .85)
    axis.axis("off")
    axis.set_title("Stem and retained logs", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
    axis.text(total / 2, .67, f"{species}  |  {total:.2f} m usable stem", ha="center", color=MUTED, fontsize=8)


def draw_inventory_grid(axis: Any, inventory: dict[str, Any], report: dict[str, Any]) -> None:
    """Show labelled physical boards; selected IDs match the cutting-plan grid."""
    boards_by_log: dict[str, list[dict[str, Any]]] = {}
    for board in inventory["boards"]:
        boards_by_log.setdefault(board["source_log_id"], []).append(board)
    selected_ids = {
        pattern["board_id"]
        for pattern in report.get("best_solution", {}).get("selected_patterns", [])
    }
    columns = list(boards_by_log)
    maximum = max(len(items) for items in boards_by_log.values())
    max_length = max(float(board["length_m"]) for board in inventory["boards"])
    for column, log_id in enumerate(columns):
        boards = sorted(boards_by_log[log_id], key=lambda item: -float(item["width_m"]))
        axis.text(column + .43, maximum + .75, log_id.replace("sampled_", ""), ha="center", fontsize=7.5, color=INK)
        for row, board in enumerate(boards):
            width = .76 * float(board["length_m"]) / max_length
            height = max(.12, .7 * float(board["width_m"]) / max(float(item["width_m"]) for item in boards))
            selected = board["id"] in selected_ids
            x0, y0 = column + .05, maximum - row
            axis.add_patch(Rectangle(
                (x0, y0), width, height,
                facecolor="#E6F2EC" if selected else CREAM,
                edgecolor=TEAL if selected else "#999933",
                linewidth=1.0 if selected else .55,
            ))
            axis.text(
                x0 + width / 2, y0 + height / 2,
                board_label(board["id"]),
                ha="center", va="center", fontsize=5.5,
                color=INK if selected else MUTED,
                fontweight="bold" if selected else "normal",
            )
    axis.set_xlim(0, len(columns))
    axis.set_ylim(-.3, maximum + 1.2)
    axis.axis("off")
    area = sum(float(board["length_m"]) * float(board["width_m"]) for board in inventory["boards"])
    axis.set_title(f"Milled slab inventory  |  {len(inventory['boards'])} slabs  |  {area:.2f} m2", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
    axis.text(0, -.10, "Teal outline = slab used in the selected guillotine plan; Log #_Slab # matches the cutting-plan label.", transform=axis.transAxes, color=MUTED, fontsize=6.8)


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
    axis.text(.5, .06, f"{summary.get('physical_boards', 0)} physical boards  |  area bound {summary.get('area_upper_bound_trusses', 0)} trusses  |  {audit}", ha="center", color=MUTED, fontsize=8)


def draw_cutting_layout_grid(axis: Any, inventory: dict[str, Any], report: dict[str, Any]) -> None:
    """Draw the selected board layouts in a compact reference-sheet grid."""
    by_id = {board["id"]: board for board in inventory["boards"]}
    patterns = report.get("best_solution", {}).get("selected_patterns", [])
    used = {pattern["board_id"] for pattern in patterns}
    blanks = report.get("blank_types", [])
    colors = {blank["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)] for index, blank in enumerate(blanks)}
    columns = 5
    cell_width, cell_height = 1.0, .25
    gap_x, gap_y = .18, .16
    rows = max(1, (len(patterns) + columns - 1) // columns)
    max_length = max(float(board["length_m"]) for board in by_id.values())
    max_depth = max(float(board["width_m"]) for board in by_id.values())
    for index, pattern in enumerate(patterns):
        column, row = index % columns, index // columns
        x0 = column * (cell_width + gap_x)
        y0 = (rows - row - 1) * (cell_height + gap_y)
        board = by_id[pattern["board_id"]]
        width = cell_width * float(board["length_m"]) / max_length
        height = cell_height * max(.16, float(board["width_m"]) / max_depth)
        axis.add_patch(Rectangle((x0, y0), width, height, facecolor="white", edgecolor=INK, linewidth=.6))
        for piece in pattern.get("layout", []):
            axis.add_patch(Rectangle((x0 + cell_width * float(piece["x_m"]) / max_length, y0 + cell_height * float(piece["y_m"]) / max_depth), cell_width * float(piece["length_m"]) / max_length, cell_height * float(piece["depth_m"]) / max_depth, facecolor=colors.get(piece["type_id"], PALE), edgecolor="white", linewidth=.22))
        axis.text(x0, y0 + height + .035, board_label(board["id"]), fontsize=5.7, color=MUTED)
    intact = [board for board_id, board in by_id.items() if board_id not in used]
    intact_y = -.43
    for index, board in enumerate(intact):
        x0 = (index % columns) * (cell_width + gap_x)
        y0 = intact_y - (index // columns) * (cell_height + .08)
        width = cell_width * float(board["length_m"]) / max_length
        height = cell_height * max(.16, float(board["width_m"]) / max_depth)
        axis.add_patch(Rectangle((x0, y0), width, height, facecolor="white", edgecolor=MUTED, linewidth=.55))
    axis.text(0, intact_y + .18, f"Remaining intact boards: {len(intact)}", color=MUTED, fontsize=7.5)
    axis.set_xlim(-.05, columns * (cell_width + gap_x) - gap_x + .1)
    axis.set_ylim(intact_y - max(0, (len(intact) - 1) // columns) * (cell_height + .08) - .08, rows * (cell_height + gap_y) + .2)
    axis.axis("off")
    axis.set_title("Selected guillotine slab cutting plan", loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
def render(
    inventory: dict[str, Any],
    reports: dict[str, dict[str, Any]],
    models: dict[str, dict[str, Any]],
    output: Path,
    validation_reports: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Render a production sheet styled around the selected best topology."""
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
    figure = plt.figure(figsize=(17, 24), facecolor="white")
    grid = figure.add_gridspec(30, 12, left=.055, right=.96, bottom=.035, top=.92, hspace=1.12, wspace=.95)
    figure.text(.5, .962, f"{inventory['source']['tree_species']} sampled tree / {topology.replace('_', ' ').title()} production sheet", ha="center", fontsize=18, color=INK, fontweight="bold")
    figure.text(.5, .940, f"DBH {dimensions['dbh_cm']:.1f} cm  |  height {dimensions['total_height_m']:.2f} m  |  crown base {dimensions['crown_base_m']:.2f} m  |  guillotine cutting / delayed column generation", ha="center", fontsize=9.5, color=MUTED)
    figure.text(.5, .922, "Colours: required lumber-board types  |  outlined rectangles: retained intact slabs  |  all dimensions are metric", ha="center", fontsize=8.5, color=MUTED)

    truss_axis = figure.add_subplot(grid[0:5, 0:4])
    schedule_axis = figure.add_subplot(grid[0:5, 4:8])
    stem_axis = figure.add_subplot(grid[0:5, 8:12])
    inventory_axis = figure.add_subplot(grid[5:10, 0:6])
    capacity_axis = figure.add_subplot(grid[5:10, 7:12])
    summary_axis = figure.add_subplot(grid[10:12, 0:12])
    cutting_axis = figure.add_subplot(grid[12:21, 0:12])
    alternatives_title_axis = figure.add_subplot(grid[21:22, 0:12])

    draw_primary_truss(truss_axis, models[topology], primary)
    draw_blank_schedule(schedule_axis, primary)
    draw_log_schematic(stem_axis, inventory)
    draw_inventory_grid(inventory_axis, inventory, primary)
    draw_capacity_comparison(capacity_axis, reports, validation_reports)
    draw_solver_summary(summary_axis, primary, validation_reports.get(topology))
    draw_cutting_layout_grid(cutting_axis, inventory, primary)

    alternatives_title_axis.axis("off")
    alternatives_title_axis.text(
        0, .5, "Alternative topology schedules",
        color=INK, fontsize=13, fontweight="bold", va="center",
    )
    alternatives_title_axis.text(
        .31, .5,
        "Each is independently sized, stock-screened, and optimized against the same tree inventory.",
        color=MUTED, fontsize=8, va="center",
    )
    for index, name in enumerate(sorted(models)):
        row, column = divmod(index, 3)
        topology_axis = figure.add_subplot(
            grid[22 + row * 4:26 + row * 4, column * 4:(column + 1) * 4]
        )
        draw_topology_capacity(
            topology_axis,
            models[name],
            reports.get(name, {}),
            validation_reports.get(name),
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render tree-to-truss production capacity.")
    parser.add_argument("--inventory", type=Path, default=Path("outputs/inventory/current/white_pine_sampled_inventory.json"))
    parser.add_argument("--production-dir", type=Path, default=Path("outputs/models/current/production_capacity"))
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/models/current"))
    parser.add_argument("--selected-stock-validation-dir", type=Path, default=Path("outputs/models/current/selected_stock_validation"))
    parser.add_argument("--output", type=Path, default=Path("outputs/visualizations/production_capacity_summary.png"))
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
    render(inventory, reports, models, args.output, validations)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
