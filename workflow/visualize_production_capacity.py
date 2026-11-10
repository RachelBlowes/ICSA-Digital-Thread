"""Render a tree-to-truss production-capacity dashboard.

Example:
    python visualize_production_capacity.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle


INK = "#253c40"
TEAL = "#247d83"
RUST = "#ba6b34"
MUTED = "#65777a"
PALE = "#dce9ec"
CREAM = "#f3ece1"
TYPE_COLORS = ("#247d83", "#ba6b34", "#6e9f6b", "#7f6aa2", "#5e9fb4", "#c47b9b", "#b7a437")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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
    axis.axhline(crown, color="#cc79a7", linestyle=(0, (3, 3)), linewidth=1)
    axis.text(-max_radius - 0.05, crown, "crown base", color="#cc79a7", fontsize=7, ha="right", va="center")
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
            color = "#cbd5e1"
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
            color="#b91c1c",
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
    section_items = [
        f"{blank_type['type_id']} {blank_type['depth_m'] * 1000:.0f}×{blank_type['thickness_m'] * 1000:.0f}"
        for blank_type in blank_types
    ]
    for line_index in range(0, len(section_items), 4):
        axis.text(
            0.02,
            0.91 - 0.075 * (line_index // 4),
            "   ".join(section_items[line_index:line_index + 4]),
            transform=axis.transAxes,
            color=MUTED,
            fontsize=5.3,
            va="top",
        )


def render(
    inventory: dict[str, Any],
    reports: dict[str, dict[str, Any]],
    models: dict[str, dict[str, Any]],
    output: Path,
    validation_reports: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Render the complete production-capacity dashboard."""
    figure = plt.figure(figsize=(18, 13), facecolor="white")
    dimensions = inventory["tree"]["sampled_dimensions"]
    figure.text(0.04, 0.965, "TREE → BOARD INVENTORY → TRUSS PRODUCTION CAPACITY", fontsize=22, fontweight="bold", color=INK)
    figure.text(0.04, 0.938, f"{inventory['source']['tree_species']} sample  ·  DBH {dimensions['dbh_cm']:.1f} cm  ·  height {dimensions['total_height_m']:.2f} m  ·  crown base {dimensions['crown_base_m']:.2f} m  ·  {inventory['summary']['boards']} physical boards", fontsize=10.5, color=MUTED)

    stem_axis = figure.add_axes([0.05, 0.59, 0.18, 0.28])
    inventory_axis = figure.add_axes([0.29, 0.62, 0.26, 0.22])
    cutting_axis = figure.add_axes([0.62, 0.60, 0.32, 0.27])
    draw_stem(stem_axis, inventory)
    draw_milled_inventory(inventory_axis, inventory)
    draw_cutting_plan(cutting_axis, inventory, reports)

    figure.text(0.04, 0.535, "04  TOPOLOGY PRODUCTION COMPARISON", fontsize=13, fontweight="bold", color=INK)
    figure.text(0.04, 0.512, "Each topology is optimized independently with delayed column generation. A nonzero saw kerf is conservatively padded, so results are labelled as feasible lower bounds unless the report explicitly certifies a zero-kerf maximum.", fontsize=9, color=MUTED)

    names = sorted(models)
    for index, topology_name in enumerate(names):
        row, column = divmod(index, 3)
        axis = figure.add_axes([0.06 + column * 0.31, 0.29 - row * 0.22, 0.23, 0.14])
        draw_topology_capacity(axis, models[topology_name], reports.get(topology_name, {}), (validation_reports or {}).get(topology_name))

    figure.text(0.04, 0.055, "READING THE STUDY", fontsize=10, fontweight="bold", color=INK)
    figure.text(0.04, 0.033, "Board rectangles are to shared length/depth scale. Coloured rectangles are member blanks from the selected best production plan; white space is retained board remainder. Red structural labels mean the second, selected-stock Karamba analysis failed deflection or member-capacity checks.", fontsize=8.4, color=MUTED, wrap=True)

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
