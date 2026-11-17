"""Render a print-ready sheet for a one-truss cutting assignment.

Example:
    python -m workflow.visualize_cutting_assignment \
        --assignment outputs/fink_red_maple_print/fink_single_truss_cutting.json \
        --inventory outputs/fink_red_maple_print/inventory.json \
        --output outputs/fink_red_maple_print/fink_single_truss_cutting_sheet.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


COLORS = ("#88CCEE", "#44AA99", "#DDCC77", "#CC6677", "#AA4499", "#999933")
INK = "#1A1A1A"
MUTED = "#555555"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _member_schedule(assignment: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(assignment["blanks"], key=lambda item: item["member_id"])


def render(
    assignment: dict[str, Any], inventory: dict[str, Any], output: Path
) -> None:
    """Write an A4-landscape cutting sheet with every selected source slab."""
    patterns = assignment.get("selected_patterns", [])
    if not patterns:
        raise ValueError("The cutting assignment has no selected patterns to render.")

    boards = {board["id"]: board for board in inventory["boards"]}
    schedule = _member_schedule(assignment)
    color_by_member = {
        item["member_id"]: COLORS[index % len(COLORS)]
        for index, item in enumerate(schedule)
    }
    figure = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    grid = figure.add_gridspec(
        3, len(patterns), height_ratios=(0.55, 3.1, 1.45), hspace=0.38, wspace=0.24
    )

    title = figure.add_subplot(grid[0, :])
    title.axis("off")
    summary = assignment["summary"]
    title.text(
        0.0, 0.76, f"{assignment['topology'].upper()} TRUSS — CUTTING PLAN",
        fontsize=17, fontweight="bold", color=INK, va="center",
    )
    title.text(
        0.0, 0.19,
        f"One Red maple truss  |  {summary['members']} members  |  "
        f"{summary['opened_boards']} slabs opened  |  "
        f"{summary['unused_opened_area_m2']:.3f} m² unused slab area",
        fontsize=8.8, color=MUTED, va="center",
    )
    title.text(
        1.0, 0.76, "All dimensions in mm", fontsize=8.8,
        color=MUTED, ha="right", va="center",
    )
    title.text(
        1.0, 0.19,
        f"Saw kerf: {assignment['assumptions']['cut_kerf_m'] * 1000:.3f} mm",
        fontsize=8.8, color=MUTED, ha="right", va="center",
    )

    for index, pattern in enumerate(patterns):
        axis = figure.add_subplot(grid[1, index])
        board = boards[pattern["board_id"]]
        length = float(board["length_m"])
        depth = float(board["width_m"])
        axis.add_patch(Rectangle((0, 0), length, depth, facecolor="#FFFFFF", edgecolor=INK, linewidth=1.2))
        for piece in pattern["layout"]:
            x, y = float(piece["x_m"]), float(piece["y_m"])
            piece_length, piece_depth = float(piece["length_m"]), float(piece["depth_m"])
            member = piece["member_id"]
            axis.add_patch(Rectangle(
                (x, y), piece_length, piece_depth,
                facecolor=color_by_member[member], edgecolor="white", linewidth=0.8,
            ))
            angle = 0 if piece_length / piece_depth < 6 else 0
            axis.text(
                x + piece_length / 2, y + piece_depth / 2,
                f"{member}\n{piece_length * 1000:.0f} × {piece_depth * 1000:.0f}",
                fontsize=6.1, ha="center", va="center", color=INK, rotation=angle,
            )
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(-0.05 * length, 1.05 * length)
        axis.set_ylim(-0.10 * depth, 1.16 * depth)
        axis.axis("off")
        axis.set_title(
            f"Slab {index + 1}: {pattern['board_id'].replace('red_maple_sampled_', '')}\n"
            f"{length * 1000:.0f} × {depth * 1000:.0f} mm",
            loc="left", fontsize=8.1, color=INK, fontweight="bold", pad=5,
        )

    schedule_axis = figure.add_subplot(grid[2, :])
    schedule_axis.axis("off")
    schedule_axis.set_title("Member cutting schedule", loc="left", fontsize=10, color=INK, fontweight="bold", pad=3)
    columns = 3
    rows = (len(schedule) + columns - 1) // columns
    for index, item in enumerate(schedule):
        column, row = divmod(index, rows)
        x = column / columns + 0.01
        y = 0.88 - row * (0.80 / max(rows, 1))
        schedule_axis.add_patch(Rectangle((x, y - 0.045), 0.018, 0.065,
                                          transform=schedule_axis.transAxes,
                                          facecolor=color_by_member[item["member_id"]], edgecolor="none"))
        schedule_axis.text(
            x + 0.025, y,
            f"{item['member_id']}: {float(item['length_m']) * 1000:.0f} × "
            f"{float(item['depth_m']) * 1000:.0f} × 38 mm",
            transform=schedule_axis.transAxes, fontsize=7.7, color=INK, va="center",
        )
    schedule_axis.text(
        0.0, -0.08,
        "Layout is a valid fixed-orientation, shelf/guillotine pattern; grain follows member length. "
        "Verify fabrication tolerances and final code-design requirements before cutting.",
        transform=schedule_axis.transAxes, fontsize=7.0, color=MUTED, va="top",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignment", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(_load(args.assignment), _load(args.inventory), args.output)
    print(f"Wrote cutting sheet: {args.output.resolve()}")


if __name__ == "__main__":
    main()
