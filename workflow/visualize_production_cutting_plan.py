"""Render a multipage print plan from a production-capacity result.

The plan contains every slab opened by the selected repeated-truss solution.
Each rectangle is labelled by lumber-board type because pieces are pooled across
identical trusses during the cutting-stock optimization.
"""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle


COLORS = ("#88CCEE", "#44AA99", "#DDCC77", "#CC6677", "#AA4499", "#999933")
INK = "#1A1A1A"
MUTED = "#555555"
PANELS_PER_PAGE = 4


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _draw_page(
    report: dict[str, Any],
    boards: dict[str, dict[str, Any]],
    patterns: list[dict[str, Any]],
    page: int,
    page_count: int,
) -> plt.Figure:
    """Draw one landscape A4 page containing up to four slab layouts."""
    trusses = int(report["summary"]["proved_feasible_truss_count"])
    blank_types = report["blank_types"]
    blank_by_id = {blank["type_id"]: blank for blank in blank_types}
    colors = {
        blank["type_id"]: COLORS[index % len(COLORS)]
        for index, blank in enumerate(blank_types)
    }
    figure = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    grid = figure.add_gridspec(3, 2, height_ratios=(0.42, 3.3, 0.88), hspace=0.40, wspace=0.20)

    header = figure.add_subplot(grid[0, :])
    header.axis("off")
    header.text(0, 0.72, f"FINK TRUSS — FULL RED MAPLE CUTTING PLAN ({trusses} TRUSSES)",
                fontsize=15.5, fontweight="bold", color=INK, va="center")
    header.text(0, 0.16,
                f"Selected guillotine layouts: {len(report['best_solution']['selected_patterns'])} slabs; "
                f"{report['assumptions']['cut_kerf_m'] * 1000:.3f} mm kerf padding; page {page} of {page_count}",
                fontsize=8.4, color=MUTED, va="center")
    header.text(1, 0.72, "All dimensions in mm", fontsize=8.4, color=MUTED, ha="right", va="center")

    for local_index, pattern in enumerate(patterns):
        axis = figure.add_subplot(grid[1 + local_index // 2, local_index % 2])
        board = boards[pattern["board_id"]]
        length, depth = float(board["length_m"]), float(board["width_m"])
        axis.add_patch(Rectangle((0, 0), length, depth, facecolor="white", edgecolor=INK, linewidth=1.15))
        for piece in pattern["layout"]:
            type_id = piece["type_id"]
            x, y = float(piece["x_m"]), float(piece["y_m"])
            piece_length, piece_depth = float(piece["length_m"]), float(piece["depth_m"])
            axis.add_patch(Rectangle((x, y), piece_length, piece_depth,
                                     facecolor=colors[type_id], edgecolor="white", linewidth=0.75))
            axis.text(x + piece_length / 2, y + piece_depth / 2,
                      f"{type_id}\n{piece_length * 1000:.0f} × {piece_depth * 1000:.0f}",
                      fontsize=6.1, color=INK, ha="center", va="center")
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(-.04 * length, 1.04 * length)
        axis.set_ylim(-.11 * depth, 1.15 * depth)
        axis.axis("off")
        axis.set_title(
            f"{pattern['board_id'].replace('red_maple_sampled_', '')}   "
            f"{length * 1000:.0f} × {depth * 1000:.0f} mm",
            loc="left", fontsize=8.0, color=INK, fontweight="bold", pad=4,
        )

    schedule = figure.add_subplot(grid[2, :])
    schedule.axis("off")
    schedule.set_title("Lumber-board type schedule", loc="left", fontsize=9.2, color=INK, fontweight="bold", pad=1)
    columns = 3
    rows = ceil(len(blank_types) / columns)
    for index, blank in enumerate(blank_types):
        column, row = divmod(index, rows)
        x = column / columns + .01
        y = .79 - row * (.67 / max(rows, 1))
        type_id = blank["type_id"]
        schedule.add_patch(Rectangle((x, y - .045), .018, .065, transform=schedule.transAxes,
                                     facecolor=colors[type_id], edgecolor="none"))
        schedule.text(x + .025, y,
                      f"{type_id}: {float(blank['length_m']) * 1000:.0f} × {float(blank['depth_m']) * 1000:.0f} × "
                      f"{float(blank['thickness_m']) * 1000:.0f} mm; "
                      f"{int(blank['quantity_per_truss'])} / truss, {int(blank['quantity_per_truss']) * trusses} total",
                      transform=schedule.transAxes, fontsize=7.25, color=INK, va="center")
    schedule.text(0, -.06,
                  "Pieces are pooled by lumber-board type across the repeated-truss batch; assign them to individual trusses during assembly. "
                  "Verify fabrication tolerances and final code-design requirements before cutting.",
                  transform=schedule.transAxes, fontsize=6.7, color=MUTED, va="top")
    return figure


def render(report: dict[str, Any], inventory: dict[str, Any], output: Path) -> None:
    """Write a complete PDF cutting plan for the selected production batch."""
    patterns = report.get("best_solution", {}).get("selected_patterns", [])
    if not patterns:
        raise ValueError("The production report has no selected cutting patterns.")
    boards = {board["id"]: board for board in inventory["boards"]}
    page_count = ceil(len(patterns) / PANELS_PER_PAGE)
    output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output) as pdf:
        for page in range(page_count):
            selected = patterns[page * PANELS_PER_PAGE:(page + 1) * PANELS_PER_PAGE]
            figure = _draw_page(report, boards, selected, page + 1, page_count)
            pdf.savefig(figure, dpi=300, facecolor="white", bbox_inches="tight")
            plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(_load(args.production), _load(args.inventory), args.output)
    print(f"Wrote production cutting plan: {args.output.resolve()}")


if __name__ == "__main__":
    main()
