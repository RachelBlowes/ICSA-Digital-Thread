"""Render a tree-to-slab inventory sheet in the TreeMatching graphic style.

Example:
    python visualize_tree_inventory.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle
from matplotlib.colors import ListedColormap


INK = "#000000"
TEAL = "#44AA99"
RUST = "#CC6677"
MUTED = "#000000"
PALE = "#88CCEE"
CREAM = "#FFFFFF"
LOG_COLORS = ("#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499")


def log_color(log_id: str) -> str:
    return LOG_COLORS[(int(log_id.split("_")[1]) - 1) % len(LOG_COLORS)]


def configure_axis(axis: Any) -> None:
    axis.set_facecolor("white")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=8)


def draw_stem(axis: Any, inventory: dict[str, Any]) -> None:
    """Draw the actual tapered logs as deliberately readable 3D line cylinders."""
    logs = inventory["logs"]
    total_height = inventory["usable_sawing_height_m"]
    diameter_scale = 2.8  # Explicit visual exaggeration, matching the reference sheets.
    max_radius = max(log["butt_diameter_cm"] / 200.0 for log in logs) * diameter_scale

    for log in logs:
        color = log_color(log["id"])
        start, end = log["start_height_m"], log["end_height_m"]
        butt_radius = log["butt_diameter_cm"] / 200.0 * diameter_scale
        tip_radius = log["tip_diameter_cm"] / 200.0 * diameter_scale
        # A trapezoid represents the tapered side view; ellipses show the
        # round log ends as in the TreeMatching catalogues.
        axis.add_patch(
            Polygon(
                [(-butt_radius, start), (butt_radius, start), (tip_radius, end), (-tip_radius, end)],
                closed=True,
                fill=False,
                edgecolor=color,
                linewidth=1.3,
            )
        )
        for height, radius in ((start, butt_radius), (end, tip_radius)):
            axis.add_patch(Ellipse((0, height), 2 * radius, 0.08, fill=False, edgecolor=color, linewidth=1.25))

        axis.text(max_radius + 0.10, (start + end) / 2, f"{log['id']}\n{log['length_m']:.3g} m", color=color, fontsize=10, va="center", weight="bold")

    crown_base = inventory["tree"]["sampled_dimensions"]["crown_base_m"]
    axis.axhline(crown_base, color="#AA4499", linewidth=1.1, linestyle=(0, (3, 3)))
    axis.text(-max_radius - 0.08, crown_base, "crown base", color="#AA4499", fontsize=8, ha="right", va="center")
    axis.annotate("usable\nsawing stem", xy=(-max_radius - 0.08, 0), xytext=(-max_radius - 0.08, total_height), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.8}, color=INK, fontsize=9, ha="right", va="center")
    axis.set_xlim(-max_radius - 0.65, max_radius + 0.75)
    axis.set_ylim(-0.25, total_height + 0.35)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def draw_cross_section(axis: Any, log: dict[str, Any], boards: list[dict[str, Any]]) -> None:
    """Draw selected rectangular slab sections at the log's large end."""
    radius = log["butt_diameter_cm"] / 200.0
    small_radius = log["tip_diameter_cm"] / 200.0
    color = log_color(log["id"])
    axis.add_patch(Circle((0, 0), radius, facecolor=CREAM, edgecolor=INK, linewidth=1.2))
    axis.add_patch(Circle((0, 0), small_radius, fill=False, edgecolor=INK, linestyle=(0, (4, 3)), linewidth=1.0))
    for fraction in (0.25, 0.5, 0.75):
        axis.add_patch(Circle((0, 0), radius * fraction, fill=False, edgecolor="#88CCEE", linewidth=0.55))

    # Tip-reaching bands produce full-length horizontal core slabs; outer bands
    # produce one shorter top or bottom slab. Show the pieces that physically
    # exist at the large (butt) end of this log.
    start_height = float(log["start_height_m"])
    butt_boards = [
        board for board in boards
        if float(board["saw_band"]["segment_start_height_m"]) <= start_height + 1e-9
    ]
    for board in butt_boards:
        band = board["saw_band"]
        axis.add_patch(
            Rectangle(
                (-float(board["width_m"]) / 2.0, band["lower_y_m"]),
                board["width_m"],
                band["upper_y_m"] - band["lower_y_m"],
                facecolor=color,
                edgecolor=color,
                alpha=0.23,
                linewidth=0.85,
            )
        )

    axis.annotate("", xy=(-radius, 0), xytext=(radius, 0), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1})
    axis.text(0, radius + 0.075, f"{log['id']}  ·  Ø {log['butt_diameter_cm'] * 10:.0f} → {log['tip_diameter_cm'] * 10:.0f} mm", color=color, fontsize=10, ha="center", weight="bold")
    axis.text(0, -radius - 0.11, f"{len(boards)} slabs · pieces present at large end", color=MUTED, fontsize=8, ha="center")
    axis.set_aspect("equal")
    axis.set_xlim(-radius * 1.25, radius * 1.25)
    axis.set_ylim(-radius * 1.4, radius * 1.4)
    axis.axis("off")


def draw_histogram(axis: Any, boards: list[dict[str, Any]], inventory: dict[str, Any]) -> None:
    """Summarise physical slab count by width and selected length."""
    widths_mm = np.array([board["width_m"] * 1000.0 for board in boards])
    lengths_m = np.array([board["length_m"] for board in boards])
    width_bins = np.arange(0, max(200, np.ceil(widths_mm.max() / 25.0) * 25.0) + 25.0, 25.0)
    length_bins = np.arange(0, max(1.0, np.ceil(lengths_m.max() / 0.5) * 0.5) + 0.5, 0.5)
    counts, x_edges, y_edges = np.histogram2d(widths_mm, lengths_m, bins=(width_bins, length_bins))
    image = axis.pcolormesh(
        x_edges, y_edges, counts.T,
        cmap=ListedColormap(["#FFFFFF", "#88CCEE", "#44AA99", "#117733", "#332288"]),
        edgecolors="#88CCEE", linewidth=0.4,
    )
    for x_index in range(counts.shape[0]):
        for y_index in range(counts.shape[1]):
            count = int(counts[x_index, y_index])
            if count:
                axis.text((x_edges[x_index] + x_edges[x_index + 1]) / 2, (y_edges[y_index] + y_edges[y_index + 1]) / 2, str(count), ha="center", va="center", fontsize=9, color="white" if count > counts.max() * 0.55 else INK)
    configure_axis(axis)
    axis.set_xlabel("Rectangular slab width [mm] / 25 mm bins", color=INK, fontsize=9)
    axis.set_ylabel("Selected slab length [m] / 0.5 m bins", color=INK, fontsize=9)
    axis.set_title("03   WIDTH × LENGTH INVENTORY", color=INK, fontsize=14, weight="bold", loc="left", pad=16)
    colorbar = axis.figure.colorbar(image, ax=axis, shrink=0.88, pad=0.02)
    colorbar.set_label("slab count", color=INK, fontsize=8)
    colorbar.ax.tick_params(labelsize=8, colors=MUTED)


def draw_board_catalogue(axis: Any, boards: list[dict[str, Any]]) -> None:
    """Draw every physical slab as a small pseudo-3D line drawing."""
    axis.axis("off")
    axis.set_title("04   PHYSICAL SLAB INVENTORY / LINE DRAWINGS", color=INK, fontsize=14, weight="bold", loc="left", pad=14)
    ordered = sorted(boards, key=lambda board: (board["source_log_id"], -board["length_m"], board["id"]))
    columns = 2
    rows = int(np.ceil(len(ordered) / columns))
    axis.set_xlim(0, columns)
    axis.set_ylim(rows, 0)

    for index, board in enumerate(ordered):
        row, column = divmod(index, columns)
        x, y = column + 0.08, row + 0.52
        color = log_color(board["source_log_id"])
        visual_length = 0.56 + 0.29 * board["length_m"] / max(item["length_m"] for item in ordered)
        visual_width = 0.035 + 0.065 * board["width_m"] / max(item["width_m"] for item in ordered)
        polygon = np.array([[x, y], [x + visual_length, y - 0.09], [x + visual_length + 0.025, y - 0.09 + visual_width], [x + 0.025, y + visual_width]])
        axis.add_patch(Polygon(polygon, fill=False, edgecolor=color, linewidth=1.1))
        axis.add_patch(Polygon(polygon + np.array([[0, 0.025]]), fill=False, edgecolor=color, linewidth=0.75))
        axis.text(x, y + 0.17, f"{board['source_log_id']} · {board['id'].split('_')[-1]}\n{board['length_m']:.2f} m × {board['width_m'] * 1000:.0f} mm", fontsize=7.5, color=INK, va="top")


def render(inventory: dict[str, Any], output: Path) -> None:
    if not inventory.get("boards"):
        raise ValueError("Inventory has no retained slabs to render")

    figure = plt.figure(figsize=(18, 12), facecolor="white")
    figure.text(0.045, 0.955, f"{inventory['source']['tree_species'].upper()}  /  TAPERED STEM TO SLAB CATALOGUE", fontsize=25, weight="bold", color=INK)
    milling = inventory["milling"]
    figure.text(0.045, 0.925, f"Sampled taper model  ·  {milling['log_length_m']:g} m maximum logs  ·  {milling['board_thickness_mm']:g} mm through-sawn thickness  ·  kerf = {milling['kerf_mm']:g} mm  ·  usable stem ends at crown base", fontsize=11, color=MUTED)
    figure.text(0.045, 0.875, "01   LOG THE STEM", fontsize=14, weight="bold", color=INK)
    figure.text(0.395, 0.875, "02   LOG CROSS-SECTIONS", fontsize=14, weight="bold", color=INK)
    figure.add_artist(plt.Line2D([0.36, 0.36], [0.18, 0.89], color=PALE, linewidth=1.5))
    figure.add_artist(plt.Line2D([0.70, 0.70], [0.18, 0.89], color=PALE, linewidth=1.5))

    stem_axis = figure.add_axes([0.07, 0.25, 0.22, 0.56])
    draw_stem(stem_axis, inventory)

    logs_by_id = {log["id"]: log for log in inventory["logs"]}
    boards_by_log = {
        log_id: [board for board in inventory["boards"] if board["source_log_id"] == log_id]
        for log_id in logs_by_id
    }
    log_count = len(inventory["logs"])
    cross_width = 0.29 / max(log_count, 1)
    for index, log in enumerate(inventory["logs"]):
        cross_axis = figure.add_axes([0.39 + index * cross_width, 0.53, cross_width - 0.015, 0.27])
        draw_cross_section(cross_axis, log, boards_by_log[log["id"]])

    histogram_axis = figure.add_axes([0.40, 0.23, 0.27, 0.20])
    draw_histogram(histogram_axis, inventory["boards"], inventory)

    catalogue_axis = figure.add_axes([0.73, 0.25, 0.23, 0.57])
    draw_board_catalogue(catalogue_axis, inventory["boards"])

    dimensions = inventory["tree"]["sampled_dimensions"]
    summary = inventory["summary"]
    notes = [
        "READING THE STUDY",
        f"Sampled tree: DBH {dimensions['dbh_cm']:.1f} cm; total height {dimensions['total_height_m']:.2f} m; crown base {dimensions['crown_base_m']:.2f} m. Usable sawing stem: {inventory['usable_sawing_height_m']:.2f} m.",
        f"{summary['boards']} physical slabs from {summary['logs']} logs; retained rectangular-stock volume = {summary['board_volume_m3']:.3f} m³. Cross-sections show selected rectangles; dashed circles show each log's small end.",
        "Stem width is exaggerated and small vertical gaps separate logs for readability. Every retained slab is a constant-width, constant-thickness rectangle, located along its source log by its stored start and end heights.",
        "Curved wane, end trimming, bark allowance, defects, and residual-piece recovery are outside this inventory model. Dimensions are suitable for the next assignment stage, not fabrication instructions.",
    ]
    figure.text(0.045, 0.145, notes[0], fontsize=11, color=INK, weight="bold")
    for index, note in enumerate(notes[1:]):
        figure.text(0.045, 0.118 - index * 0.023, note, fontsize=9.3, color=MUTED)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a tree slab inventory.")
    parser.add_argument("--input", type=Path, default=Path("outputs/inventory/current/white_pine_sampled_inventory.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/inventory/current/white_pine_sampled_inventory.svg"))
    args = parser.parse_args()
    render(json.loads(args.input.read_text(encoding="utf-8")), args.output)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
