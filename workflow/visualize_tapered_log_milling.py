"""Visualize longitudinal taper segmentation for one freshly milled log.

Example::

    python -m workflow.visualize_tapered_log_milling --species "Red maple" --seed 78 --log-index 1
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from .tree_inventory import make_tree_board_inventory
from .tree_taper import SPECIES, sample_tree_geometry


DEFAULT_OUTPUT = Path("outputs/visualizations/tapered_log_milling_method.svg")
INK = "#000000"
TEAL = "#44AA99"
ROSE = "#CC6677"
SAND = "#DDCC77"
CREAM = "#FFFFFF"
MUTED = "#000000"
GRID = "#88CCEE"


def _log_boards(inventory: dict[str, Any], log: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(
        [
            board for board in inventory["boards"]
            if board["source_log_id"] == log["id"]
        ],
        key=lambda board: (
            float(board["saw_band"]["center_y_m"]),
            float(board["saw_band"]["segment_start_height_m"]),
        ),
    )


def _radius_at_height(inventory: dict[str, Any], height_m: float) -> float:
    """Interpolate the bark-reduced radius from the stored taper stations."""
    stations = sorted(inventory["tree"]["stem_stations"], key=lambda item: item["height_m"])
    factor = float(inventory["milling"]["outside_bark_diameter_factor"])
    if height_m <= stations[0]["height_m"]:
        return factor * float(stations[0]["radius_m"])
    for lower, upper in zip(stations, stations[1:]):
        if lower["height_m"] <= height_m <= upper["height_m"]:
            fraction = (height_m - lower["height_m"]) / max(upper["height_m"] - lower["height_m"], 1e-12)
            return factor * (
                float(lower["radius_m"]) + fraction * (float(upper["radius_m"]) - float(lower["radius_m"]))
            )
    return factor * float(stations[-1]["radius_m"])


def _draw_cross_section(
    axis: plt.Axes,
    log: dict[str, Any],
    boards: list[dict[str, Any]],
    *,
    end: str,
    shared_radius: float,
) -> None:
    radius = float(log["butt_diameter_cm"] if end == "butt" else log["tip_diameter_cm"]) / 200.0
    axis.add_patch(Circle((0, 0), radius, facecolor=CREAM, edgecolor=INK, linewidth=1.15))
    # At the butt, show all horizontal slabs that begin there. At the tip,
    # only the full-length core slabs remain.
    present: list[dict[str, Any]] = []
    for board in boards:
        segment_start = float(board["saw_band"]["segment_start_height_m"])
        segment_end = float(board["saw_band"]["segment_end_height_m"])
        if end == "butt" and segment_start > float(log["start_height_m"]) + 1e-9:
            continue
        if end == "tip" and segment_end < float(log["end_height_m"]) - 1e-9:
            continue
        present.append(board)
    for board in present:
        band = board["saw_band"]
        role = str(band.get("milling_role", "outer_taper_slab"))
        width = float(board["width_m"])
        axis.add_patch(Rectangle(
            (-width / 2.0, float(band["lower_y_m"])), width,
            float(band["upper_y_m"]) - float(band["lower_y_m"]),
            facecolor=TEAL if role == "full_length_core" else SAND,
            edgecolor=TEAL if role == "full_length_core" else SAND,
            alpha=.30, linewidth=.7,
        ))
    axis.set_aspect("equal")
    # Use the butt-end extent in both insets. The green full-length core slabs
    # therefore occupy the same physical positions and dimensions at each end.
    axis.set_xlim(-shared_radius * 1.2, shared_radius * 1.2)
    axis.set_ylim(-shared_radius * 1.2, shared_radius * 1.2)
    axis.axis("off")
    axis.set_title(f"{end.title()} cross-section\nØ {2 * radius * 1000:.0f} mm", color=INK, fontsize=8.5, fontweight="bold", pad=3)


def render(*, species: str, seed: int, log_index: int, output: Path) -> None:
    """Render a stem-side milling schematic for one log."""
    tree = sample_tree_geometry(species, seed=seed, stations=101)
    inventory = make_tree_board_inventory(tree, species_name=species, scenario="milling_diagram")
    if not 1 <= log_index <= len(inventory["logs"]):
        raise ValueError(f"log-index must be between 1 and {len(inventory['logs'])}")
    log = inventory["logs"][log_index - 1]
    boards = _log_boards(inventory, log)
    start = float(log["start_height_m"])
    end = float(log["end_height_m"])
    length = float(log["length_m"])
    minimum_length = float(inventory["milling"]["minimum_retained_longitudinal_segment_m"])
    full_length_count = sum(bool(board["saw_band"]["uses_full_log_length"]) for board in boards)

    figure = plt.figure(figsize=(15, 8.5), facecolor="white")
    grid = figure.add_gridspec(12, 18, left=.055, right=.965, bottom=.08, top=.86, hspace=.72, wspace=.8)
    figure.suptitle("HORIZONTAL SLAB RETENTION THROUGH TAPER", color=INK, fontsize=18, fontweight="bold", y=.945)
    figure.text(
        .5, .910,
        f"{species} · seed {seed} · {log['id']} ({length:.2f} m). Taper and crosscuts use the 0.90D bark-reduced usable-wood profile.",
        ha="center", color=MUTED, fontsize=9.4,
    )

    plan_axis = figure.add_subplot(grid[0:8, 0:12])
    plan_axis.set_title("Side elevation: saw bands and retained rectangular slab segments", loc="left", color=INK, fontsize=11, fontweight="bold")
    sample_heights = [start + length * index / 120 for index in range(121)]
    radii = [_radius_at_height(inventory, height) for height in sample_heights]
    local_x = [height - start for height in sample_heights]
    plan_axis.fill_between(local_x, [-radius for radius in radii], radii, color=CREAM, edgecolor=INK, linewidth=1.1, zorder=1)

    for board in boards:
        band = board["saw_band"]
        x0 = float(band["segment_start_height_m"]) - start
        x1 = float(band["segment_end_height_m"]) - start
        role = str(band.get("milling_role", "outer_taper_slab"))
        lower = float(band["lower_y_m"])
        thickness = float(band["upper_y_m"]) - lower
        y0, height = lower, thickness
        color = TEAL if role == "full_length_core" else SAND
        plan_axis.add_patch(Rectangle(
            (x0, y0), x1 - x0, height,
            facecolor=color, edgecolor="white", linewidth=.22, alpha=.82, zorder=2,
        ))

    cut_positions = sorted({
        round(float(board["saw_band"]["segment_end_height_m"]) - start, 8)
        for board in boards
        if float(board["saw_band"]["segment_end_height_m"]) < end - 1e-9
    })
    for position in cut_positions:
        plan_axis.axvline(position, color=ROSE, linewidth=.55, linestyle=(0, (2, 2)), alpha=.70, zorder=3)
    plan_axis.axvline(0, color=INK, linewidth=1.05)
    plan_axis.axvline(length, color=INK, linewidth=1.05)
    plan_axis.text(length * .01, max(radii) * 1.10, "butt cut", color=INK, fontsize=7.6, ha="left")
    plan_axis.text(length * .99, max(radii) * 1.10, "tip cut", color=INK, fontsize=7.6, ha="right")
    plan_axis.set_xlim(-.05 * length, 1.05 * length)
    plan_axis.set_ylim(-max(radii) * 1.28, max(radii) * 1.35)
    plan_axis.set_xlabel("distance along log (m)", color=INK, fontsize=8.5)
    plan_axis.set_ylabel("saw-band position (m)", color=INK, fontsize=8.5)
    plan_axis.grid(axis="x", color=GRID, linewidth=.55)
    plan_axis.set_axisbelow(True)
    for spine in ("top", "right"):
        plan_axis.spines[spine].set_visible(False)

    butt_axis = figure.add_subplot(grid[0:4, 13:15])
    tip_axis = figure.add_subplot(grid[0:4, 16:18])
    shared_radius = float(log["butt_diameter_cm"]) / 200.0
    _draw_cross_section(butt_axis, log, boards, end="butt", shared_radius=shared_radius)
    _draw_cross_section(tip_axis, log, boards, end="tip", shared_radius=shared_radius)

    explanation_axis = figure.add_subplot(grid[5:8, 13:18])
    explanation_axis.axis("off")
    explanation_axis.set_title("Read the diagram", loc="left", color=INK, fontsize=10.5, fontweight="bold")
    explanation_axis.add_patch(Rectangle((.02, .73), .05, .10, transform=explanation_axis.transAxes, facecolor=SAND, edgecolor="none"))
    explanation_axis.text(.10, .78, "taper-limited top or bottom slab", transform=explanation_axis.transAxes, color=MUTED, fontsize=8.2, va="center")
    explanation_axis.add_patch(Rectangle((.02, .53), .05, .10, transform=explanation_axis.transAxes, facecolor=TEAL, edgecolor="none"))
    explanation_axis.text(.10, .58, "full-length central core slab", transform=explanation_axis.transAxes, color=MUTED, fontsize=8.2, va="center")
    explanation_axis.text(.02, .30, "Rose dashed lines mark the full-thickness endpoint of a shorter outer horizontal slab. There are no left/right side flitches.", transform=explanation_axis.transAxes, color=MUTED, fontsize=8.1, va="top", wrap=True)
    explanation_axis.text(.02, .05, f"One rectangular slab per saw band\nMinimum retained length: {minimum_length:.2f} m", transform=explanation_axis.transAxes, color=INK, fontsize=8.1, va="bottom", fontweight="bold")

    summary_axis = figure.add_subplot(grid[9:12, 0:18])
    summary_axis.axis("off")
    summary_axis.text(.01, .74, f"{len(boards)} rectangular slabs from {len({board['saw_band']['id'] for board in boards})} radial saw bands", transform=summary_axis.transAxes, color=INK, fontsize=12, fontweight="bold")
    summary_axis.text(.01, .48, f"{len(cut_positions)} displayed taper endpoints; {full_length_count} full-log core slabs; {len(boards) - full_length_count} taper-limited top/bottom slabs", transform=summary_axis.transAxes, color=MUTED, fontsize=9)
    summary_axis.text(.01, .22, "The physical inventory receives the coloured rectangles as individual stock slabs; offcuts below the minimum retained length are excluded. This figure is diagnostic only and does not alter cutting optimization.", transform=summary_axis.transAxes, color=MUTED, fontsize=8.7)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="svg", facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=sorted(SPECIES), default="Red maple")
    parser.add_argument("--seed", type=int, default=78)
    parser.add_argument("--log-index", type=int, default=1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(species=args.species, seed=args.seed, log_index=args.log_index, output=args.output)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
