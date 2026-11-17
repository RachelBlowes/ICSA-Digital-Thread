"""Render a compact Red maple tree-to-truss production reference sheet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

from .topologies import DEFAULT_TOPOLOGIES
from .tree_taper import SPECIES, tree_geometry_from_dimensions
from .visualize_production_capacity import _display_member_order, _mitered_member_profile


INK = "#000000"
MUTED = "#333333"
TEAL = "#44AA99"
SAND = "#DDCC77"
ROSE = "#CC6677"
MIN_GREEN = "#117733"
SAMPLE_BLUE = "#88CCEE"
TYPE_COLORS = ("#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677")
WIDTH_CM = 11.7
HEIGHT_CM = 19.1
FONT = "Arial"
MIN_MEMBER_LINEWIDTH_PT = .65
MEMBER_LINEWIDTH_PER_M_PT = 10.0


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _profile(axis: Any, model: dict[str, Any], report: dict[str, Any], blank_by_member: dict[str, dict[str, Any]], *, color: str = INK) -> None:
    """Draw selected sections as black, depth-proportional member lines."""
    nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
    members = model["members"]
    for member in _display_member_order(members):
        blank = blank_by_member.get(member["id"])
        start, end = nodes[member["start_node"]], nodes[member["end_node"]]
        depth = float(blank["depth_m"]) if blank else 0.0
        axis.plot(
            (start[0], end[0]), (start[2], end[2]), color=color,
            linewidth=max(MIN_MEMBER_LINEWIDTH_PT, depth * MEMBER_LINEWIDTH_PER_M_PT),
            solid_capstyle="butt",
        )
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")


def _blank_map(report: dict[str, Any], compatibility: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Expand production demand types back to the physical topology members."""
    members_by_demand = {
        demand["demand_type_id"]: demand["member_ids"]
        for demand in compatibility["demand_types"]
    }
    return {
        member_id: blank
        for blank in report["blank_types"]
        for demand_id in blank.get("demand_type_ids", [])
        for member_id in members_by_demand.get(demand_id, [])
    }


def _tree_from_percentile(species: str, percentile: float) -> dict[str, object]:
    parameters = SPECIES[species]
    return tree_geometry_from_dimensions(
        species,
        dimensions={
            "dbh_cm": parameters.min_dbh_cm + percentile * (parameters.max_dbh_cm - parameters.min_dbh_cm),
            "total_height_m": parameters.min_height_m + percentile * (parameters.max_height_m - parameters.min_height_m),
            "crown_base_m": parameters.min_crown_base_m + percentile * (parameters.max_crown_base_m - parameters.min_crown_base_m),
        },
        stations=101,
    )


def _draw_tree(axis: Any, tree: dict[str, object], *, label: str, color: str, maximum_height: float) -> None:
    stations = tree["stem_stations"]
    dimensions = tree["sampled_dimensions"]
    heights = [float(station["height_m"]) for station in stations]
    radii = [float(station["radius_m"]) for station in stations]
    crown_base = float(dimensions["crown_base_m"])
    axis.fill_betweenx(heights, [-radius for radius in radii], radii, color=color, alpha=.58,
                       edgecolor=color, linewidth=.7)
    axis.axhline(crown_base, color=ROSE, linewidth=.7)
    axis.text(0, maximum_height + .45, label, ha="center", va="bottom", fontsize=5.7, color=INK, fontweight="bold")
    axis.text(0, -.65, f"H {float(dimensions['total_height_m']):.1f} m\nDBH {float(dimensions['dbh_cm']):.1f} cm",
              ha="center", va="top", fontsize=4.6, color=MUTED)
    axis.set_xlim(-.43, .43)
    axis.set_ylim(-.95, maximum_height + .75)
    axis.set_aspect("equal")
    axis.axis("off")


def _stats(axis: Any, *, capacity: int, members: int, mass_kg: float, limits: dict[str, float]) -> None:
    """Draw compact independently normalised capacity/member/mass bars."""
    axis.axis("off")
    data = (("C", capacity, limits["capacity"], TEAL), ("E", members, limits["members"], SAND), ("M", mass_kg, limits["mass"], ROSE))
    for row, (label, value, maximum, color) in enumerate(data):
        y = .79 - row * .30
        axis.add_patch(Rectangle((.18, y), .72, .12, transform=axis.transAxes, facecolor="#E8E8E8", edgecolor="none"))
        axis.add_patch(Rectangle((.18, y), .72 * value / maximum, .12, transform=axis.transAxes, facecolor=color, edgecolor="none"))
        suffix = "" if label != "M" else " kg"
        axis.text(.02, y + .06, label, transform=axis.transAxes, va="center", fontsize=5.4, color=INK, fontweight="bold")
        axis.text(.94, y + .06, f"{value:.0f}{suffix}", transform=axis.transAxes, va="center", ha="right", fontsize=5.4, color=INK)


def _draw_pattern(axis: Any, inventory: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """Draw the densest selected Fan layout as an identifiable cut pattern."""
    boards = {board["id"]: board for board in inventory["boards"]}
    pattern = max(report["best_solution"]["selected_patterns"], key=lambda item: len(item["layout"]))
    board = boards[pattern["board_id"]]
    vertical_scale = 5.0
    colors = {blank["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)] for index, blank in enumerate(report["blank_types"])}
    axis.add_patch(Rectangle((0, 0), float(board["length_m"]), float(board["width_m"]) * vertical_scale,
                             facecolor="white", edgecolor=INK, linewidth=.8))
    for piece in pattern["layout"]:
        type_id = piece["type_id"]
        x, y = float(piece["x_m"]), float(piece["y_m"]) * vertical_scale
        length, depth = float(piece["length_m"]), float(piece["depth_m"])
        display_depth = depth * vertical_scale
        axis.add_patch(Rectangle((x, y), length, display_depth, facecolor=colors[type_id], edgecolor="white", linewidth=.25))
        if length > 1.15 and display_depth > .10:
            axis.text(x + length / 2, y + display_depth / 2, type_id, ha="center", va="center", fontsize=4.4, color="white", fontweight="bold")
    axis.set_xlim(-.06, float(board["length_m"]) + .06)
    axis.set_ylim(-.06, float(board["width_m"]) * vertical_scale + .12)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title("Representative Fan slab pattern", loc="left", fontsize=5.8, color=INK, fontweight="bold", pad=2)
    axis.text(0, -.18, f"{board['id'].replace('red_maple_sampled_', '')}  |  colours = board type  |  5× depth display scale", transform=axis.transAxes, fontsize=4.2, color=MUTED, va="top")
    return board


def _draw_full_cutting_plan(axis: Any, inventory: dict[str, Any], report: dict[str, Any]) -> None:
    """Draw every selected Fan slab pattern in a compact, readable sheet grid."""
    boards = {board["id"]: board for board in inventory["boards"]}
    patterns = list(report["best_solution"]["selected_patterns"])
    colors = {blank["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)] for index, blank in enumerate(report["blank_types"])}
    max_length = max(float(boards[pattern["board_id"]]["length_m"]) for pattern in patterns)
    max_depth = max(float(boards[pattern["board_id"]]["width_m"]) for pattern in patterns)
    vertical_scale = 8.0
    # Four columns make the individual slabs wider and fill the available lower
    # page area with seven compact rows.
    columns = 4
    rows = int(np.ceil(len(patterns) / columns))
    # Keep only a narrow inter-slab gutter, letting the cutting plan approach
    # the page margins without making adjacent layouts touch.
    gap_x = max_length * .025
    gap_y = max_depth * vertical_scale * .22
    pitch_y = max_depth * vertical_scale + gap_y
    for index, pattern in enumerate(patterns):
        row, column = divmod(index, columns)
        x0 = column * (max_length + gap_x)
        y0 = (rows - row - 1) * pitch_y
        board = boards[pattern["board_id"]]
        board_depth = float(board["width_m"]) * vertical_scale
        axis.add_patch(Rectangle((x0, y0), float(board["length_m"]), board_depth,
                                 facecolor="white", edgecolor=INK, linewidth=.35))
        for piece in pattern["layout"]:
            type_id = piece["type_id"]
            x = x0 + float(piece["x_m"])
            y = y0 + float(piece["y_m"]) * vertical_scale
            length = float(piece["length_m"])
            depth = float(piece["depth_m"]) * vertical_scale
            axis.add_patch(Rectangle((x, y), length, depth, facecolor=colors[type_id], edgecolor="white", linewidth=.14))
            if length > 1.15 and depth > .23:
                axis.text(x + length / 2, y + depth / 2, type_id, ha="center", va="center", fontsize=2.6, color="white", fontweight="bold")
        log_number = str(board["source_log_id"]).split("_")[-1]
        board_number = str(board["id"]).split("_")[-1]
        axis.text(x0, y0 + board_depth + max_depth * vertical_scale * .035,
                  f"L{int(log_number):02d}-{board_number}", fontsize=2.8, color=MUTED, ha="left", va="bottom")
    axis.set_xlim(-gap_x * .04, columns * (max_length + gap_x) - gap_x * .97)
    axis.set_ylim(-gap_y * .75, rows * pitch_y + gap_y * .75)
    # Use the complete lower-page width and retain a modest depth exaggeration.
    # A non-square display aspect prevents the small slab depths from making the
    # full cutting-plan grid appear disproportionately tall.
    axis.set_aspect(.45, adjustable="box")
    axis.axis("off")
    axis.set_title(f"Full selected Fan cutting plan ({len(patterns)} opened slabs)", loc="left", fontsize=5.6, color=INK, fontweight="bold", pad=1)
    axis.text(.01, -.025, "Colours correspond to the adjacent Fan board schedule; 8x depth display scale; labels identify source slabs.", transform=axis.transAxes, fontsize=3.5, color=MUTED, va="top")


def _draw_log_cross_sections(axis: Any, inventory: dict[str, Any], highlighted_board: dict[str, Any]) -> None:
    """Show source-log butt cross-sections and the selected pattern source slab."""
    logs = inventory["logs"]
    boards_by_log: dict[str, list[dict[str, Any]]] = {}
    for board in inventory["boards"]:
        boards_by_log.setdefault(board["source_log_id"], []).append(board)
    for index, log in enumerate(logs):
        inset = axis.inset_axes((index / len(logs) + .02, .19, .29, .66))
        radius = float(log["butt_diameter_cm"]) / 200.0
        inset.add_patch(Circle((0, 0), radius, facecolor=SAND, edgecolor=INK, alpha=.35, linewidth=.65))
        for board in boards_by_log.get(log["id"], []):
            band = board["saw_band"]
            lower, upper = float(band["lower_y_m"]), float(band["upper_y_m"])
            selected = board["id"] == highlighted_board["id"]
            inset.add_patch(Rectangle((-radius, lower), 2 * radius, upper - lower,
                                      facecolor=TEAL if selected else "none",
                                      edgecolor=TEAL if selected else MUTED,
                                      alpha=.75 if selected else 1, linewidth=.35))
        inset.set_xlim(-radius * 1.13, radius * 1.13)
        inset.set_ylim(-radius * 1.13, radius * 1.13)
        inset.set_aspect("equal")
        inset.axis("off")
        inset.set_title(f"L{index + 1}", fontsize=4.3, pad=0)
    axis.axis("off")
    axis.set_title("Log butt cross-sections", loc="left", fontsize=5.8, color=INK, fontweight="bold", pad=2)
    axis.text(.01, .02, "teal = source slab of pattern", transform=axis.transAxes, fontsize=4.3, color=MUTED)


def _draw_sampled_tree(axis: Any, inventory: dict[str, Any]) -> None:
    """Draw the sampled stem, crown base, and retained log segments."""
    stations = inventory["tree"]["stem_stations"]
    heights = [float(station["height_m"]) for station in stations]
    radii = [float(station["radius_m"]) for station in stations]
    axis.fill_betweenx(heights, [-radius for radius in radii], radii, color=SAMPLE_BLUE,
                       alpha=.45, edgecolor=SAMPLE_BLUE, linewidth=.7)
    for index, log in enumerate(inventory["logs"]):
        start, end = float(log["start_height_m"]), float(log["end_height_m"])
        axis.axhspan(start, end, facecolor="none", edgecolor=TYPE_COLORS[index], linewidth=.65)
        axis.text(max(radii) * 1.12, (start + end) / 2, f"L{index + 1}", fontsize=4.4, color=TYPE_COLORS[index], va="center")
    crown = float(inventory["tree"]["sampled_dimensions"]["crown_base_m"])
    axis.axhline(crown, color=ROSE, linewidth=.75)
    axis.text(-max(radii) * 1.08, crown, "crown base", fontsize=4.2, color=ROSE, ha="right", va="center")
    axis.set_xlim(-max(radii) * 1.35, max(radii) * 1.45)
    axis.set_ylim(-.35, max(heights) + .35)
    axis.set_aspect("equal")
    axis.axis("off")
    dimensions = inventory["tree"]["sampled_dimensions"]
    axis.set_title("Sampled Red maple stem", loc="left", fontsize=6.2, color=INK, fontweight="bold", pad=1)
    axis.text(.02, .01, f"H {float(dimensions['total_height_m']):.1f} m  |  DBH {float(dimensions['dbh_cm']):.1f} cm", transform=axis.transAxes, fontsize=4.1, color=MUTED)


def _draw_tree_envelope(axis: Any, inventory: dict[str, Any]) -> None:
    """Show minimum, sampled, and maximum Red maple stems on one scale."""
    axis.axis("off")
    sampled = tree_geometry_from_dimensions(
        "Red maple", dimensions=inventory["tree"]["sampled_dimensions"], stations=101
    )
    trees = (
        _tree_from_percentile("Red maple", 0.0),
        sampled,
        _tree_from_percentile("Red maple", 1.0),
    )
    labels = ("Minimum", "Sampled", "Maximum")
    colors = (MIN_GREEN, SAMPLE_BLUE, SAND)
    maximum_height = SPECIES["Red maple"].max_height_m
    for index, (tree, label, color) in enumerate(zip(trees, labels, colors)):
        inset = axis.inset_axes((.02 + index * .325, .08, .28, .80))
        _draw_tree(inset, tree, label=label, color=color, maximum_height=maximum_height)
    axis.set_title("Red maple tree-size envelope", loc="left", fontsize=6.2, color=INK, fontweight="bold", pad=1)


def _draw_inventory(axis: Any, inventory: dict[str, Any]) -> None:
    """Draw the full physical slab inventory in source-log columns."""
    boards = inventory["boards"]
    logs = [str(log["id"]) for log in inventory["logs"]]
    max_length = max(float(board["length_m"]) for board in boards)
    max_depth = max(float(board["width_m"]) for board in boards)
    gap = max_length * .06
    by_log = {
        log_id: sorted((board for board in boards if board["source_log_id"] == log_id), key=lambda board: -float(board["width_m"]))
        for log_id in logs
    }
    rows = max(len(items) for items in by_log.values())
    for column, log_id in enumerate(logs):
        for row, board in enumerate(by_log[log_id]):
            x = column * (max_length + gap)
            y = (rows - row - 1) * (max_depth + gap * .18)
            axis.add_patch(Rectangle((x, y), float(board["length_m"]), float(board["width_m"]),
                                     facecolor="white", edgecolor=TYPE_COLORS[column], linewidth=.45))
        axis.text(column * (max_length + gap) + max_length / 2, -max_depth * .18,
                  f"Log {column + 1}", ha="center", va="top", fontsize=4.4, color=INK, fontweight="bold")
    axis.set_xlim(-gap * .15, len(logs) * (max_length + gap) - gap * .8)
    axis.set_ylim(-max_depth * .35, rows * (max_depth + gap * .18) + max_depth * .35)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(f"Milled slab inventory ({len(boards)} slabs)", loc="left", fontsize=6.2, color=INK, fontweight="bold", pad=1)


def _comparison_bars(axis: Any, records: list[dict[str, Any]], *, key: str, title: str, color: str, suffix: str = "") -> None:
    """Draw one small cross-topology horizontal comparison chart."""
    values = [float(record[key]) for record in records]
    names = [record["name"].replace("_", " ").title() for record in records]
    positions = np.arange(len(records))
    axis.barh(positions, values, color=color, height=.56)
    maximum = max(values) if values else 1.0
    for position, value in zip(positions, values):
        axis.text(value + maximum * .025, position, f"{value:.0f}{suffix}", fontsize=4.2, color=INK, va="center")
    axis.set_yticks(positions, names, fontsize=4.2)
    axis.invert_yaxis()
    axis.set_xlim(0, maximum * 1.18)
    axis.tick_params(axis="x", labelsize=3.7, length=1.5)
    axis.grid(axis="x", color="#DDEEEF", linewidth=.35)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(title, loc="left", fontsize=5.4, color=INK, fontweight="bold", pad=2)


def _draw_coloured_profile(axis: Any, model: dict[str, Any], report: dict[str, Any], blank_by_member: dict[str, dict[str, Any]]) -> None:
    """Draw Fan members by board type and label them with their type IDs."""
    nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
    members = model["members"]
    colors = {blank["type_id"]: TYPE_COLORS[index % len(TYPE_COLORS)] for index, blank in enumerate(report["blank_types"])}
    for member in _display_member_order(members):
        blank = blank_by_member[member["id"]]
        start, end = nodes[member["start_node"]], nodes[member["end_node"]]
        profile = _mitered_member_profile(member, nodes, members, float(blank["depth_m"]) * 1.6)
        axis.add_patch(Polygon(profile, closed=True, facecolor=colors[blank["type_id"]], edgecolor="white", linewidth=.35))
        axis.text((start[0] + end[0]) / 2, (start[2] + end[2]) / 2, blank["type_id"], ha="center", va="center", fontsize=4.1, color="white", fontweight="bold")
    axis.autoscale_view()
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title("Fan truss — board types", loc="left", fontsize=6.0, color=INK, fontweight="bold", pad=1)


def _draw_fan_schedule(axis: Any, report: dict[str, Any]) -> None:
    """List the coloured Fan board types and physical board dimensions."""
    axis.axis("off")
    blanks = report["blank_types"]
    rows = int(np.ceil(len(blanks) / 2))
    for index, blank in enumerate(blanks):
        column, row = divmod(index, rows)
        x = .02 + .50 * column
        y = .90 - row * (.78 / max(rows, 1))
        axis.add_patch(Rectangle((x, y - .04), .025, .045, transform=axis.transAxes,
                                 facecolor=TYPE_COLORS[index % len(TYPE_COLORS)], edgecolor="none"))
        axis.text(
            x + .035, y,
            f"{blank['type_id']}  {int(blank['quantity_per_truss'])}×  {float(blank['length_m']):.2f} m × "
            f"{float(blank['depth_m']) * 1000:.0f} × {float(blank['thickness_m']) * 1000:.0f} mm",
            transform=axis.transAxes, fontsize=3.7, color=INK, va="center",
        )
    axis.set_title("Fan board schedule / one truss", loc="left", fontsize=5.3, color=INK, fontweight="bold", pad=1)


def render(*, inventory_path: Path, model_dir: Path, compatibility_dir: Path, production_dir: Path, analysis_path: Path, output: Path) -> None:
    """Write the Red maple topology comparison and Fan cutting-plan sheet."""
    plt.rcParams.update({"font.family": FONT, "font.size": 6})
    inventory = _read(inventory_path)
    if inventory["source"]["tree_species"] != "Red maple":
        raise ValueError("This sheet is intentionally scoped to the sampled Red maple inventory.")
    analysis = _read(analysis_path)
    reports = {name: _read(production_dir / f"{name}.json") for name in DEFAULT_TOPOLOGIES}
    models = {name: _read(model_dir / f"{name}.json") for name in DEFAULT_TOPOLOGIES}
    compatibility = {name: _read(compatibility_dir / f"{name}.json") for name in DEFAULT_TOPOLOGIES}
    selected = [name for name in DEFAULT_TOPOLOGIES if reports[name].get("source", {}).get("inventory_species") == "Red maple"]
    if len(selected) != len(DEFAULT_TOPOLOGIES):
        raise ValueError("Current default topology results do not all correspond to Red maple.")
    records = []
    for name in selected:
        result = analysis[name]["result"]
        records.append({
            "name": name,
            "model": models[name],
            "report": reports[name],
            "blank_by_member": _blank_map(reports[name], compatibility[name]),
            "capacity": int(reports[name]["summary"]["proved_feasible_truss_count"]),
            "members": len(models[name]["members"]),
            "mass": float(result["mass_kg"]),
        })
    figure = plt.figure(figsize=(WIDTH_CM / 2.54, HEIGHT_CM / 2.54), facecolor="white")
    grid = figure.add_gridspec(48, 12, left=.06, right=.95, bottom=.03, top=.90, hspace=.38, wspace=.42)
    figure.suptitle("RED MAPLE TREE-TO-TRUSS PRODUCTION", x=.5, y=.975, fontsize=9, fontweight="bold", color=INK)
    figure.text(.5, .945, "Black topology-member widths are proportional to selected board depths, with a minimum display width for slender members.", ha="center", fontsize=4.8, color=MUTED)

    # Top row: Red maple envelope and its complete physical slab inventory.
    stem_axis = figure.add_subplot(grid[0:6, 0:5])
    inventory_axis = figure.add_subplot(grid[0:6, 5:12])
    _draw_tree_envelope(stem_axis, inventory)
    _draw_inventory(inventory_axis, inventory)

    # Six black topology profiles in two rows of three.
    for index, item in enumerate(records):
        row, column = divmod(index, 3)
        truss_axis = figure.add_subplot(grid[7 + row * 4:11 + row * 4, column * 4:(column + 1) * 4])
        _profile(truss_axis, item["model"], item["report"], item["blank_by_member"])
        truss_axis.set_title(item["name"].replace("_", " ").title(), loc="left", fontsize=5.8, fontweight="bold", color=INK, pad=1)

    # Three cross-topology comparisons.
    _comparison_bars(figure.add_subplot(grid[16:20, 0:4]), records, key="capacity", title="Complete trusses", color=TEAL)
    _comparison_bars(figure.add_subplot(grid[16:20, 4:8]), records, key="members", title="Truss elements", color=SAND)
    _comparison_bars(figure.add_subplot(grid[16:20, 8:12]), records, key="mass", title="Optimized mass", color=ROSE, suffix=" kg")

    # Fan detail and board schedule precede the complete selected-pattern sheet.
    fan = next(item for item in records if item["name"] == "fan")
    fan_axis = figure.add_subplot(grid[23:30, 0:5])
    schedule_axis = figure.add_subplot(grid[23:30, 5:12])
    _draw_coloured_profile(fan_axis, fan["model"], fan["report"], fan["blank_by_member"])
    _draw_fan_schedule(schedule_axis, fan["report"])
    pattern_axis = figure.add_subplot(grid[30:48, 0:12])
    _draw_full_cutting_plan(pattern_axis, inventory, fan["report"])

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("outputs/inventory/current/red_maple_sampled_inventory.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/models/current"))
    parser.add_argument("--compatibility-dir", type=Path, default=Path("outputs/models/current/compatibility"))
    parser.add_argument("--production-dir", type=Path, default=Path("outputs/models/current/production_capacity"))
    parser.add_argument("--analysis", type=Path, default=Path("outputs/models/current/analysis_results.json"))
    parser.add_argument("--output", type=Path, default=Path("Figure References/red_maple_topology_production_sheet.svg"))
    args = parser.parse_args()
    render(inventory_path=args.inventory, model_dir=args.model_dir, compatibility_dir=args.compatibility_dir, production_dir=args.production_dir, analysis_path=args.analysis, output=args.output)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
