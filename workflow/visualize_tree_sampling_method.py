"""Render a concise diagram of the correlated tree-sampling method.

Example::

    python -m workflow.visualize_tree_sampling_method
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from .tree_taper import BREAST_HEIGHT_M, SPECIES, sample_tree_geometry


DEFAULT_OUTPUT = Path("outputs/visualizations/correlated_tree_sampling_method.svg")
INK = "#000000"
TEAL = "#44AA99"
ROSE = "#CC6677"
CYAN = "#88CCEE"
BARK = "#DDCC77"
MUTED = "#000000"
GRID = "#88CCEE"


def _arrow(axis: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    axis.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=13,
        linewidth=1.4, color=INK,
    ))


def render(*, species: str, seed: int, output: Path) -> None:
    """Render the correlated crown-base / DBH sampling method."""
    if species not in SPECIES:
        raise ValueError(f"Unknown species {species!r}")

    parameters = SPECIES[species]
    tree = sample_tree_geometry(species, seed=seed, stations=101)
    dimensions = tree["sampled_dimensions"]
    fraction = float(dimensions["crown_base_interpolation_fraction"])

    figure = plt.figure(figsize=(15, 8.4), facecolor="white")
    grid = figure.add_gridspec(
        12, 18, left=.055, right=.965, bottom=.075, top=.86,
        hspace=.65, wspace=.95,
    )
    figure.suptitle(
        "CORRELATED TREE-SAMPLE GENERATION", x=.5, y=.945,
        color=INK, fontsize=18, fontweight="bold",
    )
    figure.text(
        .5, .910,
        "One randomly selected crown-base height determines the paired DBH and height within each species' published Table 2 ranges.",
        ha="center", color=MUTED, fontsize=9.5,
    )

    range_axis = figure.add_subplot(grid[0:8, 0:7])
    range_axis.set_title("1. Sample crown-base percentile", loc="left", color=INK, fontweight="bold", fontsize=11)
    labels = ("Crown base\n(m)", "DBH\n(cm)", "Tree height\n(m)")
    low = (parameters.min_crown_base_m, parameters.min_dbh_cm, parameters.min_height_m)
    high = (parameters.max_crown_base_m, parameters.max_dbh_cm, parameters.max_height_m)
    selected = (
        float(dimensions["crown_base_m"]), float(dimensions["dbh_cm"]),
        float(dimensions["total_height_m"]),
    )
    for index, (label, lower, upper, value) in enumerate(zip(labels, low, high, selected)):
        range_axis.plot((index, index), (lower, upper), color=GRID, linewidth=10, solid_capstyle="round", zorder=1)
        range_axis.plot((index, index), (lower, value), color=TEAL, linewidth=10, solid_capstyle="round", zorder=2)
        range_axis.scatter(index, value, s=72, color=ROSE, edgecolor="white", linewidth=1.1, zorder=3)
        range_axis.text(index, lower, f"min\n{lower:.1f}", ha="center", va="top", fontsize=7.7, color=MUTED)
        range_axis.text(index, upper, f"max\n{upper:.1f}", ha="center", va="bottom", fontsize=7.7, color=MUTED)
        range_axis.text(index, lower - (upper - lower) * .16, label, ha="center", va="top", fontsize=8.8, color=INK, fontweight="bold")
    range_axis.set_xlim(-.6, 2.6)
    range_axis.set_xticks([])
    range_axis.set_yticks([])
    for spine in range_axis.spines.values():
        spine.set_visible(False)
    range_axis.text(
        .5, .025, f"u = {fraction:.3f}  |  sampled {species}",
        transform=range_axis.transAxes, ha="center", color=ROSE,
        fontsize=9.5, fontweight="bold",
    )

    equation_axis = figure.add_subplot(grid[0:8, 7:12])
    equation_axis.axis("off")
    equation_axis.set_title("2. Apply one shared interpolation", loc="left", color=INK, fontweight="bold", fontsize=11)
    blocks = (
        ("Draw", "u ~ Uniform(0, 1)", TEAL),
        ("Crown base", "CB(u) = CBmin + u(CBmax − CBmin)", CYAN),
        ("DBH", "DBH(u) = DBHmin + u(DBHmax − DBHmin)", CYAN),
        ("Tree height", "H(u) = Hmin + u(Hmax − Hmin)", CYAN),
    )
    y_positions = (.82, .62, .42, .22)
    for (label, formula, color), y in zip(blocks, y_positions):
        equation_axis.add_patch(FancyBboxPatch(
            (.03, y - .075), .94, .13, boxstyle="round,pad=.018,rounding_size=.025",
        linewidth=1.0, edgecolor=color, facecolor="#FFFFFF",
        ))
        equation_axis.text(.08, y + .015, label, transform=equation_axis.transAxes, color=INK, fontsize=8.8, fontweight="bold")
        equation_axis.text(.08, y - .037, formula, transform=equation_axis.transAxes, color=MUTED, fontsize=7.9)
    for y in (.735, .535, .335):
        _arrow(equation_axis, (.5, y), (.5, y - .055))

    stem_axis = figure.add_subplot(grid[0:8, 12:15])
    stem_axis.set_title("3. Retain full stem; saw 0.90D below crown", loc="left", color=INK, fontweight="bold", fontsize=11)
    stations = tree["stem_stations"]
    heights = [float(point["height_m"]) for point in stations]
    radii = [float(point["radius_m"]) for point in stations]
    crown_base_m = float(dimensions["crown_base_m"])
    usable = [(height, radius) for height, radius in zip(heights, radii) if height <= crown_base_m + 1e-12]
    upper = [(height, radius) for height, radius in zip(heights, radii) if height >= crown_base_m - 1e-12]
    # Pale outline = Larsen outside-bark profile. Teal core = usable wood
    # profile after applying the 0.90 diameter bark allowance for milling.
    stem_axis.fill_betweenx([height for height, _ in usable], [-radius for _, radius in usable], [radius for _, radius in usable], color=BARK, alpha=.30, edgecolor=BARK, linewidth=1.0)
    stem_axis.fill_betweenx([height for height, _ in usable], [-.90 * radius for _, radius in usable], [.90 * radius for _, radius in usable], color=TEAL, alpha=.55, edgecolor=TEAL, linewidth=1.2)
    stem_axis.fill_betweenx([height for height, _ in upper], [-radius for _, radius in upper], [radius for _, radius in upper], color=CYAN, alpha=.28, edgecolor=CYAN, linewidth=1.1)
    stem_axis.axhline(BREAST_HEIGHT_M, color=INK, linewidth=.9, linestyle=(0, (3, 2)))
    stem_axis.axhline(crown_base_m, color=ROSE, linewidth=1.35)
    stem_axis.text(max(radii) * 1.3, BREAST_HEIGHT_M, "breast height", color=INK, fontsize=8, va="center")
    stem_axis.text(max(radii) * 1.3, crown_base_m, "crown base / inventory limit", color=ROSE, fontsize=8, va="center")
    stem_axis.text(max(radii) * 1.3, crown_base_m * .60, "outside bark: D\nusable wood: 0.90D", color=TEAL, fontsize=7.4, va="center")
    stem_axis.annotate("usable stem", xy=(-max(radii) * 1.25, 0), xytext=(-max(radii) * 1.25, crown_base_m), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.0}, color=INK, ha="center", va="center", fontsize=8.5, rotation=90)
    stem_axis.text(max(radii) * .75, (crown_base_m + float(dimensions["total_height_m"])) / 2, "stored\nupper stem", color=MUTED, fontsize=7.5, ha="center", va="center")
    stem_axis.set_aspect("equal")
    stem_axis.set_xlim(-max(radii) * 2.15, max(radii) * 2.85)
    stem_axis.set_ylim(-.35, float(dimensions["total_height_m"]) + .5)
    stem_axis.set_xticks([])
    stem_axis.set_yticks([])
    for spine in stem_axis.spines.values():
        spine.set_visible(False)

    section_axis = figure.add_subplot(grid[0:8, 15:18])
    section_axis.set_title("Bark allowance cross-section", loc="left", color=INK, fontweight="bold", fontsize=10)
    section_axis.add_patch(Circle((0, 0), 1.0, facecolor=BARK, edgecolor=INK, alpha=.42, linewidth=1.35))
    section_axis.add_patch(Circle((0, 0), .90, facecolor=TEAL, edgecolor=TEAL, alpha=.62, linewidth=1.25))
    section_axis.add_patch(FancyArrowPatch((-1.0, .35), (1.0, .35), arrowstyle="<->", mutation_scale=12, linewidth=1.1, color=INK))
    section_axis.add_patch(FancyArrowPatch((-.90, -.35), (.90, -.35), arrowstyle="<->", mutation_scale=12, linewidth=1.1, color=TEAL))
    section_axis.text(0, .48, "outside-bark diameter D", ha="center", va="bottom", fontsize=7.4, color=INK, fontweight="bold")
    section_axis.text(0, -.48, "usable wood diameter 0.90D", ha="center", va="top", fontsize=7.2, color=TEAL, fontweight="bold")
    section_axis.text(0, -1.23, "bark removed radially\nusable wood area = 81% of outside-bark area", ha="center", va="top", fontsize=7.2, color=MUTED)
    section_axis.set_aspect("equal")
    section_axis.set_xlim(-1.35, 1.35)
    section_axis.set_ylim(-1.72, 1.32)
    section_axis.axis("off")

    note_axis = figure.add_subplot(grid[9:12, 0:18])
    note_axis.axis("off")
    note_axis.add_patch(FancyBboxPatch(
        (.01, .12), .98, .72, boxstyle="round,pad=.018,rounding_size=.025",
        linewidth=1.0, edgecolor=GRID, facecolor="#FFFFFF",
    ))
    note_axis.text(.04, .66, "Modelling scope", transform=note_axis.transAxes, color=INK, fontsize=10.5, fontweight="bold")
    note_axis.text(.04, .43, "Table 2 provides independent published ranges, not measured joint distributions. The shared percentile is a transparent correlation assumption that prevents independently sampled DBH and crown-base combinations.", transform=note_axis.transAxes, color=MUTED, fontsize=9)
    note_axis.text(.04, .23, "Larsen diameters are outside bark. Before sawing, each logged-stem diameter is reduced to 0.90D; inventory remains ground through crown base. The stored upper stem continues to total height using the upper-stem cone.", transform=note_axis.transAxes, color=MUTED, fontsize=9)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="svg", facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=sorted(SPECIES), default="Red maple")
    parser.add_argument("--seed", type=int, default=78)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(species=args.species, seed=args.seed, output=args.output)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
