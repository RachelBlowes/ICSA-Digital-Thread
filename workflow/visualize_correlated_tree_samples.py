"""Show correlated tree-dimension sampling beside minimum/sample/maximum stems."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

from .tree_taper import SPECIES, sample_tree_geometry, tree_geometry_from_dimensions


INK = "#000000"
MIN = "#117733"
SAMPLE = "#88CCEE"
MAX = "#DDCC77"
ROSE = "#CC6677"
GRID = "#88CCEE"
MUTED = "#333333"


def _dimensions(species: str, percentile: float) -> dict[str, float]:
    """Interpolate the published extrema with one shared percentile."""
    parameters = SPECIES[species]
    return {
        "dbh_cm": parameters.min_dbh_cm + percentile * (parameters.max_dbh_cm - parameters.min_dbh_cm),
        "total_height_m": parameters.min_height_m + percentile * (parameters.max_height_m - parameters.min_height_m),
        "crown_base_m": parameters.min_crown_base_m + percentile * (parameters.max_crown_base_m - parameters.min_crown_base_m),
    }


def _draw_stem(axis: plt.Axes, tree: dict[str, object], *, label: str, color: str) -> None:
    stations = tree["stem_stations"]
    dimensions = tree["sampled_dimensions"]
    heights = [float(station["height_m"]) for station in stations]
    radii = [float(station["radius_m"]) for station in stations]
    crown_base = float(dimensions["crown_base_m"])
    axis.fill_betweenx(heights, [-radius for radius in radii], radii, color=color, alpha=.55,
                       edgecolor=color, linewidth=1.25)
    axis.axhline(crown_base, color=ROSE, linewidth=1.35)
    axis.text(0, max(heights) + .65, label, ha="center", va="bottom", color=INK,
              fontsize=10, fontweight="bold")
    axis.text(0, -.72,
              f"H {float(dimensions['total_height_m']):.1f} m\n"
              f"DBH {float(dimensions['dbh_cm']):.1f} cm\n"
              f"CB {crown_base:.1f} m",
              ha="center", va="top", color=MUTED, fontsize=8.2)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def render(*, species: str, seed: int, output: Path) -> None:
    """Write a morphology-led correlated sampling illustration."""
    if species not in SPECIES:
        raise ValueError(f"Unknown species {species!r}")
    parameters = SPECIES[species]
    sampled = sample_tree_geometry(species, seed=seed, stations=101)
    sample_dimensions = sampled["sampled_dimensions"]
    percentile = float(sample_dimensions["crown_base_interpolation_fraction"])
    minimum = tree_geometry_from_dimensions(species, dimensions=_dimensions(species, 0), stations=101)
    maximum = tree_geometry_from_dimensions(species, dimensions=_dimensions(species, 1), stations=101)

    figure = plt.figure(figsize=(14, 8), facecolor="white")
    grid = figure.add_gridspec(11, 16, left=.055, right=.965, top=.84, bottom=.08,
                               hspace=.52, wspace=.75)
    figure.suptitle(f"CORRELATED {species.upper()} TREE SAMPLING", y=.945,
                     fontsize=18, fontweight="bold", color=INK)
    figure.text(.5, .907,
                "One crown-base percentile is shared by DBH, total height, and crown-base height; the three silhouettes use one common physical scale.",
                ha="center", fontsize=9.5, color=MUTED)

    percentile_axis = figure.add_subplot(grid[0:3, 0:16])
    percentile_axis.set_title("Shared interpolation from published minimum to maximum dimensions", loc="left",
                              fontsize=11, fontweight="bold", color=INK, pad=9)
    rows = (
        ("Crown-base height", parameters.min_crown_base_m, parameters.max_crown_base_m, float(sample_dimensions["crown_base_m"]), "m"),
        ("Diameter at breast height", parameters.min_dbh_cm, parameters.max_dbh_cm, float(sample_dimensions["dbh_cm"]), "cm"),
        ("Total height", parameters.min_height_m, parameters.max_height_m, float(sample_dimensions["total_height_m"]), "m"),
    )
    for index, (label, lower, upper, selected, unit) in enumerate(rows):
        y = 2 - index
        percentile_axis.plot((0, 1), (y, y), color=GRID, linewidth=10, solid_capstyle="round", zorder=1)
        percentile_axis.plot((0, percentile), (y, y), color=MIN, linewidth=10, solid_capstyle="round", zorder=2)
        percentile_axis.scatter(percentile, y, color=ROSE, s=65, edgecolor="white", linewidth=1.2, zorder=3)
        percentile_axis.text(-.04, y, label, ha="right", va="center", fontsize=9, color=INK, fontweight="bold")
        percentile_axis.text(0, y -.34, f"min {lower:.1f} {unit}", ha="left", va="top", fontsize=7.7, color=MUTED)
        percentile_axis.text(1, y -.34, f"max {upper:.1f} {unit}", ha="right", va="top", fontsize=7.7, color=MUTED)
        percentile_axis.text(percentile, y +.30, f"{selected:.1f} {unit}", ha="center", va="bottom", fontsize=8.4, color=ROSE, fontweight="bold")
    percentile_axis.add_patch(FancyArrowPatch((percentile, -.43), (percentile, -.04), arrowstyle="-|>",
                                                mutation_scale=13, linewidth=1.2, color=ROSE))
    percentile_axis.text(percentile, -.61, f"sampled percentile u = {percentile:.3f}", ha="center", va="top",
                         fontsize=9.2, color=ROSE, fontweight="bold")
    percentile_axis.set_xlim(-.20, 1.07)
    percentile_axis.set_ylim(-.85, 2.7)
    percentile_axis.set_xticks((0, percentile, 1), ("0 — minimum", f"u = {percentile:.3f}", "1 — maximum"))
    percentile_axis.set_yticks([])
    for spine in percentile_axis.spines.values():
        spine.set_visible(False)

    stem_axes = [figure.add_subplot(grid[4:9, start:start + 4]) for start in (1, 6, 11)]
    for axis, tree, label, color in zip(stem_axes, (minimum, sampled, maximum),
                                        ("Minimum morphology", "Sampled morphology", "Maximum morphology"),
                                        (MIN, SAMPLE, MAX)):
        _draw_stem(axis, tree, label=label, color=color)
        axis.set_xlim(-.62, .62)
        axis.set_ylim(-1.6, parameters.max_height_m + 1.8)
    stem_axes[0].annotate("red line = crown base", xy=(-.58, 0), xytext=(-.58, parameters.max_height_m * .55),
                          arrowprops={"arrowstyle": "<->", "color": ROSE, "lw": 1.0},
                          color=ROSE, ha="center", va="center", fontsize=8, rotation=90)
    section_axes = [figure.add_subplot(grid[9:11, start:start + 4]) for start in (1, 6, 11)]
    section_data = (
        (minimum, "Minimum cross-section", MIN),
        (sampled, "Sampled cross-section", SAMPLE),
        (maximum, "Maximum cross-section", MAX),
    )
    maximum_radius_cm = parameters.max_dbh_cm / 2
    for axis, (tree, label, color) in zip(section_axes, section_data):
        dbh_cm = float(tree["sampled_dimensions"]["dbh_cm"])
        radius_cm = dbh_cm / 2
        axis.add_patch(Circle((0, 0), radius_cm, facecolor=color, edgecolor=INK,
                              alpha=.55, linewidth=1.1))
        axis.add_patch(FancyArrowPatch((-radius_cm, 0), (radius_cm, 0), arrowstyle="<->",
                                       mutation_scale=10, linewidth=1.0, color=INK))
        axis.text(0, radius_cm + maximum_radius_cm * .10, f"DBH {dbh_cm:.1f} cm",
                  ha="center", va="bottom", fontsize=8.1, color=INK, fontweight="bold")
        axis.set_title(label, fontsize=8.8, color=INK, fontweight="bold", pad=3)
        axis.set_xlim(-maximum_radius_cm * 1.22, maximum_radius_cm * 1.22)
        axis.set_ylim(-maximum_radius_cm * 1.22, maximum_radius_cm * 1.36)
        axis.set_aspect("equal")
        axis.axis("off")
    figure.text(.5, .018,
                "Correlation is a transparent modelling assumption: Table 2 publishes marginal ranges, so using one percentile avoids independently combining a small crown-base height with maximum DBH and height.",
                ha="center", fontsize=8.3, color=MUTED)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="svg", facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=sorted(SPECIES), default="Red maple")
    parser.add_argument("--seed", type=int, default=62)
    parser.add_argument("--output", type=Path,
                        default=Path("Figure References/red_maple_correlated_tree_sample_morphology.svg"))
    args = parser.parse_args()
    render(species=args.species, seed=args.seed, output=args.output)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
