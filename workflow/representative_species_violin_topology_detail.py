"""Render the completed representative-species decile study in topology panels."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.ticker import MaxNLocator

from main import BOTTOM_CHORD_LOAD_KN_PER_M, RISE_SPAN_RATIO, SPAN_M, TOP_CHORD_LOAD_KN_PER_M
from workflow.representative_species_grid_capacity_violin import (
    _modeled_stem_mass_tonnes,
    _tree_at_percentile,
)
from workflow.topologies import make_topology
from workflow.tree_dimension_capacity_comparison import (
    NDS_GROUP_COLORS, REPRESENTATIVE_GROUP_LABELS, REPRESENTATIVE_SPECIES,
)
from workflow.visualize_nds_material_groups import PROPERTIES, group_material_records


SOURCE = Path("outputs/representative_species_decile_capacity_violin/capacity_grid_distribution.csv")
SVG_OUTPUT = Path("Figure References/representative_species_decile_capacity_topology_violin_detail.svg")
PNG_OUTPUT = Path("Figure References/representative_species_decile_capacity_topology_violin_detail.png")
TOPOLOGIES = ("fan", "fink", "howe", "pratt", "queen_post", "scissor")
INK = "#000000"


def load_records(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        records = [row for row in csv.DictReader(handle) if row["species"] in REPRESENTATIVE_SPECIES]
    expected = len(REPRESENTATIVE_SPECIES) * len(TOPOLOGIES) * 11
    if len(records) != expected:
        raise ValueError(f"Expected {expected} completed decile records; found {len(records)}")
    return records


def _draw_tree_strip(figure: plt.Figure, colors: dict[str, str]) -> None:
    labels = {
        "White pine": "White\npine", "Loblolly pine": "Loblolly\npine",
        "Bald cypress": "Bald\ncypress", "Hickory": "Hickory",
        "Northern red oak": "Northern\nred oak", "Southern red oak": "Southern\nred oak",
        "Red maple": "Red\nmaple", "White oak": "White\noak", "Yellow-poplar": "Yellow-\npoplar",
    }
    maximum_trees = {species: _tree_at_percentile(species, 1.0, stations=101) for species in REPRESENTATIVE_SPECIES}
    maximum_radius = max(float(station["radius_m"]) for tree in maximum_trees.values() for station in tree["stem_stations"])
    maximum_height = max(float(tree["sampled_dimensions"]["total_height_m"]) for tree in maximum_trees.values())
    grid = figure.add_gridspec(1, len(REPRESENTATIVE_SPECIES), left=.10, right=.98, bottom=.770, top=.934, wspace=.07)
    tree_axes: list[plt.Axes] = []
    for index, species in enumerate(REPRESENTATIVE_SPECIES):
        axis = figure.add_subplot(grid[0, index])
        tree_axes.append(axis)
        for percentile, alpha, linewidth in ((1.0, .26, .55), (0.0, .78, .7)):
            tree = maximum_trees[species] if percentile == 1.0 else _tree_at_percentile(species, 0.0, stations=101)
            stations = tree["stem_stations"]
            heights = np.asarray([float(station["height_m"]) for station in stations])
            radii = np.asarray([float(station["radius_m"]) for station in stations])
            axis.fill_betweenx(heights, -radii, radii, color=colors[species], alpha=alpha,
                               edgecolor=colors[species], linewidth=linewidth)
            axis.axhline(float(tree["sampled_dimensions"]["crown_base_m"]), color=INK, linewidth=.4)
        axis.set_xlim(-maximum_radius * 1.2, maximum_radius * 1.2)
        axis.set_ylim(0, maximum_height * 1.06)
        axis.set_aspect("equal")
        axis.axis("off")
        axis.set_title(labels[species], fontsize=5.5, pad=1.5, color=INK)

    # The property profile is deliberately compact; its axis labels are shown
    # once on the first species, as in the original violin-study figure.
    material_groups = group_material_records()
    property_keys = [key for key, _, _ in PROPERTIES if key != "Fc_compression_perpendicular"]
    angles = np.linspace(0, 2 * np.pi, len(property_keys), endpoint=False)
    closed_angles = np.append(angles, angles[0])
    group_values = {
        group: np.asarray([
            float(record["material"]["specific_gravity_oven_dry"]
                  if key == "specific_gravity_oven_dry"
                  else record["material"]["clear_wood_screening_values_MPa"][key])
            for key in property_keys
        ])
        for group, record in material_groups.items()
    }
    property_maxima = np.max(np.asarray(list(group_values.values())), axis=0)
    for index, species in enumerate(REPRESENTATIVE_SPECIES):
        tree_position = tree_axes[index].get_position()
        # Equal-aspect tree axes are intentionally narrow.  Use their centre
        # for registration, but a fixed radar diameter for readable profiles.
        radar_width = .070
        radar_x = tree_position.x0 + tree_position.width / 2 - radar_width / 2
        axis = figure.add_axes((radar_x, .643, radar_width, .082), projection="polar")
        normalized = group_values[REPRESENTATIVE_GROUP_LABELS[species]] / property_maxima
        profile = np.append(normalized, normalized[0])
        axis.plot(closed_angles, profile, color=colors[species], linewidth=.55)
        axis.fill(closed_angles, profile, color=colors[species], alpha=.25)
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        if index == 0:
            axis.set_xticks(angles, ("Fb", "Ft∥", "Fv∥", "Fc∥", "E", "S.G."), fontsize=4.5,
                            color=INK, fontfamily="DejaVu Sans")
            axis.tick_params(axis="x", pad=-2)
        else:
            axis.set_xticks(angles, ("",) * len(angles))
        axis.set_yticks((.25, .5, .75, 1.0), ("", "", "", ""))
        axis.set_ylim(0, 1)
        axis.yaxis.grid(color="#88CCEE", linewidth=.22)
        axis.xaxis.grid(color="#88CCEE", linewidth=.22)
        axis.spines["polar"].set_color(INK)
        axis.spines["polar"].set_linewidth(.30)


def _draw_truss(axis: plt.Axes, topology: str) -> None:
    model = make_topology(
        topology, span_m=SPAN_M, rise_m=SPAN_M * RISE_SPAN_RATIO,
        uniform_load_kN_per_m=TOP_CHORD_LOAD_KN_PER_M,
        bottom_chord_load_kN_per_m=BOTTOM_CHORD_LOAD_KN_PER_M,
    )
    nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
    for member in model["members"]:
        start, end = nodes[member["start_node"]], nodes[member["end_node"]]
        axis.plot((start[0], end[0]), (start[2], end[2]), color=INK, linewidth=.78)
    axis.set_xlim(0, SPAN_M)
    axis.set_ylim(-.06 * SPAN_M, SPAN_M * RISE_SPAN_RATIO * 1.14)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(topology.replace("_", " ").title(), fontsize=6.8, fontweight="bold", pad=0)


def render(records: list[dict[str, str]], output: Path) -> None:
    colors = {species: NDS_GROUP_COLORS[REPRESENTATIVE_GROUP_LABELS[species]] for species in REPRESENTATIVE_SPECIES}
    values = {
        (species, topology): [
            int(row["structurally_validated_truss_count"]) / _modeled_stem_mass_tonnes(species, float(row["u"]))
            for row in records if row["species"] == species and row["topology"] == topology
        ]
        for species in REPRESENTATIVE_SPECIES for topology in TOPOLOGIES
    }
    global_maximum = max(value for distribution in values.values() for value in distribution)
    y_maximum = float(np.ceil(global_maximum * 1.08))

    figure = plt.figure(figsize=(11.7 / 2.54, 13.0 / 2.54), facecolor="white")
    _draw_tree_strip(figure, colors)
    # Retain the prior horizontal scale, while reducing only the vertical
    # extent of the topology charts beneath the fixed-size top sections.
    grid = figure.add_gridspec(2, 3, left=.15, right=.90, bottom=.098, top=.540, hspace=.27, wspace=.25)
    for index, topology in enumerate(TOPOLOGIES):
        row, column = divmod(index, 3)
        panel = grid[row, column].subgridspec(2, 1, height_ratios=(.34, 1.70), hspace=.00)
        truss_axis = figure.add_subplot(panel[0, 0])
        _draw_truss(truss_axis, topology)
        axis = figure.add_subplot(panel[1, 0])
        for species_index, species in enumerate(REPRESENTATIVE_SPECIES):
            distribution = values[(species, topology)]
            violin = axis.violinplot([distribution], positions=[species_index], widths=.56,
                                     showmeans=False, showmedians=True, showextrema=True)
            for body in violin["bodies"]:
                body.set_facecolor(colors[species])
                body.set_edgecolor(colors[species])
                body.set_linewidth(.35)
                body.set_alpha(.50)
            for key in ("cmedians", "cbars", "cmins", "cmaxes"):
                violin[key].set_color(INK)
                violin[key].set_linewidth(.32)
            axis.scatter(np.full(len(distribution), species_index), distribution, s=3.2,
                         facecolor=to_rgba(colors[species], .50), edgecolor=to_rgba(INK, .50),
                         linewidth=.25, zorder=4)
        axis.set_xlim(-.72, len(REPRESENTATIVE_SPECIES) - .28)
        axis.set_ylim(0, y_maximum)
        axis.set_xticks([])
        axis.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        axis.grid(axis="y", color="#D9E7EC", linewidth=.55)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for spine_name in ("left", "bottom"):
            axis.spines[spine_name].set_visible(True)
            axis.spines[spine_name].set_color(INK)
            axis.spines[spine_name].set_linewidth(.55)
        if column == 0:
            axis.set_ylabel("complete trusses\nper tonne", fontsize=6)
            axis.tick_params(axis="y", labelsize=6, color=INK, length=2.1)
        else:
            axis.tick_params(axis="y", left=True, labelleft=False, color=INK, length=2.1)
    figure.text(.025, .943, "a", color=INK, fontsize=8, fontweight="bold", ha="left", va="top")
    figure.text(.025, .752, "b", color=INK, fontsize=8, fontweight="bold", ha="left", va="top")
    figure.text(.025, .562, "c", color=INK, fontsize=8, fontweight="bold", ha="left", va="top")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=.04)
    plt.close(figure)


def main() -> None:
    records = load_records(SOURCE)
    render(records, SVG_OUTPUT)
    render(records, PNG_OUTPUT)
    print(f"Wrote: {SVG_OUTPUT.resolve()}")
    print(f"Wrote: {PNG_OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
