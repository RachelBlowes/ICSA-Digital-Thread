"""Summarize topology capacity for comparable representative tree inventories.

The source decile study has already run the complete inventory, cutting, and
selected-stock validation workflow for u = 0.0 ... 1.0.  This script extracts
the u = 0.5 sample for every representative NDS species so species comparison
is not confounded by an arbitrary difference in sampled tree percentile.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from main import BOTTOM_CHORD_LOAD_KN_PER_M, RISE_SPAN_RATIO, SPAN_M, TOP_CHORD_LOAD_KN_PER_M
from workflow.topologies import make_topology
from workflow.tree_dimension_capacity_comparison import (
    NDS_GROUP_COLORS, REPRESENTATIVE_GROUP_LABELS, REPRESENTATIVE_SPECIES,
)


SOURCE_DIR = Path("outputs/representative_species_decile_capacity_violin")
DEFAULT_OUTPUT_DIR = Path("outputs/representative_species_inventory_selection")
DEFAULT_PLOT = Path("Figure References/representative_species_midrange_inventory_topology_capacity.svg")
DEFAULT_DETAIL_PLOT = Path("Figure References/representative_species_midrange_inventory_topology_detail.svg")
DEFAULT_RANDOM_OUTPUT_DIR = Path("outputs/representative_species_random_inventory_selection")
DEFAULT_RANDOM_DETAIL_PLOT = Path("Figure References/representative_species_random_inventory_topology_detail.svg")
TOPOLOGIES = ("fan", "fink", "howe", "pratt", "queen_post", "scissor")
TARGET_U = 0.5
INK = "#000000"


def _slug(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_records(source_dir: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Load all validated capacities for the shared u = 0.5 tree sample."""
    csv_path = source_dir / "capacity_grid_distribution.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if abs(float(row["u"]) - TARGET_U) < 1e-9
            and row["species"] in REPRESENTATIVE_SPECIES
        ]
    required = {(species, topology) for species in REPRESENTATIVE_SPECIES for topology in TOPOLOGIES}
    observed = {(row["species"], row["topology"]) for row in rows}
    if observed != required:
        missing = sorted(required.difference(observed))
        raise ValueError(f"Source study is incomplete at u={TARGET_U}: {missing}")

    inventories = {
        species: _read(source_dir / _slug(species) / "u_06" / "inventory.json")
        for species in REPRESENTATIVE_SPECIES
    }
    return rows, inventories


def load_random_decile_records(
    source_dir: Path, seed: int,
) -> tuple[list[dict[str, str]], dict[str, Any], dict[str, float]]:
    """Select one independently random completed decile sample per species."""
    rng = random.Random(seed)
    percentiles = {species: rng.randrange(11) / 10 for species in REPRESENTATIVE_SPECIES}
    csv_path = source_dir / "capacity_grid_distribution.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["species"] in REPRESENTATIVE_SPECIES
            and abs(float(row["u"]) - percentiles[row["species"]]) < 1e-9
        ]
    required = {(species, topology) for species in REPRESENTATIVE_SPECIES for topology in TOPOLOGIES}
    observed = {(row["species"], row["topology"]) for row in rows}
    if observed != required:
        missing = sorted(required.difference(observed))
        raise ValueError(f"Source study is incomplete for randomized selection: {missing}")
    inventories = {
        species: _read(
            source_dir / _slug(species) / f"u_{int(percentiles[species] * 10) + 1:02d}" / "inventory.json"
        )
        for species in REPRESENTATIVE_SPECIES
    }
    return rows, inventories, percentiles


def render(records: list[dict[str, str]], output: Path) -> None:
    """Render a capacity matrix and emphasize the best sampled inventory."""
    lookup = {(row["species"], row["topology"]): int(row["structurally_validated_truss_count"])
              for row in records}
    values = np.asarray([
        [lookup[(species, topology)] for topology in TOPOLOGIES]
        for species in REPRESENTATIVE_SPECIES
    ])
    figure, axis = plt.subplots(figsize=(11.7 / 2.54, 8.3 / 2.54), facecolor="white")
    image = axis.imshow(values, cmap="YlGnBu", aspect="auto")
    axis.set_xticks(range(len(TOPOLOGIES)), ("Fan", "Fink", "Howe", "Pratt", "Queen\nPost", "Scissor"), fontsize=7.2)
    axis.set_yticks(range(len(REPRESENTATIVE_SPECIES)), [name.title() for name in REPRESENTATIVE_SPECIES], fontsize=8)
    axis.set_xlabel("truss topology", fontsize=8)
    axis.set_ylabel("sampled tree inventory", fontsize=8)
    for row, species in enumerate(REPRESENTATIVE_SPECIES):
        for column, topology in enumerate(TOPOLOGIES):
            value = values[row, column]
            axis.text(column, row, str(value), ha="center", va="center", fontsize=8,
                      color="white" if value > values.max() * .58 else INK)
    for column in range(values.shape[1]):
        best = values[:, column].max()
        for row in np.flatnonzero(values[:, column] == best):
            axis.add_patch(Rectangle((column - .5, row - .5), 1, 1, fill=False,
                                     edgecolor=INK, linewidth=1.25))
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xticks(np.arange(-.5, len(TOPOLOGIES), 1), minor=True)
    axis.set_yticks(np.arange(-.5, len(REPRESENTATIVE_SPECIES), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=.8)
    axis.tick_params(which="minor", bottom=False, left=False)
    colorbar = figure.colorbar(image, ax=axis, shrink=.90, pad=.02)
    colorbar.set_label("structurally validated complete trusses", fontsize=7)
    colorbar.ax.tick_params(labelsize=7)
    figure.suptitle("COMPARABLE MID-RANGE SAMPLED-TREE INVENTORIES\nTOPOLOGY CAPACITY", fontsize=8,
                     fontweight="bold", y=.985, linespacing=1.05)
    figure.text(.5, .895,
                "Each species uses its deterministic correlated mid-range sample (u = 0.5). "
                "Black boxes identify the highest capacity for each topology.",
                ha="center", fontsize=5.7, color=INK)
    figure.tight_layout(rect=(0, 0, 1, .84))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor="white")
    plt.close(figure)


def render_detail(
    records: list[dict[str, str]], inventories: dict[str, Any], output: Path,
    *, sample_percentiles: dict[str, float] | None = None,
) -> None:
    """Show the comparable tree inventories and a capacity panel per topology."""
    lookup = {(row["species"], row["topology"]): int(row["structurally_validated_truss_count"])
              for row in records}
    colors = {
        species: NDS_GROUP_COLORS[REPRESENTATIVE_GROUP_LABELS[species]]
        for species in REPRESENTATIVE_SPECIES
    }
    trees = {species: inventories[species]["tree"] for species in REPRESENTATIVE_SPECIES}
    maximum_radius = max(
        float(station["radius_m"])
        for tree in trees.values() for station in tree["stem_stations"]
    )
    maximum_height = max(float(tree["sampled_dimensions"]["total_height_m"]) for tree in trees.values())
    global_capacity = max(lookup.values())

    figure = plt.figure(figsize=(11.7 / 2.54, 18.2 / 2.54), facecolor="white")
    grid = figure.add_gridspec(3, 3, left=.10, right=.98, bottom=.06, top=.865,
                               height_ratios=(.80, 2.15, 2.15), hspace=.30, wspace=.25)
    morphology_grid = grid[0, :].subgridspec(1, len(REPRESENTATIVE_SPECIES), wspace=.07)
    short_labels = {
        "White pine": "White\npine", "Loblolly pine": "Loblolly\npine",
        "Bald cypress": "Bald\ncypress", "Hickory": "Hickory",
        "Northern red oak": "Northern\nred oak", "Southern red oak": "Southern\nred oak",
        "Red maple": "Red\nmaple", "White oak": "White\noak",
        "Yellow-poplar": "Yellow-\npoplar",
    }
    for index, species in enumerate(REPRESENTATIVE_SPECIES):
        tree_axis = figure.add_subplot(morphology_grid[0, index])
        tree = trees[species]
        stations = tree["stem_stations"]
        heights = np.asarray([float(station["height_m"]) for station in stations])
        radii = np.asarray([float(station["radius_m"]) for station in stations])
        tree_axis.fill_betweenx(heights, -radii, radii, color=colors[species], alpha=.72, linewidth=0)
        tree_axis.axhline(float(tree["sampled_dimensions"]["crown_base_m"]), color=INK, linewidth=.45)
        tree_axis.set_xlim(-maximum_radius * 1.2, maximum_radius * 1.2)
        tree_axis.set_ylim(0, maximum_height * 1.06)
        tree_axis.set_aspect("equal")
        tree_axis.axis("off")
        label = short_labels[species]
        if sample_percentiles is not None:
            label = f"{label}\nu = {sample_percentiles[species]:.1f}"
        tree_axis.set_title(label, fontsize=5.0 if sample_percentiles is not None else 5.2, pad=1, color=INK)

    for index, topology in enumerate(TOPOLOGIES):
        row, column = divmod(index, 3)
        panel = grid[row + 1, column].subgridspec(2, 1, height_ratios=(.72, 1.58), hspace=.00)
        geometry_axis = figure.add_subplot(panel[0, 0])
        model = make_topology(
            topology, span_m=SPAN_M, rise_m=SPAN_M * RISE_SPAN_RATIO,
            uniform_load_kN_per_m=TOP_CHORD_LOAD_KN_PER_M,
            bottom_chord_load_kN_per_m=BOTTOM_CHORD_LOAD_KN_PER_M,
        )
        nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
        for member in model["members"]:
            start, end = nodes[member["start_node"]], nodes[member["end_node"]]
            geometry_axis.plot((start[0], end[0]), (start[2], end[2]), color=INK, linewidth=1.15)
        geometry_axis.set_xlim(0, SPAN_M)
        geometry_axis.set_ylim(-.06 * SPAN_M, SPAN_M * RISE_SPAN_RATIO * 1.14)
        geometry_axis.set_aspect("equal")
        geometry_axis.axis("off")
        geometry_axis.set_title(topology.replace("_", " ").title(), fontsize=8, fontweight="bold", pad=1)

        bar_axis = figure.add_subplot(panel[1, 0])
        values = [lookup[(species, topology)] for species in REPRESENTATIVE_SPECIES]
        bar_axis.bar(np.arange(len(REPRESENTATIVE_SPECIES)), values,
                     color=[colors[species] for species in REPRESENTATIVE_SPECIES], width=.68)
        for x, value in enumerate(values):
            bar_axis.text(x, value + max(.12, global_capacity * .015), str(value), ha="center", va="bottom", fontsize=5)
        bar_axis.set_ylim(0, global_capacity * 1.13 + .25)
        bar_axis.set_xlim(-.7, len(REPRESENTATIVE_SPECIES) - .3)
        bar_axis.set_xticks([])
        bar_axis.grid(axis="y", color="#D9E7EC", linewidth=.55)
        bar_axis.set_axisbelow(True)
        for spine in bar_axis.spines.values():
            spine.set_visible(False)
        if column == 0:
            bar_axis.set_ylabel("complete\ntrusses", fontsize=6)
            bar_axis.tick_params(axis="y", labelsize=6)
        else:
            bar_axis.tick_params(axis="y", left=False, labelleft=False)
    title = ("RANDOMIZED SAMPLED-TREE INVENTORIES: TOPOLOGY CAPACITY"
             if sample_percentiles is not None else "MID-RANGE SAMPLED-TREE INVENTORIES: TOPOLOGY CAPACITY")
    figure.suptitle(title, fontsize=9,
                     fontweight="bold", y=.980)
    subtitle = ("Tree and bar colours identify species; each inventory uses an independently selected correlated percentile."
                if sample_percentiles is not None
                else "Tree and bar colours identify species; all trees share the same correlated percentile (u = 0.5).")
    figure.text(.5, .935, subtitle,
                ha="center", fontsize=6.4, color=INK)
    figure.text(.5, .018, "Bars follow the species order shown in the shared-scale morphology strip.",
                ha="center", fontsize=6.1, color=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=.04)
    plt.close(figure)


def run(*, source_dir: Path, output_dir: Path, plot_output: Path) -> list[dict[str, str]]:
    records, inventories = load_records(source_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sample_tree_inventories.json").write_text(json.dumps(inventories, indent=2), encoding="utf-8")
    records.sort(key=lambda row: (REPRESENTATIVE_SPECIES.index(row["species"]), TOPOLOGIES.index(row["topology"])))
    (output_dir / "capacity_comparison.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    with (output_dir / "capacity_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    render(records, plot_output)
    print(f"Wrote selection data: {(output_dir / 'capacity_comparison.csv').resolve()}")
    print(f"Wrote selection plot: {plot_output.resolve()}")
    return records


def run_random_decile_selection(*, source_dir: Path, output_dir: Path, detail_output: Path, seed: int) -> None:
    """Package and plot a reproducible random inventory from completed grid samples."""
    records, inventories, percentiles = load_random_decile_records(source_dir, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    records.sort(key=lambda row: (REPRESENTATIVE_SPECIES.index(row["species"]), TOPOLOGIES.index(row["topology"])))
    (output_dir / "sample_tree_inventories.json").write_text(json.dumps(inventories, indent=2), encoding="utf-8")
    (output_dir / "capacity_comparison.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    with (output_dir / "capacity_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    provenance = {
        "selection_method": "independent random selection from completed u=0.0 to 1.0 decile-grid workflow results",
        "seed": seed,
        "u_by_species": percentiles,
    }
    (output_dir / "random_selection.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    render_detail(records, inventories, detail_output, sample_percentiles=percentiles)
    print(f"Wrote randomized selection data: {(output_dir / 'capacity_comparison.csv').resolve()}")
    print(f"Wrote randomized selection plot: {detail_output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--plot-output", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--detail-plot-output", type=Path, default=None)
    parser.add_argument("--random-decile-seed", type=int, default=None,
                        help="Select one independent random u value from the completed decile grid per species.")
    args = parser.parse_args()
    if args.random_decile_seed is not None:
        detail_output = args.detail_plot_output or DEFAULT_RANDOM_DETAIL_PLOT
        output_dir = args.output_dir if args.output_dir != DEFAULT_OUTPUT_DIR else DEFAULT_RANDOM_OUTPUT_DIR
        run_random_decile_selection(
            source_dir=args.source_dir, output_dir=output_dir, detail_output=detail_output,
            seed=args.random_decile_seed,
        )
        return
    records = run(source_dir=args.source_dir, output_dir=args.output_dir, plot_output=args.plot_output)
    if args.detail_plot_output is not None:
        _, inventories = load_records(args.source_dir)
        render_detail(records, inventories, args.detail_plot_output)
        print(f"Wrote detailed selection plot: {args.detail_plot_output.resolve()}")


if __name__ == "__main__":
    main()
