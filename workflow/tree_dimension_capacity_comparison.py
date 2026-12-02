"""Compare topology capacity for minimum and maximum tree envelopes.

Example::

    python -m workflow.tree_dimension_capacity_comparison

The minimum and maximum trees combine every published lower or upper taper
dimension for a species.  They are deterministic geometric envelopes, not
necessarily combinations observed in one real tree.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from main import (
    BOTTOM_CHORD_LOAD_KN_PER_M,
    BOARD_THICKNESS_MM,
    KERF_MM,
    LOG_LENGTH_M,
    RISE_SPAN_RATIO,
    SPAN_M,
    TOP_CHORD_LOAD_KN_PER_M,
    analyze_models,
    build_models,
    write_analysis_results,
    write_compatibility_reports,
    write_models,
    write_production_capacity_reports,
    write_selected_stock_validation_reports,
)
from workflow.nds_materials import included_species, material_for_species
from workflow.topologies import DEFAULT_TOPOLOGIES, TOPOLOGY_FACTORIES, make_topology
from workflow.tree_inventory import make_tree_board_inventory
from workflow.tree_taper import extreme_tree_geometries


DEFAULT_SPECIES = ("Loblolly pine", "Red maple", "White pine")
DEFAULT_OUTPUT_DIR = Path("outputs/tree_dimension_capacity_comparison")
DEFAULT_PLOT = Path("outputs/visualizations/tree_dimension_topology_capacity.svg")
FIGURE_EXCLUDED_SPECIES = {"Hemlock"}

# One taper species represents each NDS grouping in the compact comparison.
REPRESENTATIVE_SPECIES = (
    "White pine", "Loblolly pine", "Bald cypress", "Hickory", "Northern red oak",
    "Southern red oak", "Red maple", "White oak", "Yellow-poplar",
)
REPRESENTATIVE_GROUP_LABELS = {
    "Loblolly pine": "Southern Pine",
    "White pine": "Eastern White Pine",
    "Bald cypress": "Baldcypress",
    "Red maple": "Red maple",
    "Hickory": "Beech-Birch-Hickory",
    "Yellow-poplar": "Yellow Poplar",
    "White oak": "White Oak",
    "Southern red oak": "Red Oak",
    "Northern red oak": "Northern Red Oak",
}
PAUL_TOL_MUTED = (
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933",
    "#DDCC77", "#CC6677", "#882255", "#AA4499",
)
NDS_GROUP_COLORS = {
    "Eastern White Pine": "#332288",
    "Southern Pine": "#88CCEE",
    "Baldcypress": "#44AA99",
    "Beech-Birch-Hickory": "#117733",
    "Northern Red Oak": "#999933",
    "Red Oak": "#DDCC77",
    "Red maple": "#CC6677",
    "White Oak": "#882255",
    "Yellow Poplar": "#AA4499",
}

# Paul Tol muted palette; the same species hue is retained for both envelopes.
SPECIES_COLORS = ("#332288", "#44AA99", "#CC6677")
INK = "#000000"
MUTED = "#000000"

# Increment whenever the generated topology contract changes.  This keeps a
# prior Karamba sizing/capacity result from being reused after a topology edit.
STUDY_CACHE_VERSION = 3


def _slug(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _study_manifest(*, species_names: list[str], topologies: list[str], stations: int, envelopes: tuple[str, ...]) -> dict[str, Any]:
    """Describe inputs that must match before a study cache can be reused."""
    return {
        "cache_version": STUDY_CACHE_VERSION,
        "species": species_names,
        "topologies": topologies,
        "envelopes": list(envelopes),
        "span_m": SPAN_M,
        "rise_span_ratio": RISE_SPAN_RATIO,
        "top_chord_load_kN_per_m": TOP_CHORD_LOAD_KN_PER_M,
        "bottom_chord_load_kN_per_m": BOTTOM_CHORD_LOAD_KN_PER_M,
        "stations": stations,
        "material_source": "nds_no_2",
    }


def _records_for_case(
    *,
    species: str,
    envelope: str,
    tree: dict[str, Any],
    topologies: list[str],
    production_dir: Path,
    validation_dir: Path,
) -> list[dict[str, Any]]:
    """Return one zero-safe plotted record per topology for a tree envelope."""
    dimensions = tree["sampled_dimensions"]
    records: list[dict[str, Any]] = []
    for topology in topologies:
        production = _read_json(production_dir / f"{topology}.json")
        validation = _read_json(validation_dir / f"{topology}.json")
        produced = int((production or {}).get("summary", {}).get("proved_feasible_truss_count", 0))
        validation_status = (validation or {}).get("status", "not_run")
        structurally_valid = validation_status == "passed"
        records.append({
            "species": species,
            "tree_envelope": envelope,
            "topology": topology,
            "dbh_cm": float(dimensions["dbh_cm"]),
            "height_m": float(dimensions["total_height_m"]),
            "crown_base_m": float(dimensions["crown_base_m"]),
            "produced_before_validation": produced,
            "structurally_validated_truss_count": produced if structurally_valid else 0,
            "selected_section_validation_status": validation_status,
            "status": "passed" if structurally_valid else (
                "structurally_infeasible" if validation_status == "failed"
                else f"validation_{validation_status}"
            ),
            "capacity_type": (production or {}).get("capacity_type"),
        })
    return records


def render(
    records: list[dict[str, Any]], output: Path, *, species_names: list[str], topologies: list[str], envelopes: tuple[str, ...]
) -> None:
    """Render topology categories on x with species/envelope capacity bars."""
    lookup = {
        (row["topology"], row["species"], row["tree_envelope"]): row
        for row in records
    }
    cases = [
        (species, envelope)
        for species in species_names
        for envelope in envelopes
    ]
    positions = np.arange(len(topologies), dtype=float)
    bar_width = 0.78 / len(cases)
    figure, axis = plt.subplots(figsize=(16, 8.5), facecolor="white")

    for index, (species, envelope) in enumerate(cases):
        color = SPECIES_COLORS[species_names.index(species) % len(SPECIES_COLORS)]
        offset = (index - (len(cases) - 1) / 2) * bar_width
        values = [
            lookup[(topology, species, envelope)]["structurally_validated_truss_count"]
            for topology in topologies
        ]
        axis.bar(
            positions + offset, values, width=bar_width * .92, color=color,
            alpha=.48 if envelope == "minimum" else 1.0,
            hatch="//" if envelope == "minimum" else None,
            edgecolor="white", linewidth=.55,
        )
        failed = [
            row for row, topology in enumerate(topologies)
            if lookup[(topology, species, envelope)]["status"] == "structurally_infeasible"
        ]
        if failed:
            axis.scatter(
                positions[failed] + offset, np.zeros(len(failed)), marker="x",
                s=28, linewidths=1.0, color="#882255", zorder=4,
            )

    axis.set_xticks(positions, [name.replace("_", " ").title() for name in topologies])
    axis.set_ylabel("structurally validated complete trusses", color=INK)
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis="y", color="#88CCEE", linewidth=.7)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    species_handles = [
        Patch(facecolor=SPECIES_COLORS[index % len(SPECIES_COLORS)], label=species)
        for index, species in enumerate(species_names)
    ]
    envelope_handles = [
        Patch(facecolor="#88CCEE", alpha=.48, hatch="//", label="minimum dimensions"),
        Patch(facecolor="#88CCEE", label="maximum dimensions"),
    ]
    species_legend = axis.legend(
        handles=species_handles, title="species", frameon=False, ncols=3,
        loc="upper left", fontsize=8, title_fontsize=8,
    )
    axis.add_artist(species_legend)
    if len(envelopes) > 1:
        axis.legend(
            handles=envelope_handles, title="taper envelope", frameon=False,
            loc="upper right", fontsize=8, title_fontsize=8,
        )
    figure.suptitle(
        "TRUSS PRODUCTION CAPACITY AT MINIMUM AND MAXIMUM TREE DIMENSIONS",
        x=.5, y=.975, color=INK, fontsize=16, fontweight="bold",
    )
    figure.text(
        .5, .932,
        "Each bar uses a species-specific NDS No. 2 material record, a separate taper-derived slab inventory, and exact zero-kerf guillotine cutting optimization. "
        "A wine × at zero marks a structural-validation failure; the capacity is plotted as zero.",
        ha="center", color=MUTED, fontsize=8.2,
    )
    figure.text(
        .5, .015,
        "Minimum and maximum cases combine all published lower or upper DBH, total-height, and crown-base bounds; they are geometric envelopes rather than observed individual trees.",
        ha="center", color=MUTED, fontsize=7.3,
    )
    figure.tight_layout(rect=(.02, .05, .98, .90))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def render_maximum_morphology_capacity(
    records: list[dict[str, Any]], output: Path, *, species_names: list[str],
    topologies: list[str], trees: dict[str, dict[str, dict[str, object]]],
) -> None:
    """Plot maximum-envelope capacity with a colour-matched morphology key."""
    maximum_records = [row for row in records if row["tree_envelope"] == "maximum"]
    lookup = {(row["species"], row["topology"]): row for row in maximum_records}
    required_keys = {(species, topology) for species in species_names for topology in topologies}
    if not required_keys.issubset(lookup):
        raise ValueError("Maximum-tree capacity records are incomplete.")

    colors = {
        species: plt.get_cmap("tab20")(index % 20)
        for index, species in enumerate(species_names)
    }
    figure = plt.figure(figsize=(17, 9.3), facecolor="white")
    grid = figure.add_gridspec(1, 2, width_ratios=(3.35, 1.15), left=.055, right=.975,
                               bottom=.145, top=.86, wspace=.10)
    axis = figure.add_subplot(grid[0, 0])
    positions = np.arange(len(topologies), dtype=float)
    bar_width = .86 / len(species_names)
    for index, species in enumerate(species_names):
        offset = (index - (len(species_names) - 1) / 2) * bar_width
        values = [lookup[(species, topology)]["structurally_validated_truss_count"] for topology in topologies]
        axis.bar(positions + offset, values, width=bar_width * .96, color=colors[species], linewidth=0)
    axis.set_xticks(positions, [name.replace("_", " ").title() for name in topologies])
    axis.set_ylabel("complete trusses from one maximum-dimension tree", color=INK, fontsize=10)
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis="y", color="#D9E7EC", linewidth=.7)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(axis="x", labelsize=9)
    axis.tick_params(axis="y", labelsize=8)

    # A compact black line drawing below each category makes the topology
    # labels readable without requiring a separate topology key.
    main_bounds = axis.get_position()
    icon_width = main_bounds.width / len(topologies) * .70
    for index, topology in enumerate(topologies):
        icon_axis = figure.add_axes((
            main_bounds.x0 + main_bounds.width * (index + .5) / len(topologies) - icon_width / 2,
            .028, icon_width, .055,
        ))
        model = make_topology(
            topology, span_m=SPAN_M, rise_m=SPAN_M * RISE_SPAN_RATIO,
            uniform_load_kN_per_m=TOP_CHORD_LOAD_KN_PER_M,
            bottom_chord_load_kN_per_m=BOTTOM_CHORD_LOAD_KN_PER_M,
        )
        nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
        for member in model["members"]:
            start, end = nodes[member["start_node"]], nodes[member["end_node"]]
            icon_axis.plot((start[0], end[0]), (start[2], end[2]), color=INK, linewidth=.8)
        icon_axis.set_xlim(0, SPAN_M)
        icon_axis.set_ylim(-.03 * SPAN_M, SPAN_M * RISE_SPAN_RATIO * 1.08)
        icon_axis.set_aspect("equal")
        icon_axis.axis("off")

    morphology_grid = grid[0, 1].subgridspec(6, 3, hspace=.58, wspace=.40)
    for index, species in enumerate(species_names):
        morphology_axis = figure.add_subplot(morphology_grid[index // 3, index % 3])
        tree = trees[species]["maximum"]
        stations = tree["stem_stations"]
        heights = np.asarray([float(station["height_m"]) for station in stations])
        radii = np.asarray([float(station["radius_m"]) for station in stations])
        morphology_axis.fill_betweenx(heights, -radii, radii, color=colors[species], alpha=.72, linewidth=0)
        crown_base = float(tree["sampled_dimensions"]["crown_base_m"])
        morphology_axis.axhline(crown_base, color=INK, linewidth=.45, alpha=.65)
        morphology_axis.set_xlim(-max(radii) * 1.22, max(radii) * 1.22)
        morphology_axis.set_ylim(0, max(heights) * 1.07)
        morphology_axis.set_aspect("equal")
        morphology_axis.axis("off")
        dimensions = tree["sampled_dimensions"]
        morphology_axis.set_title(
            f"{species}\nH {float(dimensions['total_height_m']):.1f} m | DBH {float(dimensions['dbh_cm']):.0f} cm",
            fontsize=5.7, color=INK, pad=1.5,
        )

    figure.suptitle("MAXIMUM TREE DIMENSIONS: TOPOLOGY PRODUCTION CAPACITY", x=.42, y=.965,
                     color=INK, fontsize=15, fontweight="bold")
    figure.text(.42, .925,
                "Each coloured bar represents one CSV-included species using its maximum published DBH, total height, and crown-base dimensions.\n"
                "The matching right-hand tree is the deterministic maximum-dimension taper envelope; black line = crown base.",
                ha="center", va="top", color=MUTED, fontsize=8.2)
    figure.text(.855, .920, "Maximum tree morphologies\n(bar colour by species)", ha="center", va="top",
                color=INK, fontsize=8.2, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, facecolor="white")
    plt.close(figure)


def render_representative_maximum_capacity(
    records: list[dict[str, Any]], output: Path, *, topologies: list[str],
    trees: dict[str, dict[str, dict[str, object]]],
) -> None:
    """Render the nine species chosen to represent the NDS groupings."""
    species_names = list(REPRESENTATIVE_SPECIES)
    maximum_records = [row for row in records if row["tree_envelope"] == "maximum"]
    lookup = {(row["species"], row["topology"]): row for row in maximum_records}
    required_keys = {(species, topology) for species in species_names for topology in topologies}
    if not required_keys.issubset(lookup):
        raise ValueError("Representative maximum-tree capacity records are incomplete.")
    # Match the group panels in visualize_nds_material_groups.py exactly.
    colors = {
        species: NDS_GROUP_COLORS[REPRESENTATIVE_GROUP_LABELS[species]]
        for species in species_names
    }
    stem_volumes_m3 = {}
    for species in species_names:
        stations = trees[species]["maximum"]["stem_stations"]
        heights = np.asarray([float(station["height_m"]) for station in stations])
        radii = np.asarray([float(station["radius_m"]) for station in stations])
        stem_volumes_m3[species] = float(np.trapezoid(np.pi * radii ** 2, heights))

    # Keep the companion-figure width while using a more compact 15.2 cm
    # height; all visible labels are set at 8 pt for print legibility.
    figure = plt.figure(figsize=(11.7 / 2.54, 15.2 / 2.54), facecolor="white")
    grid = figure.add_gridspec(2, 1, height_ratios=(.93, 2.62), left=.125, right=.97,
                               bottom=.12, top=.84, hspace=.16)
    morphology_grid = grid[0, 0].subgridspec(1, len(species_names), wspace=.07)
    for index, species in enumerate(species_names):
        morphology_axis = figure.add_subplot(morphology_grid[0, index])
        tree = trees[species]["maximum"]
        stations = tree["stem_stations"]
        heights = np.asarray([float(station["height_m"]) for station in stations])
        radii = np.asarray([float(station["radius_m"]) for station in stations])
        morphology_axis.fill_betweenx(heights, -radii, radii, color=colors[species], alpha=.75, linewidth=0)
        morphology_axis.axhline(float(tree["sampled_dimensions"]["crown_base_m"]), color=INK, linewidth=.55)
        morphology_axis.set_xlim(-max(radii) * 1.25, max(radii) * 1.25)
        morphology_axis.set_ylim(0, max(heights) * 1.08)
        morphology_axis.set_aspect("equal")
        morphology_axis.axis("off")
        short_labels = {
            "Loblolly pine": "Loblolly\npine", "White pine": "White\npine",
            "Bald cypress": "Bald\ncypress", "Red maple": "Red\nmaple",
            "Hickory": "Hickory", "Yellow-poplar": "Yellow-\npoplar",
            "White oak": "White\noak", "Southern red oak": "Southern\nred oak",
            "Northern red oak": "Northern\nred oak",
        }
        morphology_axis.set_title(short_labels[species], fontsize=8, color=INK, pad=1.2)

    axis = figure.add_subplot(grid[1, 0])
    positions = np.arange(len(topologies), dtype=float)
    bar_width = .82 / len(species_names)
    for index, species in enumerate(species_names):
        offset = (index - (len(species_names) - 1) / 2) * bar_width
        values = [
            lookup[(species, topology)]["structurally_validated_truss_count"] / stem_volumes_m3[species]
            for topology in topologies
        ]
        axis.bar(positions + offset, values, width=bar_width * .95, color=colors[species], linewidth=0)
    axis.set_xticks(positions, [name.replace("_", " ").title() for name in topologies])
    axis.set_ylabel("complete trusses per m³ of modeled stem", color=INK, fontsize=8)
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis="y", color="#D9E7EC", linewidth=.7)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(axis="x", labelsize=8, pad=2)
    axis.tick_params(axis="y", labelsize=8)

    # Topology glyphs below their matching category labels.
    bounds = axis.get_position()
    icon_width = bounds.width / len(topologies) * .64
    for index, topology in enumerate(topologies):
        icon_axis = figure.add_axes((
            bounds.x0 + bounds.width * (index + .5) / len(topologies) - icon_width / 2,
            .027, icon_width, .042,
        ))
        model = make_topology(
            topology, span_m=SPAN_M, rise_m=SPAN_M * RISE_SPAN_RATIO,
            uniform_load_kN_per_m=TOP_CHORD_LOAD_KN_PER_M,
            bottom_chord_load_kN_per_m=BOTTOM_CHORD_LOAD_KN_PER_M,
        )
        nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
        for member in model["members"]:
            start, end = nodes[member["start_node"]], nodes[member["end_node"]]
            icon_axis.plot((start[0], end[0]), (start[2], end[2]), color=INK, linewidth=.85)
        icon_axis.set_xlim(0, SPAN_M)
        icon_axis.set_ylim(-.03 * SPAN_M, SPAN_M * RISE_SPAN_RATIO * 1.08)
        icon_axis.set_aspect("equal")
        icon_axis.axis("off")

    figure.suptitle("REPRESENTATIVE NDS SPECIES: MAXIMUM TREE VOLUME-NORMALIZED CAPACITY", x=.5, y=.975,
                     color=INK, fontsize=8, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, facecolor="white")
    plt.close(figure)


def run_study(
    *,
    species_names: list[str], topologies: list[str], output_dir: Path,
    plot_output: Path, stations: int, maximum_trusses: int | None,
    production_time_limit_s: float | None, reuse_existing: bool,
    verify_selected_stock: bool = False, envelopes: tuple[str, ...] = ("minimum", "maximum"),
) -> list[dict[str, Any]]:
    """Run the two deterministic envelope cases for every requested species."""
    unsupported = sorted(set(species_names).difference(included_species()))
    if unsupported:
        raise ValueError("NDS material properties are unavailable for: " + ", ".join(unsupported))
    trees = extreme_tree_geometries(stations=stations)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "study_manifest.json"
    manifest = _study_manifest(
        species_names=species_names, topologies=topologies, stations=stations, envelopes=envelopes,
    )
    cache_is_current = reuse_existing and _read_json(manifest_path) == manifest
    if reuse_existing and not cache_is_current:
        print(
            "Study cache does not match the current topology/configuration; "
            "regenerating sizing and capacity results.",
            flush=True,
        )
    (output_dir / "tree_envelopes.json").write_text(json.dumps(
        {species: trees[species] for species in species_names}, indent=2
    ), encoding="utf-8")
    records: list[dict[str, Any]] = []

    for species in species_names:
        species_dir = output_dir / _slug(species)
        model_dir = species_dir / "reference_models"
        results_path = model_dir / "analysis_results.json"
        if cache_is_current and results_path.is_file():
            models = {
                topology: json.loads((model_dir / f"{topology}.json").read_text(encoding="utf-8"))
                for topology in topologies
            }
            results = json.loads(results_path.read_text(encoding="utf-8"))
            print(f"{species}: reused reference sizing.", flush=True)
        else:
            print(f"{species}: sizing reference topologies once...", flush=True)
            models = build_models(
                topologies, span_m=SPAN_M, rise_span_ratio=RISE_SPAN_RATIO,
                top_chord_load_kN_per_m=TOP_CHORD_LOAD_KN_PER_M,
                bottom_chord_load_kN_per_m=BOTTOM_CHORD_LOAD_KN_PER_M,
                fea_material=material_for_species(species),
            )
            write_models(models, model_dir)
            results = analyze_models(models)
            write_analysis_results(results, model_dir)

        for envelope in envelopes:
            case_dir = species_dir / envelope
            record_path = case_dir / "capacity_records.json"
            if cache_is_current and record_path.is_file():
                records.extend(json.loads(record_path.read_text(encoding="utf-8")))
                print(f"  {envelope}: reused capacity records.", flush=True)
                continue
            print(f"  {envelope}: inventory and cutting optimization...", flush=True)
            inventory = make_tree_board_inventory(
                trees[species][envelope], species_name=species, scenario=envelope,
                log_length_m=LOG_LENGTH_M, kerf_mm=KERF_MM,
                thickness_mm=BOARD_THICKNESS_MM, material_source="nds",
            )
            case_dir.mkdir(parents=True, exist_ok=True)
            inventory_path = case_dir / "inventory.json"
            inventory_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
            compatibility_dir = case_dir / "compatibility"
            production_dir = case_dir / "production_capacity"
            validation_dir = case_dir / "selected_stock_validation"
            compatible = write_compatibility_reports(
                models, results, inventory_path, compatibility_dir,
                trim_allowance_m=.05, effective_length_factor=1.0,
            )
            write_production_capacity_reports(
                compatible, compatibility_dir, production_dir,
                maximum_trusses=maximum_trusses,
                production_time_limit_s=production_time_limit_s,
            )
            write_selected_stock_validation_reports(
                {name: models[name] for name in compatible}, compatibility_dir,
                production_dir, validation_dir,
                verify_with_karamba=verify_selected_stock,
            )
            case_records = _records_for_case(
                species=species, envelope=envelope, tree=trees[species][envelope],
                topologies=topologies, production_dir=production_dir,
                validation_dir=validation_dir,
            )
            record_path.write_text(json.dumps(case_records, indent=2), encoding="utf-8")
            records.extend(case_records)

    (output_dir / "capacity_comparison.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    with (output_dir / "capacity_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]) if records else ["species", "tree_envelope", "topology"])
        writer.writeheader()
        writer.writerows(records)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    render(records, plot_output, species_names=species_names, topologies=topologies, envelopes=envelopes)
    print(f"Wrote comparison data: {(output_dir / 'capacity_comparison.csv').resolve()}")
    print(f"Wrote comparison plot: {plot_output.resolve()}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", nargs="+", choices=included_species(), default=list(DEFAULT_SPECIES))
    parser.add_argument("--topologies", nargs="+", choices=sorted(TOPOLOGY_FACTORIES), default=list(DEFAULT_TOPOLOGIES))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--plot-output", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--stations", type=int, default=101)
    parser.add_argument("--maximum-trusses", type=int, default=None)
    parser.add_argument("--production-time-limit-s", type=float, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--verify-selected-stock", action="store_true")
    parser.add_argument("--maximum-only", action="store_true", help="Run only maximum published tree dimensions.")
    parser.add_argument("--morphology-plot", type=Path, default=None,
                        help="Optional maximum-dimension plot with the colour-matched tree morphologies at right.")
    parser.add_argument("--representative-plot", type=Path, default=None,
                        help="Optional compact plot for the nine representative NDS species.")
    args = parser.parse_args()
    envelopes = ("maximum",) if args.maximum_only else ("minimum", "maximum")
    records = run_study(
        species_names=args.species, topologies=args.topologies,
        output_dir=args.output_dir, plot_output=args.plot_output,
        stations=args.stations, maximum_trusses=args.maximum_trusses,
        production_time_limit_s=args.production_time_limit_s,
        reuse_existing=args.reuse_existing,
        verify_selected_stock=args.verify_selected_stock, envelopes=envelopes,
    )
    if args.morphology_plot is not None:
        if "maximum" not in envelopes:
            raise ValueError("--morphology-plot requires maximum-dimension records.")
        plotted_species = [species for species in args.species if species not in FIGURE_EXCLUDED_SPECIES]
        render_maximum_morphology_capacity(
            records, args.morphology_plot, species_names=plotted_species,
            topologies=args.topologies, trees=extreme_tree_geometries(stations=args.stations),
        )
        print(f"Wrote morphology plot: {args.morphology_plot.resolve()}")
    if args.representative_plot is not None:
        if "maximum" not in envelopes:
            raise ValueError("--representative-plot requires maximum-dimension records.")
        render_representative_maximum_capacity(
            records, args.representative_plot, topologies=args.topologies,
            trees=extreme_tree_geometries(stations=args.stations),
        )
        print(f"Wrote representative plot: {args.representative_plot.resolve()}")


if __name__ == "__main__":
    main()
