"""Decile-scale production-capacity study for representative NDS species.

Eleven deterministic, correlated tree scales are evaluated for every selected
species.  The scale percentile ``u`` runs at 0.0, 0.1, ..., 1.0, interpolating
DBH, total height, and crown-base height together.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

from main import (
    BOTTOM_CHORD_LOAD_KN_PER_M, BOARD_THICKNESS_MM, KERF_MM, LOG_LENGTH_M,
    RISE_SPAN_RATIO, SPAN_M, TOP_CHORD_LOAD_KN_PER_M, analyze_models,
    build_models, write_analysis_results, write_compatibility_reports,
    write_models, write_production_capacity_reports,
    write_selected_stock_validation_reports,
)
from workflow.nds_materials import material_for_species
from workflow.topologies import DEFAULT_TOPOLOGIES, TOPOLOGY_FACTORIES, make_topology
from workflow.tree_dimension_capacity_comparison import (
    NDS_GROUP_COLORS, REPRESENTATIVE_GROUP_LABELS, REPRESENTATIVE_SPECIES,
)
from workflow.tree_inventory import make_tree_board_inventory
from workflow.tree_taper import SPECIES, tree_geometry_from_dimensions
from workflow.visualize_nds_material_groups import PROPERTIES, group_material_records


DEFAULT_OUTPUT_DIR = Path("outputs/representative_species_decile_capacity_violin")
DEFAULT_PLOT = Path("Figure References/representative_species_decile_capacity_violin.svg")
DEFAULT_MASS_PLOT = Path("Figure References/representative_species_decile_capacity_violin_mass.svg")
GRID_PERCENTILES = tuple(index / 10 for index in range(11))
INK = "#000000"
MUTED = "#000000"


def _slug(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _tree_at_percentile(species: str, u: float, *, stations: int) -> dict[str, Any]:
    """Create one deterministic correlated-dimension taper tree at percentile u."""
    if not 0.0 <= u <= 1.0:
        raise ValueError("u must lie between zero and one")
    parameters = SPECIES[species]
    dimensions = {
        "dbh_cm": parameters.min_dbh_cm + u * (parameters.max_dbh_cm - parameters.min_dbh_cm),
        "total_height_m": parameters.min_height_m + u * (parameters.max_height_m - parameters.min_height_m),
        "crown_base_m": parameters.min_crown_base_m + u * (parameters.max_crown_base_m - parameters.min_crown_base_m),
        "crown_base_interpolation_fraction": u,
    }
    return tree_geometry_from_dimensions(species, dimensions=dimensions, stations=stations)


def _modeled_stem_volume_m3(species: str, u: float) -> float:
    """Return volume of the full taper-model stem at percentile u."""
    tree = _tree_at_percentile(species, u, stations=101)
    stations = tree["stem_stations"]
    heights = np.asarray([float(station["height_m"]) for station in stations])
    radii = np.asarray([float(station["radius_m"]) for station in stations])
    stem_volume_m3 = float(np.trapezoid(np.pi * radii ** 2, heights))
    return stem_volume_m3


def _modeled_stem_mass_tonnes(species: str, u: float) -> float:
    """Return full modeled stem mass in tonnes using oven-dry specific gravity."""
    density_kg_m3 = 1000.0 * float(material_for_species(species)["specific_gravity_oven_dry"])
    return _modeled_stem_volume_m3(species, u) * density_kg_m3 / 1000.0


def _records_for_case(
    species: str, sample_index: int, u: float, tree: dict[str, Any], topologies: list[str],
    production_dir: Path, validation_dir: Path,
) -> list[dict[str, Any]]:
    dimensions = tree["sampled_dimensions"]
    records: list[dict[str, Any]] = []
    for topology in topologies:
        production = _read(production_dir / f"{topology}.json")
        validation = _read(validation_dir / f"{topology}.json")
        produced = int((production or {}).get("summary", {}).get("proved_feasible_truss_count", 0))
        validation_status = (validation or {}).get("status", "not_run")
        valid = validation_status == "passed"
        records.append({
            "species": species, "sample_index": sample_index, "u": u,
            "topology": topology, "dbh_cm": float(dimensions["dbh_cm"]),
            "height_m": float(dimensions["total_height_m"]),
            "crown_base_m": float(dimensions["crown_base_m"]),
            "produced_before_validation": produced,
            "structurally_validated_truss_count": produced if valid else 0,
            "selected_stock_validation_status": validation_status,
            "status": "passed" if valid else "structurally_infeasible",
            "capacity_type": (production or {}).get("capacity_type"),
        })
    return records


def _draw_topology_icons(figure: Any, axis: Any, topologies: list[str]) -> None:
    bounds = axis.get_position()
    icon_width = bounds.width / len(topologies) * .64
    for index, topology in enumerate(topologies):
        icon_axis = figure.add_axes((
            bounds.x0 + bounds.width * (index + .5) / len(topologies) - icon_width / 2,
            .165, icon_width, .042,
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


def render(
    records: list[dict[str, Any]], output: Path, *, topologies: list[str],
    normalization: str = "volume", show_sample_points: bool = False,
) -> None:
    """Render grouped species violins for the eleven correlated scale samples."""
    species_names = list(REPRESENTATIVE_SPECIES)
    colors = {
        species: NDS_GROUP_COLORS[REPRESENTATIVE_GROUP_LABELS[species]]
        for species in species_names
    }
    figure = plt.figure(figsize=(11.7 / 2.54, 12.5 / 2.54), facecolor="white")
    axis = figure.add_axes((.10, .24, .85, .32))
    positions = np.arange(len(topologies), dtype=float)
    violin_width = .82 / len(species_names)
    if normalization not in {"volume", "mass"}:
        raise ValueError("normalization must be 'volume' or 'mass'")
    normalizers = {
        (species, round(float(row["u"]), 6)): (
            _modeled_stem_volume_m3(species, float(row["u"]))
            if normalization == "volume" else _modeled_stem_mass_tonnes(species, float(row["u"]))
        )
        for species in species_names
        for row in records if row["species"] == species
    }
    for species_index, species in enumerate(species_names):
        offset = (species_index - (len(species_names) - 1) / 2) * violin_width
        for topology_index, topology in enumerate(topologies):
            values = [
                row["structurally_validated_truss_count"] / normalizers[(species, round(float(row["u"]), 6))]
                for row in records
                if row["species"] == species and row["topology"] == topology
            ]
            if len(values) != len(GRID_PERCENTILES):
                raise ValueError(f"Expected {len(GRID_PERCENTILES)} grid samples for {species} / {topology}; found {len(values)}")
            violin = axis.violinplot(
                [values], positions=[positions[topology_index] + offset], widths=violin_width * .92,
                showmeans=False, showmedians=True, showextrema=True,
            )
            for body in violin["bodies"]:
                body.set_facecolor(colors[species])
                body.set_edgecolor("white")
                body.set_linewidth(.25)
                body.set_alpha(.50)
            for key in ("cmedians", "cbars", "cmins", "cmaxes"):
                if key in violin:
                    violin[key].set_color(INK)
                    violin[key].set_linewidth(.35)
            if show_sample_points:
                axis.scatter(np.full(len(values), positions[topology_index] + offset), values,
                             s=5.0625, facecolor=to_rgba(colors[species], .50),
                             edgecolor=to_rgba(INK, .50), linewidth=.28, zorder=4)
    axis.set_xticks(positions, [name.replace("_", " ").title() for name in topologies])
    axis.set_ylabel(
        "complete trusses per m³ of modeled stem" if normalization == "volume"
        else "complete trusses per tonne of modeled stem",
        color=INK, fontsize=8,
    )
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis="y", color=INK, alpha=.30, linewidth=.25)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for spine_name in ("left", "bottom"):
        axis.spines[spine_name].set_visible(True)
        axis.spines[spine_name].set_color(INK)
        axis.spines[spine_name].set_linewidth(.65)
    axis.tick_params(axis="x", labelsize=8, pad=2, length=0)
    axis.tick_params(axis="y", labelsize=8, length=2.5, width=.25, color=INK)
    axis.text(.012, .982, "c", transform=axis.transAxes, ha="left", va="top",
              color=INK, fontsize=8, fontweight="bold", zorder=6)
    _draw_topology_icons(figure, axis, topologies)

    # The morphology key overlays published minimum and maximum envelopes for
    # each representative species.  The opaque silhouette is minimum scale;
    # the transparent silhouette is maximum scale.
    short_labels = {
        "Loblolly pine": "Loblolly\npine", "White pine": "White\npine",
        "Bald cypress": "Bald\ncypress", "Red maple": "Red\nmaple",
        "Hickory": "Hickory", "Yellow-poplar": "Yellow-\npoplar",
        "White oak": "White\noak", "Southern red oak": "Southern\nred oak",
        "Northern red oak": "Northern\nred oak",
    }
    group_records = group_material_records()
    # Fc-perpendicular is retained in the material registry but excluded here:
    # this workflow has no perpendicular-to-grain compression check.
    property_keys = [key for key, _, _ in PROPERTIES if key != "Fc_compression_perpendicular"]
    angles = np.linspace(0, 2 * np.pi, len(property_keys), endpoint=False)
    closed_angles = np.append(angles, angles[0])
    group_values = {
        group: np.asarray([
            float(
                record["material"]["specific_gravity_oven_dry"]
                if key == "specific_gravity_oven_dry"
                else record["material"]["clear_wood_screening_values_MPa"][key]
            )
            for key in property_keys
        ])
        for group, record in group_records.items()
    }
    property_maxima = np.max(np.asarray(list(group_values.values())), axis=0)
    # One labeled radar at left serves as the shared axis key for the nine
    # compact species profiles.
    radar_key = figure.add_axes((.039, .573, .081, .063), projection="polar")
    radar_key.plot(closed_angles, np.ones(len(closed_angles)), color=INK, linewidth=.35)
    radar_key.set_theta_offset(np.pi / 2)
    radar_key.set_theta_direction(-1)
    radar_key.set_xticks(
        angles, ("Fb", "Ft∥", "Fv∥", "Fc∥", "E", "S.G."),
        fontsize=3.3, fontfamily="DejaVu Sans", color=INK,
    )
    radar_key.tick_params(axis="x", pad=0)
    radar_key.set_yticks((.25, .5, .75, 1.0), ("", "", "", ""))
    radar_key.set_ylim(0, 1)
    radar_key.yaxis.grid(color=INK, alpha=.30, linewidth=.25)
    radar_key.xaxis.grid(color=INK, alpha=.30, linewidth=.25)
    radar_key.spines["polar"].set_color(INK)
    radar_key.spines["polar"].set_linewidth(.35)
    radar_key.set_title("axes", fontsize=3.7, color=INK, pad=1)
    radar_key.set_visible(False)
    tree_left, tree_width = .080, .860 / len(species_names)
    maximum_trees = {
        species: _tree_at_percentile(species, 1.0, stations=101)
        for species in species_names
    }
    shared_maximum_radius = max(
        float(station["radius_m"])
        for tree in maximum_trees.values() for station in tree["stem_stations"]
    )
    shared_maximum_height = max(
        float(tree["sampled_dimensions"]["total_height_m"])
        for tree in maximum_trees.values()
    )
    for index, species in enumerate(species_names):
        x_position = tree_left + index * tree_width
        tree_axis = figure.add_axes((x_position, .755, tree_width * .86, .200))
        minimum = _tree_at_percentile(species, 0.0, stations=101)
        maximum = maximum_trees[species]
        for tree, alpha, linewidth in ((maximum, .40, .5), (minimum, 1.0, .5)):
            stations = tree["stem_stations"]
            heights = np.asarray([float(station["height_m"]) for station in stations])
            radii = np.asarray([float(station["radius_m"]) for station in stations])
            tree_axis.fill_betweenx(heights, -radii, radii,
                                    facecolor=to_rgba(colors[species], alpha),
                                    edgecolor=to_rgba(colors[species], 1.0), linewidth=linewidth)
            tree_axis.axhline(float(tree["sampled_dimensions"]["crown_base_m"]), color=INK,
                              linewidth=.4, linestyle="--", alpha=.30)
        tree_axis.set_xlim(-shared_maximum_radius * 7.2, shared_maximum_radius * 7.2)
        tree_axis.set_ylim(0, shared_maximum_height * 1.06)
        tree_axis.set_aspect("equal")
        tree_axis.axis("off")
        group = REPRESENTATIVE_GROUP_LABELS[species]
        tree_axis.text(.5, -.03, short_labels[species], transform=tree_axis.transAxes,
                       ha="center", va="top",
                       fontsize=7 if species in {"Northern red oak", "Southern red oak"} else 8,
                       color=INK)
        radar_values = group_values[group] / property_maxima
        radar_axis = figure.add_axes((x_position + tree_width * .08, .610, tree_width * .70, .070), projection="polar")
        radar_axis.plot(closed_angles, np.append(radar_values, radar_values[0]), color=colors[species], linewidth=.5)
        radar_axis.fill(closed_angles, np.append(radar_values, radar_values[0]), color=colors[species], alpha=.28)
        radar_axis.set_theta_offset(np.pi / 2)
        radar_axis.set_theta_direction(-1)
        if index == 0:
            radar_axis.set_xticks(
                angles, ("Fb", "Ft\u2225", "Fv\u2225", "Fc\u2225", "E", "S.G."),
                fontsize=4.2, fontfamily="DejaVu Sans", color=INK,
            )
            radar_axis.tick_params(axis="x", pad=-4)
        else:
            radar_axis.set_xticks(angles, ("",) * len(angles))
        radar_axis.set_yticks((.25, .5, .75, 1.0), ("", "", "", ""))
        radar_axis.set_ylim(0, 1)
        radar_axis.yaxis.grid(color=INK, alpha=.30, linewidth=.25)
        radar_axis.xaxis.grid(color=INK, alpha=.30, linewidth=.25)
        radar_axis.spines["polar"].set_color(INK)
        radar_axis.spines["polar"].set_linewidth(.35)
    figure.text(.026, .885, "a", color=INK, fontsize=8, fontweight="bold")
    figure.text(.026, .665, "b", color=INK, fontsize=8, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_options: dict[str, Any] = {"dpi": 200, "facecolor": "white"}
    if normalization == "mass":
        # Preserve the 11.7 cm page width and all plotted scales while removing
        # the unused lower margin beneath the raised topology icons.
        width, height = figure.get_size_inches()
        lower_crop_in = .55
        save_options["bbox_inches"] = Bbox.from_bounds(0, lower_crop_in, width, height - lower_crop_in)
    figure.savefig(output, **save_options)
    plt.close(figure)


def run_study(
    *, topologies: list[str], output_dir: Path, plot_output: Path, stations: int,
    maximum_trusses: int | None, production_time_limit_s: float | None,
    reuse_existing: bool,
) -> list[dict[str, Any]]:
    """Evaluate the eleven requested correlated decile tree scales."""
    percentiles = GRID_PERCENTILES
    output_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    for species in REPRESENTATIVE_SPECIES:
        print(f"\n=== {species}: sizing reference topologies once ===", flush=True)
        species_dir = output_dir / _slug(species)
        model_dir = species_dir / "reference_models"
        results_path = model_dir / "analysis_results.json"
        if reuse_existing and results_path.is_file():
            models = {topology: json.loads((model_dir / f"{topology}.json").read_text(encoding="utf-8")) for topology in topologies}
            results = json.loads(results_path.read_text(encoding="utf-8"))
        else:
            models = build_models(
                topologies, span_m=SPAN_M, rise_span_ratio=RISE_SPAN_RATIO,
                top_chord_load_kN_per_m=TOP_CHORD_LOAD_KN_PER_M,
                bottom_chord_load_kN_per_m=BOTTOM_CHORD_LOAD_KN_PER_M,
                fea_material=material_for_species(species),
            )
            write_models(models, model_dir)
            results = analyze_models(models)
            write_analysis_results(results, model_dir)
        for sample_index, u in enumerate(percentiles, start=1):
            case_dir = species_dir / f"u_{sample_index:02d}"
            record_path = case_dir / "capacity_records.json"
            if reuse_existing and record_path.is_file():
                all_records.extend(json.loads(record_path.read_text(encoding="utf-8")))
                continue
            print(f"{species}: u={u:.1f} ({sample_index}/{len(percentiles)})", flush=True)
            tree = _tree_at_percentile(species, float(u), stations=stations)
            inventory = make_tree_board_inventory(
                tree, species_name=species, scenario=f"grid_u_{u:.4f}",
                log_length_m=LOG_LENGTH_M, kerf_mm=KERF_MM,
                thickness_mm=BOARD_THICKNESS_MM, material_source="nds",
            )
            case_dir.mkdir(parents=True, exist_ok=True)
            inventory_path = case_dir / "inventory.json"
            inventory_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
            compatibility_dir = case_dir / "compatibility"
            production_dir = case_dir / "production_capacity"
            validation_dir = case_dir / "selected_stock_validation"
            compatible = write_compatibility_reports(models, results, inventory_path, compatibility_dir,
                                                     trim_allowance_m=.05, effective_length_factor=1.0)
            write_production_capacity_reports(compatible, compatibility_dir, production_dir,
                                              maximum_trusses=maximum_trusses,
                                              production_time_limit_s=production_time_limit_s)
            write_selected_stock_validation_reports({name: models[name] for name in compatible}, compatibility_dir,
                                                    production_dir, validation_dir)
            rows = _records_for_case(species, sample_index, float(u), tree, topologies, production_dir, validation_dir)
            record_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            all_records.extend(rows)
    (output_dir / "capacity_grid_distribution.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    with (output_dir / "capacity_grid_distribution.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_records[0]))
        writer.writeheader()
        writer.writerows(all_records)
    render(all_records, plot_output, topologies=topologies)
    print(f"Wrote grid study: {(output_dir / 'capacity_grid_distribution.csv').resolve()}")
    print(f"Wrote violin plot: {plot_output.resolve()}")
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topologies", nargs="+", choices=sorted(TOPOLOGY_FACTORIES), default=list(DEFAULT_TOPOLOGIES))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--plot-output", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--normalization", choices=("volume", "mass"), default="volume")
    parser.add_argument("--show-sample-points", action="store_true")
    parser.add_argument("--stations", type=int, default=101)
    parser.add_argument("--maximum-trusses", type=int, default=None)
    parser.add_argument("--production-time-limit-s", type=float, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    records = run_study(topologies=args.topologies, output_dir=args.output_dir, plot_output=args.plot_output,
                        stations=args.stations, maximum_trusses=args.maximum_trusses,
                        production_time_limit_s=args.production_time_limit_s, reuse_existing=args.reuse_existing)
    if args.normalization != "volume" or args.show_sample_points:
        render(records, args.plot_output, topologies=args.topologies,
               normalization=args.normalization, show_sample_points=args.show_sample_points)


if __name__ == "__main__":
    main()
