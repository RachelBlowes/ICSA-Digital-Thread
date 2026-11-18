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
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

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


DEFAULT_OUTPUT_DIR = Path("outputs/representative_species_decile_capacity_violin")
DEFAULT_PLOT = Path("Figure References/representative_species_decile_capacity_violin.svg")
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


def render(records: list[dict[str, Any]], output: Path, *, topologies: list[str]) -> None:
    """Render grouped species violins for the eleven correlated scale samples."""
    species_names = list(REPRESENTATIVE_SPECIES)
    colors = {
        species: NDS_GROUP_COLORS[REPRESENTATIVE_GROUP_LABELS[species]]
        for species in species_names
    }
    figure = plt.figure(figsize=(11.7 / 2.54, 15.2 / 2.54), facecolor="white")
    axis = figure.add_axes((.10, .16, .85, .65))
    positions = np.arange(len(topologies), dtype=float)
    violin_width = .82 / len(species_names)
    for species_index, species in enumerate(species_names):
        offset = (species_index - (len(species_names) - 1) / 2) * violin_width
        for topology_index, topology in enumerate(topologies):
            values = [
                row["structurally_validated_truss_count"] for row in records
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
                body.set_alpha(.82)
            for key in ("cmedians", "cbars", "cmins", "cmaxes"):
                if key in violin:
                    violin[key].set_color(INK)
                    violin[key].set_linewidth(.35)
    axis.set_xticks(positions, [name.replace("_", " ").title() for name in topologies])
    axis.set_ylabel("complete trusses from one tree", color=INK, fontsize=8)
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(axis="y", color="#D9E7EC", linewidth=.7)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(axis="x", labelsize=8, pad=2)
    axis.tick_params(axis="y", labelsize=8)
    _draw_topology_icons(figure, axis, topologies)

    handles = [Patch(facecolor=colors[species], label=species) for species in species_names]
    figure.legend(handles=handles, ncols=3, frameon=False, loc="upper center",
                  bbox_to_anchor=(.5, .875), fontsize=6.1, columnspacing=1.1,
                  handlelength=1.2, handletextpad=.35)
    figure.suptitle("TREE SCALE: REPRESENTATIVE NDS SPECIES PRODUCTION CAPACITY", x=.5, y=.975,
                     color=INK, fontsize=8, fontweight="bold")
    figure.text(.5, .940,
                "Each violin shows eleven correlated tree scales, with u = 0.0, 0.1, …, 1.0; colour identifies the representative NDS species group.",
                ha="center", color=MUTED, fontsize=6.6)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, facecolor="white")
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
    parser.add_argument("--stations", type=int, default=101)
    parser.add_argument("--maximum-trusses", type=int, default=None)
    parser.add_argument("--production-time-limit-s", type=float, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    run_study(topologies=args.topologies, output_dir=args.output_dir, plot_output=args.plot_output,
              stations=args.stations, maximum_trusses=args.maximum_trusses,
              production_time_limit_s=args.production_time_limit_s, reuse_existing=args.reuse_existing)


if __name__ == "__main__":
    main()
