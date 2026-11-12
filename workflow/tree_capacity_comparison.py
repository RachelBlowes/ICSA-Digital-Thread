"""Batch tree-sample production study and grouped topology-capacity plot.

Run from the repository root, for example::

    python -m workflow.tree_capacity_comparison

The study keeps each species in its own output directory. A plotted capacity
is zero whenever its selected-section equivalence audit does not pass.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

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
    write_production_capacity_reports,
    write_selected_stock_validation_reports,
    write_models,
)
from workflow.nds_materials import included_species, material_for_species
from workflow.topologies import DEFAULT_TOPOLOGIES, TOPOLOGY_FACTORIES
from workflow.tree_inventory import make_tree_board_inventory
from workflow.tree_taper import comparison_tree_geometries


DEFAULT_OUTPUT_DIR = Path("outputs/tree_capacity_comparison")
DEFAULT_PLOT = Path("outputs/visualizations/tree_topology_capacity.svg")
INK = "#000000"
MUTED = "#000000"
COLORS = ("#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499")


def _slug(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _records_for_species(
    species: str,
    topologies: list[str],
    production_dir: Path,
    validation_dir: Path,
) -> list[dict[str, Any]]:
    """Return one explicit plotted record per topology, including zeros."""
    records = []
    for topology in topologies:
        production = _read_json(production_dir / f"{topology}.json")
        validation = _read_json(validation_dir / f"{topology}.json")
        produced = int((production or {}).get("summary", {}).get("proved_feasible_truss_count", 0))
        validation_status = (validation or {}).get("status", "not_run")
        valid = validation_status == "passed"
        if production is None:
            status = "no_compatible_stock_or_production_error"
        elif not valid:
            status = "structurally_infeasible" if validation_status == "failed" else f"validation_{validation_status}"
        else:
            status = "passed"
        records.append({
            "species": species,
            "topology": topology,
            "produced_before_validation": produced,
            "plotted_truss_count": produced if valid else 0,
            "selected_stock_validation_status": validation_status,
            "status": status,
            "capacity_type": (production or {}).get("capacity_type"),
        })
    return records


def render(records: list[dict[str, Any]], output: Path) -> None:
    """Render a grouped horizontal bar chart with invalid designs held at zero."""
    species = list(dict.fromkeys(record["species"] for record in records))
    topologies = list(dict.fromkeys(record["topology"] for record in records))
    lookup = {(record["species"], record["topology"]): record for record in records}
    y = np.arange(len(species))
    bar_height = 0.76 / max(1, len(topologies))
    figure, axis = plt.subplots(figsize=(15, max(9, 0.42 * len(species) + 2.3)), facecolor="white")

    for index, topology in enumerate(topologies):
        offset = (index - (len(topologies) - 1) / 2) * bar_height
        values = [lookup[(name, topology)]["plotted_truss_count"] for name in species]
        axis.barh(y + offset, values, height=bar_height * 0.92, color=COLORS[index % len(COLORS)], label=topology.replace("_", " ").title())
        # A red marker makes an otherwise invisible zero explicitly legible as
        # a selected-section-equivalence failure, rather than no material.
        invalid = [
            row for row, name in enumerate(species)
            if lookup[(name, topology)]["status"] == "structurally_infeasible"
        ]
        if invalid:
            axis.scatter(np.zeros(len(invalid)), y[invalid] + offset, marker="x", s=22, linewidths=1.1, color="#CC6677", zorder=4)

    axis.set_yticks(y, species)
    axis.invert_yaxis()
    axis.set_xlabel("complete trusses from one sampled tree", color=INK)
    axis.set_title("STRUCTURALLY VALIDATED TRUSS PRODUCTION BY SAMPLED TREE", loc="left", color=INK, fontweight="bold", pad=16)
    axis.text(0, 1.01, "Bars use species-specific NDS material records for CSV-included species. Red × = a production plan existed, but its selected sections did not meet the Karamba sizing target; plotted capacity is zero.", transform=axis.transAxes, color=MUTED, fontsize=8.5, va="bottom")
    axis.grid(axis="x", color="#88CCEE", linewidth=0.7)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.legend(ncols=min(3, len(topologies)), frameon=False, loc="lower right", fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def run_study(
    *,
    species_names: list[str],
    topologies: list[str],
    output_dir: Path,
    plot_output: Path,
    seed: int,
    stations: int,
    maximum_trusses: int | None,
    production_time_limit_s: float | None,
    reuse_existing: bool,
    verify_selected_stock: bool = False,
) -> list[dict[str, Any]]:
    """Run the complete species-specific pipeline and write comparison data."""
    unsupported = sorted(set(species_names).difference(included_species()))
    if unsupported:
        raise ValueError(
            "NDS comparison accepts only CSV-included species: "
            + ", ".join(unsupported)
        )
    trees = comparison_tree_geometries(seed=seed, stations=stations)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tree_samples.json").write_text(json.dumps(trees, indent=2), encoding="utf-8")
    records: list[dict[str, Any]] = []

    for species in species_names:
        print(f"\n=== {species} ===", flush=True)
        species_dir = output_dir / _slug(species)
        inventory_path = species_dir / "inventory.json"
        model_dir = species_dir / "models"
        compatibility_dir = model_dir / "compatibility"
        production_dir = model_dir / "production_capacity"
        validation_dir = model_dir / "selected_stock_validation"
        report_path = species_dir / "capacity_records.json"

        if reuse_existing and report_path.is_file():
            records.extend(json.loads(report_path.read_text(encoding="utf-8")))
            print("Reused existing records.", flush=True)
            continue

        material = material_for_species(species)
        inventory = make_tree_board_inventory(
            trees[species]["sampled"], species_name=species, scenario="sampled",
            log_length_m=LOG_LENGTH_M, kerf_mm=KERF_MM,
            thickness_mm=BOARD_THICKNESS_MM, material_source="nds",
        )
        species_dir.mkdir(parents=True, exist_ok=True)
        inventory_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
        models = build_models(
            topologies, span_m=SPAN_M, rise_span_ratio=RISE_SPAN_RATIO,
            top_chord_load_kN_per_m=TOP_CHORD_LOAD_KN_PER_M,
            bottom_chord_load_kN_per_m=BOTTOM_CHORD_LOAD_KN_PER_M,
            fea_material=material,
        )
        write_models(models, model_dir)
        results = analyze_models(models)
        write_analysis_results(results, model_dir)
        compatible = write_compatibility_reports(
            models, results, inventory_path, compatibility_dir,
            trim_allowance_m=0.05, effective_length_factor=1.0,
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
        species_records = _records_for_species(species, topologies, production_dir, validation_dir)
        report_path.write_text(json.dumps(species_records, indent=2), encoding="utf-8")
        records.extend(species_records)

    (output_dir / "capacity_comparison.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    with (output_dir / "capacity_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]) if records else ["species", "topology"])
        writer.writeheader()
        writer.writerows(records)
    render(records, plot_output)
    print(f"Wrote comparison data: {(output_dir / 'capacity_comparison.csv').resolve()}")
    print(f"Wrote comparison plot: {plot_output.resolve()}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--species", nargs="+", choices=included_species(),
        default=list(included_species()),
        help="NDS-included sampled species to include (default: all CSV rows marked Y)",
    )
    parser.add_argument("--topologies", nargs="+", choices=sorted(TOPOLOGY_FACTORIES), default=list(DEFAULT_TOPOLOGIES))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--plot-output", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--seed", type=int, default=78)
    parser.add_argument("--stations", type=int, default=101)
    parser.add_argument("--maximum-trusses", type=int, default=None)
    parser.add_argument("--production-time-limit-s", type=float, default=None)
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse completed per-species capacity records instead of rerunning them")
    parser.add_argument("--verify-selected-stock", action="store_true", help="Run an optional second Karamba audit for each selected-stock truss")
    args = parser.parse_args()
    run_study(
        species_names=args.species, topologies=args.topologies, output_dir=args.output_dir,
        plot_output=args.plot_output, seed=args.seed, stations=args.stations,
        maximum_trusses=args.maximum_trusses, production_time_limit_s=args.production_time_limit_s,
        reuse_existing=args.reuse_existing, verify_selected_stock=args.verify_selected_stock,
    )


if __name__ == "__main__":
    main()
