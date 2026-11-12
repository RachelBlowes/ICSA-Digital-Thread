"""Monte Carlo tree-to-truss capacity study with species/topology violin plots.

Example::

    python -m workflow.tree_capacity_distribution --samples 25

Initial Karamba section sizing is run once per species and reused for every
tree realization. Every realization still receives its own slab inventory,
cutting optimization, and selected-section equivalence audit.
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
from workflow.tree_taper import sample_tree_geometry


DEFAULT_OUTPUT_DIR = Path("outputs/tree_capacity_distribution")
DEFAULT_PLOT = Path("outputs/visualizations/tree_topology_capacity_violin.svg")
COLORS = ("#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499")
INK = "#000000"
MUTED = "#000000"


def _slug(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _stable_seed(base_seed: int, species_index: int, sample_index: int) -> int:
    """Give each species/sample pair a reproducible independent stream."""
    return base_seed + species_index * 100_000 + sample_index


def _sample_records(
    species: str,
    sample_index: int,
    tree: dict[str, Any],
    topologies: list[str],
    production_dir: Path,
    validation_dir: Path,
) -> list[dict[str, Any]]:
    dimensions = tree["sampled_dimensions"]
    records = []
    for topology in topologies:
        production = _read(production_dir / f"{topology}.json")
        validation = _read(validation_dir / f"{topology}.json")
        pre_validation = int((production or {}).get("summary", {}).get("proved_feasible_truss_count", 0))
        validation_status = (validation or {}).get("status", "not_run")
        structurally_valid = validation_status == "passed"
        records.append({
            "species": species,
            "sample_index": sample_index,
            "topology": topology,
            "dbh_cm": float(dimensions["dbh_cm"]),
            "height_m": float(dimensions["total_height_m"]),
            "crown_base_m": float(dimensions["crown_base_m"]),
            "produced_before_validation": pre_validation,
            # This is intentionally the plotted variable: every structural
            # validation failure participates in the distribution as zero.
            "structurally_validated_truss_count": pre_validation if structurally_valid else 0,
            "selected_stock_validation_status": validation_status,
            "status": "passed" if structurally_valid else (
                "structurally_infeasible" if validation_status == "failed" else f"validation_{validation_status}"
            ),
            "capacity_type": (production or {}).get("capacity_type"),
        })
    return records


def render(records: list[dict[str, Any]], output: Path) -> None:
    """Draw one violin panel per topology; zero includes failed validation."""
    species = list(dict.fromkeys(row["species"] for row in records))
    topologies = list(dict.fromkeys(row["topology"] for row in records))
    figure, axes = plt.subplots(2, 3, figsize=(25, 14), sharey=True, facecolor="white")
    axes = axes.ravel()
    for index, topology in enumerate(topologies):
        axis = axes[index]
        series = [
            [row["structurally_validated_truss_count"] for row in records if row["species"] == name and row["topology"] == topology]
            for name in species
        ]
        violins = axis.violinplot(series, positions=np.arange(1, len(species) + 1), widths=0.82,
                                  showmedians=True, showextrema=True)
        for body in violins["bodies"]:
            body.set_facecolor(COLORS[index % len(COLORS)])
            body.set_edgecolor("white")
            body.set_alpha(0.80)
        for key in ("cmedians", "cbars", "cmins", "cmaxes"):
            if key in violins:
                violins[key].set_color(INK)
                violins[key].set_linewidth(0.8)
        axis.set_title(topology.replace("_", " ").title(), loc="left", color=INK, fontweight="bold")
        axis.set_xticks(np.arange(1, len(species) + 1), species, rotation=62, ha="right", fontsize=7)
        axis.grid(axis="y", color="#88CCEE", linewidth=0.7)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(False)
        if index % 3 == 0:
            axis.set_ylabel("structurally validated complete trusses")
    for axis in axes[len(topologies):]:
        axis.axis("off")
    figure.suptitle("TREE-SAMPLE VARIABILITY IN STRUCTURALLY VALIDATED TRUSS CAPACITY", x=0.02, ha="left", color=INK, fontsize=18, fontweight="bold")
    figure.text(0.02, 0.945, "One violin per species. Each point comes from a separate sampled taper tree, inventory, cutting solve, and selected-section equivalence audit. Failed checks contribute zero.", color=MUTED, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def run_study(
    *,
    species_names: list[str],
    topologies: list[str],
    samples: int,
    output_dir: Path,
    plot_output: Path,
    seed: int,
    stations: int,
    maximum_trusses: int | None,
    production_time_limit_s: float | None,
    reuse_existing: bool,
    verify_selected_stock: bool = False,
) -> list[dict[str, Any]]:
    if samples < 2:
        raise ValueError("At least two tree samples per species are required for a violin plot.")
    unsupported = sorted(set(species_names).difference(included_species()))
    if unsupported:
        raise ValueError(
            "NDS distribution accepts only CSV-included species: "
            + ", ".join(unsupported)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []

    for species_index, species in enumerate(species_names):
        print(f"\n=== {species}: sizing reference topology set once ===", flush=True)
        species_dir = output_dir / _slug(species)
        model_dir = species_dir / "reference_models"
        results_path = model_dir / "analysis_results.json"
        if reuse_existing and results_path.is_file():
            models = {
                topology: json.loads((model_dir / f"{topology}.json").read_text(encoding="utf-8"))
                for topology in topologies
            }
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

        for sample_index in range(samples):
            sample_dir = species_dir / f"sample_{sample_index + 1:03d}"
            record_path = sample_dir / "capacity_records.json"
            if reuse_existing and record_path.is_file():
                all_records.extend(json.loads(record_path.read_text(encoding="utf-8")))
                continue
            print(f"{species}: sample {sample_index + 1}/{samples}", flush=True)
            tree = sample_tree_geometry(
                species, seed=_stable_seed(seed, species_index, sample_index), stations=stations,
            )
            inventory = make_tree_board_inventory(
                tree, species_name=species, scenario=f"monte_carlo_{sample_index + 1:03d}",
                log_length_m=LOG_LENGTH_M, kerf_mm=KERF_MM,
                thickness_mm=BOARD_THICKNESS_MM, material_source="nds",
            )
            sample_dir.mkdir(parents=True, exist_ok=True)
            inventory_path = sample_dir / "inventory.json"
            inventory_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
            compatibility_dir = sample_dir / "compatibility"
            production_dir = sample_dir / "production_capacity"
            validation_dir = sample_dir / "selected_stock_validation"
            compatible = write_compatibility_reports(
                models, results, inventory_path, compatibility_dir,
                trim_allowance_m=0.05, effective_length_factor=1.0,
            )
            write_production_capacity_reports(
                compatible, compatibility_dir, production_dir,
                maximum_trusses=maximum_trusses, production_time_limit_s=production_time_limit_s,
            )
            write_selected_stock_validation_reports(
                {name: models[name] for name in compatible}, compatibility_dir,
                production_dir, validation_dir,
                verify_with_karamba=verify_selected_stock,
            )
            rows = _sample_records(species, sample_index + 1, tree, topologies, production_dir, validation_dir)
            record_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            all_records.extend(rows)

    (output_dir / "capacity_distribution.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    with (output_dir / "capacity_distribution.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_records[0]) if all_records else ["species", "sample_index", "topology"])
        writer.writeheader()
        writer.writerows(all_records)
    render(all_records, plot_output)
    print(f"Wrote distribution data: {(output_dir / 'capacity_distribution.csv').resolve()}")
    print(f"Wrote violin plot: {plot_output.resolve()}")
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--species", nargs="+", choices=included_species(),
        default=list(included_species()),
        help="NDS-included species to include (default: all CSV rows marked Y)",
    )
    parser.add_argument("--topologies", nargs="+", choices=sorted(TOPOLOGY_FACTORIES), default=list(DEFAULT_TOPOLOGIES))
    parser.add_argument("--samples", type=int, default=25, help="Independent tree samples per species (default: 25)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--plot-output", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--seed", type=int, default=78)
    parser.add_argument("--stations", type=int, default=101)
    parser.add_argument("--maximum-trusses", type=int, default=None)
    parser.add_argument("--production-time-limit-s", type=float, default=None)
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse completed sizing and sample records")
    parser.add_argument("--verify-selected-stock", action="store_true", help="Run an optional second Karamba audit for every selected-stock sample")
    args = parser.parse_args()
    run_study(
        species_names=args.species, topologies=args.topologies, samples=args.samples,
        output_dir=args.output_dir, plot_output=args.plot_output, seed=args.seed,
        stations=args.stations, maximum_trusses=args.maximum_trusses,
        production_time_limit_s=args.production_time_limit_s, reuse_existing=args.reuse_existing,
        verify_selected_stock=args.verify_selected_stock,
    )


if __name__ == "__main__":
    main()
