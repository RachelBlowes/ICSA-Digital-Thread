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
from workflow.topologies import DEFAULT_TOPOLOGIES, TOPOLOGY_FACTORIES
from workflow.tree_inventory import make_tree_board_inventory
from workflow.tree_taper import extreme_tree_geometries


DEFAULT_SPECIES = ("Loblolly pine", "Red maple", "White pine")
DEFAULT_OUTPUT_DIR = Path("outputs/tree_dimension_capacity_comparison")
DEFAULT_PLOT = Path("outputs/visualizations/tree_dimension_topology_capacity.svg")

# Paul Tol muted palette; the same species hue is retained for both envelopes.
SPECIES_COLORS = ("#332288", "#44AA99", "#CC6677")
INK = "#000000"
MUTED = "#000000"

# Increment whenever the generated topology contract changes.  This keeps a
# prior Karamba sizing/capacity result from being reused after a topology edit.
STUDY_CACHE_VERSION = 2


def _slug(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _study_manifest(*, species_names: list[str], topologies: list[str], stations: int) -> dict[str, Any]:
    """Describe inputs that must match before a study cache can be reused."""
    return {
        "cache_version": STUDY_CACHE_VERSION,
        "species": species_names,
        "topologies": topologies,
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
    records: list[dict[str, Any]], output: Path, *, species_names: list[str], topologies: list[str]
) -> None:
    """Render topology categories on x with species/envelope capacity bars."""
    lookup = {
        (row["topology"], row["species"], row["tree_envelope"]): row
        for row in records
    }
    cases = [
        (species, envelope)
        for species in species_names
        for envelope in ("minimum", "maximum")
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
        Patch(facecolor=SPECIES_COLORS[index], label=species)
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


def run_study(
    *,
    species_names: list[str], topologies: list[str], output_dir: Path,
    plot_output: Path, stations: int, maximum_trusses: int | None,
    production_time_limit_s: float | None, reuse_existing: bool,
    verify_selected_stock: bool = False,
) -> list[dict[str, Any]]:
    """Run the two deterministic envelope cases for every requested species."""
    unsupported = sorted(set(species_names).difference(included_species()))
    if unsupported:
        raise ValueError("NDS material properties are unavailable for: " + ", ".join(unsupported))
    trees = extreme_tree_geometries(stations=stations)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "study_manifest.json"
    manifest = _study_manifest(
        species_names=species_names, topologies=topologies, stations=stations,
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

        for envelope in ("minimum", "maximum"):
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
    render(records, plot_output, species_names=species_names, topologies=topologies)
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
    args = parser.parse_args()
    run_study(
        species_names=args.species, topologies=args.topologies,
        output_dir=args.output_dir, plot_output=args.plot_output,
        stations=args.stations, maximum_trusses=args.maximum_trusses,
        production_time_limit_s=args.production_time_limit_s,
        reuse_existing=args.reuse_existing,
        verify_selected_stock=args.verify_selected_stock,
    )


if __name__ == "__main__":
    main()
