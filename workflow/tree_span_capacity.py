"""Sweep truss span for one sampled tree and plot validated production capacity.

Example::

    python -m workflow.tree_span_capacity --tree-species "Red maple" --tree-seed 78 \
        --spans 4 5 6 7 8

The tree is sampled once and its milled slab inventory is held fixed. Every
span receives a fresh Karamba cross-section-sizing run and production-capacity
solve. A topology is plotted as zero when its selected-section equivalence
audit fails, including the L/180 sizing deflection criterion.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from main import (
    BOTTOM_CHORD_LOAD_KN_PER_M,
    BOARD_THICKNESS_MM,
    KERF_MM,
    LOG_LENGTH_M,
    RISE_SPAN_RATIO,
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
from workflow.tree_taper import comparison_tree_geometries


DEFAULT_OUTPUT_DIR = Path("outputs/tree_span_capacity")
DEFAULT_PLOT = Path("outputs/visualizations/tree_span_capacity.svg")
DEFAULT_SPANS_M = (4.0, 5.0, 6.0, 7.0, 8.0)

# Paul Tol muted palette.
COLORS = (
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933",
    "#DDCC77", "#CC6677", "#882255", "#AA4499", "#000000",
)
INK = "#332288"
MUTED = "#667075"


def _span_slug(span_m: float) -> str:
    """Return a stable filesystem name for one metric span."""
    return f"span_{span_m:.2f}m".replace(".", "_")


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _records_for_span(
    span_m: float,
    topologies: list[str],
    production_dir: Path,
    validation_dir: Path,
    analysis_results: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build explicit plotted records, holding invalid capacity at zero."""
    records: list[dict[str, Any]] = []
    for topology in topologies:
        production = _read_json(production_dir / f"{topology}.json")
        validation = _read_json(validation_dir / f"{topology}.json")
        produced = int((production or {}).get("summary", {}).get("proved_feasible_truss_count", 0))
        validation_status = (validation or {}).get("status", "not_run")
        valid = validation_status == "passed"
        result = (analysis_results.get(topology) or {}).get("result", {})
        if production is None:
            status = "no_compatible_stock_or_production_error"
        elif not valid:
            status = "structurally_infeasible" if validation_status == "failed" else f"validation_{validation_status}"
        else:
            status = "passed"
        records.append({
            "span_m": span_m,
            "topology": topology,
            "produced_before_validation": produced,
            "plotted_truss_count": produced if valid else 0,
            "selected_section_validation_status": validation_status,
            "status": status,
            "optimized_mass_kg": result.get("mass_kg"),
            "maximum_displacement_cm": result.get("max_displacement_cm"),
        })
    return records


def render(
    records: list[dict[str, Any]],
    output: Path,
    *,
    species: str,
    sampled_dimensions: dict[str, float],
) -> None:
    """Render a capacity-versus-span line chart for every topology."""
    spans = sorted({float(record["span_m"]) for record in records})
    topologies = list(dict.fromkeys(record["topology"] for record in records))
    lookup = {(float(row["span_m"]), row["topology"]): row for row in records}
    figure, axis = plt.subplots(figsize=(12.5, 7.0), facecolor="white")

    for index, topology in enumerate(topologies):
        values = [lookup[(span, topology)]["plotted_truss_count"] for span in spans]
        color = COLORS[index % len(COLORS)]
        axis.plot(
            spans, values, color=color, linewidth=2.2, marker="o", markersize=5.6,
            label=topology.replace("_", " ").title(),
        )
        invalid_spans = [
            span for span in spans
            if lookup[(span, topology)]["status"] == "structurally_infeasible"
        ]
        if invalid_spans:
            axis.scatter(invalid_spans, [0] * len(invalid_spans), marker="x", s=45,
                         linewidths=1.4, color="#882255", zorder=4)

    axis.set_xticks(spans)
    axis.set_xlabel("truss span (m)", color=INK)
    axis.set_ylabel("structurally validated complete trusses", color=INK)
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(color="#D9E3E5", linewidth=.7)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.legend(ncols=min(3, len(topologies)), frameon=False, loc="upper right", fontsize=8.5)
    figure.suptitle(
        f"TRUSS PRODUCTION CAPACITY VS. SPAN — {species.upper()}",
        color=INK, fontsize=16, fontweight="bold", y=.975,
    )
    figure.text(
        .5, .935,
        f"One fixed sampled tree: DBH {float(sampled_dimensions['dbh_cm']):.1f} cm  |  "
        f"height {float(sampled_dimensions['total_height_m']):.2f} m  |  "
        f"crown base {float(sampled_dimensions['crown_base_m']):.2f} m. "
        "× at zero = structurally infeasible after Karamba sizing / section equivalence.",
        ha="center", color=MUTED, fontsize=8.2,
    )
    figure.tight_layout(rect=(0, 0, 1, .90))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def run_study(
    *,
    species: str,
    seed: int,
    stations: int,
    spans_m: list[float],
    topologies: list[str],
    output_dir: Path,
    plot_output: Path,
    maximum_trusses: int | None,
    production_time_limit_s: float | None,
    reuse_existing: bool,
    verify_selected_stock: bool = False,
) -> list[dict[str, Any]]:
    """Run one fixed-tree span study and write records, models, and chart."""
    if species not in included_species():
        raise ValueError(f"NDS material properties are not enabled for {species!r}")
    if not spans_m or min(spans_m) <= 0:
        raise ValueError("Provide at least one positive span")

    trees = comparison_tree_geometries(seed=seed, stations=stations)
    tree = trees[species]["sampled"]
    inventory = make_tree_board_inventory(
        tree, species_name=species, scenario="span_study", log_length_m=LOG_LENGTH_M,
        kerf_mm=KERF_MM, thickness_mm=BOARD_THICKNESS_MM, material_source="nds",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sampled_tree.json").write_text(json.dumps(tree, indent=2), encoding="utf-8")
    inventory_path = output_dir / "inventory.json"
    inventory_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    material = material_for_species(species)
    all_records: list[dict[str, Any]] = []

    for span_m in sorted(set(float(span) for span in spans_m)):
        span_dir = output_dir / _span_slug(span_m)
        record_path = span_dir / "capacity_records.json"
        if reuse_existing and record_path.is_file():
            all_records.extend(json.loads(record_path.read_text(encoding="utf-8")))
            print(f"Span {span_m:.2f} m: reused existing records.", flush=True)
            continue

        print(f"Span {span_m:.2f} m: sizing and optimizing...", flush=True)
        model_dir = span_dir / "models"
        compatibility_dir = model_dir / "compatibility"
        production_dir = model_dir / "production_capacity"
        validation_dir = model_dir / "selected_stock_validation"
        models = build_models(
            topologies, span_m=span_m, rise_span_ratio=RISE_SPAN_RATIO,
            top_chord_load_kN_per_m=TOP_CHORD_LOAD_KN_PER_M,
            bottom_chord_load_kN_per_m=BOTTOM_CHORD_LOAD_KN_PER_M,
            fea_material=material,
        )
        write_models(models, model_dir)
        results = analyze_models(models)
        write_analysis_results(results, model_dir)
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
        records = _records_for_span(
            span_m, topologies, production_dir, validation_dir, results
        )
        span_dir.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        all_records.extend(records)

    (output_dir / "span_capacity.json").write_text(
        json.dumps(all_records, indent=2), encoding="utf-8"
    )
    with (output_dir / "span_capacity.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(all_records[0]) if all_records else ["span_m", "topology"],
        )
        writer.writeheader()
        writer.writerows(all_records)
    render(
        all_records, plot_output, species=species,
        sampled_dimensions=tree["sampled_dimensions"],
    )
    print(f"Wrote span-study data: {(output_dir / 'span_capacity.csv').resolve()}")
    print(f"Wrote span-study plot: {plot_output.resolve()}")
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-species", choices=included_species(), default="Red maple")
    parser.add_argument("--tree-seed", type=int, default=78)
    parser.add_argument("--tree-stations", type=int, default=101)
    parser.add_argument("--spans", type=float, nargs="+", default=list(DEFAULT_SPANS_M),
                        help="Span values in metres (default: 4 5 6 7 8)")
    parser.add_argument("--topologies", nargs="+", choices=sorted(TOPOLOGY_FACTORIES),
                        default=list(DEFAULT_TOPOLOGIES))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--plot-output", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--maximum-trusses", type=int, default=None)
    parser.add_argument("--production-time-limit-s", type=float, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--verify-selected-stock", action="store_true")
    args = parser.parse_args()
    run_study(
        species=args.tree_species, seed=args.tree_seed, stations=args.tree_stations,
        spans_m=args.spans, topologies=args.topologies, output_dir=args.output_dir,
        plot_output=args.plot_output, maximum_trusses=args.maximum_trusses,
        production_time_limit_s=args.production_time_limit_s,
        reuse_existing=args.reuse_existing,
        verify_selected_stock=args.verify_selected_stock,
    )


if __name__ == "__main__":
    main()
