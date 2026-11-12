"""Run the single-tree tree-to-truss workflow.

The no-argument invocation is intentionally the normal working mode: one
sampled Red maple tree (seed 78), all configured truss topologies, and the
current NDS material workflow. Larger all-species studies are kept
in their dedicated modules so they cannot be triggered accidentally here.

Examples:
    python main.py
    python main.py --span 10 --rise-ratio 0.25 --top-chord-load 1.5 --bottom-chord-load 1.0
    python main.py --tree-species "White pine" --tree-seed 3
    python main.py --topologies king_post howe fink --skip-analysis
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter
from pathlib import Path
from typing import Any

from workflow.topologies import DEFAULT_TOPOLOGIES, TOPOLOGY_FACTORIES, apply_reference_material, make_topology
from workflow.tree_inventory import make_tree_board_inventory
from workflow.species_materials import material_for_species
from workflow.nds_materials import material_for_species as nds_material_for_species
from workflow.tree_taper import SPECIES, comparison_tree_geometries
from workflow.truss_geometry import validate_model
from workflow.visualize_topologies import render as render_topologies
from workflow.visualize_tree_inventory import render as render_tree_inventory
from workflow.visualize_trees import render as render_trees


# ---------------------------------------------------------------------------
# Project settings: edit these values, then run `python main.py`.
# Command-line options remain available when you want a one-off variation.
# ---------------------------------------------------------------------------
SPAN_M = 8.0
RISE_SPAN_RATIO = 3/12
TOP_CHORD_LOAD_KN_PER_M = 1.5
BOTTOM_CHORD_LOAD_KN_PER_M = 0
OUTPUT_DIR = Path("outputs/models/current")
VISUALIZATION_PATH = Path("outputs/visualizations/topology_comparison.svg")
DEMAND_VISUALIZATION_PATH = Path("outputs/visualizations/topology_demand.svg")
PRODUCTION_VISUALIZATION_PATH = Path("outputs/visualizations/production_capacity_summary.png")
PRODUCTION_SELECTED_TOPOLOGY_VISUALIZATION_PATH = Path(
    "outputs/visualizations/production_capacity_selected_topology.png"
)
TREE_SPECIES = "Red maple"
MATERIAL_SOURCE = "nds"
TREE_SEED = 78
TREE_STATIONS = 101
TREE_OUTPUT_PATH = Path("outputs/trees/generated_trees.json")
TREE_VISUALIZATION_PATH = Path("outputs/visualizations/tree_samples.svg")
INVENTORY_DIRECTORY = Path("outputs/inventory/current")
LOG_LENGTH_M = 6.0
KERF_MM = 3.175
BOARD_THICKNESS_MM = 38.1

# Default execution is deliberately ONE selected tree:
#   python main.py
#   → Red maple, reproducible seed 78, all configured topologies.
#
# Larger previously tested Monte Carlo study (run this *instead* of main.py):
# python -m workflow.tree_capacity_distribution --samples 25
#
# One sampled tree per species, rather than a distribution:
# python -m workflow.tree_capacity_comparison
#
# One fixed sampled tree over a range of spans:
# python -m workflow.tree_span_capacity --tree-species "Red maple" --tree-seed 78 --spans 4 5 6 7 8


def build_models(
    topology_names: list[str],
    *,
    span_m: float,
    rise_span_ratio: float,
    top_chord_load_kN_per_m: float,
    bottom_chord_load_kN_per_m: float,
    fea_material: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build validated models under a shared geometry/load parameter set."""
    if min(span_m, rise_span_ratio, top_chord_load_kN_per_m) <= 0:
        raise ValueError("span, rise/span ratio, and top-chord load must be positive")
    if bottom_chord_load_kN_per_m < 0:
        raise ValueError("bottom-chord load must not be negative")

    rise_m = span_m * rise_span_ratio
    models: dict[str, dict[str, Any]] = {}

    for topology_name in topology_names:
        model = make_topology(
            topology_name,
            span_m=span_m,
            rise_m=rise_m,
            uniform_load_kN_per_m=top_chord_load_kN_per_m,
            bottom_chord_load_kN_per_m=bottom_chord_load_kN_per_m,
        )
        if fea_material is not None:
            apply_reference_material(model, fea_material)
        validate_model(model)
        models[topology_name] = model

    return models


def write_models(models: dict[str, dict[str, Any]], output_dir: Path) -> None:
    """Write every model and a small batch manifest for future comparison."""
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {"models": []}
    for topology_name, model in models.items():
        path = output_dir / f"{topology_name}.json"
        path.write_text(json.dumps(model, indent=2), encoding="utf-8")
        manifest["models"].append(
            {
                "topology": topology_name,
                "file": path.name,
                "nodes": len(model["nodes"]),
                "members": len(model["members"]),
                "span_m": model["geometry"]["span_m"],
                "rise_m": model["geometry"]["rise_m"],
                "top_chord_load_kN_per_m": model["load_definition"]["top_chord_magnitude_kN_per_m"],
                "bottom_chord_load_kN_per_m": model["load_definition"]["bottom_chord_magnitude_kN_per_m"],
            }
        )

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def analyze_models(models: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Size every model through the local Rhino.Compute/Karamba evaluator.

    This initial Karamba pass selects displacement-controlled member sections
    before the slab-compatibility and cutting stages. The later selected-stock
    validation still uses the ordinary evaluator with actual assigned sections.
    """
    # Imported here so JSON generation and SVG visualization still work on a
    # computer where the Rhino.Compute Python package is not installed.
    from workflow.karamba_evaluator import evaluate_section_optimizer

    results: dict[str, dict[str, Any]] = {}
    for topology_name, model in models.items():
        print(f"Sizing {topology_name}...")
        try:
            result = evaluate_section_optimizer(model)
            if result.get("analysis_type") != "cross_section_sizing":
                raise ValueError(
                    "The section optimizer did not return analysis_type "
                    "'cross_section_sizing'."
                )
            expected_ids = {member["id"] for member in model["members"]}
            for field in ("member_demands", "optimized_sections"):
                result_ids = [item.get("member_id") for item in result.get(field, [])]
                duplicates = sorted({
                    member_id for member_id in result_ids
                    if result_ids.count(member_id) > 1
                })
                missing = sorted(expected_ids.difference(result_ids))
                unexpected = sorted(set(result_ids).difference(expected_ids))
                if duplicates or missing or unexpected:
                    details = []
                    if duplicates:
                        details.append("duplicate: " + ", ".join(str(value) for value in duplicates))
                    if missing:
                        details.append("missing: " + ", ".join(missing))
                    if unexpected:
                        details.append("unexpected: " + ", ".join(str(value) for value in unexpected))
                    raise ValueError(
                        f"Section optimizer {field} IDs do not match topology "
                        f"{topology_name!r} (" + "; ".join(details) + ")."
                    )
            maximum_m = float(result["max_displacement_cm"]) / 100.0
            limit_m = float(model["geometry"]["span_m"]) / 180.0
            results[topology_name] = {
                "success": True,
                "result": result,
                "sizing_deflection": {
                    "maximum_m": maximum_m,
                    "limit_m": limit_m,
                    "limit": "span / 180",
                    "passes": maximum_m <= limit_m,
                },
            }
            if maximum_m > limit_m:
                print(
                    f"  {topology_name} sizing FEA deflection fails L/180: "
                    f"{maximum_m * 1000:.1f} mm > {limit_m * 1000:.1f} mm"
                )
        except Exception as exc:  # Keep the batch report useful on failures.
            results[topology_name] = {
                "success": False,
                "error": str(exc),
            }
            print(f"  {topology_name} failed: {exc}")
    return results


def write_analysis_results(
    results: dict[str, dict[str, Any]],
    output_dir: Path,
) -> Path:
    """Save Karamba results beside the generated models for later comparison."""
    output_path = output_dir / "analysis_results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return output_path


def write_compatibility_reports(
    models: dict[str, dict[str, Any]],
    results: dict[str, dict[str, Any]],
    inventory_path: Path,
    output_dir: Path,
    *,
    trim_allowance_m: float,
    effective_length_factor: float,
) -> list[str]:
    """Write preliminary physical-slab compatibility reports per topology."""
    from workflow.member_compatibility import build_compatibility_report

    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    successful_topologies: list[str] = []

    for topology_name, model in models.items():
        entry = results[topology_name]
        if not entry["success"]:
            summary[topology_name] = {"success": False, "error": entry["error"]}
            continue
        try:
            report = build_compatibility_report(
                model,
                entry["result"],
                inventory,
                trim_allowance_m=trim_allowance_m,
                effective_length_factor=effective_length_factor,
            )
            # Keep the initial Karamba L/180 result with the sizing-derived
            # compatibility data. The selected-stock equivalence audit uses
            # this instead of rerunning the same linear-elastic model.
            report["sizing_deflection"] = dict(entry.get("sizing_deflection", {}))
            path = output_dir / f"{topology_name}.json"
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            summary[topology_name] = {
                "success": True,
                "file": path.name,
                **report["summary"],
            }
            successful_topologies.append(topology_name)
            print(
                f"Compatibility {topology_name}: "
                f"{report['summary']['members_with_at_least_one_candidate']}/"
                f"{report['summary']['members']} members have a candidate "
                f"({report['summary'].get('demand_types', report['summary']['members'])} "
                f"demand types x {report['summary'].get('stock_types', report['summary'].get('physical_slabs', report['summary']['physical_boards']))} "
                f"stock types)"
            )
        except Exception as exc:
            summary[topology_name] = {"success": False, "error": str(exc)}
            print(f"Compatibility {topology_name} failed: {exc}")

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return successful_topologies


def write_assignment_reports(
    topology_names: list[str],
    compatibility_dir: Path,
    output_dir: Path,
) -> None:
    """Solve the one-slab-per-member diagnostic MILP for every compatibility report."""
    from workflow.board_assignment import solve_assignment

    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for topology_name in topology_names:
        compatibility_path = compatibility_dir / f"{topology_name}.json"
        if not compatibility_path.is_file():
            continue
        try:
            compatibility = json.loads(compatibility_path.read_text(encoding="utf-8"))
            assignment = solve_assignment(compatibility)
            path = output_dir / f"{topology_name}.json"
            path.write_text(json.dumps(assignment, indent=2), encoding="utf-8")
            summary[topology_name] = {
                "status": assignment["status"],
                **assignment.get("summary", {}),
            }
            print(f"Assignment {topology_name}: {assignment['status']}")
        except Exception as exc:
            summary[topology_name] = {"status": "error", "error": str(exc)}
            print(f"Assignment {topology_name} failed: {exc}")

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def write_cutting_assignment_reports(
    topology_names: list[str],
    compatibility_dir: Path,
    output_dir: Path,
) -> None:
    """Solve restricted multi-member cutting patterns for every topology."""
    from workflow.cutting_assignment import solve_cutting_assignment

    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for topology_name in topology_names:
        compatibility_path = compatibility_dir / f"{topology_name}.json"
        if not compatibility_path.is_file():
            continue
        try:
            compatibility = json.loads(compatibility_path.read_text(encoding="utf-8"))
            result = solve_cutting_assignment(compatibility)
            path = output_dir / f"{topology_name}.json"
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            summary[topology_name] = {
                "status": result["status"],
                "pattern_pool_complete": result["pattern_pool_complete"],
                **result["summary"],
            }
            print(f"Cutting assignment {topology_name}: {result['status']}")
        except Exception as exc:
            summary[topology_name] = {"status": "error", "error": str(exc)}
            print(f"Cutting assignment {topology_name} failed: {exc}")

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def write_selected_stock_validation_reports(
    models: dict[str, dict[str, Any]],
    compatibility_dir: Path,
    production_dir: Path,
    output_dir: Path,
    *,
    verify_with_karamba: bool = False,
) -> None:
    """Audit selected sections, with an optional second Karamba verification."""
    from workflow.selected_stock_validation import (
        representative_blank_assignment,
        selected_stock_model,
        validate_selected_stock,
        verify_selected_stock_equivalence,
    )
    if verify_with_karamba:
        from workflow.karamba_evaluator import evaluate_truss
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for name, model in models.items():
        production_path = production_dir / f"{name}.json"
        compatibility_path = compatibility_dir / f"{name}.json"
        if not production_path.is_file() or not compatibility_path.is_file():
            continue
        production = json.loads(production_path.read_text(encoding="utf-8"))
        if not production.get("best_solution"):
            summary[name] = {"status": "skipped", "reason": "no feasible production plan"}
            continue
        try:
            compatibility = json.loads(compatibility_path.read_text(encoding="utf-8"))
            source = dict(compatibility.get("source", {}))
            assignment = representative_blank_assignment(production)
            validation_model = selected_stock_model(model, assignment)
            # Preserve the inventory/material identity on the standalone input
            # file so a manual Karamba check cannot be mistaken for another
            # species' run.
            validation_model["selected_stock_validation"]["source"] = source
            validation_model["selected_stock_validation"]["validation_mode"] = (
                "karamba_audit" if verify_with_karamba else "section_equivalence"
            )
            (output_dir / f"{name}_input.json").write_text(
                json.dumps(validation_model, indent=2), encoding="utf-8"
            )
            if verify_with_karamba:
                result = evaluate_truss(validation_model)
                report = validate_selected_stock(model, assignment, compatibility, result)
                report["validation_method"] = "selected_stock_karamba_audit"
                report["analysis"] = result
            else:
                report = verify_selected_stock_equivalence(
                    model, assignment, compatibility
                )
            report["source"] = source
            (output_dir / f"{name}.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            summary[name] = {"status": report["status"], **report["summary"], "deflection": report["deflection"]}
            print(f"Selected-stock validation {name}: {report['status']}")
        except Exception as exc:
            summary[name] = {"status": "error", "error": str(exc)}
            print(f"Selected-stock validation {name} failed: {exc}")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def write_production_capacity_reports(
    topology_names: list[str],
    compatibility_dir: Path,
    output_dir: Path,
    *,
    maximum_trusses: int | None,
    production_time_limit_s: float | None,
) -> None:
    """Calculate finite-inventory repeated-truss capacity per topology."""
    from workflow.production_capacity import evaluate_production_capacity

    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    started = perf_counter()
    for topology_name in topology_names:
        compatibility_path = compatibility_dir / f"{topology_name}.json"
        if not compatibility_path.is_file():
            continue
        try:
            topology_started = perf_counter()
            print(f"Production capacity {topology_name}: solving...", flush=True)
            compatibility = json.loads(compatibility_path.read_text(encoding="utf-8"))
            report = evaluate_production_capacity(
                compatibility,
                maximum_trusses=maximum_trusses,
                time_limit_s=production_time_limit_s,
                progress=lambda message, name=topology_name: print(
                    f"  {name}: {message}", flush=True
                ),
            )
            # Production capacity is derived from this exact inventory, so
            # carry its species/material identity into the report too.
            report["source"] = dict(compatibility.get("source", {}))
            path = output_dir / f"{topology_name}.json"
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            summary[topology_name] = {
                "status": report["status"],
                "capacity_type": report["capacity_type"],
                **report["summary"],
            }
            print(
                f"Production capacity {topology_name}: "
                f"{report['summary']['proved_feasible_truss_count']} "
                f"({perf_counter() - topology_started:.1f} s)",
                flush=True,
            )
        except Exception as exc:
            summary[topology_name] = {"status": "error", "error": str(exc)}
            print(
                f"Production capacity {topology_name} failed after "
                f"{perf_counter() - topology_started:.1f} s: {exc}",
                flush=True,
            )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"Production-capacity stage completed in {perf_counter() - started:.1f} s.",
        flush=True,
    )


def inventory_paths(species_name: str) -> tuple[Path, Path]:
    """Return stable, readable default paths for one sampled-tree inventory."""
    stem = species_name.lower().replace(" ", "_").replace("-", "_")
    inventory_path = INVENTORY_DIRECTORY / f"{stem}_sampled_inventory.json"
    visualization_path = INVENTORY_DIRECTORY / f"{stem}_sampled_inventory.png"
    return inventory_path, visualization_path


def generate_tree_inventory(
    *,
    species_name: str,
    seed: int | None,
    stations: int,
    tree_output: Path,
    tree_visualization_output: Path,
    inventory_output: Path,
    inventory_visualization_output: Path,
    log_length_m: float,
    kerf_mm: float,
    board_thickness_mm: float,
    material_source: str = "nds",
) -> Path:
    """Sample the selected tree, write its slab inventory, and render a sheet."""
    trees = comparison_tree_geometries(seed=seed, stations=stations)
    tree_output.parent.mkdir(parents=True, exist_ok=True)
    tree_output.write_text(json.dumps(trees, indent=2), encoding="utf-8")
    tree_svg = render_trees(trees, columns=4)
    tree_visualization_output.parent.mkdir(parents=True, exist_ok=True)
    tree_visualization_output.write_text(tree_svg, encoding="utf-8")

    sampled_tree = trees[species_name]["sampled"]
    inventory = make_tree_board_inventory(
        sampled_tree,
        species_name=species_name,
        scenario="sampled",
        log_length_m=log_length_m,
        kerf_mm=kerf_mm,
        thickness_mm=board_thickness_mm,
        material_source=material_source,
    )
    inventory_output.parent.mkdir(parents=True, exist_ok=True)
    inventory_output.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    render_tree_inventory(inventory, inventory_visualization_output)

    dimensions = sampled_tree["sampled_dimensions"]
    print(
        "Sampled tree: "
        f"{species_name}; DBH {dimensions['dbh_cm']:.1f} cm; "
        f"height {dimensions['total_height_m']:.2f} m; "
        f"crown base {dimensions['crown_base_m']:.2f} m"
    )
    print(f"Updated tree visualization: {tree_visualization_output.resolve()}")
    print(
        f"Saved inventory: {inventory_output.resolve()} "
        f"({inventory['summary']['boards']} slabs from "
        f"{inventory['summary']['logs']} logs)"
    )
    print(f"Updated inventory visualization: {inventory_visualization_output.resolve()}")
    return inventory_output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate trusses, Karamba demands, and one sampled-tree inventory."
    )
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=sorted(TOPOLOGY_FACTORIES),
        default=list(DEFAULT_TOPOLOGIES),
        help="Topologies to generate (default: standard set with Pratt)",
    )
    parser.add_argument("--span", type=float, default=SPAN_M, help="Span in metres")
    parser.add_argument(
        "--rise-ratio",
        type=float,
        default=RISE_SPAN_RATIO,
        help="Rise/span ratio",
    )
    parser.add_argument(
        "--top-chord-load",
        "--uniform-load",
        dest="top_chord_load",
        type=float,
        default=TOP_CHORD_LOAD_KN_PER_M,
        help="Vertical top-chord line load in kN/m",
    )
    parser.add_argument(
        "--bottom-chord-load",
        type=float,
        default=BOTTOM_CHORD_LOAD_KN_PER_M,
        help="Vertical bottom-chord line load in kN/m",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for generated JSON models and manifest",
    )
    parser.add_argument(
        "--visualization-output",
        type=Path,
        default=VISUALIZATION_PATH,
        help="SVG comparison sheet to overwrite after model generation",
    )
    parser.add_argument(
        "--demand-visualization-output",
        type=Path,
        default=DEMAND_VISUALIZATION_PATH,
        help="SVG demand sheet written after successful Karamba analysis",
    )
    parser.add_argument(
        "--compatibility-output-dir",
        type=Path,
        default=None,
        help="Directory for preliminary slab-to-member compatibility reports",
    )
    parser.add_argument(
        "--trim-allowance-m",
        type=float,
        default=0.05,
        help="Extra physical slab length required beyond a member length",
    )
    parser.add_argument(
        "--effective-length-factor",
        type=float,
        default=1.0,
        help="Pin-ended Euler-buckling effective-length factor used for screening",
    )
    parser.add_argument(
        "--assignment-output-dir",
        type=Path,
        default=None,
        help="Directory for one-slab-per-member HiGHS assignment results",
    )
    parser.add_argument(
        "--cutting-output-dir",
        type=Path,
        default=None,
        help="Directory for multi-member shelf-pattern cutting assignments",
    )
    parser.add_argument(
        "--include-cutting-assignment",
        action="store_true",
        help=(
            "Run the older shelf-pattern cutting-assignment diagnostic. "
            "It can be slow; production capacity already performs the "
            "TreeMatching-style cutting-pattern stage."
        ),
    )
    parser.add_argument(
        "--production-capacity-output-dir",
        type=Path,
        default=None,
        help="Directory for repeated-truss inventory-capacity reports",
    )
    parser.add_argument(
        "--production-visualization-output",
        type=Path,
        default=PRODUCTION_VISUALIZATION_PATH,
        help="PNG summary comparing topology capacity, schedules, timing, and validation",
    )
    parser.add_argument(
        "--production-selected-topology-visualization-output",
        type=Path,
        default=PRODUCTION_SELECTED_TOPOLOGY_VISUALIZATION_PATH,
        help="PNG inventory and log-slicing sheet for the highest-capacity topology",
    )
    parser.add_argument(
        "--maximum-trusses",
        type=int,
        default=None,
        help="Optional search cap for repeated-truss production capacity",
    )
    parser.add_argument(
        "--production-time-limit-s",
        type=float,
        default=None,
        help=(
            "Optional HiGHS time limit in seconds. Leave unset for an exact "
            "master-MILP optimum after exhaustive guillotine enumeration."
        ),
    )
    parser.add_argument(
        "--tree-species",
        choices=sorted(SPECIES),
        default=TREE_SPECIES,
        help="Species from which to generate the sampled slab inventory",
    )
    parser.add_argument(
        "--tree-seed",
        type=int,
        default=TREE_SEED,
        help="Random seed for reproducible tree sampling",
    )
    parser.add_argument(
        "--tree-stations",
        type=int,
        default=TREE_STATIONS,
        help="Stem stations used when writing the taper-model tree geometry",
    )
    parser.add_argument(
        "--tree-output",
        type=Path,
        default=TREE_OUTPUT_PATH,
        help="JSON output containing the sampled tree geometry catalogue",
    )
    parser.add_argument(
        "--tree-visualization-output",
        type=Path,
        default=TREE_VISUALIZATION_PATH,
        help="SVG tree min/sample/max comparison updated from the selected seed",
    )
    parser.add_argument(
        "--inventory-output",
        type=Path,
        default=None,
        help="Slab-inventory JSON output (default derives from --tree-species)",
    )
    parser.add_argument(
        "--inventory-visualization-output",
        type=Path,
        default=None,
        help="Slab-inventory PNG output (default derives from --tree-species)",
    )
    parser.add_argument(
        "--log-length",
        type=float,
        default=LOG_LENGTH_M,
        help="Maximum log length in metres",
    )
    parser.add_argument(
        "--kerf-mm",
        type=float,
        default=KERF_MM,
        help="Saw kerf in millimetres",
    )
    parser.add_argument(
        "--slab-thickness-mm",
        "--board-thickness-mm",
        type=float,
        dest="board_thickness_mm",
        default=BOARD_THICKNESS_MM,
        help="Rough slab thickness in millimetres (--board-thickness-mm retained as a legacy alias)",
    )
    parser.add_argument(
        "--material-source",
        choices=("wood_handbook", "nds"),
        default=MATERIAL_SOURCE,
        help="Material-property registry used for FEA and preliminary screening",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Generate JSON and the SVG only; do not call Rhino.Compute/Karamba",
    )
    parser.add_argument(
        "--verify-selected-stock",
        action="store_true",
        help="Run the optional second Karamba audit using the actual selected lumber-board sections",
    )
    args = parser.parse_args()

    default_inventory, default_inventory_visualization = inventory_paths(
        args.tree_species
    )
    inventory_output = args.inventory_output or default_inventory
    inventory_visualization_output = (
        args.inventory_visualization_output or default_inventory_visualization
    )

    inventory_path = generate_tree_inventory(
        species_name=args.tree_species,
        seed=args.tree_seed,
        stations=args.tree_stations,
        tree_output=args.tree_output,
        tree_visualization_output=args.tree_visualization_output,
        inventory_output=inventory_output,
        inventory_visualization_output=inventory_visualization_output,
        log_length_m=args.log_length,
        kerf_mm=args.kerf_mm,
        board_thickness_mm=args.board_thickness_mm,
        material_source=args.material_source,
    )

    models = build_models(
        args.topologies,
        span_m=args.span,
        rise_span_ratio=args.rise_ratio,
        top_chord_load_kN_per_m=args.top_chord_load,
        bottom_chord_load_kN_per_m=args.bottom_chord_load,
        fea_material=(
            material_for_species(args.tree_species)
            if args.material_source == "wood_handbook"
            else nds_material_for_species(args.tree_species)
        ),
    )
    write_models(models, args.output_dir)
    print(f"Wrote {len(models)} model(s) to {args.output_dir.resolve()}")

    svg = render_topologies(list(models.values()), labels=False, columns=3)
    args.visualization_output.write_text(svg, encoding="utf-8")
    print(f"Updated visualization: {args.visualization_output.resolve()}")

    if args.skip_analysis:
        print("Skipped Karamba analysis.")
        return

    results = analyze_models(models)
    results_path = write_analysis_results(results, args.output_dir)
    completed = sum(item["success"] for item in results.values())
    print(
        f"Saved analysis results: {results_path.resolve()} "
        f"({completed}/{len(results)} topology analyses succeeded)"
    )

    compatibility_output_dir = (
        args.compatibility_output_dir or args.output_dir / "compatibility"
    )
    compatible_topologies = write_compatibility_reports(
        models,
        results,
        inventory_path,
        compatibility_output_dir,
        trim_allowance_m=args.trim_allowance_m,
        effective_length_factor=args.effective_length_factor,
    )
    assignment_output_dir = args.assignment_output_dir or args.output_dir / "assignments"
    write_assignment_reports(
        compatible_topologies, compatibility_output_dir, assignment_output_dir
    )
    if args.include_cutting_assignment:
        cutting_output_dir = (
            args.cutting_output_dir or args.output_dir / "cutting_assignments"
        )
        write_cutting_assignment_reports(
            compatible_topologies, compatibility_output_dir, cutting_output_dir
        )
    else:
        print(
            "Skipped optional shelf-pattern cutting assignment; "
            "continuing to production capacity."
        )
    production_capacity_output_dir = (
        args.production_capacity_output_dir or args.output_dir / "production_capacity"
    )
    write_production_capacity_reports(
        compatible_topologies,
        compatibility_output_dir,
        production_capacity_output_dir,
        maximum_trusses=args.maximum_trusses,
        production_time_limit_s=args.production_time_limit_s,
    )
    write_selected_stock_validation_reports(
        {name: models[name] for name in compatible_topologies},
        compatibility_output_dir,
        production_capacity_output_dir,
        args.output_dir / "selected_stock_validation",
        verify_with_karamba=args.verify_selected_stock,
    )
    from workflow.visualize_production_capacity import render as render_production_capacity

    inventory_for_visualization = json.loads(
        inventory_path.read_text(encoding="utf-8")
    )
    production_reports = {
        topology_name: json.loads(
            (production_capacity_output_dir / f"{topology_name}.json").read_text(
                encoding="utf-8"
            )
        )
        for topology_name in compatible_topologies
        if (production_capacity_output_dir / f"{topology_name}.json").is_file()
    }
    selected_stock_validation_reports = {
        topology_name: json.loads(
            (args.output_dir / "selected_stock_validation" / f"{topology_name}.json").read_text(encoding="utf-8")
        )
        for topology_name in compatible_topologies
        if (args.output_dir / "selected_stock_validation" / f"{topology_name}.json").is_file()
    }
    render_production_capacity(
        inventory_for_visualization,
        production_reports,
        models,
        args.production_visualization_output,
        selected_stock_validation_reports,
        args.production_selected_topology_visualization_output,
        results,
    )
    print(
        "Updated production-capacity visualization: "
        f"{args.production_visualization_output.resolve()}"
    )
    print(
        "Updated selected-topology production visualization: "
        f"{args.production_selected_topology_visualization_output.resolve()}"
    )

    if completed:
        # Import lazily: topology/inventory generation remains available without
        # the optional demand-visualization dependencies.
        from workflow.visualize_demand import load_inputs, render as render_demand

        demand_svg = render_demand(load_inputs(args.output_dir))
        args.demand_visualization_output.write_text(demand_svg, encoding="utf-8")
        print(
            "Updated demand visualization: "
            f"{args.demand_visualization_output.resolve()}"
        )
    else:
        print("Skipped demand visualization because no topology analysis succeeded.")


if __name__ == "__main__":
    main()
