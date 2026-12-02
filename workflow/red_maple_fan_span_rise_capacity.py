"""Sweep Fan-truss span and span:rise ratio for the fixed Red maple sample.

The fixed inventory is ``outputs/inventory/current/red_maple_sampled_inventory.json``.
Each geometry point receives a new Fan cross-section sizing, cutting-capacity
optimization, and selected-section validation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from main import (
    BOTTOM_CHORD_LOAD_KN_PER_M, RISE_SPAN_RATIO, SPAN_M, TOP_CHORD_LOAD_KN_PER_M,
    analyze_models, build_models, write_analysis_results, write_compatibility_reports,
    write_models, write_production_capacity_reports, write_selected_stock_validation_reports,
)
from workflow.nds_materials import material_for_species


DEFAULT_INVENTORY = Path("outputs/inventory/current/red_maple_sampled_inventory.json")
DEFAULT_OUTPUT_DIR = Path("outputs/red_maple_fan_span_rise_capacity")
DEFAULT_PLOT = Path("Figure References/red_maple_fan_span_rise_capacity.svg")
DEFAULT_SPANS_M = (6.0, 7.0, 8.0)
# Input ratios are intentionally expressed as span:rise, while the model
# builder receives the reciprocal rise/span value.
DEFAULT_SPAN_RISE_RATIOS = (4.0, 3.0, 2.0)
INK = "#000000"
MUTED = "#333333"
TEAL = "#44AA99"


def _slug(value: float) -> str:
    return f"{value:.3f}".replace(".", "_")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _records_for_case(
    *, span_m: float, span_rise_ratio: float, production_dir: Path,
    validation_dir: Path, analysis_results: dict[str, Any],
) -> dict[str, Any]:
    production_path = production_dir / "fan.json"
    validation_path = validation_dir / "fan.json"
    production = _read(production_path) if production_path.is_file() else {}
    validation = _read(validation_path) if validation_path.is_file() else {}
    produced = int(production.get("summary", {}).get("proved_feasible_truss_count", 0))
    validation_status = validation.get("status", "not_run")
    valid = validation_status == "passed"
    result = (analysis_results.get("fan") or {}).get("result", {})
    return {
        "span_m": span_m,
        "span_rise_ratio": span_rise_ratio,
        "rise_span_ratio": 1.0 / span_rise_ratio,
        "rise_m": span_m / span_rise_ratio,
        "produced_before_validation": produced,
        "structurally_validated_truss_count": produced if valid else 0,
        "selected_section_validation_status": validation_status,
        "status": "passed" if valid else (
            "structurally_infeasible" if validation_status == "failed" else f"validation_{validation_status}"
        ),
        "optimized_mass_kg": result.get("mass_kg"),
        "maximum_displacement_cm": result.get("max_displacement_cm"),
        "capacity_type": production.get("capacity_type"),
    }


def render(records: list[dict[str, Any]], output: Path, *, tree_dimensions: dict[str, Any]) -> None:
    """Render a response heatmap and line chart for the Fan geometry sweep."""
    spans = sorted({float(row["span_m"]) for row in records})
    ratios = sorted({float(row["span_rise_ratio"]) for row in records}, reverse=True)
    lookup = {(float(row["span_m"]), float(row["span_rise_ratio"])): row for row in records}
    matrix = np.asarray([
        [lookup[(span, ratio)]["structurally_validated_truss_count"] for span in spans]
        for ratio in ratios
    ], dtype=float)
    cmap = LinearSegmentedColormap.from_list("capacity_teal", ("#F7FBFA", "#B8E0D8", TEAL, "#117733"))
    figure, (heat_axis, line_axis) = plt.subplots(1, 2, figsize=(11.7 / 2.54, 8.6 / 2.54), facecolor="white")

    image = heat_axis.imshow(matrix, cmap=cmap, aspect="auto", origin="upper")
    heat_axis.set_xticks(range(len(spans)), [f"{span:g}" for span in spans])
    heat_axis.set_yticks(range(len(ratios)), [f"{ratio:g}:1" for ratio in ratios])
    heat_axis.set_xlabel("span (m)", fontsize=8)
    heat_axis.set_ylabel("span:rise ratio", fontsize=8)
    heat_axis.set_title("Capacity response surface", loc="left", fontsize=8, fontweight="bold", pad=5)
    for row_index, ratio in enumerate(ratios):
        for column_index, span in enumerate(spans):
            value = int(matrix[row_index, column_index])
            heat_axis.text(column_index, row_index, str(value), ha="center", va="center", fontsize=7,
                           color="white" if value > matrix.max() * .58 else INK)
    colorbar = figure.colorbar(image, ax=heat_axis, shrink=.84, pad=.03)
    colorbar.set_label("complete Fan trusses", fontsize=7)
    colorbar.ax.tick_params(labelsize=7)

    for index, ratio in enumerate(ratios):
        values = [lookup[(span, ratio)]["structurally_validated_truss_count"] for span in spans]
        line_axis.plot(spans, values, marker="o", markersize=3.8, linewidth=1.25,
                       color=cmap(.22 + .70 * index / max(1, len(ratios) - 1)), label=f"{ratio:g}:1")
    line_axis.set_xticks(spans)
    line_axis.set_xlabel("span (m)", fontsize=8)
    line_axis.set_ylabel("complete Fan trusses", fontsize=8)
    line_axis.set_ylim(bottom=0)
    line_axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    line_axis.grid(axis="y", color="#D9E7EC", linewidth=.65)
    line_axis.set_axisbelow(True)
    for spine in line_axis.spines.values():
        spine.set_visible(False)
    line_axis.tick_params(labelsize=7)
    line_axis.legend(title="span:rise", frameon=False, fontsize=6.7, title_fontsize=6.7, loc="upper right")
    line_axis.set_title("Capacity versus span", loc="left", fontsize=8, fontweight="bold", pad=5)

    figure.suptitle("RED MAPLE SAMPLE\nFAN-TRUSS GEOMETRY AND PRODUCTION CAPACITY", x=.5, y=.97,
                     fontsize=8.4, fontweight="bold", color=INK, linespacing=1.04)
    figure.text(
        .5, .855,
        f"Fixed sampled slab inventory; each point is separately sized, cut, and validated.  "
        f"Tree: DBH {float(tree_dimensions['dbh_cm']):.1f} cm, H {float(tree_dimensions['total_height_m']):.1f} m, "
        f"crown base {float(tree_dimensions['crown_base_m']):.1f} m.",
        ha="center", fontsize=5.7, color=MUTED,
    )
    figure.subplots_adjust(left=.12, right=.97, bottom=.16, top=.70, wspace=.62)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, facecolor="white")
    plt.close(figure)


def run_study(
    *, inventory_path: Path, output_dir: Path, plot_output: Path,
    spans_m: list[float], span_rise_ratios: list[float], reuse_existing: bool,
    maximum_trusses: int | None, production_time_limit_s: float | None,
) -> list[dict[str, Any]]:
    """Evaluate the fixed Red maple inventory across Fan geometry combinations."""
    inventory = _read(inventory_path)
    if inventory.get("tree", {}).get("species", {}).get("name") not in (None, "Red maple"):
        raise ValueError("This study requires the fixed Red maple sampled inventory.")
    tree_dimensions = inventory["tree"]["sampled_dimensions"]
    output_dir.mkdir(parents=True, exist_ok=True)
    local_inventory = output_dir / "inventory.json"
    local_inventory.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    material = material_for_species("Red maple")
    records: list[dict[str, Any]] = []
    for ratio in span_rise_ratios:
        if ratio <= 0:
            raise ValueError("span:rise ratios must be positive")
        for span in spans_m:
            if span <= 0:
                raise ValueError("spans must be positive")
            case_dir = output_dir / f"span_{_slug(span)}m_ratio_{_slug(ratio)}"
            record_path = case_dir / "capacity_record.json"
            if reuse_existing and record_path.is_file():
                existing = _read(record_path)
                if existing.get("status") == "passed":
                    records.append(existing)
                    continue
            print(f"Fan: span {span:.2f} m, span:rise {ratio:g}:1", flush=True)
            model_dir = case_dir / "models"
            compatibility_dir = model_dir / "compatibility"
            production_dir = model_dir / "production_capacity"
            validation_dir = model_dir / "selected_stock_validation"
            models = build_models(
                ["fan"], span_m=span, rise_span_ratio=1.0 / ratio,
                top_chord_load_kN_per_m=TOP_CHORD_LOAD_KN_PER_M,
                bottom_chord_load_kN_per_m=BOTTOM_CHORD_LOAD_KN_PER_M,
                fea_material=material,
            )
            write_models(models, model_dir)
            results = analyze_models(models)
            write_analysis_results(results, model_dir)
            compatible = write_compatibility_reports(models, results, local_inventory, compatibility_dir,
                                                     trim_allowance_m=.05, effective_length_factor=1.0)
            write_production_capacity_reports(compatible, compatibility_dir, production_dir,
                                              maximum_trusses=maximum_trusses,
                                              production_time_limit_s=production_time_limit_s)
            write_selected_stock_validation_reports({name: models[name] for name in compatible}, compatibility_dir,
                                                    production_dir, validation_dir)
            record = _records_for_case(span_m=span, span_rise_ratio=ratio, production_dir=production_dir,
                                       validation_dir=validation_dir, analysis_results=results)
            case_dir.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            records.append(record)
    records.sort(key=lambda row: (float(row["span_rise_ratio"]), float(row["span_m"])))
    (output_dir / "fan_span_rise_capacity.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    with (output_dir / "fan_span_rise_capacity.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]) if records else ["span_m", "span_rise_ratio"])
        writer.writeheader()
        writer.writerows(records)
    render(records, plot_output, tree_dimensions=tree_dimensions)
    print(f"Wrote geometry study: {(output_dir / 'fan_span_rise_capacity.csv').resolve()}")
    print(f"Wrote geometry plot: {plot_output.resolve()}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--plot-output", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--spans", type=float, nargs="+", default=list(DEFAULT_SPANS_M))
    parser.add_argument("--span-rise-ratios", type=float, nargs="+", default=list(DEFAULT_SPAN_RISE_RATIOS))
    parser.add_argument("--maximum-trusses", type=int, default=None)
    parser.add_argument("--production-time-limit-s", type=float, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()
    run_study(inventory_path=args.inventory, output_dir=args.output_dir, plot_output=args.plot_output,
              spans_m=args.spans, span_rise_ratios=args.span_rise_ratios,
              reuse_existing=args.reuse_existing, maximum_trusses=args.maximum_trusses,
              production_time_limit_s=args.production_time_limit_s)


if __name__ == "__main__":
    main()
