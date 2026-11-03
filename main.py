"""Generate comparable reference-analysis models for one or more truss topologies.

Examples:
    python main.py
    python main.py --span 10 --rise-ratio 0.25 --top-chord-load 1.5 --bottom-chord-load 1.0
    python main.py --topologies king_post howe fink --output-dir models/span_8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from topologies import TOPOLOGY_FACTORIES, make_topology
from truss_geometry import validate_model
from visualize_topologies import render


# ---------------------------------------------------------------------------
# Project settings: edit these values, then run `python main.py`.
# Command-line options remain available when you want a one-off variation.
# ---------------------------------------------------------------------------
SPAN_M = 8.0
RISE_SPAN_RATIO = 0.25
TOP_CHORD_LOAD_KN_PER_M = 1.5
BOTTOM_CHORD_LOAD_KN_PER_M = 1.0
OUTPUT_DIR = Path("generated_models")
VISUALIZATION_PATH = Path("topology_comparison.svg")


def build_models(
    topology_names: list[str],
    *,
    span_m: float,
    rise_span_ratio: float,
    top_chord_load_kN_per_m: float,
    bottom_chord_load_kN_per_m: float,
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
    """Run every model through the local Rhino.Compute/Karamba evaluator.

    A failed topology is recorded rather than preventing the other topologies
    from being assessed.  This is useful while a new Grasshopper definition or
    topology is being debugged.
    """
    # Imported here so JSON generation and SVG visualization still work on a
    # computer where the Rhino.Compute Python package is not installed.
    from karamba_evaluator import evaluate_truss

    results: dict[str, dict[str, Any]] = {}
    for topology_name, model in models.items():
        print(f"Analysing {topology_name}...")
        try:
            results[topology_name] = {
                "success": True,
                "result": evaluate_truss(model),
            }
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a consistent batch of Karamba-ready truss models."
    )
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=sorted(TOPOLOGY_FACTORIES),
        default=sorted(TOPOLOGY_FACTORIES),
        help="Topologies to generate (default: all)",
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
        "--skip-analysis",
        action="store_true",
        help="Generate JSON and the SVG only; do not call Rhino.Compute/Karamba",
    )
    args = parser.parse_args()

    models = build_models(
        args.topologies,
        span_m=args.span,
        rise_span_ratio=args.rise_ratio,
        top_chord_load_kN_per_m=args.top_chord_load,
        bottom_chord_load_kN_per_m=args.bottom_chord_load,
    )
    write_models(models, args.output_dir)
    print(f"Wrote {len(models)} model(s) to {args.output_dir.resolve()}")

    svg = render(list(models.values()), labels=False, columns=3)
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


if __name__ == "__main__":
    main()
