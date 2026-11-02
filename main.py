"""Generate comparable reference-analysis models for one or more truss topologies.

Examples:
    python main.py
    python main.py --span 10 --rise-ratio 0.35 --uniform-load 1.2
    python main.py --topologies king_post howe fink --output-dir models/span_8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from topologies import TOPOLOGY_FACTORIES, make_topology
from truss_geometry import validate_model


def build_models(
    topology_names: list[str],
    *,
    span_m: float,
    rise_span_ratio: float,
    uniform_load_kN_per_m: float,
) -> dict[str, dict[str, Any]]:
    """Build validated models under a shared geometry/load parameter set."""
    if min(span_m, rise_span_ratio, uniform_load_kN_per_m) <= 0:
        raise ValueError("span, rise/span ratio, and line load must be positive")

    rise_m = span_m * rise_span_ratio
    models: dict[str, dict[str, Any]] = {}

    for topology_name in topology_names:
        model = make_topology(
            topology_name,
            span_m=span_m,
            rise_m=rise_m,
            uniform_load_kN_per_m=uniform_load_kN_per_m,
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
                "line_load_kN_per_m": model["load_definition"]["magnitude_kN_per_m"],
            }
        )

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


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
    parser.add_argument("--span", type=float, default=8.0, help="Span in metres")
    parser.add_argument(
        "--rise-ratio",
        type=float,
        default=0.5,
        help="Rise/span ratio",
    )
    parser.add_argument(
        "--uniform-load",
        type=float,
        default=1.0,
        help="Vertical top-chord line load in kN/m",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("generated_models"),
        help="Directory for generated JSON models and manifest",
    )
    args = parser.parse_args()

    models = build_models(
        args.topologies,
        span_m=args.span,
        rise_span_ratio=args.rise_ratio,
        uniform_load_kN_per_m=args.uniform_load,
    )
    write_models(models, args.output_dir)
    print(f"Wrote {len(models)} model(s) to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
