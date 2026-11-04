"""Call the local Grasshopper/Karamba evaluator through Rhino.Compute."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import compute_rhino3d.Grasshopper as gh
import compute_rhino3d.Util


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFINITION_PATH = PROJECT_DIR / "grasshopper" / "truss_evaluator.gh"

# Hops starts this local service while Rhino/Grasshopper are open.
compute_rhino3d.Util.url = "http://localhost:6500/"


def _decode_result(data: Any) -> dict[str, Any]:
    """Decode the JSON string returned by the Context Print component."""
    value = data

    # Grasshopper returns strings as JSON-encoded values, so the first decode
    # can produce another JSON string.
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, str):
        value = json.loads(value)

    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object from Karamba, got {value!r}")

    return value


def evaluate_truss(model: dict[str, Any]) -> dict[str, Any]:
    """Run one Karamba analysis and return its result JSON as a Python dict."""
    if not DEFINITION_PATH.is_file():
        raise FileNotFoundError(
            f"Cannot find Grasshopper evaluator: {DEFINITION_PATH}"
        )

    payload_json = json.dumps(model)

    input_tree = gh.DataTree("payload_json")
    input_tree.Append([{0}], [payload_json])

    response = gh.EvaluateDefinition(
        str(DEFINITION_PATH),
        [input_tree],
    )

    errors = response.get("errors", [])
    if errors:
        raise RuntimeError("Rhino.Compute errors:\n" + "\n".join(errors))

    warnings = response.get("warnings", [])
    if warnings:
        print("Rhino.Compute warnings:\n" + "\n".join(warnings))

    for output in response.get("values", []):
        if output["ParamName"] != "result_json":
            continue

        for values_at_path in output["InnerTree"].values():
            for value in values_at_path:
                return _decode_result(value["data"])

    available_outputs = [
        output.get("ParamName", "<unnamed>")
        for output in response.get("values", [])
    ]
    raise RuntimeError(
        "Rhino.Compute returned no output named 'result_json'. "
        f"Available outputs: {available_outputs or '<none>'}. "
        "In truss_evaluator.gh, connect the result-export Py3 component's "
        "result_json output to a Context Print component whose Name is "
        "exactly result_json, then save the definition."
    )


if __name__ == "__main__":
    from .truss_geometry import TOPOLOGY_FACTORIES, make_topology

    parser = argparse.ArgumentParser(description="Evaluate one reference truss topology.")
    parser.add_argument("--topology", choices=sorted(TOPOLOGY_FACTORIES), default="king_post")
    parser.add_argument("--span", type=float, default=8.0)
    parser.add_argument("--rise-ratio", type=float, default=0.5)
    parser.add_argument("--uniform-load", type=float, default=1.0, help="Top-chord load in kN/m")
    args = parser.parse_args()

    test_model = make_topology(
        args.topology,
        span_m=args.span,
        rise_m=args.span * args.rise_ratio,
        uniform_load_kN_per_m=args.uniform_load,
    )
    result = evaluate_truss(test_model)
    print(json.dumps(result, indent=2))
