"""Generate reference-analysis models for candidate truss topologies.

Use this module as the stable entry point for geometry generation. The actual
topology definitions live in :mod:`topologies`, so inventory allocation can be
added later without changing the topology contract.

Examples:
    python truss_geometry.py --topology howe --output howe.json
    python truss_geometry.py --topology fink --span 8 --rise-ratio 0.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .topologies import TOPOLOGY_FACTORIES, make_king_post, make_topology


# Compatibility name for the existing evaluator script. New code should use
# make_topology("king_post", ...) or one of the named factory functions.
make_king_post_truss = make_king_post


def validate_model(model: dict[str, Any]) -> None:
    """Catch connectivity and reference-analysis contract errors early."""
    node_ids = [node["id"] for node in model["nodes"]]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError("Node IDs must be unique")

    known_nodes = set(node_ids)
    member_ids = [member["id"] for member in model["members"]]
    if len(member_ids) != len(set(member_ids)):
        raise ValueError("Member IDs must be unique")

    for member in model["members"]:
        if member["start_node"] not in known_nodes or member["end_node"] not in known_nodes:
            raise ValueError(f"Member {member['id']} references an unknown node")
        if member["element_type"] not in {"beam", "truss"}:
            raise ValueError(f"Member {member['id']} has an invalid element type")

    for load in model["member_loads"]:
        if load["member_id"] not in member_ids:
            raise ValueError(f"Load references unknown member {load['member_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Karamba-ready reference truss model.")
    parser.add_argument("--topology", choices=sorted(TOPOLOGY_FACTORIES), default="king_post")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--span", type=float, default=8.0, help="Span in metres")
    parser.add_argument(
        "--rise-ratio",
        type=float,
        default=0.5,
        help="Rise/span ratio (default: 0.5)",
    )
    parser.add_argument(
        "--uniform-load",
        type=float,
        default=1.0,
        help="Downward vertical top-chord line load in kN/m",
    )
    args = parser.parse_args()

    rise_m = args.span * args.rise_ratio
    model = make_topology(
        args.topology,
        span_m=args.span,
        rise_m=rise_m,
        uniform_load_kN_per_m=args.uniform_load,
    )
    validate_model(model)

    output = args.output or Path(f"{args.topology}_truss.json")
    output.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"Wrote {output.resolve()} ({len(model['nodes'])} nodes, {len(model['members'])} members)")


if __name__ == "__main__":
    main()
