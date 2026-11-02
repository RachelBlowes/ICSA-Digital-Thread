"""Create a simple planar Warren truss for Karamba3D.

The generated JSON is deliberately made of plain numbers and IDs so it can be
read by a Rhino 8 Grasshopper Python 3 component, sent to Rhino.Compute, or
used directly by an external optimisation script.

Units are metres, square metres, and newtons throughout.

Example:
    python truss_geometry.py --output warren_truss.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def make_warren_truss(
    *,
    span_m: float = 10.0,
    panel_count: int = 4,
    height_m: float = 2.2,
    chord_area_m2: float = 0.0030,
    diagonal_area_m2: float = 0.0020,
    total_load_n: float = -5_000.0,
) -> dict[str, Any]:
    """Return a pin-jointed, in-plane Warren truss input model.

    The truss lies in the XZ plane. The Y direction is restrained at every
    node in Grasshopper so Karamba solves it as a 2D truss rather than an
    unstable 3D mechanism.
    """
    if panel_count < 2:
        raise ValueError("panel_count must be at least 2")
    if min(span_m, height_m, chord_area_m2, diagonal_area_m2) <= 0:
        raise ValueError("span, height, and member areas must be positive")
    if total_load_n >= 0:
        raise ValueError("total_load_n must be negative (a downward Z load)")

    panel_width = span_m / panel_count
    nodes: list[dict[str, Any]] = []

    # Bottom chord nodes: B0 ... Bn.
    for i in range(panel_count + 1):
        nodes.append({"id": f"B{i}", "xyz": [i * panel_width, 0.0, 0.0]})

    # Top nodes sit above the centre of each bottom-chord panel: T0 ... T(n-1).
    for i in range(panel_count):
        nodes.append(
            {
                "id": f"T{i}",
                "xyz": [(i + 0.5) * panel_width, 0.0, height_m],
            }
        )

    members: list[dict[str, Any]] = []

    def add_member(member_id: str, start: str, end: str, area: float, group: str) -> None:
        members.append(
            {
                "id": member_id,
                "start_node": start,
                "end_node": end,
                "area_m2": area,
                "group": group,
            }
        )

    for i in range(panel_count):
        add_member(f"BC{i}", f"B{i}", f"B{i + 1}", chord_area_m2, "bottom_chord")
        add_member(f"D_left_{i}", f"B{i}", f"T{i}", diagonal_area_m2, "diagonal")
        add_member(f"D_right_{i}", f"T{i}", f"B{i + 1}", diagonal_area_m2, "diagonal")

    for i in range(panel_count - 1):
        add_member(f"TC{i}", f"T{i}", f"T{i + 1}", chord_area_m2, "top_chord")

    # Pin at B0 and roller at the far end. Every node is held in Y to retain
    # the intended 2D behaviour in Karamba's 3D coordinate system.
    supports = [
        {"node_id": "B0", "fix": [True, True, True]},
        {"node_id": f"B{panel_count}", "fix": [False, True, True]},
    ]

    # Split the downward loading between the two top nodes closest to midspan.
    loaded_top_nodes = [f"T{(panel_count - 1) // 2}", f"T{panel_count // 2}"]
    loaded_top_nodes = list(dict.fromkeys(loaded_top_nodes))
    load_per_node = total_load_n / len(loaded_top_nodes)
    loads = [
        {"node_id": node_id, "force_n": [0.0, 0.0, load_per_node]}
        for node_id in loaded_top_nodes
    ]

    return {
        "units": {"length": "m", "area": "m2", "force": "N"},
        "model_type": "planar_pin_jointed_truss",
        "nodes": nodes,
        "members": members,
        "supports": supports,
        "loads": loads,
    }


def validate_model(model: dict[str, Any]) -> None:
    """Catch ID/connectivity errors before the model reaches Grasshopper."""
    node_ids = [node["id"] for node in model["nodes"]]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError("Node IDs must be unique")

    known_nodes = set(node_ids)
    for member in model["members"]:
        if member["start_node"] not in known_nodes or member["end_node"] not in known_nodes:
            raise ValueError(f"Member {member['id']} references an unknown node")
        if member["area_m2"] <= 0:
            raise ValueError(f"Member {member['id']} has a non-positive area")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Warren truss as Karamba-ready JSON.")
    parser.add_argument("--output", type=Path, default=Path("warren_truss.json"))
    parser.add_argument("--span", type=float, default=10.0, help="Truss span in metres")
    parser.add_argument("--panels", type=int, default=4, help="Number of Warren panels")
    parser.add_argument("--height", type=float, default=2.2, help="Truss height in metres")
    args = parser.parse_args()

    model = make_warren_truss(span_m=args.span, panel_count=args.panels, height_m=args.height)
    validate_model(model)
    args.output.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"Wrote {args.output.resolve()} ({len(model['nodes'])} nodes, {len(model['members'])} members)")


if __name__ == "__main__":
    main()
