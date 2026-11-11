"""Parametric planar truss topology generators.

Every generator returns the same Karamba-ready JSON contract.  The temporary
``stock_items`` entry is a single constant reference section/material for FEA
demand generation; it is not an inventory assignment.
"""

from __future__ import annotations

from math import hypot
from typing import Any, Callable


REFERENCE_STOCK_ID = "REFERENCE_SPF_NO2_2X6"
REFERENCE_STOCK = {
    "id": REFERENCE_STOCK_ID,
    "section": {
        "shape": "filled_rectangular",
        "width_cm": 3.81,
        # Actual dressed 2x6: 1.5 x 5.5 in = 38.1 x 139.7 mm.
        "depth_cm": 13.97,
    },
    "material": {
        "name": "SPF_No2_reference",
        "E_kN_cm2": 758.0,
        "G12_kN_cm2": 292.0,
        "G13_kN_cm2": 292.0,
        "gamma_kN_m3": 4.5,
    },
}


def apply_reference_material(model: dict[str, Any], material: dict[str, Any]) -> None:
    """Replace a newly built model's FEA stock material with a species record."""
    karamba_material = {
        "name": material["name"],
        **material["karamba_material"],
    }
    stock = {
        "id": material["id"],
        "section": dict(REFERENCE_STOCK["section"]),
        "material": karamba_material,
        "material_record": material,
    }
    model["reference_properties"] = stock
    model["stock_items"] = [stock]
    for member in model["members"]:
        member["stock_item_id"] = stock["id"]

MemberSpec = tuple[str, str, str, str, str]
NodeSpec = tuple[str, float, float]


def _make_model(
    name: str,
    nodes: list[NodeSpec],
    members: list[MemberSpec],
    *,
    span_m: float,
    rise_m: float,
    uniform_load_kN_per_m: float,
    bottom_chord_load_kN_per_m: float = 0.0,
) -> dict[str, Any]:
    """Build the common model contract from 2D node/member definitions."""
    if min(span_m, rise_m, uniform_load_kN_per_m) <= 0:
        raise ValueError("span, rise, and top-chord load must be positive")
    if bottom_chord_load_kN_per_m < 0:
        raise ValueError("bottom-chord load magnitude must not be negative")

    node_dict = {node_id: [x, 0.0, z] for node_id, x, z in nodes}
    top_chord_ids = [member_id for member_id, _, _, role, _ in members if role == "top_chord"]

    output_members = [
        {
            "id": member_id,
            "start_node": start,
            "end_node": end,
            "group": role,
            # A distributed member load needs a Karamba beam element.  The
            # bottom chord therefore remains an axial truss by default, but
            # becomes a beam whenever it carries the requested bottom load.
            "element_type": (
                "beam"
                if role == "bottom_chord" and bottom_chord_load_kN_per_m > 0
                else element_type
            ),
            # Retained during the reference-analysis phase so the existing
            # Grasshopper importer can continue to receive section/material data.
            "stock_item_id": REFERENCE_STOCK_ID,
        }
        for member_id, start, end, role, element_type in members
    ]

    top_chord_load_kN = sum(
        hypot(node_dict[end][0] - node_dict[start][0], node_dict[end][2] - node_dict[start][2])
        * uniform_load_kN_per_m
        for member_id, start, end, role, _ in members
        if member_id in top_chord_ids
    )
    bottom_chord_ids = [
        member_id for member_id, _, _, role, _ in members if role == "bottom_chord"
    ]
    bottom_chord_load_kN = sum(
        hypot(node_dict[end][0] - node_dict[start][0], node_dict[end][2] - node_dict[start][2])
        * bottom_chord_load_kN_per_m
        for member_id, start, end, role, _ in members
        if member_id in bottom_chord_ids
    )

    end_node = f"B{max(int(node_id[1:]) for node_id in node_dict if node_id.startswith('B'))}"
    supports = [
        {"node_id": "B0", "fix": [True, True, True]},
        {"node_id": end_node, "fix": [False, True, True]},
    ]
    supports.extend(
        {"node_id": node_id, "fix": [False, True, False]}
        for node_id in node_dict
        if node_id not in {"B0", end_node}
    )

    return {
        "units": {"length": "m", "area": "m2", "force": "kN", "line_load": "kN/m"},
        "model_type": f"planar_{name}_reference_analysis",
        "topology": name,
        "geometry": {"span_m": span_m, "rise_m": rise_m, "rise_span_ratio": rise_m / span_m},
        "reference_properties": REFERENCE_STOCK,
        "stock_items": [REFERENCE_STOCK],
        "nodes": [{"id": node_id, "xyz": xyz} for node_id, xyz in node_dict.items()],
        "members": output_members,
        "supports": supports,
        "member_loads": (
            [
                {
                    "type": "uniform_line_load",
                    "member_id": member_id,
                    "force_per_length_kN_per_m": [0.0, 0.0, -uniform_load_kN_per_m],
                    "coordinate_system": "global",
                    "chord": "top",
                }
                for member_id in top_chord_ids
            ]
            + [
                {
                    "type": "uniform_line_load",
                    "member_id": member_id,
                    "force_per_length_kN_per_m": [0.0, 0.0, -bottom_chord_load_kN_per_m],
                    "coordinate_system": "global",
                    "chord": "bottom",
                }
                for member_id in bottom_chord_ids
            ]
            if bottom_chord_load_kN_per_m > 0
            else [
                {
                    "type": "uniform_line_load",
                    "member_id": member_id,
                    "force_per_length_kN_per_m": [0.0, 0.0, -uniform_load_kN_per_m],
                    "coordinate_system": "global",
                    "chord": "top",
                }
                for member_id in top_chord_ids
            ]
        ),
        "load_definition": {
            "type": "uniform_vertical_line_load_on_top_and_bottom_chords",
            "top_chord_magnitude_kN_per_m": uniform_load_kN_per_m,
            "bottom_chord_magnitude_kN_per_m": bottom_chord_load_kN_per_m,
            "coordinate_system": "global",
            "top_chord_total_load_kN": top_chord_load_kN,
            "bottom_chord_total_load_kN": bottom_chord_load_kN,
            "total_load_kN": top_chord_load_kN + bottom_chord_load_kN,
        },
    }


def make_king_post(*, span_m: float = 8.0, rise_m: float = 4.0, uniform_load_kN_per_m: float = 1.0, bottom_chord_load_kN_per_m: float = 0.0) -> dict[str, Any]:
    half = span_m / 2
    return _make_model(
        "king_post",
        [("B0", 0, 0), ("B1", half, 0), ("B2", span_m, 0), ("T0", half, rise_m)],
        [
            ("BC0", "B0", "B1", "bottom_chord", "truss"),
            ("BC1", "B1", "B2", "bottom_chord", "truss"),
            ("TC0", "B0", "T0", "top_chord", "beam"),
            ("TC1", "T0", "B2", "top_chord", "beam"),
            ("KP0", "B1", "T0", "king_post", "truss"),
        ],
        span_m=span_m, rise_m=rise_m, uniform_load_kN_per_m=uniform_load_kN_per_m, bottom_chord_load_kN_per_m=bottom_chord_load_kN_per_m,
    )


def make_scissor(*, span_m: float = 8.0, rise_m: float = 4.0, uniform_load_kN_per_m: float = 1.0, bottom_chord_load_kN_per_m: float = 0.0) -> dict[str, Any]:
    """Make a symmetric scissor truss with crossed, raised tie members."""
    quarter = span_m / 4.0
    nodes = [
        ("B0", 0, 0), ("B4", span_m, 0),
        ("T1", quarter, rise_m / 2.0), ("T2", span_m / 2.0, rise_m),
        ("T3", 3.0 * quarter, rise_m / 2.0),
        # Intersection of ties B0-T3 and B4-T1.
        ("C0", span_m / 2.0, rise_m / 3.0),
    ]
    members = [
        ("TC0", "B0", "T1", "top_chord", "beam"),
        ("TC1", "T1", "T2", "top_chord", "beam"),
        ("TC2", "T2", "T3", "top_chord", "beam"),
        ("TC3", "T3", "B4", "top_chord", "beam"),
        # Split the intersecting ties at C0 so the analysis has a physical
        # central scissor joint rather than two members passing through.
        ("SC0", "B0", "C0", "scissor_tie", "truss"),
        ("SC1", "C0", "T3", "scissor_tie", "truss"),
        ("SC2", "B4", "C0", "scissor_tie", "truss"),
        ("SC3", "C0", "T1", "scissor_tie", "truss"),
        ("V0", "C0", "T2", "vertical", "truss"),
    ]
    return _make_model("scissor", nodes, members, span_m=span_m, rise_m=rise_m, uniform_load_kN_per_m=uniform_load_kN_per_m, bottom_chord_load_kN_per_m=bottom_chord_load_kN_per_m)


def _four_panel_nodes(span_m: float, rise_m: float) -> list[NodeSpec]:
    quarter = span_m / 4
    return [
        ("B0", 0, 0), ("B1", quarter, 0), ("B2", 2 * quarter, 0), ("B3", 3 * quarter, 0), ("B4", span_m, 0),
        ("T1", quarter, rise_m / 2), ("T2", 2 * quarter, rise_m), ("T3", 3 * quarter, rise_m / 2),
    ]


def _four_panel_chords() -> list[MemberSpec]:
    return [
        ("BC0", "B0", "B1", "bottom_chord", "truss"),
        ("BC1", "B1", "B2", "bottom_chord", "truss"),
        ("BC2", "B2", "B3", "bottom_chord", "truss"),
        ("BC3", "B3", "B4", "bottom_chord", "truss"),
        ("TC0", "B0", "T1", "top_chord", "beam"),
        ("TC1", "T1", "T2", "top_chord", "beam"),
        ("TC2", "T2", "T3", "top_chord", "beam"),
        ("TC3", "T3", "B4", "top_chord", "beam"),
    ]


def make_howe(*, span_m: float = 8.0, rise_m: float = 4.0, uniform_load_kN_per_m: float = 1.0, bottom_chord_load_kN_per_m: float = 0.0) -> dict[str, Any]:
    members = _four_panel_chords() + [
        ("V1", "B1", "T1", "vertical", "truss"),
        ("V2", "B2", "T2", "vertical", "truss"),
        ("V3", "B3", "T3", "vertical", "truss"),
        # The simple Howe layout has diagonals running from the central lower
        # panel point outward to the upper quarter points.
        ("D1", "B2", "T1", "howe_diagonal", "truss"),
        ("D2", "B2", "T3", "howe_diagonal", "truss"),
    ]
    return _make_model("howe", _four_panel_nodes(span_m, rise_m), members, span_m=span_m, rise_m=rise_m, uniform_load_kN_per_m=uniform_load_kN_per_m, bottom_chord_load_kN_per_m=bottom_chord_load_kN_per_m)


def make_fink(*, span_m: float = 8.0, rise_m: float = 4.0, uniform_load_kN_per_m: float = 1.0, bottom_chord_load_kN_per_m: float = 0.0) -> dict[str, Any]:
    sixth = span_m / 6
    nodes = [
        ("B0", 0, 0), ("B1", 2 * sixth, 0), ("B2", 4 * sixth, 0), ("B3", span_m, 0),
        # Split the top chord only at web intersections and the apex.
        ("T1", sixth, rise_m / 3), ("T3", 3 * sixth, rise_m), ("T5", 5 * sixth, rise_m / 3),
    ]
    members = [
        ("BC0", "B0", "B1", "bottom_chord", "truss"),
        ("BC1", "B1", "B2", "bottom_chord", "truss"),
        ("BC2", "B2", "B3", "bottom_chord", "truss"),
        ("TC0", "B0", "T1", "top_chord", "beam"),
        ("TC1", "T1", "T3", "top_chord", "beam"),
        ("TC2", "T3", "T5", "top_chord", "beam"),
        ("TC3", "T5", "B3", "top_chord", "beam"),
        # Fink layout: same chord geometry as Fan, without the vertical webs
        # B1-T2 and B2-T4.
        ("D1", "B1", "T1", "fink_web", "truss"),
        ("D2", "B1", "T3", "fink_web", "truss"),
        ("D3", "B2", "T3", "fink_web", "truss"),
        ("D4", "B2", "T5", "fink_web", "truss"),
    ]
    return _make_model("fink", nodes, members, span_m=span_m, rise_m=rise_m, uniform_load_kN_per_m=uniform_load_kN_per_m, bottom_chord_load_kN_per_m=bottom_chord_load_kN_per_m)


def make_fan(*, span_m: float = 8.0, rise_m: float = 4.0, uniform_load_kN_per_m: float = 1.0, bottom_chord_load_kN_per_m: float = 0.0) -> dict[str, Any]:
    sixth = span_m / 6
    nodes = [
        ("B0", 0, 0), ("B1", 2 * sixth, 0), ("B2", 4 * sixth, 0), ("B3", span_m, 0),
        ("T1", sixth, rise_m / 3), ("T2", 2 * sixth, 2 * rise_m / 3),
        ("T3", 3 * sixth, rise_m),
        ("T4", 4 * sixth, 2 * rise_m / 3), ("T5", 5 * sixth, rise_m / 3),
    ]
    members = [
        # Three bottom-chord and six top-chord segments.
        ("BC0", "B0", "B1", "bottom_chord", "truss"),
        ("BC1", "B1", "B2", "bottom_chord", "truss"),
        ("BC2", "B2", "B3", "bottom_chord", "truss"),
        ("TC0", "B0", "T1", "top_chord", "beam"),
        ("TC1", "T1", "T2", "top_chord", "beam"),
        ("TC2", "T2", "T3", "top_chord", "beam"),
        ("TC3", "T3", "T4", "top_chord", "beam"),
        ("TC4", "T4", "T5", "top_chord", "beam"),
        ("TC5", "T5", "B3", "top_chord", "beam"),
        # Symmetric fan web, matching the supplied reference diagram.
        ("F1", "B1", "T1", "fan_web", "truss"),
        ("F2", "B1", "T2", "fan_web", "truss"),
        ("F3", "B1", "T3", "fan_web", "truss"),
        ("F4", "B2", "T3", "fan_web", "truss"),
        ("F5", "B2", "T4", "fan_web", "truss"),
        ("F6", "B2", "T5", "fan_web", "truss"),
    ]
    return _make_model("fan", nodes, members, span_m=span_m, rise_m=rise_m, uniform_load_kN_per_m=uniform_load_kN_per_m, bottom_chord_load_kN_per_m=bottom_chord_load_kN_per_m)


def make_queen_post(*, span_m: float = 8.0, rise_m: float = 4.0, uniform_load_kN_per_m: float = 1.0, bottom_chord_load_kN_per_m: float = 0.0) -> dict[str, Any]:
    quarter = span_m / 4
    nodes = [
        ("B0", 0, 0), ("B1", span_m / 2, 0), ("B2", span_m, 0),
        ("T1", quarter, rise_m / 2), ("T2", span_m / 2, rise_m), ("T3", 3 * quarter, rise_m / 2),
    ]
    members = [
        ("BC0", "B0", "B1", "bottom_chord", "truss"), ("BC1", "B1", "B2", "bottom_chord", "truss"),
        ("TC0", "B0", "T1", "top_chord", "beam"), ("TC1", "T1", "T2", "top_chord", "beam"), ("TC2", "T2", "T3", "top_chord", "beam"), ("TC3", "T3", "B2", "top_chord", "beam"),
        # Simple queen-post web matching the selected reference diagram.
        ("QP0", "B1", "T2", "queen_post", "truss"),
        ("D1", "B1", "T1", "queen_web", "truss"), ("D2", "B1", "T3", "queen_web", "truss"),
    ]
    return _make_model("queen_post", nodes, members, span_m=span_m, rise_m=rise_m, uniform_load_kN_per_m=uniform_load_kN_per_m, bottom_chord_load_kN_per_m=bottom_chord_load_kN_per_m)


def make_pratt(*, span_m: float = 8.0, rise_m: float = 4.0, uniform_load_kN_per_m: float = 1.0, bottom_chord_load_kN_per_m: float = 0.0) -> dict[str, Any]:
    """Make a four-panel pitched Pratt truss with diagonals sloping to centre."""
    members = _four_panel_chords() + [
        ("V1", "B1", "T1", "vertical", "truss"),
        ("V2", "B2", "T2", "vertical", "truss"),
        ("V3", "B3", "T3", "vertical", "truss"),
        # Pratt diagonals slope upward toward the apex/centre of the truss,
        # reversing the Howe diagonal direction while retaining its panel grid.
        ("D1", "B1", "T2", "pratt_diagonal", "truss"),
        ("D2", "B3", "T2", "pratt_diagonal", "truss"),
    ]
    return _make_model("pratt", _four_panel_nodes(span_m, rise_m), members, span_m=span_m, rise_m=rise_m, uniform_load_kN_per_m=uniform_load_kN_per_m, bottom_chord_load_kN_per_m=bottom_chord_load_kN_per_m)


def make_monopitch(*, span_m: float = 8.0, rise_m: float = 4.0, uniform_load_kN_per_m: float = 1.0, bottom_chord_load_kN_per_m: float = 0.0) -> dict[str, Any]:
    quarter = span_m / 4
    nodes = [(f"B{i}", i * quarter, 0) for i in range(5)] + [
        ("T1", quarter, rise_m / 4), ("T2", 2 * quarter, rise_m / 2), ("T3", 3 * quarter, 3 * rise_m / 4), ("T4", span_m, rise_m),
    ]
    members = [
        ("BC0", "B0", "B1", "bottom_chord", "truss"), ("BC1", "B1", "B2", "bottom_chord", "truss"), ("BC2", "B2", "B3", "bottom_chord", "truss"), ("BC3", "B3", "B4", "bottom_chord", "truss"),
        ("TC0", "B0", "T1", "top_chord", "beam"), ("TC1", "T1", "T2", "top_chord", "beam"), ("TC2", "T2", "T3", "top_chord", "beam"), ("TC3", "T3", "T4", "top_chord", "beam"),
        ("V1", "B1", "T1", "vertical", "truss"), ("V2", "B2", "T2", "vertical", "truss"), ("V3", "B3", "T3", "vertical", "truss"), ("V4", "B4", "T4", "vertical", "truss"),
        ("D1", "B1", "T2", "monopitch_web", "truss"), ("D2", "B2", "T3", "monopitch_web", "truss"), ("D3", "B3", "T4", "monopitch_web", "truss"),
    ]
    return _make_model("monopitch", nodes, members, span_m=span_m, rise_m=rise_m, uniform_load_kN_per_m=uniform_load_kN_per_m, bottom_chord_load_kN_per_m=bottom_chord_load_kN_per_m)


TOPOLOGY_FACTORIES: dict[str, Callable[..., dict[str, Any]]] = {
    "king_post": make_king_post,
    "scissor": make_scissor,
    "queen_post": make_queen_post,
    "howe": make_howe,
    "fink": make_fink,
    "pratt": make_pratt,
    "fan": make_fan,
    # Kept for loading or explicitly rerunning legacy monopitch studies. It is
    # intentionally excluded from DEFAULT_TOPOLOGIES below.
    "monopitch": make_monopitch,
}

# Topologies run by default in the single-tree and batch workflows. Pratt and
# scissor replace the former monopitch and king-post alternatives; legacy
# factories remain explicit opt-in command-line choices.
DEFAULT_TOPOLOGIES = ("fan", "fink", "howe", "pratt", "queen_post", "scissor")


def make_topology(name: str, **kwargs: Any) -> dict[str, Any]:
    """Generate a supported topology by its stable name."""
    try:
        return TOPOLOGY_FACTORIES[name](**kwargs)
    except KeyError as exc:
        choices = ", ".join(TOPOLOGY_FACTORIES)
        raise ValueError(f"Unknown topology {name!r}. Choose one of: {choices}") from exc
