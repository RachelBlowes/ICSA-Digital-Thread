"""Render Karamba topology JSON models as a same-scale SVG comparison sheet.

Examples:
    python visualize_topologies.py
    python -m workflow.visualize_topologies --labels --output outputs/visualizations/topology_comparison.svg
    python -m workflow.visualize_topologies --input outputs/models/current/howe.json outputs/models/current/fink.json
"""

from __future__ import annotations

import argparse
import html
import json
from math import ceil, hypot
from pathlib import Path
from typing import Any


DEFAULT_FILES = [
    "king_post.json",
    "queen_post.json",
    "howe.json",
    "fink.json",
    "monopitch.json",
    "fan.json",
]

BEAM_COLOR = "#0072B2"
TRUSS_COLOR = "#334155"
LOAD_COLOR = "#E69F00"
SUPPORT_COLOR = "#009E73"
TEXT_COLOR = "#0f172a"
BACKGROUND = "#f8fafc"


def read_models(paths: list[Path]) -> list[dict[str, Any]]:
    """Read topology JSON files, rejecting missing or malformed inputs."""
    models = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Topology file not found: {path}")
        with path.open(encoding="utf-8") as file:
            models.append(json.load(file))
    return models


def svg_line(x1: float, y1: float, x2: float, y2: float, **attrs: Any) -> str:
    attributes = " ".join(f'{key}="{value}"' for key, value in attrs.items())
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" {attributes}/>'


def render(models: list[dict[str, Any]], *, labels: bool, columns: int) -> str:
    """Render models as a responsive fixed-size SVG comparison sheet."""
    cell_width = 390
    cell_height = 285
    padding = 38
    rows = ceil(len(models) / columns)
    width = columns * cell_width
    height = rows * cell_height + 44

    all_points = [node["xyz"] for model in models for node in model["nodes"]]
    x_min = min(point[0] for point in all_points)
    x_max = max(point[0] for point in all_points)
    z_min = min(point[2] for point in all_points)
    z_max = max(point[2] for point in all_points)
    x_range = max(x_max - x_min, 1.0)
    z_range = max(z_max - z_min, 1.0)

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
        f'<marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{LOAD_COLOR}"/></marker>',
        "</defs>",
        f'<rect width="100%" height="100%" fill="{BACKGROUND}"/>',
        f'<text x="22" y="28" font-family="Arial, sans-serif" font-size="17" font-weight="700" fill="{TEXT_COLOR}">Topology comparison</text>',
        f'<line x1="225" y1="22" x2="251" y2="22" stroke="{BEAM_COLOR}" stroke-width="4"/><text x="257" y="27" font-family="Arial, sans-serif" font-size="12" fill="{TEXT_COLOR}">beam</text>',
        f'<line x1="307" y1="22" x2="333" y2="22" stroke="{TRUSS_COLOR}" stroke-width="3"/><text x="339" y="27" font-family="Arial, sans-serif" font-size="12" fill="{TEXT_COLOR}">truss</text>',
        f'<line x1="393" y1="14" x2="393" y2="30" stroke="{LOAD_COLOR}" stroke-width="2" marker-end="url(#arrow)"/><text x="401" y="27" font-family="Arial, sans-serif" font-size="12" fill="{TEXT_COLOR}">load</text>',
    ]

    for index, model in enumerate(models):
        row, column = divmod(index, columns)
        origin_x = column * cell_width
        origin_y = 44 + row * cell_height
        inner_width = cell_width - 2 * padding
        inner_height = cell_height - 2 * padding - 36
        scale = min(inner_width / x_range, inner_height / z_range)

        def project(point: list[float]) -> tuple[float, float]:
            x = origin_x + padding + (point[0] - x_min) * scale
            y = origin_y + padding + 28 + (z_max - point[2]) * scale
            return x, y

        nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
        members = {member["id"]: member for member in model["members"]}
        topology_name = html.escape(model.get("topology", "unnamed").replace("_", " ").title())
        geometry = model.get("geometry", {})

        parts.append(
            f'<rect x="{origin_x + 6}" y="{origin_y + 6}" width="{cell_width - 12}" height="{cell_height - 12}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>'
        )
        parts.append(
            f'<text x="{origin_x + cell_width / 2:.1f}" y="{origin_y + 29}" text-anchor="middle" font-family="Arial, sans-serif" font-size="16" font-weight="700" fill="{TEXT_COLOR}">{topology_name}</text>'
        )
        parts.append(
            f'<text x="{origin_x + cell_width / 2:.1f}" y="{origin_y + 47}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#475569">span {geometry.get("span_m", "?")} m · rise {geometry.get("rise_m", "?")} m</text>'
        )

        for member in model["members"]:
            start = project(nodes[member["start_node"]])
            end = project(nodes[member["end_node"]])
            is_beam = member["element_type"] == "beam"
            parts.append(
                svg_line(
                    *start,
                    *end,
                    stroke=BEAM_COLOR if is_beam else TRUSS_COLOR,
                    **{"stroke-width": "4" if is_beam else "2.7", "stroke-linecap": "round"},
                )
            )
            if labels:
                label_x = (start[0] + end[0]) / 2
                label_y = (start[1] + end[1]) / 2 - 7
                parts.append(
                    f'<text x="{label_x:.1f}" y="{label_y:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="#7c2d12">{html.escape(member["id"])}</text>'
                )

        for load in model.get("member_loads", []):
            member = members[load["member_id"]]
            start = project(nodes[member["start_node"]])
            end = project(nodes[member["end_node"]])
            # Conventional UDL notation: a line parallel to the loaded member
            # with evenly spaced arrows in the global downward load direction.
            offset = 22
            parts.append(
                svg_line(
                    start[0], start[1] - offset,
                    end[0], end[1] - offset,
                    stroke=LOAD_COLOR,
                    **{"stroke-width": "1.8"},
                )
            )
            member_length_px = hypot(end[0] - start[0], end[1] - start[1])
            arrow_count = max(3, min(11, round(member_length_px / 28)))
            for arrow_index in range(arrow_count):
                t = arrow_index / (arrow_count - 1)
                x = start[0] + t * (end[0] - start[0])
                y = start[1] + t * (end[1] - start[1])
                parts.append(
                    svg_line(
                        x, y - offset,
                        x, y - 3,
                        stroke=LOAD_COLOR,
                        **{"stroke-width": "1.6", "marker-end": "url(#arrow)"},
                    )
                )
            magnitude = load["force_per_length_kN_per_m"][2]
            parts.append(
                f'<text x="{(start[0] + end[0]) / 2:.1f}" y="{(start[1] + end[1]) / 2 - offset - 5:.1f}" '
                f'text-anchor="middle" font-family="Arial, sans-serif" font-size="10" fill="{LOAD_COLOR}">{abs(magnitude):g} kN/m</text>'
            )

        for support in model.get("supports", []):
            point = project(nodes[support["node_id"]])
            fix = support["fix"]
            if fix[0] or fix[2]:
                # The models use an x-restrained left support (pin) and an
                # x-free right support (roller).  Draw conventional symbols
                # rather than treating both conditions as identical triangles.
                triangle = (
                    f'M {point[0] - 8:.1f} {point[1] + 12:.1f} '
                    f'L {point[0] + 8:.1f} {point[1] + 12:.1f} '
                    f'L {point[0]:.1f} {point[1] + 1:.1f} Z'
                )
                if fix[0]:
                    # Pin: triangle bears directly on the ground line.
                    parts.append(
                        f'<path d="{triangle}" fill="#ffffff" stroke="{SUPPORT_COLOR}" stroke-width="2"/>'
                    )
                    ground_y = point[1] + 14
                else:
                    # Roller: triangle bears on two rollers, then the ground.
                    parts.append(
                        f'<path d="{triangle}" fill="#ffffff" stroke="{SUPPORT_COLOR}" stroke-width="2"/>'
                    )
                    for roller_x in (point[0] - 4.5, point[0] + 4.5):
                        parts.append(
                            f'<circle cx="{roller_x:.1f}" cy="{point[1] + 16:.1f}" r="2.7" '
                            f'fill="#ffffff" stroke="{SUPPORT_COLOR}" stroke-width="1.7"/>'
                        )
                    ground_y = point[1] + 20
                parts.append(
                    svg_line(
                        point[0] - 13,
                        ground_y,
                        point[0] + 13,
                        ground_y,
                        stroke=SUPPORT_COLOR,
                        **{"stroke-width": "2"},
                    )
                )

        for node_id, point in nodes.items():
            x, y = project(point)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.3" fill="#ffffff" stroke="{TEXT_COLOR}" stroke-width="1.2"/>')
            if labels:
                parts.append(f'<text x="{x + 5:.1f}" y="{y - 5:.1f}" font-family="Arial, sans-serif" font-size="10" fill="{TEXT_COLOR}">{html.escape(node_id)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render topology JSON files as an SVG sheet.")
    parser.add_argument(
        "--input",
        nargs="+",
        type=Path,
        default=[Path(name) for name in DEFAULT_FILES],
        help="Topology JSON files to render",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/visualizations/topology_comparison.svg"))
    parser.add_argument("--labels", action="store_true", help="Show node and member IDs")
    parser.add_argument("--columns", type=int, default=3, help="Number of layout columns")
    args = parser.parse_args()

    if args.columns <= 0:
        raise ValueError("--columns must be positive")

    svg = render(read_models(args.input), labels=args.labels, columns=args.columns)
    args.output.write_text(svg, encoding="utf-8")
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
