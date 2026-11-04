"""Render axial-force and bending-moment demand diagrams from Karamba results.

Example:
    python visualize_demand.py
    python visualize_demand.py --model-dir generated_models --output topology_demand.svg
"""

from __future__ import annotations

import argparse
import html
import json
from math import ceil, hypot
from pathlib import Path
from typing import Any


TENSION_COLOR = "#2563eb"
COMPRESSION_COLOR = "#dc2626"
BENDING_POSITIVE_COLOR = "#F0E442"
BENDING_NEGATIVE_COLOR = "#56B4E9"
GEOMETRY_COLOR = "#000000"
TEXT_COLOR = "#0f172a"
BACKGROUND = "#f8fafc"


def svg_line(x1: float, y1: float, x2: float, y2: float, **attrs: Any) -> str:
    attributes = " ".join(f'{key}="{value}"' for key, value in attrs.items())
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" '
        f'x2="{x2:.2f}" y2="{y2:.2f}" {attributes}/>'
    )


def load_inputs(model_dir: Path) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Load successful analysis results together with their corresponding models."""
    result_path = model_dir / "analysis_results.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))

    data = []
    for topology_name, entry in sorted(results.items()):
        if not entry.get("success"):
            print(f"Skipping {topology_name}: analysis was not successful.")
            continue

        model_path = model_dir / f"{topology_name}.json"
        if not model_path.is_file():
            print(f"Skipping {topology_name}: model file not found ({model_path}).")
            continue

        data.append(
            (
                topology_name,
                json.loads(model_path.read_text(encoding="utf-8")),
                entry["result"],
            )
        )

    if not data:
        raise ValueError("No successful analyses were available to visualize.")
    return data


def demand_limits(data: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> tuple[float, float]:
    """Find shared diagram scales, so topology comparisons are meaningful."""
    axial_values = []
    bending_values = []

    for _, _, result in data:
        for demand in result.get("member_demands", []):
            axial_values.append(abs(float(demand.get("axial_force_kN", 0.0))))
            bending_values.extend(
                abs(float(value))
                for value in demand.get("bending_moment_kNm_samples", [])
            )

    return max(axial_values, default=1.0) or 1.0, max(bending_values, default=1.0) or 1.0


def render(data: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> str:
    """Create an SVG with axial and bending diagrams beside each topology."""
    axial_limit, bending_limit = demand_limits(data)
    panel_width = 510
    row_height = 270
    header_height = 72
    width = panel_width * 2
    height = header_height + row_height * len(data)

    all_points = [
        node["xyz"]
        for _, model, _ in data
        for node in model["nodes"]
    ]
    x_min = min(point[0] for point in all_points)
    x_max = max(point[0] for point in all_points)
    z_min = min(point[2] for point in all_points)
    z_max = max(point[2] for point in all_points)
    x_range = max(x_max - x_min, 1.0)
    z_range = max(z_max - z_min, 1.0)

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="100%" height="100%" fill="{BACKGROUND}"/>',
        f'<text x="22" y="28" font-family="Arial, sans-serif" font-size="18" font-weight="700" fill="{TEXT_COLOR}">Topology demand comparison</text>',
        f'<line x1="310" y1="23" x2="334" y2="23" stroke="{TENSION_COLOR}" stroke-width="6"/><text x="341" y="28" font-family="Arial, sans-serif" font-size="11" fill="{TEXT_COLOR}">tension</text>',
        f'<line x1="410" y1="23" x2="434" y2="23" stroke="{COMPRESSION_COLOR}" stroke-width="6"/><text x="441" y="28" font-family="Arial, sans-serif" font-size="11" fill="{TEXT_COLOR}">compression</text>',
        f'<text x="22" y="51" font-family="Arial, sans-serif" font-size="11" fill="#475569">Axial line width scale: {axial_limit:.2f} kN maximum. Bending diagram offset scale: {bending_limit:.2f} kN·m maximum.</text>',
    ]

    for row, (topology_name, model, result) in enumerate(data):
        y_origin = header_height + row * row_height
        nodes = {node["id"]: node["xyz"] for node in model["nodes"]}
        members = {member["id"]: member for member in model["members"]}
        demands = {item["member_id"]: item for item in result["member_demands"]}
        title = html.escape(topology_name.replace("_", " ").title())
        geometry = model.get("geometry", {})
        inner_width = panel_width - 70
        inner_height = 160
        scale = min(inner_width / x_range, inner_height / z_range)

        def project(point: list[float], column: int) -> tuple[float, float]:
            x = column * panel_width + 35 + (point[0] - x_min) * scale
            y = y_origin + 75 + (z_max - point[2]) * scale
            return x, y

        for column, heading in enumerate(("Axial force", "Bending moment")):
            panel_x = column * panel_width
            parts.append(
                f'<rect x="{panel_x + 7}" y="{y_origin + 7}" width="{panel_width - 14}" height="{row_height - 14}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>'
            )
            parts.append(
                f'<text x="{panel_x + panel_width / 2:.1f}" y="{y_origin + 31}" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" font-weight="700" fill="{TEXT_COLOR}">{title} — {heading}</text>'
            )
            parts.append(
                f'<text x="{panel_x + panel_width / 2:.1f}" y="{y_origin + 49}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#475569">span {geometry.get("span_m", "?")} m · rise {geometry.get("rise_m", "?")} m</text>'
            )

        # Axial diagram: colour indicates sign and line thickness magnitude.
        for member_id, member in members.items():
            start = project(nodes[member["start_node"]], 0)
            end = project(nodes[member["end_node"]], 0)
            axial = float(demands.get(member_id, {}).get("axial_force_kN", 0.0))
            width_px = 1.4 + 6.6 * abs(axial) / axial_limit
            color = TENSION_COLOR if axial >= 0 else COMPRESSION_COLOR
            parts.append(
                svg_line(
                    *start,
                    *end,
                    stroke=color,
                    **{"stroke-width": f"{width_px:.2f}", "stroke-linecap": "round"},
                )
            )

        # Bending diagram: baseline is every member; diagrams appear on beams.
        for member_id, member in members.items():
            start = project(nodes[member["start_node"]], 1)
            end = project(nodes[member["end_node"]], 1)
            parts.append(
                svg_line(
                    *start,
                    *end,
                    stroke=GEOMETRY_COLOR,
                    **{"stroke-width": "2.2", "stroke-linecap": "round"},
                )
            )

            samples = demands.get(member_id, {}).get("bending_moment_kNm_samples", [])
            if member["element_type"] != "beam" or len(samples) < 2:
                continue

            dx = end[0] - start[0]
            dy = end[1] - start[1]
            length = hypot(dx, dy)
            if length == 0:
                continue

            # SVG y increases downward; this is a local normal to the member.
            normal_x = -dy / length
            normal_y = dx / length
            offset_scale = 38.0 / bending_limit
            points = []
            baseline = []

            for index, sample in enumerate(samples):
                t = index / (len(samples) - 1)
                base_x = start[0] + t * dx
                base_y = start[1] + t * dy
                moment = float(sample)
                # Plot the conventional bending diagram on the opposite side
                # of the member from the previous rendering orientation.
                points.append((base_x - normal_x * moment * offset_scale, base_y - normal_y * moment * offset_scale))
                baseline.append((base_x, base_y))

            point_text = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            polygon_text = " ".join(
                f"{x:.2f},{y:.2f}" for x, y in baseline + list(reversed(points))
            )
            average_moment = sum(float(value) for value in samples) / len(samples)
            color = BENDING_POSITIVE_COLOR if average_moment >= 0 else BENDING_NEGATIVE_COLOR
            parts.append(f'<polygon points="{polygon_text}" fill="{color}" fill-opacity="0.18"/>')
            parts.append(
                f'<polyline points="{point_text}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>'
            )

        parts.append(
            f'<text x="{22}" y="{y_origin + row_height - 18}" font-family="Arial, sans-serif" font-size="11" fill="#475569">Mass: {float(result.get("mass_kg", 0.0)):.1f} kg · max displacement: {float(result.get("max_displacement_cm", 0.0)):.3f} cm</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render axial-force and bending-moment demand diagrams."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("generated_models"),
        help="Directory containing topology JSON files and analysis_results.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("topology_demand.svg"),
        help="SVG file to write",
    )
    args = parser.parse_args()

    svg = render(load_inputs(args.model_dir))
    args.output.write_text(svg, encoding="utf-8")
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
