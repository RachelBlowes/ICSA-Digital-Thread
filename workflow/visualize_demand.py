"""Render axial-force, bending-moment, and shear-force diagrams from Karamba.

Example:
    python visualize_demand.py
    python -m workflow.visualize_demand --model-dir outputs/models/current --output outputs/visualizations/topology_demand.svg
"""

from __future__ import annotations

import argparse
import html
import json
from math import hypot
from pathlib import Path
from typing import Any


TENSION_COLOR = "#332288"
COMPRESSION_COLOR = "#CC6677"
BENDING_POSITIVE_COLOR = "#DDCC77"
BENDING_NEGATIVE_COLOR = "#88CCEE"
SHEAR_POSITIVE_COLOR = "#117733"
SHEAR_NEGATIVE_COLOR = "#AA4499"
GEOMETRY_COLOR = "#000000"
TEXT_COLOR = "#000000"
BACKGROUND = "#ffffff"


def svg_line(x1: float, y1: float, x2: float, y2: float, **attrs: Any) -> str:
    attributes = " ".join(f'{key}="{value}"' for key, value in attrs.items())
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" '
        f'x2="{x2:.2f}" y2="{y2:.2f}" {attributes}/>'
    )


def load_inputs(model_dir: Path) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Load successful current-manifest analyses with their corresponding models."""
    result_path = model_dir / "analysis_results.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))

    manifest_path = model_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        topology_names = [
            str(entry["topology"])
            for entry in manifest.get("models", [])
            if "topology" in entry
        ]
    else:
        # Retain support for a manually assembled directory without a manifest.
        topology_names = sorted(results)

    data = []
    for topology_name in topology_names:
        entry = results.get(topology_name)
        if entry is None:
            print(f"Skipping {topology_name}: no analysis result was found.")
            continue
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


def demand_limits(
    data: list[tuple[str, dict[str, Any], dict[str, Any]]],
) -> tuple[float, float, float]:
    """Find shared diagram scales, so topology comparisons are meaningful."""
    axial_values = []
    bending_values = []
    shear_values = []

    for _, _, result in data:
        for demand in result.get("member_demands", []):
            axial_values.append(abs(float(demand.get("axial_force_kN", 0.0))))
            bending_values.extend(
                abs(float(value))
                for value in demand.get("bending_moment_kNm_samples", [])
            )
            shear_values.extend(
                abs(float(value))
                for value in demand.get("shear_force_kN_samples", [])
            )

    return (
        max(axial_values, default=1.0) or 1.0,
        max(bending_values, default=1.0) or 1.0,
        max(shear_values, default=1.0) or 1.0,
    )


def render(data: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> str:
    """Create an SVG with axial, bending, and shear diagrams per topology."""
    axial_limit, bending_limit, shear_limit = demand_limits(data)
    panel_width = 400
    row_height = 270
    header_height = 84
    width = panel_width * 3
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
        f'<text x="22" y="67" font-family="Arial, sans-serif" font-size="11" fill="#000000">Shear diagram offset scale: {shear_limit:.2f} kN maximum.</text>',
        f'<text x="22" y="51" font-family="Arial, sans-serif" font-size="11" fill="#000000">Axial line width scale: {axial_limit:.2f} kN maximum. Bending diagram offset scale: {bending_limit:.2f} kN·m maximum.</text>',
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

        for column, heading in enumerate(("Axial force", "Bending moment", "Shear force")):
            panel_x = column * panel_width
            parts.append(
                f'<rect x="{panel_x + 7}" y="{y_origin + 7}" width="{panel_width - 14}" height="{row_height - 14}" rx="10" fill="#ffffff" stroke="#88CCEE"/>'
            )
            parts.append(
                f'<text x="{panel_x + panel_width / 2:.1f}" y="{y_origin + 31}" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" font-weight="700" fill="{TEXT_COLOR}">{title} — {heading}</text>'
            )
            parts.append(
                f'<text x="{panel_x + panel_width / 2:.1f}" y="{y_origin + 49}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#000000">span {geometry.get("span_m", "?")} m · rise {geometry.get("rise_m", "?")} m</text>'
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

        # Shear diagram: baseline is every member; diagrams appear on beams.
        # The sign convention is the local Karamba member-force convention.
        for member_id, member in members.items():
            start = project(nodes[member["start_node"]], 2)
            end = project(nodes[member["end_node"]], 2)
            parts.append(
                svg_line(
                    *start,
                    *end,
                    stroke=GEOMETRY_COLOR,
                    **{"stroke-width": "2.2", "stroke-linecap": "round"},
                )
            )

            samples = demands.get(member_id, {}).get("shear_force_kN_samples", [])
            if member["element_type"] != "beam" or len(samples) < 2:
                continue

            dx = end[0] - start[0]
            dy = end[1] - start[1]
            length = hypot(dx, dy)
            if length == 0:
                continue

            normal_x = -dy / length
            normal_y = dx / length
            # Choose the normal whose screen direction is upward. This makes
            # positive shear consistently plot above the element axis.
            if normal_y > 0:
                normal_x = -normal_x
                normal_y = -normal_y
            offset_scale = 38.0 / shear_limit

            def point_at(t: float, value: float) -> tuple[tuple[float, float], tuple[float, float]]:
                """Return the member-axis point and the offset shear point."""
                base = (start[0] + t * dx, start[1] + t * dy)
                plotted = (
                    base[0] + normal_x * value * offset_scale,
                    base[1] + normal_y * value * offset_scale,
                )
                return base, plotted

            values = [float(value) for value in samples]
            sample_count = len(values)

            # Draw each interval independently. If it crosses zero, split it
            # at the interpolated zero point so positive and negative regions
            # receive their own fill and line colour.
            for index, (start_value, end_value) in enumerate(zip(values, values[1:])):
                start_t = index / (sample_count - 1)
                end_t = (index + 1) / (sample_count - 1)
                interval_parts: list[tuple[float, float, float, float, str]] = []

                if start_value >= 0.0 and end_value >= 0.0:
                    interval_parts.append(
                        (start_t, start_value, end_t, end_value, SHEAR_POSITIVE_COLOR)
                    )
                elif start_value <= 0.0 and end_value <= 0.0:
                    interval_parts.append(
                        (start_t, start_value, end_t, end_value, SHEAR_NEGATIVE_COLOR)
                    )
                else:
                    zero_fraction = start_value / (start_value - end_value)
                    zero_t = start_t + (end_t - start_t) * zero_fraction
                    start_color = (
                        SHEAR_POSITIVE_COLOR
                        if start_value > 0.0
                        else SHEAR_NEGATIVE_COLOR
                    )
                    end_color = (
                        SHEAR_POSITIVE_COLOR
                        if end_value > 0.0
                        else SHEAR_NEGATIVE_COLOR
                    )
                    interval_parts.extend(
                        [
                            (start_t, start_value, zero_t, 0.0, start_color),
                            (zero_t, 0.0, end_t, end_value, end_color),
                        ]
                    )

                for t0, value0, t1, value1, color in interval_parts:
                    base0, point0 = point_at(t0, value0)
                    base1, point1 = point_at(t1, value1)
                    polygon_text = " ".join(
                        f"{x:.2f},{y:.2f}"
                        for x, y in (base0, base1, point1, point0)
                    )
                    line_text = " ".join(
                        f"{x:.2f},{y:.2f}" for x, y in (point0, point1)
                    )
                    parts.append(
                        f'<polygon points="{polygon_text}" fill="{color}" fill-opacity="0.22"/>'
                    )
                    parts.append(
                        f'<polyline points="{line_text}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>'
                    )

        parts.append(
            f'<text x="{22}" y="{y_origin + row_height - 18}" font-family="Arial, sans-serif" font-size="11" fill="#000000">Mass: {float(result.get("mass_kg", 0.0)):.1f} kg · max displacement: {float(result.get("max_displacement_cm", 0.0)):.3f} cm</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render axial-force, bending-moment, and shear-force demand diagrams."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("outputs/models/current"),
        help="Directory containing topology JSON files and analysis_results.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/visualizations/topology_demand.svg"),
        help="SVG file to write",
    )
    args = parser.parse_args()

    svg = render(load_inputs(args.model_dir))
    args.output.write_text(svg, encoding="utf-8")
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
