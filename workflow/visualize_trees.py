"""Render minimum- and maximum-dimension simple-taper trees as one SVG sheet.

Example:
    python visualize_trees.py
"""

from __future__ import annotations

import argparse
import html
import json
from math import ceil
from pathlib import Path
from typing import Any


BACKGROUND = "#f8fafc"
TEXT = "#000000"
MIN_FILL = "#009E73"
MIN_OUTLINE = "#009E73"
SAMPLE_FILL = "#56B4E9"
SAMPLE_OUTLINE = "#56B4E9"
MAX_FILL = "#E69F00"
MAX_OUTLINE = "#E69F00"
GROUND = "#000000"
CROWN = "#CC79A7"


def svg_line(x1: float, y1: float, x2: float, y2: float, **attrs: Any) -> str:
    attributes = " ".join(f'{key}="{value}"' for key, value in attrs.items())
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" {attributes}/>'


def is_extreme_dataset(trees: dict[str, Any]) -> bool:
    """Check for the min/random/max structure produced by tree_taper.py."""
    return bool(trees) and all(
        isinstance(item, dict) and {"minimum", "sampled", "maximum"}.issubset(item)
        for item in trees.values()
    )


def render(trees: dict[str, dict[str, Any]], *, columns: int) -> str:
    """Render lower-bound, sampled, and upper-bound profiles for every species."""
    if columns <= 0:
        raise ValueError("columns must be positive")
    if not is_extreme_dataset(trees):
        raise ValueError(
            "Expected min/random/max tree JSON. Regenerate it with `python tree_taper.py`."
        )

    tree_items = sorted(trees.items())
    cell_width, cell_height, header_height = 330, 282, 79
    rows = ceil(len(tree_items) / columns)
    width = columns * cell_width
    height = header_height + rows * cell_height

    # A single metres-to-pixels scale preserves each stem's real height-to-
    # diameter proportion and makes all cells directly comparable.
    maximum_height_m = max(
        bounds["maximum"]["sampled_dimensions"]["total_height_m"]
        for _, bounds in tree_items
    )
    height_scale = 168.0 / maximum_height_m
    radius_scale = height_scale

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="100%" height="100%" fill="{BACKGROUND}"/>',
        f'<text x="22" y="28" font-family="Arial, sans-serif" font-size="18" font-weight="700" fill="{TEXT}">Tree geometry envelopes — Larsen simple taper</text>',
        f'<text x="22" y="49" font-family="Arial, sans-serif" font-size="11" fill="#475569">Each species shows Table 2 minimum, one valid random sample, and maximum dimensions. Horizontal and vertical dimensions use the same metre scale.</text>',
        f'<rect x="22" y="59" width="15" height="10" fill="{MIN_FILL}" stroke="{MIN_OUTLINE}"/><text x="43" y="68" font-family="Arial, sans-serif" font-size="11" fill="{TEXT}">minimum dimensions</text>',
        f'<rect x="166" y="59" width="15" height="10" fill="{SAMPLE_FILL}" stroke="{SAMPLE_OUTLINE}"/><text x="187" y="68" font-family="Arial, sans-serif" font-size="11" fill="{TEXT}">random sample</text>',
        f'<rect x="286" y="59" width="15" height="10" fill="{MAX_FILL}" stroke="{MAX_OUTLINE}"/><text x="307" y="68" font-family="Arial, sans-serif" font-size="11" fill="{TEXT}">maximum dimensions</text>',
        f'<line x1="450" y1="64" x2="474" y2="64" stroke="{CROWN}" stroke-width="2" stroke-dasharray="2 2"/><text x="480" y="68" font-family="Arial, sans-serif" font-size="11" fill="{TEXT}">crown base</text>',
    ]

    for index, (species_name, bounds) in enumerate(tree_items):
        row, column = divmod(index, columns)
        origin_x = column * cell_width
        origin_y = header_height + row * cell_height
        ground_y = origin_y + 225

        parts.append(
            f'<rect x="{origin_x + 7}" y="{origin_y + 7}" width="{cell_width - 14}" height="{cell_height - 14}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>'
        )
        parts.append(
            f'<text x="{origin_x + cell_width / 2:.1f}" y="{origin_y + 30}" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" font-weight="700" fill="{TEXT}">{html.escape(species_name)}</text>'
        )

        for label, tree, center_x, fill, outline in (
            ("Minimum", bounds["minimum"], origin_x + 65, MIN_FILL, MIN_OUTLINE),
            ("Sample", bounds["sampled"], origin_x + 165, SAMPLE_FILL, SAMPLE_OUTLINE),
            ("Maximum", bounds["maximum"], origin_x + 265, MAX_FILL, MAX_OUTLINE),
        ):
            dimensions = tree["sampled_dimensions"]
            stations = tree["stem_stations"]
            right_profile = [
                (center_x + station["radius_m"] * radius_scale, ground_y - station["height_m"] * height_scale)
                for station in stations
            ]
            left_profile = [
                (center_x - station["radius_m"] * radius_scale, ground_y - station["height_m"] * height_scale)
                for station in reversed(stations)
            ]
            points = " ".join(f"{x:.2f},{y:.2f}" for x, y in right_profile + left_profile)
            parts.append(
                f'<polygon points="{points}" fill="{fill}" fill-opacity="0.5" '
                f'stroke="{outline}" stroke-width="1"/>'
            )
            parts.append(svg_line(center_x - 34, ground_y, center_x + 34, ground_y, stroke=GROUND, **{"stroke-width": "1.2"}))

            crown_y = ground_y - dimensions["crown_base_m"] * height_scale
            parts.append(svg_line(center_x - 18, crown_y, center_x + 18, crown_y, stroke=CROWN, **{"stroke-width": "1.5", "stroke-dasharray": "2 2"}))
            parts.append(f'<text x="{center_x:.1f}" y="{origin_y + 52}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" font-weight="700" fill="{outline}">{label}</text>')
            parts.append(f'<text x="{center_x:.1f}" y="{origin_y + 244}" text-anchor="middle" font-family="Arial, sans-serif" font-size="9" fill="{TEXT}">H {dimensions["total_height_m"]:.1f} m</text>')
            parts.append(f'<text x="{center_x:.1f}" y="{origin_y + 257}" text-anchor="middle" font-family="Arial, sans-serif" font-size="9" fill="{TEXT}">DBH {dimensions["dbh_cm"]:.1f} cm · CB {dimensions["crown_base_m"]:.1f} m</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize lower- and upper-bound tree taper geometry.")
    parser.add_argument("--input", type=Path, default=Path("outputs/trees/generated_trees.json"), help="Min/max tree JSON generated by tree_taper.py")
    parser.add_argument("--output", type=Path, default=Path("outputs/visualizations/tree_samples.svg"), help="SVG image to write")
    parser.add_argument("--columns", type=int, default=4, help="Grid columns")
    args = parser.parse_args()

    trees = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.write_text(render(trees, columns=args.columns), encoding="utf-8")
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
