"""Render normalized radar charts for the CSV-included NDS species groups.

Run from the repository root::

    python -m workflow.visualize_nds_material_groups

Each panel represents one NDS species group, rather than one individual taper
species.  Values are No. 2 visual dimension-lumber reference values from the
active material registry.  Every radial axis is normalized by that property's
largest value across the plotted group dataset, so a radius of one is the
highest group value for that individual property.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .nds_materials import material_for_species, included_species


DEFAULT_OUTPUT = Path("outputs/visualizations/nds_group_mechanical_properties.svg")

# Usable area on a portrait A4 page after the requested margins:
# 21.0 - 4.7 - 4.6 = 11.7 cm wide; 29.7 - 5.0 - 5.6 = 19.1 cm high.
PORTRAIT_A4_CONTENT_WIDTH_CM = 11.7
# Reduced height after removing secondary annotations; this remains within the
# available 19.1 cm portrait-A4 content height.
PORTRAIT_A4_CONTENT_HEIGHT_CM = 13.2

# Paul Tol's muted qualitative palette; one restrained colour per group panel.
COLORS = (
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933",
    "#DDCC77", "#CC6677", "#882255", "#AA4499", "#000000",
)
INK = "#000000"
MUTED = "#000000"
FONT_FAMILY = "Arial"
SYMBOL_FONT_FAMILY = "DejaVu Sans"
FONT_SIZE_PT = 8

# Keep the coniferous NDS groups together before the hardwood groups. These
# labels are the material-registry group names, not individual taper species.
SOFTWOOD_GROUP_ORDER = (
    "Eastern White Pine",
    "Southern Pine",
    "Baldcypress",
)

# Hemlock is retained in the material registry and workflow data, but omitted
# from the comparative figures because it produces no complete trusses in the
# maximum-tree capacity study.
FIGURE_EXCLUDED_SPECIES = {"Hemlock"}

# These are the NDS strength/stiffness properties plus the tabulated
# oven-dry specific gravity. Strength and stiffness are reported in MPa after
# conversion by ``material_for_species``; specific gravity is dimensionless.
PROPERTIES = (
    ("Fb_bending", "Fb", " MPa"),
    ("Ft_tension_parallel", "Ft∥", " MPa"),
    ("Fv_shear_parallel", "Fv∥", " MPa"),
    ("Fc_compression_perpendicular", "Fc⊥", " MPa"),
    ("Fc_compression_parallel", "Fc∥", " MPa"),
    ("E", "E", " MPa"),
    ("specific_gravity_oven_dry", "G", ""),
)


def group_material_records() -> dict[str, dict[str, Any]]:
    """Return one material record and all represented taper species per group."""
    members: dict[str, list[str]] = defaultdict(list)
    records: dict[str, dict[str, Any]] = {}
    for species in included_species():
        if species in FIGURE_EXCLUDED_SPECIES:
            continue
        material = material_for_species(species)
        group = str(material["nds_species_group"])
        members[group].append(species)
        records.setdefault(group, material)
    return {
        group: {"material": records[group], "species": tuple(sorted(names))}
        for group, names in members.items()
    }


def render(output: Path) -> None:
    """Write a small-multiple normalized mechanical-property radar chart."""
    plt.rcParams.update({"font.family": FONT_FAMILY, "font.size": FONT_SIZE_PT})
    groups = group_material_records()
    softwoods = [group for group in SOFTWOOD_GROUP_ORDER if group in groups]
    hardwoods = sorted(group for group in groups if group not in softwoods)
    group_names = softwoods + hardwoods
    keys = [key for key, _, _ in PROPERTIES]
    labels = [label for _, label, _ in PROPERTIES]
    units = [unit for _, _, unit in PROPERTIES]
    raw = {
        group: [
            float(
                groups[group]["material"]["specific_gravity_oven_dry"]
                if key == "specific_gravity_oven_dry"
                else groups[group]["material"]["clear_wood_screening_values_MPa"][key]
            )
            for key in keys
        ]
        for group in group_names
    }
    maximums = np.max(np.asarray(list(raw.values()), dtype=float), axis=0)
    angles = np.linspace(0, 2 * np.pi, len(keys), endpoint=False)
    closed_angles = np.append(angles, angles[0])

    figure = plt.figure(
        figsize=(
            PORTRAIT_A4_CONTENT_WIDTH_CM / 2.54,
            PORTRAIT_A4_CONTENT_HEIGHT_CM / 2.54,
        ),
        facecolor="white",
    )
    # Three softwoods occupy the first row. The six hardwood groups use two
    # centred rows of three panels, each with equal horizontal allocation.
    grid = figure.add_gridspec(
        3, 12, left=.12, right=.945, bottom=.055, top=.84,
        wspace=.20, hspace=.46,
    )
    axes = [
        figure.add_subplot(grid[0, column * 4:(column + 1) * 4], projection="polar")
        for column in range(3)
    ]
    axes.extend(
        figure.add_subplot(grid[row, column * 4:(column + 1) * 4], projection="polar")
        for row in (1, 2)
        for column in range(3)
    )

    for index, group in enumerate(group_names):
        axis = axes[index]
        normalized = np.asarray(raw[group], dtype=float) / maximums
        closed_values = np.append(normalized, normalized[0])
        color = COLORS[index % len(COLORS)]
        axis.plot(closed_angles, closed_values, color=color, linewidth=1.0)
        axis.fill(closed_angles, closed_values, color=color, alpha=.23)
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        axis.set_xticks(
            angles, labels, fontsize=FONT_SIZE_PT, color=INK,
            fontfamily=SYMBOL_FONT_FAMILY,
        )
        axis.tick_params(axis="x", pad=0)
        axis.set_ylim(0, 1)
        axis.set_yticks((.25, .5, .75, 1.0), ("", "", "", ""))
        # Keep the outer-ring value inside the plot so it cannot collide with
        # property symbols placed beyond the circumference.
        axis.text(
            np.deg2rad(180), .82, "1.00", fontsize=FONT_SIZE_PT,
            color=MUTED, ha="center", va="center",
        )
        axis.yaxis.grid(color="#88CCEE", linewidth=.35)
        axis.xaxis.grid(color="#88CCEE", linewidth=.35)
        axis.spines["polar"].set_color("#000000")
        axis.set_title(group, color=INK, fontsize=FONT_SIZE_PT, fontweight="bold", pad=7)

    figure.suptitle(
        "NDS NO. 2 PROPERTIES BY SPECIES GROUP",
        x=.5, y=.985, color=INK, fontsize=FONT_SIZE_PT, fontweight="bold",
    )
    figure.text(
        .5, .920,
        "Normalized to each property's included-group maximum (1.00).\n"
        "Softwood groups are shown first; hardwood groups follow.",
        ha="center", color=MUTED, fontsize=FONT_SIZE_PT,
    )
    # Apply five successive 0.9 reductions to each radar panel while
    # preserving its grid position. The clearance keeps neighbouring labels
    # legible.
    for axis in axes[:len(group_names)]:
        bounds = axis.get_position()
        width = bounds.width * .59049
        height = bounds.height * .59049
        axis.set_position((
            bounds.x0 + (bounds.width - width) / 2,
            bounds.y0 + (bounds.height - height) / 2,
            width,
            height,
        ))
    # Use the dedicated left gutter for section labels so they cannot overlap
    # any individual NDS species-group title.
    figure.text(
        .055, (axes[0].get_position().y0 + axes[0].get_position().y1) / 2,
        "SOFTWOODS", ha="center", va="center", rotation=90,
        color=INK, fontsize=FONT_SIZE_PT, fontweight="bold",
    )
    figure.text(
        .055, (axes[3].get_position().y1 + axes[8].get_position().y0) / 2,
        "HARDWOODS", ha="center", va="center", rotation=90,
        color=INK, fontsize=FONT_SIZE_PT, fontweight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render normalized NDS species-group mechanical-property radar charts."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(args.output)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
