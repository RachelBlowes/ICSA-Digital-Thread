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

# Paul Tol's muted qualitative palette; one restrained colour per group panel.
COLORS = (
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933",
    "#DDCC77", "#CC6677", "#882255", "#AA4499", "#4477AA",
)
INK = "#332288"
MUTED = "#667075"

# These are the NDS strength/stiffness properties plus the tabulated
# oven-dry specific gravity. Strength and stiffness are reported in MPa after
# conversion by ``material_for_species``; specific gravity is dimensionless.
PROPERTIES = (
    ("Fb_bending", "Fb\nbending", " MPa"),
    ("Ft_tension_parallel", "Ft\ntension ∥", " MPa"),
    ("Fv_shear_parallel", "Fv\nshear ∥", " MPa"),
    ("Fc_compression_perpendicular", "Fc⊥\ncompression", " MPa"),
    ("Fc_compression_parallel", "Fc\ncompression ∥", " MPa"),
    ("E", "E\nstiffness", " MPa"),
    ("specific_gravity_oven_dry", "G\nspecific gravity", ""),
)


def group_material_records() -> dict[str, dict[str, Any]]:
    """Return one material record and all represented taper species per group."""
    members: dict[str, list[str]] = defaultdict(list)
    records: dict[str, dict[str, Any]] = {}
    for species in included_species():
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
    groups = group_material_records()
    group_names = sorted(groups)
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

    columns = 5
    rows = int(np.ceil(len(group_names) / columns))
    figure, axes = plt.subplots(
        rows, columns,
        figsize=(15.6, max(6.6, rows * 6.1)),
        subplot_kw={"projection": "polar"},
        facecolor="white",
    )
    axes = np.atleast_1d(axes).ravel()

    for index, group in enumerate(group_names):
        axis = axes[index]
        normalized = np.asarray(raw[group], dtype=float) / maximums
        closed_values = np.append(normalized, normalized[0])
        color = COLORS[index % len(COLORS)]
        axis.plot(closed_angles, closed_values, color=color, linewidth=2.1)
        axis.fill(closed_angles, closed_values, color=color, alpha=.23)
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        axis.set_xticks(angles, labels, fontsize=7.3, color=INK)
        axis.set_ylim(0, 1)
        axis.set_yticks((.25, .5, .75, 1.0), (".25", ".50", ".75", "1.00"), fontsize=5.8, color=MUTED)
        axis.yaxis.grid(color="#D9E3E5", linewidth=.65)
        axis.xaxis.grid(color="#D9E3E5", linewidth=.65)
        axis.spines["polar"].set_color("#BFCFD2")
        axis.set_title(group, color=INK, fontsize=11, fontweight="bold", pad=20)
        axis.text(
            .5, -.25,
            " · ".join(groups[group]["species"]),
            transform=axis.transAxes, ha="center", va="top", wrap=True,
            fontsize=6.3, color=MUTED,
        )

    for axis in axes[len(group_names):]:
        axis.remove()

    maximum_text = "  |  ".join(
        f"{label.replace(chr(10), ' ')} max: {value:.2f}{unit}"
        for label, value, unit in zip(labels, maximums, units)
    )
    figure.suptitle(
        "NDS NO. 2 MECHANICAL PROPERTIES BY SPECIES GROUP",
        x=.5, y=.985, color=INK, fontsize=17, fontweight="bold",
    )
    figure.text(
        .5, .945,
        "Each property is normalized to its maximum across the included NDS group dataset. "
        "A radius of 1.00 is therefore the group maximum for that property.",
        ha="center", color=MUTED, fontsize=8.5,
    )
    figure.text(.5, .020, maximum_text, ha="center", color=MUTED, fontsize=7.2)
    figure.subplots_adjust(left=.035, right=.965, bottom=.10, top=.89, wspace=.50, hspace=.72)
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
