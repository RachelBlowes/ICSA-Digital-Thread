"""Render normalized radar charts for all Wood Handbook tree-taper species.

Run from the repository root::

    python -m workflow.visualize_wood_handbook_materials

Every panel is one species from the taper dataset. Each radial axis is
normalized by its maximum across the complete Wood Handbook dataset, rather
than against a value from a different property. This makes shapes comparable
without obscuring the very different units of strength, stiffness, and
specific gravity.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .species_materials import material_for_species
from .tree_taper import SPECIES


DEFAULT_OUTPUT = Path("outputs/visualizations/wood_handbook_species_mechanical_properties.svg")

# Paul Tol's muted qualitative palette.
COLORS = (
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933",
    "#DDCC77", "#CC6677", "#882255", "#AA4499", "#4477AA",
)
INK = "#332288"
MUTED = "#667075"

# The Handbook contains no tension-parallel value. It is intentionally omitted
# here rather than plotting the workflow's duplicated MOR screening proxy.
PROPERTIES = (
    ("MOR", "MOR\nbending", " MPa"),
    ("Fv", "Fv\nshear ∥", " MPa"),
    ("Fc", "Fc\ncompression ∥", " MPa"),
    ("E", "E\nstiffness", " MPa"),
    ("GLR", "G-LR\nshear", " MPa"),
    ("GLT", "G-LT\nshear", " MPa"),
    ("SG", "SG\nat 12% MC", ""),
)


def species_material_records() -> dict[str, dict[str, Any]]:
    """Return the Wood Handbook material record for every taper species."""
    return {species: material_for_species(species) for species in sorted(SPECIES)}


def property_values(material: dict[str, Any]) -> dict[str, float]:
    """Extract one set of chart values from a handbook material record."""
    clear = material["clear_wood_properties"]
    screening = material["clear_wood_screening_values_MPa"]
    return {
        "MOR": float(screening["Fb_bending"]),
        "Fv": float(screening["Fv_shear_parallel"]),
        "Fc": float(screening["Fc_compression_parallel"]),
        "E": float(clear["E_longitudinal_MPa"]),
        "GLR": float(clear["G_LR_MPa"]),
        "GLT": float(clear["G_LT_MPa"]),
        "SG": float(clear["specific_gravity_12_percent"]),
    }


def render(output: Path) -> None:
    """Write small-multiple radar charts for every Wood Handbook species."""
    records = species_material_records()
    names = list(records)
    keys = [key for key, _, _ in PROPERTIES]
    labels = [label for _, label, _ in PROPERTIES]
    units = [unit for _, _, unit in PROPERTIES]
    raw = {name: property_values(records[name]) for name in names}
    maximums = np.max(
        np.asarray([[raw[name][key] for key in keys] for name in names], dtype=float),
        axis=0,
    )
    angles = np.linspace(0, 2 * np.pi, len(keys), endpoint=False)
    closed_angles = np.append(angles, angles[0])

    columns = 5
    rows = int(np.ceil(len(names) / columns))
    figure, axes = plt.subplots(
        rows, columns,
        figsize=(15.6, max(6.6, rows * 5.3)),
        subplot_kw={"projection": "polar"},
        facecolor="white",
    )
    axes = np.atleast_1d(axes).ravel()

    for index, name in enumerate(names):
        axis = axes[index]
        values = np.asarray([raw[name][key] for key in keys], dtype=float) / maximums
        closed_values = np.append(values, values[0])
        color = COLORS[index % len(COLORS)]
        clear = records[name]["clear_wood_properties"]
        has_property_proxy = "handbook_proxy" in clear
        uses_shear_fallback = "E/16 isotropic approximation" in clear["shear_modulus_basis"]
        marker = ("†" if has_property_proxy else "") + ("‡" if uses_shear_fallback else "")

        axis.plot(closed_angles, closed_values, color=color, linewidth=1.9)
        axis.fill(closed_angles, closed_values, color=color, alpha=.22)
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        axis.set_xticks(angles, labels, fontsize=6.7, color=INK)
        axis.set_ylim(0, 1)
        axis.set_yticks((.25, .5, .75, 1.0), (".25", ".50", ".75", "1.00"), fontsize=5.4, color=MUTED)
        axis.yaxis.grid(color="#D9E3E5", linewidth=.6)
        axis.xaxis.grid(color="#D9E3E5", linewidth=.6)
        axis.spines["polar"].set_color("#BFCFD2")
        axis.set_title(name + marker, color=INK, fontsize=9.5, fontweight="bold", pad=18)

    for axis in axes[len(names):]:
        axis.remove()

    maximum_text = "  |  ".join(
        f"{label.replace(chr(10), ' ')} max: {value:.2f}{unit}"
        for label, value, unit in zip(labels, maximums, units)
    )
    figure.suptitle(
        "WOOD HANDBOOK CLEAR-WOOD PROPERTIES BY TREE-TAPER SPECIES",
        x=.5, y=.992, color=INK, fontsize=17, fontweight="bold",
    )
    figure.text(
        .5, .978,
        "Approximately 12% moisture content. Each property is normalized to its maximum across all plotted species; "
        "a radius of 1.00 is the dataset maximum for that property.",
        ha="center", color=MUTED, fontsize=8.2,
    )
    figure.text(
        .5, .045,
        "† a named Wood Handbook property proxy is used; ‡ G-LR/G-LT use the explicit E/16 isotropic approximation. "
        "Tension parallel to grain is omitted because the Handbook does not tabulate it.",
        ha="center", color=MUTED, fontsize=7.2,
    )
    figure.text(.5, .025, maximum_text, ha="center", color=MUTED, fontsize=6.8)
    figure.subplots_adjust(left=.035, right=.965, bottom=.075, top=.955, wspace=.50, hspace=.80)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render normalized Wood Handbook species mechanical-property radar charts."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render(args.output)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
