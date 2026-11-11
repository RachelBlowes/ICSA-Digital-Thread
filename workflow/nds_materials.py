"""NDS 2018 No. 2, nominal 2-in-and-wider material-selection registry.

``CSV/Tree Species Groupings.csv`` is the authority for which Larsen taper
species can use NDS data and which NDS species group applies.  Only rows marked
``Include? = Y`` are exposed. There is deliberately no Wood Handbook fallback:
an unsupported selection raises ``ValueError`` before analysis begins.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .tree_taper import SPECIES

PSI_TO_MPA = 0.00689475729
PSI_TO_KN_CM2 = 0.000689475729

# NDS 2018 Supplement Tables 2.1, 4A, and 4B. Values are No. 2 visual
# dimension lumber, nominal 2 in and wider, dry service. CSV group labels are
# retained here so the returned record can be traced directly to the selected
# grouping. Eastern Hemlock corresponds to the Table 4A Eastern
# Hemlock-Balsam Fir combination.
_GROUPS = {
    "Southern Pine": (1100, 675, 175, 565, 1450, 1_400_000, .55),
    "Baldcypress": (825, 450, 160, 615, 900, 1_300_000, .47),
    "Beech-Birch-Hickory": (1000, 600, 195, 715, 750, 1_500_000, .71),
    "Eastern Hemlock": (575, 275, 140, 335, 825, 1_100_000, .36),
    "Eastern White Pine": (575, 275, 135, 350, 825, 1_100_000, .36),
    "Red maple": (900, 525, 210, 615, 700, 1_500_000, .58),
    "Red Oak": (800, 475, 170, 820, 625, 1_200_000, .67),
    "Northern Red Oak": (975, 575, 220, 885, 725, 1_300_000, .68),
    "White Oak": (850, 500, 220, 800, 700, 900_000, .73),
    "Yellow Poplar": (700, 400, 145, 420, 575, 1_300_000, .43),
}

_GROUPINGS_CSV = Path(__file__).resolve().parents[1] / "CSV" / "Tree Species Groupings.csv"


def _normalise_species_name(value: str) -> str:
    """Match CSV names despite whitespace, hyphens, and spacing variations."""
    return "".join(character for character in value.casefold() if character.isalnum())


def _load_included_species_groups() -> dict[str, str]:
    """Load only CSV rows explicitly selected for NDS inclusion."""
    if not _GROUPINGS_CSV.is_file():
        raise FileNotFoundError(f"NDS species-groupings CSV is missing: {_GROUPINGS_CSV}")

    taper_names = {
        _normalise_species_name(name): name
        for name in SPECIES
    }
    groups: dict[str, str] = {}
    with _GROUPINGS_CSV.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "Species Name in Tree Taper Study (Larsen)",
            "NDS Species Grouping (Table 2.1)",
            "Include?",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"{_GROUPINGS_CSV} must contain these columns: "
                + ", ".join(sorted(required))
            )
        for row in reader:
            if row["Include?"].strip().upper() != "Y":
                continue
            csv_name = row["Species Name in Tree Taper Study (Larsen)"].strip()
            group = row["NDS Species Grouping (Table 2.1)"].strip()
            species_name = taper_names.get(_normalise_species_name(csv_name))
            if species_name is None:
                raise ValueError(
                    f"NDS groupings CSV names unknown taper species {csv_name!r}"
                )
            if not group or group.casefold() == "n/a":
                raise ValueError(
                    f"Included species {csv_name!r} has no NDS group in {_GROUPINGS_CSV}"
                )
            if species_name in groups:
                raise ValueError(f"NDS groupings CSV repeats included species {species_name!r}")
            groups[species_name] = group

    missing_groups = sorted(set(groups.values()).difference(_GROUPS))
    if missing_groups:
        raise ValueError(
            "NDS material values are missing for included CSV groups: "
            + ", ".join(missing_groups)
        )
    return groups


_SPECIES_GROUPS = _load_included_species_groups()


def included_species() -> tuple[str, ...]:
    """Return the taper-model species explicitly selected in the NDS CSV."""
    return tuple(sorted(_SPECIES_GROUPS))


def material_for_species(species_name: str) -> dict[str, Any]:
    """Return the selected NDS product record or fail without substitution."""
    group = _SPECIES_GROUPS.get(species_name)
    if group is None:
        raise ValueError(
            f"NDS material properties are missing for {species_name!r}; "
            "no Wood Handbook fallback is applied."
        )
    fb, ft, fv, fc_perp, fc, e, sg = _GROUPS[group]
    values = {"Fb_bending": fb * PSI_TO_MPA, "Ft_tension_parallel": ft * PSI_TO_MPA,
              "Fv_shear_parallel": fv * PSI_TO_MPA,
              "Fc_compression_perpendicular": fc_perp * PSI_TO_MPA,
              "Fc_compression_parallel": fc * PSI_TO_MPA, "E": e * PSI_TO_MPA}
    return {
        "id": "NDS2018_" + group.upper().replace("-", "_").replace(" ", "_"),
        "name": f"{group}, No. 2, nominal 2 in and wider",
        "source": "2018 NDS Supplement, Tables 2.1, 4A, and 4B",
        "species_grouping_source": "CSV/Tree Species Groupings.csv (Include? = Y)",
        "nds_species_group": group,
        "reference_conditions": "No. 2 visual dimension lumber; normal duration; dry service.",
        "specific_gravity_oven_dry": sg,
        "clear_wood_screening_values_MPa": values,
        "karamba_material": {
            "E_kN_cm2": e * PSI_TO_KN_CM2,
            "G12_kN_cm2": e * PSI_TO_KN_CM2 / 16.0,
            "G13_kN_cm2": e * PSI_TO_KN_CM2 / 16.0,
            "gamma_kN_m3": sg * 9.80665,
            "material_basis": "NDS graded-lumber record; provisional isotropic G = E/16",
        },
    }
