"""NDS 2018 No. 1, nominal 2-in-and-wider material-selection registry.

Only species explicitly covered by an NDS sawn-lumber combination are mapped.
There is deliberately no Wood Handbook fallback: an unsupported selection
raises ``ValueError`` before analysis begins.
"""

from __future__ import annotations

from typing import Any

PSI_TO_MPA = 0.00689475729
PSI_TO_KN_CM2 = 0.000689475729

# NDS 2018 Supplement Tables 2.1, 4A, and 4B. Values are No. 1 visual
# dimension lumber, nominal 2 in and wider, dry service. Group mapping is
# explicit because NDS values apply to a graded commercial product, not an
# ungraded individual tree.
_GROUPS = {
    "Southern Pine": (1450, 875, 175, 565, 1650, 1_500_000, .51),
    "Baldcypress": (1000, 550, 160, 615, 1050, 1_400_000, .47),
    "Beech-Birch-Hickory": (1050, 600, 195, 715, 950, 1_600_000, .71),
    "Eastern White Pine": (775, 350, 135, 350, 1000, 1_100_000, .36),
    "Mixed Maple": (725, 425, 195, 620, 700, 1_200_000, .55),
    "Mixed Oak": (825, 500, 170, 800, 825, 1_000_000, .68),
    "Northern Red Oak": (1000, 575, 220, 885, 925, 1_400_000, .68),
    "White Oak": (875, 500, 220, 800, 900, 1_000_000, .73),
    "Yellow Poplar": (725, 425, 145, 420, 725, 1_400_000, .43),
}
_SPECIES_GROUPS = {
    **{name: "Southern Pine" for name in ("Loblolly pine", "Longleaf pine", "Shortleaf pine", "Slash pine", "Pond pine", "Virginia pine")},
    "Bald cypress": "Baldcypress", "Red maple": "Mixed Maple",
    "Hickory": "Beech-Birch-Hickory", "Beech": "Beech-Birch-Hickory",
    "White pine": "Eastern White Pine", "Yellow-poplar": "Yellow Poplar",
    **{name: "Mixed Oak" for name in ("Black oak", "Cherrybark oak", "Laurel oak", "Scarlet oak", "Southern red oak", "Water oak", "Willow oak")},
    "Northern red oak": "Northern Red Oak",
    **{name: "White Oak" for name in ("White oak", "Chestnut oak", "Overcup oak", "Post oak")},
}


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
              "Fv_shear_parallel": fv * PSI_TO_MPA, "Fc_compression_parallel": fc * PSI_TO_MPA,
              "E": e * PSI_TO_MPA}
    return {
        "id": "NDS2018_" + group.upper().replace("-", "_").replace(" ", "_"),
        "name": f"{group}, No. 1, nominal 2 in and wider",
        "source": "2018 NDS Supplement, Tables 2.1, 4A, and 4B",
        "reference_conditions": "No. 1 visual dimension lumber; normal duration; dry service.",
        "clear_wood_screening_values_MPa": values,
        "karamba_material": {
            "E_kN_cm2": e * PSI_TO_KN_CM2,
            "G12_kN_cm2": e * PSI_TO_KN_CM2 / 16.0,
            "G13_kN_cm2": e * PSI_TO_KN_CM2 / 16.0,
            "gamma_kN_m3": sg * 9.80665,
            "material_basis": "NDS graded-lumber record; provisional isotropic G = E/16",
        },
    }
