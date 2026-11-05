"""Species-specific clear-wood material records for the FEA model.

The values below are transcribed from USDA *Wood Handbook*, FPL-GTR-282,
Chapter 5, Tables 5-1 and 5-3a.  They describe clear wood at approximately
12% moisture content, not visually graded lumber design values.  Consequently
they are appropriate for the current linear-elastic Karamba reference model,
but must not be used as NDS design strengths without the applicable grading
and adjustment process.
"""

from __future__ import annotations

from typing import Any


_SOURCE = (
    "USDA Forest Products Laboratory, Wood Handbook: Wood as an Engineering "
    "Material, FPL-GTR-282 (2021), Chapter 5, Tables 5-1 and 5-3a"
)
_FALLBACK_G_RATIO = 1.0 / 16.0

# Species in ``tree_taper.SPECIES``.  Specific gravity and bending modulus are
# the Table 5-3a 12%-moisture entries.  GLR/EL and GLT/EL are Table 5-1 values.
# A proxy is declared instead of silently treating an absent Handbook row as
# measured data for the selected species.
_WOOD_HANDBOOK_12_PERCENT: dict[str, dict[str, Any]] = {
    # sg, E, MOR, compression parallel, and shear parallel are Table 5-3a.
    # Stresses are MPa; MOR is used for the preliminary bending screen.
    "Sand pine": {"sg": .48, "E_MPa": 9700, "MOR": 80, "Fc": 47700/1000, "Fv": 9.6, "proxy": "Sand pine; shortleaf-pine shear"},
    "Shortleaf pine": {"sg": .51, "E_MPa": 12100, "MOR": 90, "Fc": 50.1, "Fv": 9.6},
    "Slash pine": {"sg": .59, "E_MPa": 13700, "MOR": 112, "Fc": 56.1, "Fv": 11.6, "GLR_E": .055, "GLT_E": .053},
    "Spruce pine": {"sg": .44, "E_MPa": 8500, "MOR": 72, "Fc": 39, "Fv": 10.3},
    "Longleaf pine": {"sg": .59, "E_MPa": 13700, "MOR": 100, "Fc": 58.4, "Fv": 10.4, "GLR_E": .071, "GLT_E": .060},
    "Table Mountain pine": {"sg": .48, "E_MPa": 9700, "MOR": 80, "Fc": 47.7, "Fv": 9.6, "proxy": "Sand pine"},
    "Pitch pine": {"sg": .52, "E_MPa": 9900, "MOR": 74, "Fc": 41, "Fv": 9.4},
    "Pond pine": {"sg": .56, "E_MPa": 12100, "MOR": 80, "Fc": 52, "Fv": 9.5, "GLR_E": .050, "GLT_E": .045},
    "White pine": {"sg": .35, "E_MPa": 8500, "MOR": 59, "Fc": 33.1, "Fv": 6.2, "proxy": "Eastern white pine"},
    "Loblolly pine": {"sg": .51, "E_MPa": 12300, "MOR": 88, "Fc": 49.2, "Fv": 9.6, "GLR_E": .082, "GLT_E": .081},
    "Virginia pine": {"sg": .48, "E_MPa": 10500, "MOR": 90, "Fc": 46.3, "Fv": 9.3},
    "Bald cypress": {"sg": .46, "E_MPa": 9900, "MOR": 73, "Fc": 43.9, "Fv": 6.9, "GLR_E": .063, "GLT_E": .054},
    "Pond cypress": {"sg": .46, "E_MPa": 9900, "MOR": 73, "Fc": 43.9, "Fv": 6.9, "GLR_E": .063, "GLT_E": .054, "proxy": "Baldcypress"},
    "Hemlock": {"sg": .40, "E_MPa": 8300, "MOR": 61, "Fc": 37.3, "Fv": 7.3, "proxy": "Eastern hemlock"},
    "Red maple": {"sg": .54, "E_MPa": 11300, "MOR": 92, "Fc": 45.1, "Fv": 12.8, "GLR_E": .133, "GLT_E": .074},
    "Hickory": {"sg": .62, "E_MPa": 13900, "MOR": 123, "Fc": 59.3, "Fv": 12, "proxy": "Hickory, true; mockernut shear"},
    "Beech": {"sg": .64, "E_MPa": 11900, "MOR": 103, "Fc": 50.3, "Fv": 13.9, "proxy": "American beech"},
    "Sweetgum": {"sg": .52, "E_MPa": 11300, "MOR": 86, "Fc": 43.6, "Fv": 11, "GLR_E": .089, "GLT_E": .061},
    "Yellow-poplar": {"sg": .42, "E_MPa": 10900, "MOR": 70, "Fc": 38.2, "Fv": 8.2, "GLR_E": .075, "GLT_E": .069},
    "Sycamore": {"sg": .49, "E_MPa": 9800, "MOR": 69, "Fc": 37.1, "Fv": 10.1, "proxy": "American sycamore"},
    "Cherry": {"sg": .50, "E_MPa": 10300, "MOR": 85, "Fc": 49, "Fv": 11.7, "GLR_E": .147, "GLT_E": .097, "proxy": "Black cherry"},
    "White oak": {"sg": .68, "E_MPa": 12300, "MOR": 105, "Fc": 51.3, "Fv": 13.8, "GLR_E": .086},
    "Scarlet oak": {"sg": .67, "E_MPa": 13200, "MOR": 120, "Fc": 57.4, "Fv": 13, "GLR_E": .089, "GLT_E": .081, "proxy": "Scarlet oak; red-oak G ratios"},
    "Southern red oak": {"sg": .59, "E_MPa": 10300, "MOR": 75, "Fc": 42, "Fv": 9.6, "GLR_E": .089, "GLT_E": .081, "proxy": "Southern red oak; red-oak G ratios"},
    "Cherrybark oak": {"sg": .68, "E_MPa": 15700, "MOR": 125, "Fc": 60.3, "Fv": 13.8, "GLR_E": .089, "GLT_E": .081, "proxy": "Cherrybark oak; red-oak G ratios"},
    "Laurel oak": {"sg": .63, "E_MPa": 11700, "MOR": 87, "Fc": 48.1, "Fv": 12.6, "GLR_E": .089, "GLT_E": .081, "proxy": "Laurel oak; red-oak G ratios"},
    "Overcup oak": {"sg": .63, "E_MPa": 9800, "MOR": 87, "Fc": 42.7, "Fv": 13.8, "GLR_E": .086, "proxy": "Overcup oak; white-oak G ratio"},
    "Water oak": {"sg": .63, "E_MPa": 13900, "MOR": 106, "Fc": 46.7, "Fv": 13.9, "GLR_E": .089, "GLT_E": .081, "proxy": "Water oak; red-oak G ratios"},
    "Willow oak": {"sg": .69, "E_MPa": 13100, "MOR": 100, "Fc": 48.5, "Fv": 11.4, "GLR_E": .089, "GLT_E": .081, "proxy": "Willow oak; red-oak G ratios"},
    "Chestnut oak": {"sg": .66, "E_MPa": 11000, "MOR": 92, "Fc": 47.1, "Fv": 10.3, "GLR_E": .086, "proxy": "Chestnut oak; white-oak G ratio"},
    "Northern red oak": {"sg": .63, "E_MPa": 12500, "MOR": 99, "Fc": 46.6, "Fv": 12.3, "GLR_E": .089, "GLT_E": .081, "proxy": "Northern red oak; red-oak G ratios"},
    "Post oak": {"sg": .67, "E_MPa": 10400, "MOR": 91, "Fc": 45.3, "Fv": 12.7, "GLR_E": .086, "proxy": "Post oak; white-oak G ratio"},
    "Black oak": {"sg": .61, "E_MPa": 11300, "MOR": 96, "Fc": 45, "Fv": 13.2, "GLR_E": .089, "GLT_E": .081, "proxy": "Black oak; red-oak G ratios"},
    "Black locust": {"sg": .69, "E_MPa": 14100, "MOR": 134, "Fc": 70.2, "Fv": 17.1},
}


def material_for_species(species_name: str) -> dict[str, Any]:
    """Return the Wood Handbook clear-wood record used by the FEA model."""
    try:
        values = _WOOD_HANDBOOK_12_PERCENT[species_name]
    except KeyError as exc:
        raise ValueError(f"No Wood Handbook material record for {species_name!r}") from exc

    elastic_modulus_mpa = float(values["E_MPa"])
    glr_ratio = float(values.get("GLR_E", _FALLBACK_G_RATIO))
    glt_ratio = float(values.get("GLT_E", glr_ratio))
    gamma_kN_m3 = float(values["sg"]) * 9.80665
    shear_basis = (
        "Wood Handbook Table 5-1 elastic ratio"
        if "GLR_E" in values
        else "E/16 isotropic approximation; Table 5-1 has no species-specific shear ratio"
    )
    return {
        "id": "WOOD_HANDBOOK_" + species_name.upper().replace(" ", "_").replace("-", "_"),
        "name": f"{species_name} clear wood at approximately 12% moisture content",
        "source": _SOURCE,
        "reference_conditions": (
            "Clear-wood test data at approximately 12% moisture content; "
            "not graded-lumber design values."
        ),
        "clear_wood_properties": {
            "specific_gravity_12_percent": float(values["sg"]),
            "E_longitudinal_MPa": elastic_modulus_mpa,
            "G_LR_MPa": elastic_modulus_mpa * glr_ratio,
            "G_LT_MPa": elastic_modulus_mpa * glt_ratio,
            "shear_modulus_basis": shear_basis,
            **({"handbook_proxy": values["proxy"]} if "proxy" in values else {}),
        },
        "clear_wood_screening_values_MPa": {
            "Fb_bending": float(values["MOR"]),
            # Tables 5-3a/b report no tension-parallel result. MOR is retained
            # as an explicit preliminary proxy so axial tension remains a
            # checked limit state rather than silently being omitted.
            "Ft_tension_parallel": float(values["MOR"]),
            "Fv_shear_parallel": float(values["Fv"]),
            "Fc_compression_parallel": float(values["Fc"]),
            "E": elastic_modulus_mpa,
        },
        "screening_value_notes": {
            "Fb_bending": "Wood Handbook Table 5-3a modulus of rupture.",
            "Ft_tension_parallel": (
                "No tension-parallel value is tabulated in Table 5-3a; "
                "uses that species's modulus of rupture as a preliminary proxy."
            ),
            "Fv_shear_parallel": "Wood Handbook Table 5-3a shear parallel to grain.",
            "Fc_compression_parallel": "Wood Handbook Table 5-3a compression parallel to grain.",
            "E": "Wood Handbook Table 5-3a bending modulus of elasticity.",
        },
        "karamba_material": {
            "E_kN_cm2": elastic_modulus_mpa / 10.0,
            "G12_kN_cm2": elastic_modulus_mpa * glr_ratio / 10.0,
            "G13_kN_cm2": elastic_modulus_mpa * glt_ratio / 10.0,
            "gamma_kN_m3": gamma_kN_m3,
            "material_basis": "Wood Handbook clear-wood FEA reference material",
            "shear_modulus_basis": shear_basis,
        },
    }
