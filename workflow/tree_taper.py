"""Generate tree stem geometry using Larsen's simple-taper equations.

The species parameters are transcribed from Tables 1 and 2 of
``Tree_taper.pdf`` (Larsen, 2017, *Simple Taper: Taper Equations for the
Field Forester*).  Diameters are outside-bark diameters.

Example:
    python -m workflow.tree_taper --stations 101 --output outputs/trees/generated_trees.json

Use from Python:
    from tree_taper import comparison_tree_geometries

    trees = comparison_tree_geometries(seed=42)["White oak"]
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


BREAST_HEIGHT_M = 1.37


@dataclass(frozen=True)
class SpeciesParameters:
    """Table 1 taper rates and Table 2 sampling limits for one species."""

    name: str
    code: int
    stump_taper_rate: float
    stem_taper_rate: float
    min_dbh_cm: float
    max_dbh_cm: float
    min_height_m: float
    max_height_m: float
    min_crown_base_m: float
    max_crown_base_m: float


# name, code, stump taper, stem taper, DBH min/max (cm),
# total-height min/max (m), crown-base-height min/max (m)
_TABLE_DATA = [
    ("Sand pine", 107, -0.0257, -0.0115, 10.4, 46.7, 8.53, 24.38, 1.89, 18.38),
    ("Shortleaf pine", 110, -0.0390, -0.0132, 13.0, 55.1, 7.32, 29.26, 1.95, 18.04),
    ("Slash pine", 111, -0.0460, -0.0128, 2.8, 60.5, 3.96, 28.96, 1.89, 19.51),
    ("Spruce pine", 115, -0.0354, -0.0112, 19.6, 56.4, 17.68, 25.30, 6.58, 16.00),
    ("Longleaf pine", 121, -0.0373, -0.0103, 5.1, 67.1, 3.96, 27.13, 1.98, 18.29),
    ("Table Mountain pine", 123, -0.0326, -0.0097, 12.4, 34.5, 10.67, 19.51, 6.55, 16.18),
    ("Pitch pine", 126, -0.0375, -0.0132, 10.4, 38.9, 8.23, 19.51, 4.02, 12.44),
    ("Pond pine", 128, -0.0414, -0.0124, 11.2, 51.8, 7.32, 24.99, 2.13, 17.50),
    ("White pine", 129, -0.0209, -0.0107, 3.0, 39.1, 3.35, 26.52, 1.95, 14.30),
    ("Loblolly pine", 131, -0.0496, -0.0142, 13.0, 88.1, 5.79, 29.87, 1.89, 19.51),
    ("Virginia pine", 132, -0.0268, -0.0117, 4.6, 54.9, 6.10, 23.77, 2.38, 15.09),
    ("Bald cypress", 221, -0.1208, -0.0173, 2.8, 51.1, 4.27, 29.57, 3.20, 19.63),
    ("Pond cypress", 222, -0.1645, -0.0199, 10.2, 56.6, 6.10, 28.35, 2.68, 22.68),
    ("Hemlock", 260, -0.0170, -0.0149, 4.8, 26.9, 5.18, 18.29, 1.95, 4.57),
    ("Red maple", 316, -0.0422, -0.0142, 4.3, 66.0, 7.62, 27.43, 2.19, 17.07),
    ("Hickory", 400, -0.0518, -0.0158, 4.3, 70.6, 5.79, 30.78, 2.13, 18.38),
    ("Beech", 531, -0.0529, -0.0172, 8.9, 41.7, 9.14, 21.95, 3.29, 6.49),
    ("Sweetgum", 611, -0.0427, -0.0146, 4.1, 60.7, 4.27, 32.00, 1.92, 21.46),
    ("Yellow-poplar", 621, -0.0453, -0.0121, 2.8, 74.4, 5.18, 28.04, 2.07, 18.35),
    ("Sycamore", 731, -0.0568, -0.0140, 12.7, 67.6, 8.53, 29.26, 4.39, 19.84),
    ("Cherry", 762, -0.0210, -0.0098, 3.6, 42.2, 5.79, 24.69, 2.32, 14.63),
    ("White oak", 802, -0.0713, -0.0169, 13.0, 70.1, 7.62, 30.78, 2.29, 18.47),
    ("Scarlet oak", 806, -0.0682, -0.0153, 13.0, 70.4, 10.06, 26.52, 3.57, 15.91),
    ("Southern red oak", 812, -0.0624, -0.0211, 4.8, 81.8, 5.49, 28.04, 1.95, 14.08),
    ("Cherrybark oak", 813, -0.0635, -0.0152, 13.0, 66.0, 12.80, 28.35, 2.19, 15.58),
    ("Laurel oak", 820, -0.0722, -0.0172, 3.0, 78.0, 5.49, 28.96, 2.01, 17.92),
    ("Overcup oak", 822, -0.1688, -0.0212, 24.4, 84.3, 15.85, 29.87, 4.75, 14.30),
    ("Water oak", 827, -0.0531, -0.0168, 3.3, 76.5, 5.18, 27.74, 1.95, 17.92),
    ("Willow oak", 831, -0.0625, -0.0202, 8.9, 96.3, 7.01, 32.00, 2.10, 13.87),
    ("Chestnut oak", 832, -0.0307, -0.0125, 4.1, 53.6, 4.88, 28.04, 2.38, 14.02),
    ("Northern red oak", 833, -0.0603, -0.0122, 13.0, 39.1, 12.80, 22.86, 6.22, 11.89),
    ("Post oak", 835, -0.0565, -0.0196, 4.1, 62.0, 4.88, 24.38, 2.13, 12.19),
    ("Black oak", 837, -0.0762, -0.0165, 13.0, 61.7, 8.53, 24.99, 4.48, 13.87),
    ("Black locust", 901, -0.0216, -0.0100, 5.6, 34.3, 7.32, 22.86, 4.02, 15.15),
]

SPECIES = {
    row[0]: SpeciesParameters(*row)
    for row in _TABLE_DATA
}


def sample_tree_dimensions(
    species: str,
    *,
    rng: random.Random | None = None,
    max_attempts: int = 10_000,
) -> dict[str, float]:
    """Sample one crown-base height and interpolate the other dimensions.

    Larsen's Table 2 reports marginal ranges, not joint tree measurements.
    For this workflow, the sampled crown-base percentile is therefore the
    single latent variable: a low crown base maps to the low DBH and height
    bounds, and a high crown base maps to the high bounds. This is an explicit
    modelling assumption, rather than an implied statistical fit.
    """
    parameters = SPECIES[species]
    rng = rng or random.Random()
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")

    crown_base_interpolation_fraction = rng.random()
    crown_base_m = parameters.min_crown_base_m + crown_base_interpolation_fraction * (
        parameters.max_crown_base_m - parameters.min_crown_base_m
    )
    dbh_cm = parameters.min_dbh_cm + crown_base_interpolation_fraction * (
        parameters.max_dbh_cm - parameters.min_dbh_cm
    )
    total_height_m = parameters.min_height_m + crown_base_interpolation_fraction * (
        parameters.max_height_m - parameters.min_height_m
    )
    diameter_at_crown_base_cm = dbh_cm + parameters.stem_taper_rate * (
        crown_base_m * 100.0 - BREAST_HEIGHT_M * 100.0
    )
    if not (
        BREAST_HEIGHT_M < crown_base_m < total_height_m
        and diameter_at_crown_base_cm > 0.0
    ):
        raise RuntimeError(
            f"The interpolated Table 2 envelope is invalid for {species!r}."
        )
    return {
        "dbh_cm": dbh_cm,
        "total_height_m": total_height_m,
        "crown_base_m": crown_base_m,
        "crown_base_interpolation_fraction": crown_base_interpolation_fraction,
    }


def taper_diameter_cm(
    height_m: float,
    *,
    dbh_cm: float,
    total_height_m: float,
    crown_base_m: float,
    stump_taper_rate: float,
    stem_taper_rate: float,
) -> float:
    """Calculate outside-bark diameter using equations 2–4 in the paper.

    Taper rates are unitless, so heights are converted to cm to match DBH.
    Above crown base, the paper's conical upper-stem equation is used.
    """
    if not 0.0 <= height_m <= total_height_m:
        raise ValueError("height_m must lie between 0 and total_height_m")

    height_cm = height_m * 100.0
    breast_height_cm = BREAST_HEIGHT_M * 100.0
    crown_base_cm = crown_base_m * 100.0
    total_height_cm = total_height_m * 100.0

    diameter_at_crown_base_cm = dbh_cm + stem_taper_rate * (
        crown_base_cm - breast_height_cm
    )

    if height_cm < breast_height_cm:
        diameter_cm = dbh_cm + stump_taper_rate * (height_cm - breast_height_cm)
    elif height_cm < crown_base_cm:
        diameter_cm = dbh_cm + stem_taper_rate * (height_cm - breast_height_cm)
    else:
        crown_length_cm = total_height_cm - crown_base_cm
        top_height_rate = diameter_at_crown_base_cm / crown_length_cm
        diameter_cm = (total_height_cm - height_cm) * top_height_rate

    return max(0.0, diameter_cm)


def sample_tree_geometry(
    species: str,
    *,
    seed: int | None = None,
    rng: random.Random | None = None,
    stations: int = 101,
) -> dict[str, object]:
    """Return one JSON-ready, axisymmetric tree-stem geometry model.

    ``stem_stations`` can be revolved around the vertical Z axis in Rhino or
    Grasshopper. Each station includes height, diameter, and radius in metres.
    """
    if species not in SPECIES:
        choices = ", ".join(SPECIES)
        raise ValueError(f"Unknown species {species!r}. Choose one of: {choices}")
    if stations < 2:
        raise ValueError("stations must be at least 2")
    if seed is not None and rng is not None:
        raise ValueError("Specify either seed or rng, not both")

    rng = rng or random.Random(seed)
    dimensions = sample_tree_dimensions(species, rng=rng)
    return tree_geometry_from_dimensions(
        species,
        dimensions=dimensions,
        stations=stations,
    )


def tree_geometry_from_dimensions(
    species: str,
    *,
    dimensions: dict[str, float],
    stations: int = 101,
) -> dict[str, object]:
    """Create a JSON-ready stem model from explicit DBH, height, and crown base."""
    if species not in SPECIES:
        choices = ", ".join(SPECIES)
        raise ValueError(f"Unknown species {species!r}. Choose one of: {choices}")
    if stations < 2:
        raise ValueError("stations must be at least 2")

    parameters = SPECIES[species]
    dbh_cm = float(dimensions["dbh_cm"])
    total_height_m = float(dimensions["total_height_m"])
    crown_base_m = float(dimensions["crown_base_m"])
    if not BREAST_HEIGHT_M < crown_base_m < total_height_m:
        raise ValueError("crown base must lie between breast height and total height")

    # Store the complete stem, including breast height and crown base exactly.
    # The inventory stage separately limits sawing to ground through crown base.
    heights_m = {
        total_height_m * index / (stations - 1)
        for index in range(stations)
    }
    heights_m.update((BREAST_HEIGHT_M, crown_base_m, total_height_m))

    stem_stations = []
    for height_m in sorted(height for height in heights_m if height <= total_height_m):
        diameter_cm = taper_diameter_cm(
            height_m,
            dbh_cm=dbh_cm,
            total_height_m=total_height_m,
            crown_base_m=crown_base_m,
            stump_taper_rate=parameters.stump_taper_rate,
            stem_taper_rate=parameters.stem_taper_rate,
        )
        stem_stations.append(
            {
                "height_m": height_m,
                "diameter_cm": diameter_cm,
                "radius_m": diameter_cm / 200.0,
            }
        )
    usable_stem_stations = [
        station for station in stem_stations
        if station["height_m"] <= crown_base_m + 1e-12
    ]

    sampled_dimensions = {
        "dbh_cm": dbh_cm,
        "total_height_m": total_height_m,
        "crown_base_m": crown_base_m,
    }
    if "crown_base_interpolation_fraction" in dimensions:
        sampled_dimensions["crown_base_interpolation_fraction"] = float(
            dimensions["crown_base_interpolation_fraction"]
        )

    return {
        "model_type": "axisymmetric_tree_stem_simple_taper",
        "source": "Larsen (2017), Tree_taper.pdf, Tables 1–2 and equations 2–4",
        "units": {"height": "m", "diameter": "cm", "radius": "m"},
        "species": asdict(parameters),
        "sampled_dimensions": sampled_dimensions,
        "breast_height_m": BREAST_HEIGHT_M,
        "stored_stem_extent": "ground through total tree height",
        "usable_inventory_extent": "ground through crown base only",
        "dimension_sampling": (
            "DBH and total height linearly interpolated from the sampled "
            "crown-base percentile within Table 2 ranges"
            if "crown_base_interpolation_fraction" in dimensions
            else "explicit dimensions"
        ),
        "upper_stem_model": "cone_from_crown_base_to_zero_diameter_at_tree_top",
        "stem_stations": stem_stations,
        "usable_stem_stations": usable_stem_stations,
    }


def extreme_tree_geometries(*, stations: int = 101) -> dict[str, dict[str, dict[str, object]]]:
    """Create lower- and upper-bound tree geometry for every Table 2 species.

    Each ``minimum`` tree uses all three published minimum dimensions; each
    ``maximum`` tree uses all three maxima. These are deterministic envelope
    models, not observed combinations of dimensions from individual trees.
    """
    trees = {}
    for species, parameters in SPECIES.items():
        trees[species] = {
            "minimum": tree_geometry_from_dimensions(
                species,
                dimensions={
                    "dbh_cm": parameters.min_dbh_cm,
                    "total_height_m": parameters.min_height_m,
                    "crown_base_m": parameters.min_crown_base_m,
                },
                stations=stations,
            ),
            "maximum": tree_geometry_from_dimensions(
                species,
                dimensions={
                    "dbh_cm": parameters.max_dbh_cm,
                    "total_height_m": parameters.max_height_m,
                    "crown_base_m": parameters.max_crown_base_m,
                },
                stations=stations,
            ),
        }
    return trees


def comparison_tree_geometries(
    *,
    seed: int | None = None,
    stations: int = 101,
) -> dict[str, dict[str, dict[str, object]]]:
    """Create minimum, random, and maximum tree geometry for every species."""
    trees = extreme_tree_geometries(stations=stations)
    rng = random.Random(seed)
    for species in SPECIES:
        trees[species]["sampled"] = sample_tree_geometry(
            species,
            rng=rng,
            stations=stations,
        )
    return trees


def sample_all_species_geometries(
    *,
    seed: int | None = None,
    stations: int = 101,
) -> dict[str, dict[str, object]]:
    """Generate one reproducible random tree geometry for every study species."""
    rng = random.Random(seed)
    return {
        species: sample_tree_geometry(species, rng=rng, stations=stations)
        for species in SPECIES
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate tree-stem geometry from Larsen simple-taper data."
    )
    parser.add_argument(
        "--mode",
        choices=("comparison", "extremes", "random"),
        default="comparison",
        help="Create min/random/max trees (default), min/max only, or random only",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed used only with --mode random")
    parser.add_argument(
        "--stations",
        type=int,
        default=101,
        help="Number of evenly spaced stem stations before adding break points",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/trees/generated_trees.json"),
        help="JSON file containing one sampled model per species",
    )
    args = parser.parse_args()

    if args.mode == "comparison":
        trees = comparison_tree_geometries(seed=args.seed, stations=args.stations)
        model_count = len(trees) * 3
    elif args.mode == "extremes":
        trees = extreme_tree_geometries(stations=args.stations)
        model_count = len(trees) * 2
    else:
        trees = sample_all_species_geometries(seed=args.seed, stations=args.stations)
        model_count = len(trees)
    args.output.write_text(json.dumps(trees, indent=2), encoding="utf-8")
    print(f"Wrote {model_count} tree geometry model(s) to {args.output.resolve()}")


if __name__ == "__main__":
    main()
