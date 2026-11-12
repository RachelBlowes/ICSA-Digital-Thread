"""Convert one generated taper-model tree into a metric slab inventory.

Slabs are derived directly from the metric Larsen simple-taper stem generated
by ``tree_taper.py``.  Only the stem from the ground to the sampled crown-base
height is sawn.  This deliberately avoids replacing a curved taper profile with
the linear-frustum approximation used in the earlier TreeMatching prototype.

Example:
    python -m workflow.tree_inventory --species "White pine" --scenario sampled
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .tree_taper import taper_diameter_cm
from .species_materials import material_for_species
from .nds_materials import material_for_species as nds_material_for_species


PSI_TO_KN_PER_CM2 = 0.000689475729
# The Larsen taper data are outside-bark diameters.  The inventory reduces
# every logged-stem diameter uniformly before sawing to represent bark removal.
USABLE_WOOD_DIAMETER_FACTOR = 0.90

# Provisional material record for the first assignment experiments.
# Fb, Ft, Fv, Fc and E are the unadjusted reference values for SPF No. 1,
# 2 in and wider, in the cited 2018 NDS Supplement addendum. G is explicitly
# an interim E/16 estimate for Karamba; it is not an NDS tabulated design value.
SPF_NO1_PROVISIONAL = {
    "id": "SPF_NO1_PROVISIONAL",
    "name": "SPF No. 1 (provisional)",
    "source": "2018 NDS Supplement addendum, Table 4G; provisional project record",
    "reference_conditions": "Normal load duration and dry service; no adjustment factors applied",
    "reference_design_values_psi": {
        "Fb_bending": 725.0,
        "Ft_tension_parallel": 325.0,
        "Fv_shear_parallel": 120.0,
        "Fc_compression_parallel": 975.0,
        "Fc_perp_compression": 210.0,
        "E": 1_200_000.0,
        "E_min": 440_000.0,
    },
    "reference_design_values_MPa": {
        "Fb_bending": 725.0 * PSI_TO_KN_PER_CM2 * 10.0,
        "Ft_tension_parallel": 325.0 * PSI_TO_KN_PER_CM2 * 10.0,
        "Fv_shear_parallel": 120.0 * PSI_TO_KN_PER_CM2 * 10.0,
        "Fc_compression_parallel": 975.0 * PSI_TO_KN_PER_CM2 * 10.0,
        "Fc_perp_compression": 210.0 * PSI_TO_KN_PER_CM2 * 10.0,
        "E": 1_200_000.0 * PSI_TO_KN_PER_CM2 * 10.0,
        "E_min": 440_000.0 * PSI_TO_KN_PER_CM2 * 10.0,
    },
    "karamba_material": {
        "E_kN_cm2": 1_200_000.0 * PSI_TO_KN_PER_CM2,
        "G12_kN_cm2": (1_200_000.0 * PSI_TO_KN_PER_CM2) / 16.0,
        "G13_kN_cm2": (1_200_000.0 * PSI_TO_KN_PER_CM2) / 16.0,
        "gamma_kN_m3": 4.5,
        "G_note": "Provisional isotropic approximation G = E / 16; replace with selected species/product data.",
    },
}


def outside_bark_diameter_at_height_cm(tree: dict[str, Any], height_m: float) -> float:
    """Evaluate the selected tree's outside-bark Larsen taper diameter."""
    species = tree["species"]
    dimensions = tree["sampled_dimensions"]
    return taper_diameter_cm(
        height_m,
        dbh_cm=float(dimensions["dbh_cm"]),
        total_height_m=float(dimensions["total_height_m"]),
        crown_base_m=float(dimensions["crown_base_m"]),
        stump_taper_rate=float(species["stump_taper_rate"]),
        stem_taper_rate=float(species["stem_taper_rate"]),
    )


def diameter_at_height_cm(tree: dict[str, Any], height_m: float) -> float:
    """Return the usable wood diameter after the uniform bark allowance."""
    return USABLE_WOOD_DIAMETER_FACTOR * outside_bark_diameter_at_height_cm(
        tree, height_m
    )


def usable_sawing_height_m(tree: dict[str, Any]) -> float:
    """Return crown-base height: the specified upper limit for usable stem."""
    return float(tree["sampled_dimensions"]["crown_base_m"])


def profile_sawn_boards(
    tree: dict[str, Any],
    *,
    start_height_m: float,
    end_height_m: float,
    thickness_m: float,
    kerf_m: float,
    stations: int = 100,
    minimum_segment_length_m: float = 0.30,
) -> list[dict[str, float | int | bool | str]]:
    """Create parallel-sawn rectangular slabs from the actual stem profile.

    The saw pattern is centred on the pith. Every band that reaches the log tip
    yields one full-length horizontal slab at its tip-controlled width. To
    recover a limited amount of taper material without multiplying inventory
    types, each viable non-tip-reaching horizontal band above and below that
    core is retained as one shorter top or bottom slab. Bands are never split
    into left/right side flitches.
    """
    if not start_height_m < end_height_m:
        raise ValueError("log end must be above its start")
    if min(thickness_m, stations, minimum_segment_length_m) <= 0:
        raise ValueError("thickness, stations, and minimum segment length must be positive")
    if kerf_m < 0:
        raise ValueError("kerf must be non-negative")

    heights = [
        start_height_m + (end_height_m - start_height_m) * index / (stations - 1)
        for index in range(stations)
    ]
    radii_m = [diameter_at_height_cm(tree, height) / 200.0 for height in heights]
    butt_radius_m = radii_m[0]
    half_thickness_m = thickness_m / 2.0
    pitch_m = thickness_m + kerf_m
    band_count = max(0, math.floor((butt_radius_m - half_thickness_m) / pitch_m))
    boards: list[dict[str, float | int | bool | str]] = []
    next_id = 1

    def append_board(
        *,
        band_index: int,
        lower_y_m: float,
        upper_y_m: float,
        center_y_m: float,
        width_m: float,
        start_index: int,
        end_index: int,
        role: str,
        lateral_position: str,
        uses_full_log_length: bool,
    ) -> None:
        nonlocal next_id
        length_m = heights[end_index] - heights[start_index]
        if width_m < thickness_m - 1e-12 or length_m < minimum_segment_length_m:
            return
        boards.append({
            "id": next_id,
            "saw_band_id": band_index,
            "lower_y_m": lower_y_m,
            "upper_y_m": upper_y_m,
            "center_y_m": center_y_m,
            "thickness_m": thickness_m,
            "width_m": width_m,
            "length_m": length_m,
            "start_height_m": heights[start_index],
            "end_height_m": heights[end_index],
            "full_thickness_reach_m": length_m,
            "uses_full_log_length": uses_full_log_length,
            "milling_role": role,
            "lateral_position": lateral_position,
            "status": "retained_stock",
            "volume_m3": width_m * thickness_m * length_m,
        })
        next_id += 1

    def append_taper_slab(
        widths: list[float],
        *,
        band_index: int,
        lower_y_m: float,
        upper_y_m: float,
        center_y_m: float,
        role: str,
        lateral_position: str,
    ) -> bool:
        """Retain the single longest valid rectangular slab in one outer band."""
        last_valid_index = max(
            (index for index, width in enumerate(widths) if width >= thickness_m - 1e-12),
            default=-1,
        )
        if last_valid_index <= 0:
            return False
        before_count = len(boards)
        append_board(
            band_index=band_index,
            lower_y_m=lower_y_m,
            upper_y_m=upper_y_m,
            center_y_m=center_y_m,
            width_m=min(widths[:last_valid_index + 1]),
            start_index=0,
            end_index=last_valid_index,
            role=role,
            lateral_position=lateral_position,
            uses_full_log_length=False,
        )
        return len(boards) > before_count

    outer_band_candidates: list[dict[str, Any]] = []
    for band_index in range(-band_count, band_count + 1):
        center_y_m = band_index * pitch_m
        lower_y_m = center_y_m - half_thickness_m
        upper_y_m = center_y_m + half_thickness_m
        outer_radius_m = max(abs(lower_y_m), abs(upper_y_m))
        widths = [
            2.0 * math.sqrt(max(0.0, radius**2 - outer_radius_m**2))
            for radius in radii_m
        ]
        tip_width_m = widths[-1]
        if tip_width_m >= thickness_m - 1e-12:
            append_board(
                band_index=band_index,
                lower_y_m=lower_y_m,
                upper_y_m=upper_y_m,
                center_y_m=center_y_m,
                width_m=tip_width_m,
                start_index=0,
                end_index=len(heights) - 1,
                role="full_length_core",
                lateral_position="core",
                uses_full_log_length=True,
            )
        else:
            # Keep candidates in order of proximity to the full-length core.
            # One per sign will be selected below: the top and bottom slabs.
            outer_band_candidates.append({
                "band_index": band_index,
                "lower_y_m": lower_y_m,
                "upper_y_m": upper_y_m,
                "center_y_m": center_y_m,
                "widths": widths,
            })

    for sign, role, position in (
        (1, "top_taper_slab", "top"),
        (-1, "bottom_taper_slab", "bottom"),
    ):
        candidates = sorted(
            (candidate for candidate in outer_band_candidates if candidate["band_index"] * sign > 0),
            key=lambda candidate: abs(int(candidate["band_index"])),
        )
        for candidate in candidates:
            append_taper_slab(
                candidate["widths"],
                band_index=int(candidate["band_index"]),
                lower_y_m=float(candidate["lower_y_m"]),
                upper_y_m=float(candidate["upper_y_m"]),
                center_y_m=float(candidate["center_y_m"]),
                role=role,
                lateral_position=position,
            )
    return boards


def make_tree_board_inventory(
    tree: dict[str, Any],
    *,
    species_name: str,
    scenario: str,
    log_length_m: float = 6.0,
    kerf_mm: float = 3.175,
    thickness_mm: float = 38.1,
    material: dict[str, Any] | None = None,
    material_source: str = "nds",
) -> dict[str, Any]:
    """Saw the bark-reduced below-crown stem into physical slabs in metric units."""
    if min(log_length_m, kerf_mm, thickness_mm) <= 0:
        raise ValueError("log length, kerf, and thickness must be positive")

    # The selected species-specific material registry drives both the FEA
    # reference model and the preliminary cutting screen.
    if material is None:
        if material_source == "wood_handbook":
            material = material_for_species(species_name)
        elif material_source == "nds":
            material = nds_material_for_species(species_name)
        else:
            raise ValueError("material_source must be 'wood_handbook' or 'nds'")
    usable_height = usable_sawing_height_m(tree)
    thickness_m = thickness_mm / 1000.0
    kerf_m = kerf_mm / 1000.0

    logs = []
    boards = []
    start_m = 0.0
    log_index = 1

    while start_m < usable_height - 1e-9:
        end_m = min(start_m + log_length_m, usable_height)
        length_m = end_m - start_m
        butt_diameter_outside_bark_cm = outside_bark_diameter_at_height_cm(tree, start_m)
        tip_diameter_outside_bark_cm = outside_bark_diameter_at_height_cm(tree, end_m)
        butt_diameter_cm = USABLE_WOOD_DIAMETER_FACTOR * butt_diameter_outside_bark_cm
        tip_diameter_cm = USABLE_WOOD_DIAMETER_FACTOR * tip_diameter_outside_bark_cm
        raw_boards = profile_sawn_boards(
            tree,
            start_height_m=start_m,
            end_height_m=end_m,
            thickness_m=thickness_m,
            kerf_m=kerf_m,
        )
        log_id = f"log_{log_index:02d}"
        log_record = {
            "id": log_id,
            "start_height_m": start_m,
            "end_height_m": end_m,
            "length_m": length_m,
            "butt_diameter_cm": butt_diameter_cm,
            "tip_diameter_cm": tip_diameter_cm,
            "butt_diameter_outside_bark_cm": butt_diameter_outside_bark_cm,
            "tip_diameter_outside_bark_cm": tip_diameter_outside_bark_cm,
            "slab_count": len(raw_boards),
            "board_count": len(raw_boards),
            "profile_station_count": 100,
            "minimum_profile_diameter_cm": min(
                diameter_at_height_cm(tree, start_m + length_m * index / 99)
                for index in range(100)
            ),
        }
        logs.append(log_record)

        for raw_board in raw_boards:
            board_id = f"{species_name.lower().replace(' ', '_')}_{scenario}_{log_id}_board_{raw_board['id']:03d}"
            board = {
                "id": board_id,
                "source_log_id": log_id,
                "source_tree_species": species_name,
                "source_tree_scenario": scenario,
                "material_id": material["id"],
                "length_m": raw_board["length_m"],
                "width_m": raw_board["width_m"],
                "thickness_m": raw_board["thickness_m"],
                "volume_m3": raw_board["volume_m3"],
                "status": raw_board["status"],
                # Traceability back to the metric, taper-profile saw-band calculation.
                "saw_band": {
                    "id": raw_board["saw_band_id"],
                    "center_y_m": raw_board["center_y_m"],
                    "lower_y_m": raw_board["lower_y_m"],
                    "upper_y_m": raw_board["upper_y_m"],
                    "selected_length_m": raw_board["length_m"],
                    "full_thickness_reach_m": raw_board["full_thickness_reach_m"],
                    "uses_full_log_length": raw_board["uses_full_log_length"],
                    "segment_start_height_m": raw_board["start_height_m"],
                    "segment_end_height_m": raw_board["end_height_m"],
                    "milling_role": raw_board["milling_role"],
                    "lateral_position": raw_board["lateral_position"],
                },
            }
            boards.append(board)

        start_m = end_m
        log_index += 1

    return {
        "model_type": "plain_sawn_metric_tree_board_inventory",
        "terminology": {
            "inventory_item": "slab",
            "truss_member_piece": "lumber board",
            "legacy_field_note": "The established boards/board_* JSON keys identify physical slabs and are retained for backward compatibility.",
        },
        "source": {
            "tree_model": "outputs/trees/generated_trees.json",
            "tree_species": species_name,
            "tree_scenario": scenario,
            "logging_geometry": "tree_taper.py outside-bark Larsen simple-taper profile; 100-station conservative parallel-saw evaluation per log",
        },
        "units": {
            "length": "m",
            "diameter": "cm",
            "section_dimensions": "m",
            "kerf": "mm",
            "volume": "m3",
        },
        "milling": {
            "log_length_m": log_length_m,
            "kerf_mm": kerf_mm,
            "slab_thickness_mm": thickness_mm,
            "board_thickness_mm": thickness_mm,
            "usable_stem_limit": "ground to crown-base height",
            "outside_bark_diameter_factor": USABLE_WOOD_DIAMETER_FACTOR,
            "bark_allowance": "Every logged-stem outside-bark diameter is multiplied by 0.90 before calculating slab geometry.",
            "longitudinal_taper_strategy": "Each tip-reaching saw band yields one full-length horizontal slab at its tip width. Every viable non-tip-reaching horizontal band above or below that core yields one taper-limited slab, cut once at its full-thickness endpoint; no band is split into side flitches.",
            "minimum_retained_longitudinal_segment_m": 0.30,
            "sawing_assumptions": "centred plain-sawn slab, parallel saw bands, conservative minimum width within each retained taper segment, zero crosscut kerf and trim allowance",
        },
        "tree": tree,
        "material": material,
        "usable_sawing_height_m": usable_height,
        "logs": logs,
        "boards": boards,
        "summary": {
            "logs": len(logs),
            "slabs": len(boards),
            "boards": len(boards),
            "slab_volume_m3": sum(board["volume_m3"] for board in boards),
            "board_volume_m3": sum(board["volume_m3"] for board in boards),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a generated taper tree into a metric slab inventory."
    )
    parser.add_argument("--tree-file", type=Path, default=Path("outputs/trees/generated_trees.json"))
    parser.add_argument("--species", default="White pine")
    parser.add_argument("--scenario", choices=("minimum", "sampled", "maximum"), default="sampled")
    parser.add_argument("--log-length-m", type=float, default=6.0)
    parser.add_argument("--kerf-mm", type=float, default=3.175)
    parser.add_argument("--thickness-mm", type=float, default=38.1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/inventory/current/white_pine_sampled_inventory.json"),
    )
    args = parser.parse_args()

    trees = json.loads(args.tree_file.read_text(encoding="utf-8"))
    try:
        tree = trees[args.species][args.scenario]
    except KeyError as exc:
        raise KeyError(
            f"Could not find species/scenario {args.species!r}/{args.scenario!r} in {args.tree_file}"
        ) from exc

    inventory = make_tree_board_inventory(
        tree,
        species_name=args.species,
        scenario=args.scenario,
        log_length_m=args.log_length_m,
        kerf_mm=args.kerf_mm,
        thickness_mm=args.thickness_mm,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(
        f"Wrote {inventory['summary']['boards']} slabs from "
        f"{inventory['summary']['logs']} logs to {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
