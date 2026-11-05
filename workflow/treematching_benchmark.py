"""Reproduce the TreeMatching R01 American-beech cutting-stock case.

This is deliberately a packing benchmark, not a second structural analysis. It
uses TreeMatching's already sized R01 member blanks and the exact idealised
stock assumptions so the result isolates whether this workflow's production
optimizer agrees with TreeMatching's published 44-frame result.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from TreeMatching.logging_geometry import segment_stem, through_saw
from .production_capacity import evaluate_production_capacity


ROOT = Path(__file__).resolve().parents[1]
FRAME_CSV = ROOT / "TreeMatching" / "outputs" / "roof_20ft_pinned_uniform" / "roof_frame_boards.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "benchmarks" / "treematching" / "R01_american_beech.json"
INCH_TO_M = 0.0254
FOOT_TO_M = 0.3048


def make_r01_compatibility() -> dict[str, Any]:
    """Build a production-capacity input from TreeMatching's exact R01 blanks."""
    with FRAME_CSV.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["specimen"] == "R01"]
    if not rows:
        raise ValueError("TreeMatching R01 rows were not found in roof_frame_boards.csv")

    boards: list[dict[str, Any]] = []
    sawn_section = through_saw(24.0, thickness_in=1.5, kerf_in=0.0)
    for log in segment_stem(60.0, log_length_ft=16.0):
        for strip in sawn_section["boards"]:
            boards.append(
                {
                    "board_id": f"L{log['id']:02d}_B{strip['id']:02d}",
                    "log_id": f"L{log['id']:02d}",
                    "length_m": float(log["length_ft"]) * FOOT_TO_M,
                    "width_m": float(strip["width_in"]) * INCH_TO_M,
                    "thickness_m": 1.5 * INCH_TO_M,
                }
            )

    # ``make_member_blanks`` derives depth from bending demand. Set a neutral
    # material and reverse that equation so the resulting rectangles exactly
    # equal the dimensions in TreeMatching's board schedule.
    breadth = 1.5 * INCH_TO_M
    bending_strength_mpa = 1.0
    requirements = []
    for row in rows:
        member_id = f"R01_{row['piece_id']}"
        depth_m = float(row["depth_in"]) * INCH_TO_M
        requirements.append(
            {
                "member_id": member_id,
                "required_board_length_m": float(row["length_ft"]) * FOOT_TO_M,
                "member_length_m": float(row["length_ft"]) * FOOT_TO_M,
                "axial_tension_demand_kN": 0.0,
                "axial_compression_demand_kN": 0.0,
                "max_abs_shear_demand_kN": 0.0,
                "max_abs_bending_moment_demand_kNm": bending_strength_mpa * 1000.0 * breadth * depth_m**2 / 6.0,
            }
        )
    assignments = [
        {"board_id": board["board_id"], "member_id": requirement["member_id"], "feasible": True}
        for board in boards
        for requirement in requirements
    ]
    return {
        "schema": "treematching_r01_benchmark_v1",
        "topology": "king_post_R01_20ft",
        "requirements": requirements,
        "boards": boards,
        "assignments": assignments,
        "material_screening_values_MPa": {
            "Fb_bending": bending_strength_mpa,
            "Ft_tension_parallel": 1_000_000.0,
            "Fv_shear_parallel": 1_000_000.0,
            "Fc_compression_parallel": 1_000_000.0,
            "E": 1_000_000.0,
        },
        "assumptions": {"effective_length_factor": 1.0},
        "milling": {"kerf_mm": 0.0, "trim_allowance_m": 0.0},
        "benchmark_assumptions": {
            "stem": "24 in diameter x 60 ft cylindrical American beech",
            "logs": "3 x 16 ft plus 1 x 12 ft",
            "boards": "1.5 in thick, centred through-saw, zero kerf and trim",
            "member_schedule": "TreeMatching R01 20 ft king-post schedule; 2 top chords, 2 bottom chords, 1 web",
            "structural_note": "Member dimensions are imported from TreeMatching's bending-only sizing; this benchmark does not rerun Karamba or add axial/shear checks.",
        },
    }


def run(*, packing_model: str, output: Path) -> dict[str, Any]:
    compatibility = make_r01_compatibility()
    report = evaluate_production_capacity(
        compatibility,
        # The R01 case only has three blank types, so full enumeration is
        # small. Non-guillotine is optional because the published result is
        # already based on the guillotine pool.
        max_patterns_per_board=100_000,
        maximum_trusses=61,
        packing_model=packing_model,
    )
    report["benchmark"] = compatibility["benchmark_assumptions"]
    report["expected_tree_matching_guillotine_capacity"] = 44
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the TreeMatching R01 beech benchmark.")
    parser.add_argument("--packing-model", choices=("guillotine", "non_guillotine"), default="guillotine")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(packing_model=args.packing_model, output=args.output)
    found = report["summary"]["proved_feasible_truss_count"]
    print(f"Wrote {args.output.resolve()} — R01 capacity: {found} trusses (TreeMatching reference: 44)")


if __name__ == "__main__":
    main()
