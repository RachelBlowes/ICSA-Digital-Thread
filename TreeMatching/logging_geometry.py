"""Ideal cylindrical / linearly tapered stems and centred parallel through-sawing.

Dimensions are explicitly feet for stem lengths and inches for cross-sections.
All full boards are retained stock. Side edging and end slabs are separate from
stock reserved for future frames. Taper is an explicit geometric input, not an
inferred species property. No merchantable-height model is inferred.

Derivation, units, worked examples, and coding-agent handoff:
PLAIN_SAWN_BOARD_CALCULATIONS.md. Equal end diameters select a cylinder;
the current tapered API requires a positive tip diameter (a conical frustum).
"""

from math import asin, floor, isfinite, pi, sqrt


def _positive(value, name):
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def segment_stem(height_ft, log_length_ft=16):
    """Return every segment, including a retained short final log; zero crosscut kerf."""
    _positive(height_ft, "height_ft")
    _positive(log_length_ft, "log_length_ft")
    count = int(floor(height_ft / log_length_ft))
    lengths = [float(log_length_ft)] * count
    remainder = height_ft - count * log_length_ft
    if remainder > 1e-9:
        lengths.append(remainder)
    records, start = [], 0.0
    for index, length in enumerate(lengths, 1):
        records.append({"id": index, "start_ft": start, "end_ft": start + length,
                        "length_ft": length, "full_length": abs(length - log_length_ft) < 1e-9,
                        "status": "retained_stock"})
        start += length
    return records


def _circle_integral(y, radius):
    """Antiderivative of the circular chord width, 2 sqrt(R²-y²)."""
    y = max(-radius, min(radius, y))
    return y * sqrt(max(0, radius * radius - y * y)) + radius * radius * asin(y / radius)


def through_saw(diameter_in, thickness_in=1.5, kerf_in=0):
    """Centre a board on the pith, then step outward by thickness + kerf.

    Report the largest rectangular width contained throughout each 1.5-in band,
    and the wider centreline chord for comparison. A strip touching the circle's
    tangent has no positive full-thickness rectangular width and is an end slab.
    This deterministic alignment is not an optimized sawing offset.
    """
    _positive(diameter_in, "diameter_in")
    _positive(thickness_in, "thickness_in")
    if not isfinite(kerf_in) or kerf_in < 0:
        raise ValueError("kerf_in must be finite and nonnegative")
    radius, half, pitch = diameter_in / 2, thickness_in / 2, thickness_in + kerf_in
    boards = []
    n = max(0, int(floor((radius - half) / pitch)))
    for i in range(-n, n + 1):
        center = i * pitch
        lo, hi = center - half, center + half
        outer = max(abs(lo), abs(hi))
        if outer >= radius - 1e-10:
            continue
        width = 2 * sqrt(radius * radius - outer * outer)
        band_area = _circle_integral(hi, radius) - _circle_integral(lo, radius)
        boards.append({"id": len(boards) + 1, "lower_y_in": lo, "upper_y_in": hi,
                       "center_y_in": center, "thickness_in": thickness_in,
                       "width_in": width,
                       "centerline_chord_in": 2 * sqrt(radius * radius - center * center),
                       "rectangle_area_in2": width * thickness_in,
                       "unedged_band_area_in2": band_area, "status": "retained_stock"})
    # Internal saw slots, plus the two slots that release the outermost boards.
    slots = []
    if boards and kerf_in:
        slots = [(max(-radius, boards[0]["lower_y_in"] - kerf_in), boards[0]["lower_y_in"])]
        slots += [(b["upper_y_in"], min(radius, b["upper_y_in"] + kerf_in)) for b in boards]
    kerf_area = sum(_circle_integral(hi, radius) - _circle_integral(lo, radius) for lo, hi in slots)
    total_area = pi * radius * radius
    rectangle_area = sum(b["rectangle_area_in2"] for b in boards)
    band_area = sum(b["unedged_band_area_in2"] for b in boards)
    return {
        "diameter_in": diameter_in, "thickness_in": thickness_in, "kerf_in": kerf_in,
        "alignment": "one board centred on pith; symmetric outward cuts",
        "width_definition": "minimum chord across full thickness; rectangular edged board",
        "boards": boards, "saw_slots_in": slots,
        "areas_in2": {"log": total_area, "rectangular_stock": rectangle_area,
                      "side_edgings": band_area - rectangle_area,
                      "end_slabs": max(0, total_area - band_area - kerf_area), "saw_kerf": kerf_area},
        "rectangular_area_fraction": rectangle_area / total_area,
    }


def board_width_at(board, distance_ft):
    """Available full-thickness width before rectangular trimming, at an axial station.

    The circular side wane is excluded: use the narrower chord of the two faces.
    A zero-width tip marks the limiting full-thickness reach, not rectangular stock.
    """
    if not isfinite(distance_ft) or not 0 <= distance_ft <= board["full_thickness_reach_ft"]:
        raise ValueError("distance_ft must lie within the full-thickness reach")
    radius = board["base_radius_in"] - board["radius_taper_in_per_ft"] * distance_ft
    outer = max(abs(board["lower_y_in"]), abs(board["upper_y_in"]))
    return 2 * sqrt(max(0, radius * radius - outer * outer))


def tapered_log_boards(base_diameter_in, tip_diameter_in, length_ft=16,
                       thickness_in=1.5, kerf_in=0):
    """Maximum-volume rectangular board per parallel saw band, anchored at the butt.

    For radius R at the butt, radial taper k, and outer band offset a, maximize
    L * 2 sqrt((R-kL)^2-a^2) over the available length. The stationary radius is
    r* = (R + sqrt(R^2 + 8a^2)) / 4, and L* = (R-r*)/k, capped by log length.
    This chooses one rectangle per band; it does not pack residual offcuts.
    """
    _positive(tip_diameter_in, "tip_diameter_in")
    _positive(length_ft, "length_ft")
    section = through_saw(base_diameter_in, thickness_in, kerf_in)
    if base_diameter_in < tip_diameter_in:
        raise ValueError("base_diameter_in must be >= tip_diameter_in")
    base_radius = base_diameter_in / 2
    taper = (base_diameter_in - tip_diameter_in) / (2 * length_ft)
    boards = []
    for original in section["boards"]:
        outer = max(abs(original["lower_y_in"]), abs(original["upper_y_in"]))
        reach = (base_radius - outer) / taper if taper else length_ft
        optimal_radius = (base_radius + sqrt(base_radius ** 2 + 8 * outer ** 2)) / 4
        optimal_length = (base_radius - optimal_radius) / taper if taper else length_ft
        selected_length = min(length_ft, optimal_length)
        board = {
            "id": original["id"],
            "lower_y_in": original["lower_y_in"], "upper_y_in": original["upper_y_in"],
            "center_y_in": original["center_y_in"], "thickness_in": thickness_in,
            "base_radius_in": base_radius, "radius_taper_in_per_ft": taper,
            "length_ft": selected_length, "base_width_in": original["width_in"],
            "full_thickness_reach_ft": min(length_ft, reach),
            "full_log_length": abs(selected_length - length_ft) < 1e-9,
            "status": "retained_stock",
        }
        board["width_in"] = board_width_at(board, selected_length)
        board["volume_in3"] = board["width_in"] * thickness_in * selected_length * 12
        boards.append(board)
    return {"base_diameter_in": base_diameter_in, "tip_diameter_in": tip_diameter_in,
            "length_ft": length_ft, "thickness_in": thickness_in, "kerf_in": kerf_in,
            "base_section": section, "boards": boards}


def tapered_stem(height_ft=64, base_diameter_in=36, tip_diameter_in=24,
                 log_length_ft=16, thickness_in=1.5, kerf_in=0):
    """Log a conical frustum and group equal rectangular stock sizes into types."""
    _positive(base_diameter_in, "base_diameter_in")
    _positive(tip_diameter_in, "tip_diameter_in")
    if tip_diameter_in > base_diameter_in:
        raise ValueError("base_diameter_in must be >= tip_diameter_in")
    segments = segment_stem(height_ft, log_length_ft)
    diameter_drop = (base_diameter_in - tip_diameter_in) / height_ft
    logs, boards = [], []
    for segment in segments:
        large = base_diameter_in - diameter_drop * segment["start_ft"]
        small = base_diameter_in - diameter_drop * segment["end_ft"]
        log = tapered_log_boards(large, small, segment["length_ft"], thickness_in, kerf_in)
        log.update({"id": segment["id"], "start_ft": segment["start_ft"], "end_ft": segment["end_ft"]})
        for board in log["boards"]:
            board["log_id"] = log["id"]
        logs.append(log)
        boards.extend(log["boards"])
    unique = {}
    # Pith to bark within each log, so the diagram array follows a clear sequence.
    for board in sorted(boards, key=lambda b: (b["log_id"], abs(b["center_y_in"]))):
        key = tuple(round(v, 9) for v in (board["width_in"], board["length_ft"], thickness_in))
        if key not in unique:
            unique[key] = {**board, "type_id": f"T{len(unique) + 1:02d}", "quantity": 0, "log_ids": []}
        unique[key]["quantity"] += 1
        if board["log_id"] not in unique[key]["log_ids"]:
            unique[key]["log_ids"].append(board["log_id"])
        board["type_id"] = unique[key]["type_id"]
    return {
        "height_ft": height_ft, "base_diameter_in": base_diameter_in,
        "tip_diameter_in": tip_diameter_in, "thickness_in": thickness_in, "kerf_in": kerf_in,
        "logs": logs, "boards": boards, "board_types": list(unique.values()),
    }
