"""Metric nondominated guillotine-pattern enumeration for finite board stock.

Adapted from the TreeMatching cutting-stock dynamic program.  Each count vector
retains only componentwise nondominated bounding rectangles, which is exact for
guillotine compositions within the enumerated count-vector limits.
"""

from __future__ import annotations

import itertools
from typing import Any


EPSILON = 1e-9


def _count_vectors(
    items: list[dict[str, Any]],
    limits: list[int],
    length_m: float,
    depth_m: float,
    *,
    max_vectors: int,
) -> tuple[list[tuple[int, ...]], bool]:
    """Enumerate area-admissible count vectors, smallest piece count first."""
    vectors: list[tuple[int, ...]] = []
    complete = True
    counts = [0] * len(items)
    board_area = length_m * depth_m

    def visit(index: int, used_area: float) -> None:
        nonlocal complete
        if not complete:
            return
        if index == len(items):
            if any(counts):
                vectors.append(tuple(counts))
                if len(vectors) >= max_vectors:
                    complete = False
            return
        item_area = items[index]["packing_length_m"] * items[index]["packing_depth_m"]
        maximum = min(limits[index], int((board_area - used_area + EPSILON) // item_area))
        for quantity in range(maximum + 1):
            counts[index] = quantity
            visit(index + 1, used_area + quantity * item_area)
            if not complete:
                return
        counts[index] = 0

    visit(0, 0.0)
    return sorted(vectors, key=lambda vector: (sum(vector), vector)), complete


def _partitions(count: tuple[int, ...]):
    """Yield one ordering of every non-trivial split ``a + b = count``."""
    for left in itertools.product(*(range(quantity + 1) for quantity in count)):
        right = tuple(quantity - value for quantity, value in zip(count, left))
        if not any(left) or not any(right) or left > right:
            continue
        yield left, right


def guillotine_patterns(
    items: list[dict[str, Any]],
    *,
    board_length_m: float,
    board_depth_m: float,
    kerf_m: float,
    limits: list[int],
    max_count_vectors: int = 50_000,
) -> tuple[list[dict[str, Any]], bool]:
    """Return one valid guillotine layout per feasible count vector.

    ``items`` must provide ``type_id``, ``length_m`` and ``depth_m``.  Kerf is
    reserved conservatively by extending each blank in both packing directions;
    its displayed rectangle remains the physical member blank.
    """
    if len(items) != len(limits):
        raise ValueError("items and limits must have equal length")
    if kerf_m < 0:
        raise ValueError("kerf must be non-negative")

    packed_items = [
        {
            **item,
            "packing_length_m": float(item["length_m"]) + kerf_m,
            "packing_depth_m": float(item["depth_m"]) + kerf_m,
        }
        for item in items
    ]
    vectors, vectors_complete = _count_vectors(
        packed_items,
        limits,
        board_length_m,
        board_depth_m,
        max_vectors=max_count_vectors,
    )
    states: dict[tuple[int, ...], list[tuple[float, float, list[dict[str, Any]]]]] = {}

    for count in vectors:
        candidates: list[tuple[float, float, list[dict[str, Any]]]] = []
        if sum(count) == 1:
            item_index = count.index(1)
            item = packed_items[item_index]
            candidates.append(
                (
                    item["packing_length_m"],
                    item["packing_depth_m"],
                    [
                        {
                            "type_id": item["type_id"],
                            "x_m": 0.0,
                            "y_m": 0.0,
                            "length_m": float(item["length_m"]),
                            "depth_m": float(item["depth_m"]),
                        }
                    ],
                )
            )
        else:
            for left, right in _partitions(count):
                if left not in states or right not in states:
                    continue
                for left_length, left_depth, left_layout in states[left]:
                    for right_length, right_depth, right_layout in states[right]:
                        # Side-by-side guillotine cut.
                        length = left_length + right_length
                        depth = max(left_depth, right_depth)
                        if length <= board_length_m + EPSILON and depth <= board_depth_m + EPSILON:
                            layout = left_layout + [
                                {**piece, "x_m": piece["x_m"] + left_length}
                                for piece in right_layout
                            ]
                            candidates.append((length, depth, layout))
                        # Stacked guillotine cut.
                        length = max(left_length, right_length)
                        depth = left_depth + right_depth
                        if length <= board_length_m + EPSILON and depth <= board_depth_m + EPSILON:
                            layout = left_layout + [
                                {**piece, "y_m": piece["y_m"] + left_depth}
                                for piece in right_layout
                            ]
                            candidates.append((length, depth, layout))

        frontier: list[tuple[float, float, list[dict[str, Any]]]] = []
        for length, depth, layout in sorted(candidates, key=lambda item: (item[0], item[1])):
            if not any(
                old_length <= length + EPSILON and old_depth <= depth + EPSILON
                for old_length, old_depth, _ in frontier
            ):
                frontier.append((length, depth, layout))
        if frontier:
            states[count] = frontier

    patterns = []
    for count, layouts in states.items():
        _, _, layout = layouts[0]
        used_area = sum(piece["length_m"] * piece["depth_m"] for piece in layout)
        patterns.append(
            {
                "type_counts": {
                    packed_items[index]["type_id"]: quantity
                    for index, quantity in enumerate(count)
                    if quantity
                },
                "layout": layout,
                "used_area_m2": used_area,
                "unused_area_m2": board_length_m * board_depth_m - used_area,
            }
        )
    return patterns, vectors_complete
