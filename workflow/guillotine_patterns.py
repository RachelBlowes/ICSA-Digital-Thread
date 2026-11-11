"""Metric nondominated guillotine-pattern enumeration for finite board stock.

Adapted from the TreeMatching cutting-stock dynamic program.  Each count vector
retains only componentwise nondominated bounding rectangles, which is exact for
guillotine compositions within the enumerated count-vector limits.
"""

from __future__ import annotations

import itertools
from time import perf_counter
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


EPSILON = 1e-9


def exact_tree_matching_guillotine_patterns(
    items: list[dict[str, Any]],
    *,
    board_length_m: float,
    board_depth_m: float,
    kerf_m: float,
    limits: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Exhaustively enumerate TreeMatching-style guillotine patterns.

    This is the metric adaptation of ``TreeMatching.cuttingstock.patterns``.
    Every area-admissible item-count vector is considered.  For each vector,
    every unique binary guillotine partition is composed and only geometrically
    dominated bounding rectangles are discarded.  Thus a returned pattern pool
    is complete for fixed-orientation guillotine cuts.

    Kerf is represented at every guillotine split, rather than by padding every
    rectangle in both directions.  With ``kerf_m == 0`` this is the original
    TreeMatching recurrence exactly.
    """
    if kerf_m < 0:
        raise ValueError("kerf_m must be non-negative")
    if not items:
        return []

    dimensions = [
        (float(item["length_m"]), float(item["depth_m"]))
        for item in items
    ]
    if any(length <= 0 or depth <= 0 for length, depth in dimensions):
        raise ValueError("Pattern items must have positive length and depth")

    # The same safe per-type upper bound used by TreeMatching. Kerf is not
    # included here so that it can never exclude a feasible layout; it is
    # enforced exactly during every slicing composition below.
    geometric_limits = [
        int(board_length_m // length) * int(board_depth_m // depth)
        for length, depth in dimensions
    ]
    if limits is None:
        limits = geometric_limits
    elif len(limits) != len(items):
        raise ValueError("items and limits must have equal length")
    else:
        limits = [
            min(int(limit), geometric_limit)
            for limit, geometric_limit in zip(limits, geometric_limits)
        ]
    states: dict[tuple[int, ...], list[tuple[float, float, list[dict[str, Any]]]]] = {}
    board_area = board_length_m * board_depth_m

    # This produces precisely the same count-vector set as TreeMatching's
    # Cartesian product followed by its area filter, but avoids materializing
    # obviously over-area vectors for a tapered-slab inventory.
    count_vectors: list[tuple[int, ...]] = []
    current = [0] * len(items)

    def visit(item_index: int, used_area: float) -> None:
        if item_index == len(items):
            if any(current):
                count_vectors.append(tuple(current))
            return
        length, depth = dimensions[item_index]
        maximum = min(
            limits[item_index],
            int((board_area - used_area + EPSILON) // (length * depth)),
        )
        for quantity in range(maximum + 1):
            current[item_index] = quantity
            visit(item_index + 1, used_area + quantity * length * depth)
        current[item_index] = 0

    visit(0, 0.0)
    count_vectors.sort(key=lambda count: (sum(count), count))

    for count in count_vectors:
        if not any(count):
            continue
        candidates: list[tuple[float, float, list[dict[str, Any]]]] = []
        if sum(count) == 1:
            item_index = count.index(1)
            length, depth = dimensions[item_index]
            candidates.append((
                length,
                depth,
                [{
                    "type_id": items[item_index]["type_id"],
                    "x_m": 0.0,
                    "y_m": 0.0,
                    "length_m": length,
                    "depth_m": depth,
                }],
            ))
        else:
            for left in itertools.product(*(range(quantity + 1) for quantity in count)):
                right = tuple(quantity - value for quantity, value in zip(count, left))
                # Reject empty splits and retain one ordering of each pair.
                if not any(left) or not any(right) or left > right:
                    continue
                if left not in states or right not in states:
                    continue
                for left_length, left_depth, left_layout in states[left]:
                    for right_length, right_depth, right_layout in states[right]:
                        # Rip the two child rectangles side by side.
                        length = left_length + kerf_m + right_length
                        depth = max(left_depth, right_depth)
                        if (
                            length <= board_length_m + EPSILON
                            and depth <= board_depth_m + EPSILON
                        ):
                            candidates.append((
                                length,
                                depth,
                                left_layout + [
                                    {
                                        **piece,
                                        "x_m": piece["x_m"] + left_length + kerf_m,
                                    }
                                    for piece in right_layout
                                ],
                            ))

                        # Crosscut the two child rectangles one above another.
                        length = max(left_length, right_length)
                        depth = left_depth + kerf_m + right_depth
                        if (
                            length <= board_length_m + EPSILON
                            and depth <= board_depth_m + EPSILON
                        ):
                            candidates.append((
                                length,
                                depth,
                                left_layout + [
                                    {
                                        **piece,
                                        "y_m": piece["y_m"] + left_depth + kerf_m,
                                    }
                                    for piece in right_layout
                                ],
                            ))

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
        patterns.append({
            "type_counts": {
                items[index]["type_id"]: quantity
                for index, quantity in enumerate(count)
                if quantity
            },
            "layout": layout,
            "used_area_m2": used_area,
            "unused_area_m2": board_area - used_area,
        })
    return patterns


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


def count_vectors(
    items: list[dict[str, Any]],
    *,
    board_length_m: float,
    board_depth_m: float,
    kerf_m: float,
    limits: list[int],
    max_count_vectors: int = 50_000,
) -> tuple[list[tuple[int, ...]], bool]:
    """Return all area-admissible packing count vectors within the chosen cap."""
    packed_items = [
        {
            **item,
            "packing_length_m": float(item["length_m"]) + kerf_m,
            "packing_depth_m": float(item["depth_m"]) + kerf_m,
        }
        for item in items
    ]
    return _count_vectors(
        packed_items, limits, board_length_m, board_depth_m,
        max_vectors=max_count_vectors,
    )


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
    max_partitions_per_vector: int = 64,
    max_candidates_per_vector: int = 2_048,
    max_frontier_per_state: int = 8,
) -> tuple[list[dict[str, Any]], bool]:
    """Return one valid guillotine layout per feasible count vector.

    ``items`` must provide ``type_id``, ``length_m`` and ``depth_m``.  Kerf is
    reserved conservatively by extending each blank in both packing directions;
    its displayed rectangle remains the physical lumber board.
    """
    if len(items) != len(limits):
        raise ValueError("items and limits must have equal length")
    if kerf_m < 0:
        raise ValueError("kerf must be non-negative")
    if min(max_partitions_per_vector, max_candidates_per_vector, max_frontier_per_state) < 1:
        raise ValueError("guillotine pattern limits must be positive")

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
    # A capped recursive enumeration can otherwise end before it reaches a
    # later item type. Always retain feasible singleton vectors so a pattern
    # cap cannot incorrectly report that an individually fitting demand type
    # has no possible stock board.
    singleton_vectors = {
        tuple(1 if index == item_index else 0 for index in range(len(packed_items)))
        for item_index, item in enumerate(packed_items)
        if item["packing_length_m"] <= board_length_m + EPSILON
        and item["packing_depth_m"] <= board_depth_m + EPSILON
    }
    vectors = sorted(set(vectors).union(singleton_vectors), key=lambda vector: (sum(vector), vector))
    states: dict[tuple[int, ...], list[tuple[float, float, list[dict[str, Any]]]]] = {}
    composition_complete = True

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
            candidate_limit_reached = False
            for partition_index, (left, right) in enumerate(_partitions(count)):
                if partition_index >= max_partitions_per_vector:
                    composition_complete = False
                    break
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
                            if len(candidates) >= max_candidates_per_vector:
                                candidate_limit_reached = True
                                break
                        # Stacked guillotine cut.
                        length = max(left_length, right_length)
                        depth = left_depth + right_depth
                        if length <= board_length_m + EPSILON and depth <= board_depth_m + EPSILON:
                            layout = left_layout + [
                                {**piece, "y_m": piece["y_m"] + left_depth}
                                for piece in right_layout
                            ]
                            candidates.append((length, depth, layout))
                            if len(candidates) >= max_candidates_per_vector:
                                candidate_limit_reached = True
                                break
                    if candidate_limit_reached:
                        break
                if candidate_limit_reached:
                    composition_complete = False
                    break

        frontier: list[tuple[float, float, list[dict[str, Any]]]] = []
        for length, depth, layout in sorted(candidates, key=lambda item: (item[0], item[1])):
            if not any(
                old_length <= length + EPSILON and old_depth <= depth + EPSILON
                for old_length, old_depth, _ in frontier
            ):
                frontier.append((length, depth, layout))
        if frontier:
            if len(frontier) > max_frontier_per_state:
                frontier = frontier[:max_frontier_per_state]
                composition_complete = False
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
    return patterns, vectors_complete and composition_complete


def unrestricted_pattern(
    items: list[dict[str, Any]],
    count: tuple[int, ...],
    *,
    board_length_m: float,
    board_depth_m: float,
    kerf_m: float,
    time_limit_s: float = 0.5,
) -> tuple[list[dict[str, Any]] | None, int, float]:
    """Test one count vector with a continuous, non-guillotine packing MILP.

    Lumber boards retain grain direction: they may translate but not rotate. Kerf is
    conservatively represented by padded rectangles; returned rectangles retain
    the physical lumber-board dimensions. Solver status 0 is feasible/optimal, 2 is
    infeasible, and 1 means the time limit expired without a layout.
    """
    pieces = [
        (index, float(item["length_m"]), float(item["depth_m"]))
        for index, item in enumerate(items)
        for _ in range(count[index])
    ]
    number = len(pieces)
    if not number:
        return [], 0, 0.0
    pairs = list(itertools.combinations(range(number), 2))
    size = 2 * number + 4 * len(pairs)
    lower, upper = np.zeros(size), np.ones(size)
    integrality = np.zeros(size)
    padded = [(index, length + kerf_m, depth + kerf_m) for index, length, depth in pieces]
    for index, (_, length, depth) in enumerate(padded):
        upper[2 * index: 2 * index + 2] = [board_length_m - length, board_depth_m - depth]
    if np.any(upper[:2 * number] < -EPSILON):
        return None, 2, 0.0
    integrality[2 * number:] = 1
    rows: list[dict[int, float]] = []
    rhs: list[float] = []
    for pair_index, (left, right) in enumerate(pairs):
        binary = 2 * number + 4 * pair_index
        for first, second, dimension, extent, board_extent, offset in (
            (left, right, 0, padded[left][1], board_length_m, 0),
            (right, left, 0, padded[right][1], board_length_m, 1),
            (left, right, 1, padded[left][2], board_depth_m, 2),
            (right, left, 1, padded[right][2], board_depth_m, 3),
        ):
            rows.append({2 * first + dimension: 1, 2 * second + dimension: -1, binary + offset: board_extent})
            rhs.append(board_extent - extent)
        rows.append({binary + offset: -1 for offset in range(4)})
        rhs.append(-1)
    # Break interchangeable-piece symmetry cheaply.
    for index in range(number - 1):
        if pieces[index][0] == pieces[index + 1][0]:
            rows.append({2 * index: 1, 2 * (index + 1): -1})
            rhs.append(0)
    matrix = lil_matrix((len(rows), size))
    for row_index, values in enumerate(rows):
        for column, value in values.items():
            matrix[row_index, column] = value
    started = perf_counter()
    result = milp(
        np.zeros(size), integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix.tocsr(), -np.inf, np.asarray(rhs)),
        options={"time_limit": time_limit_s},
    )
    elapsed = perf_counter() - started
    if result.x is None:
        return None, int(result.status), elapsed
    layout = [
        {
            "type_id": items[type_index]["type_id"],
            "x_m": float(result.x[2 * piece_index]),
            "y_m": float(result.x[2 * piece_index + 1]),
            "length_m": length,
            "depth_m": depth,
        }
        for piece_index, (type_index, length, depth) in enumerate(pieces)
    ]
    return layout, int(result.status), elapsed
