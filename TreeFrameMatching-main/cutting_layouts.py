"""Shared row normalization and deterministic hashes for selected cutting layouts.
    Used for visualization. Does not affect the cutting stock MILP solve"""
from hashlib import sha256
import json


def _row_groups(pieces):
    # Keep vertically overlapping pieces in one band: a tall piece must never
    # be split merely because another piece starts at an intermediate height.
    bands = []
    for piece in sorted(pieces, key=lambda p: (p[2], p[1], p[0])):
        _, _, y, _, height = piece
        if not bands or y >= bands[-1][1]-1e-8:
            bands.append([y, y+height, [piece]])
        else:
            bands[-1][1] = max(bands[-1][1], y+height)
            bands[-1][2].append(piece)
    groups = {}
    for bottom, top, row in bands:
        signature = (round(top-bottom, 6), tuple(sorted(
            (int(t), round(x, 6), round(y-bottom, 6), round(l, 6), round(w, 6))
            for t, x, y, l, w in row)))
        groups.setdefault(signature, []).append((bottom, top, row))
    return groups


def _place_groups(groups):
    result, next_y = [], 0.
    for rows in groups:
        for bottom, top, row in rows:
            result.extend((t, x, next_y+y-bottom, l, w)
                          for t, x, y, l, w in sorted(row, key=lambda p: (p[1], p[2], p[0])))
            next_y += top-bottom
    return result


def group_identical_rows(pieces):
    """Group equal row signatures in first-occurrence order; O(P log P)."""
    return _place_groups(_row_groups(pieces).values())


def canonical_layout(pieces):
    """Order row groups greedily, independently of their input vertical order.

    Start with the group having most vertical boundary positions. Then prefer
    the group sharing most positions with the previous group, breaking ties
    by fewest new positions and finally the geometric signature. This is an
    alignment heuristic, not an optimization of actual guillotine saw passes.
    Worst-case cost: O(P log P + G^2 K), for G groups and K cuts per group.
    """
    groups = _row_groups(pieces)
    cuts = {key: {round(edge, 6) for _, x, _, l, _ in key[1]
                  for edge in (x, x+l) if edge > 1e-6} for key in groups}
    remaining, ordered = set(groups), []
    previous = None
    while remaining:
        if previous is None:
            selected = min(remaining, key=lambda key: (-len(cuts[key]), key))
        else:
            selected = min(remaining, key=lambda key: (
                -len(cuts[previous] & cuts[key]), len(cuts[key]-cuts[previous]), key))
        ordered.append(groups[selected])
        remaining.remove(selected)
        previous = selected
    # Reposition whole row groups only. Within-row x positions and all piece
    # dimensions stay unchanged, so selected pattern counts remain unchanged.
    return _place_groups(ordered)


def pattern_hash(stock_size, pieces):
    """Stable SHA-256 of stock size and normalized geometry (1e-6 inch).

    Ignore physical board IDs, input piece order, and permutations of separable
    rows. Different horizontal arrangements and reflections remain distinct.
    """
    normalized = canonical_layout(pieces)
    signature = (tuple(round(float(v), 6) for v in stock_size), tuple(sorted(
        (int(t), *(round(float(v), 6) or 0.0 for v in (x, y, l, w))) for t, x, y, l, w in normalized)))
    return sha256(json.dumps(signature, separators=(',', ':')).encode()).hexdigest()
