"""Standalone MILP inner loop for minimum-opened-board count."""
import argparse
import csv
import json
from bisect import bisect_right
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from cutting_layouts import canonical_layout, pattern_hash
from cuttingstock_search import binary_search_frames

TOL = 1e-8


def group_item_lengths(items, quantities, threshold_mm=5.):
    """Round nearby lengths up to a category's longest member; keep depths exact."""
    representatives, longest = {}, None
    for length in sorted({l for l, _ in items}, reverse=True):
        # Anchor at the longest length: do not chain consecutive sub-5 mm gaps.
        if longest is None or round((longest-length)*25.4, 9) >= threshold_mm:
            longest = length
        representatives[length] = longest
    grouped, counts = [], []
    for (length, width), quantity in zip(items, quantities):
        item = (representatives[length], width)
        if item not in grouped:
            grouped.append(item)
            counts.append(0)
        counts[grouped.index(item)] += quantity
    return grouped, counts


def normal_coordinates(dimensions, extent):
    """Reachable sums of item dimensions, not item-count vectors or patterns."""
    reached = {0.0}
    pending = [0.0]
    while pending:
        position = pending.pop()
        for dimension in dimensions:
            value = round(position + dimension, 10)
            if value <= extent + TOL and value not in reached:
                reached.add(value)
                pending.append(value)
    return sorted(reached | {extent})


class GuillotinePricer:
    """Exact unbounded slicing DP on normal-coordinate rectangles.

    A compact slicing layout has bounding dimensions that are sums of item
    dimensions. A first cut can therefore be shifted to a normal coordinate;
    its remaining rectangle can be rounded down to the next such coordinate.
    Each cell retains only the best dual-weighted layout, not all patterns.
    """
    def __init__(self, items, length, width):
        self.items = items
        self.xs = normal_coordinates([l for l, _ in items], length)
        self.uniform_width = len({w for _, w in items}) == 1
        if self.uniform_width:
            self.rows = int((width+TOL)//items[0][1])
            self.steps = [np.searchsorted(self.xs, np.array(self.xs)-l+TOL,
                                         side='right')-1 for l, _ in items]
            return
        self.ys = normal_coordinates([w for _, w in items], width)
        self.xcuts = self.cuts(self.xs)
        self.ycuts = self.cuts(self.ys)

    @staticmethod
    def cuts(coords):
        return [[(k, min(i-1, bisect_right(coords, value-coords[k]+TOL)-1))
                 for k in range(1, i) if coords[k] <= value/2+TOL]
                for i, value in enumerate(coords)]

    def price(self, prices):
        if self.uniform_width:
            return self.price_rows(prices)
        values = np.zeros((len(self.xs), len(self.ys)))
        choices = {}
        for i, length in enumerate(self.xs[1:], 1):
            for j, width in enumerate(self.ys[1:], 1):
                best, choice = 0., None
                for t, (l, w) in enumerate(self.items):
                    if l <= length+TOL and w <= width+TOL and prices[t] > best:
                        best, choice = float(prices[t]), ('item', t)
                for k, r in self.xcuts[i]:
                    score = values[k, j] + values[r, j]
                    if score > best+1e-12:
                        best, choice = score, ('x', k, r)
                for k, r in self.ycuts[j]:
                    score = values[i, k] + values[i, r]
                    if score > best+1e-12:
                        best, choice = score, ('y', k, r)
                values[i, j] = best
                choices[i, j] = choice

        layout = []
        def unpack(i, j, x, y):
            choice = choices.get((i, j))
            if choice is None:
                return
            if choice[0] == 'item':
                t = choice[1]
                layout.append((t, x, y, *self.items[t]))
            elif choice[0] == 'x':
                k, r = choice[1:]
                unpack(k, j, x, y)
                unpack(r, j, x+self.xs[k], y)
            else:
                k, r = choice[1:]
                unpack(i, k, x, y)
                unpack(i, r, x, y+self.ys[k])
        unpack(len(self.xs)-1, len(self.ys)-1, 0., 0.)
        count = tuple(sum(piece[0] == t for piece in layout) for t in range(len(self.items)))
        return float(np.dot(prices, count)), count, layout

    def price_rows(self, prices):
        """Exact equal-width pricing: interval coloring repacks any plan into rows.

        At any x, at most floor(stock width / piece width) pieces overlap.
        Coloring their x intervals gives that many rows, each bounded by the
        same one-dimensional knapsack optimum; repeating its row attains it.
        """
        values = np.zeros(len(self.xs))
        choices = np.full(len(self.xs), -1, dtype=int)
        for i in range(1, len(self.xs)):
            for t, steps in enumerate(self.steps):
                r = int(steps[i])
                if 0 <= r < i:
                    score = prices[t]+values[r]
                    if score > values[i]+1e-12:
                        values[i], choices[i] = score, t
        row, i, x = [], len(self.xs)-1, 0.
        while choices[i] >= 0:
            t = int(choices[i])
            l, w = self.items[t]
            row.append((t, x, 0., l, w))
            x += l
            i = int(self.steps[t][i])
        layout = [(t, x, j*w, l, w) for j in range(self.rows)
                  for t, x, _, l, w in row]
        count = tuple(sum(piece[0] == t for piece in layout) for t in range(len(self.items)))
        return float(np.dot(prices, count)), count, layout


def solve_column(items, stock, demand, time_limit=300):
    """Fixed-demand minimum-board column generation, used by the binary-search outer loop."""
    demand = np.asarray(demand, dtype=float)
    started = perf_counter()
    groups = {}
    for b, size in enumerate(stock):
        groups.setdefault(tuple(size), []).append(b)
    sizes = list(groups)
    capacities = np.array([len(groups[size]) for size in sizes])
    pricers = [GuillotinePricer(items, *size) for size in sizes]
    m, g = len(items), len(sizes)
    columns, known, history = [], set(), []
    pricing_seconds = lp_seconds = 0.

    def add(s, count, layout):
        key = (s, tuple(count))
        if not any(count) or key in known:
            return False
        known.add(key)
        columns.append((s, tuple(count), layout))
        return True

    # Single-piece seeds only: pricing generates patterns instead of enumerating them.
    for s, (length, width) in enumerate(sizes):
        for t, (l, w) in enumerate(items):
            if l <= length+TOL and w <= width+TOL:
                add(s, tuple(int(i == t) for i in range(m)), [(t, 0., 0., l, w)])
    setup_seconds = perf_counter()-started

    def matrices():
        a = np.array([c for _, c, _ in columns], dtype=float).T.reshape(m, -1)
        b = np.zeros((g, len(columns)))
        for k, (s, _, _) in enumerate(columns):
            b[s, k] = 1
        return a, b

    record = dict(frames=None, objective='min_open_boards',
                  method='delayed_column_generation',
                  layout=[], pattern_pool_complete=False, lp_certified=False,
                  integer_optimal=False, has_incumbent=False, setup_seconds=setup_seconds)
    # Use Phase I and the same fixed-count minimum-board LP.
    for phase in (1, 2):
        while True:
            a, b = matrices()
            cost = 0. if phase == 1 else 1.
            aeq = np.column_stack((a, np.eye(m))) if phase == 1 else a
            aub = np.column_stack((b, np.zeros((g, m)))) if phase == 1 else b
            costs = np.r_[np.zeros(len(columns)), np.ones(m)] if phase == 1 else np.ones(len(columns))
            tick = perf_counter()
            lp = linprog(costs, A_ub=aub, b_ub=capacities, A_eq=aeq, b_eq=demand,
                         bounds=(0, None), method='highs')
            lp_seconds += perf_counter()-tick
            if not lp.success:
                raise RuntimeError(f'Restricted master LP failed: {lp.message}')
            tick = perf_counter()
            reduced_costs, added = [], 0
            for s, pricer in enumerate(pricers):
                value, count, layout = pricer.price(lp.eqlin.marginals)
                reduced = cost-value-lp.ineqlin.marginals[s]
                reduced_costs.append(float(reduced))
                if reduced < -TOL:
                    if not add(s, count, layout):
                        raise RuntimeError('Pricing returned an existing negative-cost column')
                    added += 1
            pricing_seconds += perf_counter()-tick
            history.append(dict(phase=phase, objective=float(lp.fun), added=added,
                                columns=len(columns), min_reduced_cost=min(reduced_costs)))
            if added:
                continue
            # Adjust capacity duals down for any residual numerical violations.
            bound = float(np.dot(demand, lp.eqlin.marginals) +
                          np.dot(capacities, lp.ineqlin.marginals+np.minimum(0, reduced_costs)))
            if phase == 1 and lp.fun > 1e-7:
                if bound <= 1e-7:
                    raise RuntimeError('Positive artificials without a Phase I certificate')
                record.update(status=2, message='Full guillotine LP infeasible (certified Phase I)',
                              lp_certified=True, infeasibility_certified=True,
                              phase_one_lower_bound=bound)
            elif phase == 2:
                record.update(lp_certified=True, lp_objective=float(lp.fun), lp_lower_bound=bound,
                              integer_lower_bound=ceil(bound-1e-7))
            break
        if record.get('infeasibility_certified'):
            break

    if not record.get('infeasibility_certified'):
        a, b = matrices()
        costs = np.ones(len(columns))
        tick = perf_counter()
        result = milp(costs, integrality=np.ones(len(costs)),
                      bounds=Bounds(0, np.inf),
                      constraints=LinearConstraint(np.vstack((a, b)),
                                                   np.r_[demand, np.zeros(g)], np.r_[np.full(m, np.inf), capacities]),
                      options={'time_limit': time_limit, 'mip_rel_gap': 0})
        record.update(integer_solve_seconds=perf_counter()-tick, restricted_mip_status=int(result.status),
                      restricted_mip_message=result.message)
        if result.x is not None:
            layout, assigned = [], [0]*g
            remaining = demand.astype(int).copy()
            for copies, (s, _, pieces) in zip(np.rint(result.x[:len(columns)]).astype(int), columns):
                for _ in range(copies):
                    board = groups[sizes[s]][assigned[s]]
                    assigned[s] += 1
                    # Subsets of guillotine patterns stay valid: surplus pieces are waste.
                    trimmed = []
                    for piece in pieces:
                        t = piece[0]
                        if remaining[t] > 0:
                            trimmed.append(piece)
                            remaining[t] -= 1
                    if trimmed:
                        layout.append((board, trimmed))
            validate(layout, stock, demand)
            used = sum(stock[b][0]*stock[b][1] for b, _ in layout)
            needed = sum(q*l*w for q, (l, w) in zip(demand, items))
            optimal = len(layout) == record['integer_lower_bound']
            record.update(layout=layout, has_incumbent=True, boards_used=len(layout), intact_boards=len(stock)-len(layout), unused_opened_ft2=(used-needed)/144,
                          integer_optimal=optimal, status=0 if optimal else 1,
                          message='Integer optimal (matches full LP bound)' if optimal else
                                  'Feasible integer plan; full integer optimality not proved',
                          restricted_mip_gap=float(result.mip_gap),
                          restricted_mip_dual_bound=float(result.mip_dual_bound))
            record['global_gap_boards'] = len(layout)-record['integer_lower_bound']
        else:
            record.update(status=1, message='No integer plan in generated pool; full integer feasibility unresolved')
    record.update(solve_seconds=perf_counter()-started, pricing_seconds=pricing_seconds,
                  lp_solve_seconds=lp_seconds, generated_columns=len(columns), iterations=history,
                  timing_scope='setup + Phase I (fixed demand only) + LP column generation/pricing + integer master + validation; excludes plotting')
    return record


def solve_max_frames(items, stock, quantities, time_limit=300):
    """Binary search with minimum-board LP/pricing/MILP solves at fixed n."""
    quantities = np.asarray(quantities)
    frame_area = sum(q*l*w for q, (l, w) in zip(quantities, items))
    upper = int(sum(l*w for l, w in stock)//frame_area)
    def solve(n):
        result = solve_column(items, stock, quantities*n, time_limit)
        result['frames'] = n
        return result
    # Only certified Phase I infeasibility can lower the upper frame bound.
    # A restricted integer-master failure is unknown and cannot prune the search.
    result = binary_search_frames(solve, upper)
    result.update(method='delayed_column_generation', area_upper_bound=upper,
                  intact_boards=len(stock)-result['boards_used'])
    return result


def board_signature(board, stock, item_types, geometry=False):
    """Ignore interchangeable board IDs and piece-list order; round to 1e-6 in."""
    b, pieces = board
    size = tuple(round(v, 6) for v in stock[b])
    if geometry:
        contents = tuple(sorted((int(t), *(round(v, 6) for v in (x, y, l, w)))
                                for t, x, y, l, w in pieces))
    else:
        contents = tuple(sum(p[0] == t for p in pieces) for t in range(item_types))
    return size, contents


def ordered_layout(layout, stock, item_types):
    """Largest boards first, then descending piece counts, then geometry and ID."""
    def key(board):
        size, counts = board_signature(board, stock, item_types)
        return (tuple(-v for v in size), tuple(-v for v in counts),
                board_signature(board, stock, item_types, geometry=True)[1], board[0])
    return sorted(layout, key=key)


def validate(layout, stock, demand):
    actual = np.zeros(len(demand), dtype=int)
    for b, pieces in layout:
        length,width = stock[b]
        for i,(t,x,y,l,w) in enumerate(pieces):
            actual[t]+=1
            assert min(x,y)>=-1e-7 and x+l<=length+1e-7 and y+w<=width+1e-7
            for _,xx,yy,ll,ww in pieces[:i]:
                assert x+l<=xx+1e-7 or xx+ll<=x+1e-7 or y+w<=yy+1e-7 or yy+ww<=y+1e-7
    assert list(actual)==list(demand)
    assert len({b for b,_ in layout})==len(layout)


def load_inputs(frame_path, tree_path):
    """Read a single analyzed specimen and an explicit physical-board inventory."""
    frame = json.loads(Path(frame_path).read_text())
    tree = json.loads(Path(tree_path).read_text())
    specimen = frame['specimen']
    boards = tree['boards']
    members = specimen['sizing']['boards']
    if specimen['status'] != 'stable' or not members or not boards:
        raise ValueError('A stable, sized frame and nonempty stock are required')
    if tree['logging']['model'] != 'cylinder':
        raise ValueError('This example format supports cylindrical stems')
    cutting = dict(kerf_in=0., trim_in=0., allow_rotation=False)
    if tree.get('cutting', cutting) != cutting:
        raise ValueError('Solver requires zero cutting kerf/trim and no rotation')
    if [b['id'] for b in boards] != list(range(len(boards))):
        raise ValueError('Board IDs must be zero-based consecutive indices')
    for row in members + boards:
        dimensions = (row.get('length_in', row.get('length_ft', 0)*12),
                      row.get('width_in', row.get('depth_in', 0)), row['thickness_in'])
        if not all(np.isfinite(v) and v > 0 for v in dimensions):
            raise ValueError('All dimensions must be finite and positive')
    thickness = members[0]['thickness_in']
    if any(abs(b['thickness_in']-thickness) > 1e-7 for b in members + boards):
        raise ValueError('All members and stock must have the same thickness')
    items, quantities = [], []
    for member in members:
        item = (member['length_ft']*12, member['depth_in'])
        if item not in items:
            items.append(item)
            quantities.append(0)
        quantities[items.index(item)] += 1
    stock = [(b['length_in'], b['width_in']) for b in boards]
    return frame, tree, items, quantities, stock


def run(frame_path, tree_path, out, time_limit=300):
    """Solve and save JSON/CSV; visualization is a separate consumer."""
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time_limit must be finite and positive')
    started = perf_counter()
    frame, tree, source_items, source_quantities, stock = load_inputs(frame_path, tree_path)
    items, quantities = group_item_lengths(source_items, source_quantities)
    result = solve_max_frames(items, stock, quantities, time_limit)
    tick = perf_counter()
    result['layout'] = ordered_layout(
        [(b, canonical_layout(pieces)) for b, pieces in result['layout']], stock, len(items))
    result['pattern_hashes'] = [pattern_hash(stock[b], pieces) for b, pieces in result['layout']]
    validate(result['layout'], stock, np.array(quantities)*result['frames'])
    result['row_normalization_seconds'] = perf_counter()-tick
    elapsed = perf_counter()-started
    result['optimization_wall_seconds'] = elapsed
    payload = dict(schema_version=1, frame_id=frame['specimen']['id'], version='guillotine',
                   mode='max_frames', method='delayed_column_generation',
                   assumptions='Explicit finite stock; zero cutting kerf/trim; no rotation; uniform thickness',
                   stock_in=stock, items_in=items, per_frame_quantities=quantities,
                   source_items_in=source_items, source_per_frame_quantities=source_quantities,
                   length_grouping_threshold_mm=5.,
                   length_grouping_rule='Round up to longest category member; strict < 5 mm; no chaining; depths unchanged',
                   stock_area_ft2=sum(l*w for l,w in stock)/144,
                   frame_area_ft2=sum(q*l*w for q,(l,w) in zip(quantities,items))/144,
                   area_upper_bound=result['area_upper_bound'], results=[result],
                   optimization_wall_seconds=elapsed,
                   timing_scope='Input loading, setup, LP/pricing, MILP, validation and normalization; excludes saving/plotting')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'solutions_column_max_frames.json').write_text(json.dumps(payload, indent=2)+'\n')
    fields = ['frames', 'boards_used', 'intact_boards', 'maximum_certified', 'min_boards_certified',
              'frame_lower_bound', 'frame_upper_bound', 'global_gap_frames', 'message',
              'optimization_wall_seconds', 'lp_solve_seconds', 'pricing_seconds',
              'integer_solve_seconds', 'integer_solve_count', 'average_integer_solve_seconds']
    with (out/'summary_column_max_frames.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerow(result)
    print(f"Frames: {result['frames']}; interval: [{result['frame_lower_bound']}, "
          f"{result['frame_upper_bound']}]; boards: {result['boards_used']}; {result['message']}", flush=True)
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame', type=Path, required=True)
    parser.add_argument('--tree', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--time-limit', type=float, default=300,
                        help='Seconds per MILP; excludes LP/pricing')
    args = parser.parse_args()
    run(args.frame, args.tree, args.out, args.time_limit)
