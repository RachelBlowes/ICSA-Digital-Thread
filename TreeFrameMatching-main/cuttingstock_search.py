"""Binary search over fixed-frame, minimum-opened-board cutting-stock solves."""
from time import perf_counter


def binary_search_frames(solve, upper):
    """Use only feasible plans or certified infeasibility to narrow the interval.

    ``solve(n)`` minimizes opened boards for exactly n frames. A timeout or
    restricted-pool failure without a plan is unknown, never infeasible.
    """
    started = perf_counter()
    lower, history, probes = 0, [], []
    best = dict(frames=0, layout=[], boards_used=0, unused_opened_ft2=0.,
                has_incumbent=True, integer_optimal=True, solve_seconds=0.,
                pattern_hashes=[])
    while lower < upper:
        n = (lower+upper+1)//2
        result = solve(n)
        probes.append(result)
        if result.get('has_incumbent', bool(result['layout'])):
            lower, best = n, result
            outcome = 'feasible'
        elif result.get('infeasibility_certified', False):
            upper = n-1
            outcome = 'infeasible'
        else:
            outcome = 'unknown'
        history.append(dict(frames=n, outcome=outcome, status=result['status'],
                            boards_used=result.get('boards_used'),
                            min_boards_certified=result.get('integer_optimal', False),
                            solve_seconds=result['solve_seconds'],
                            integer_solve_seconds=result.get('integer_solve_seconds'),
                            frame_lower_bound=lower, frame_upper_bound=upper))
        if outcome == 'unknown':
            break
    record = dict(best)
    record['selected_solve_seconds'] = best['solve_seconds']
    # Report total search work, rather than only the final feasible candidate.
    for key in ('solve_seconds', 'setup_seconds', 'lp_solve_seconds', 'pricing_seconds',
                'integer_solve_seconds', 'row_grouping_seconds', 'generated_columns'):
        record[key] = sum(probe.get(key, 0) for probe in probes)
    record['integer_solve_count'] = sum('integer_solve_seconds' in probe for probe in probes)
    record['average_integer_solve_seconds'] = (
        record['integer_solve_seconds']/record['integer_solve_count']
        if record['integer_solve_count'] else 0.)
    if any('lp_certified' in probe for probe in probes):
        record['lp_certified'] = all(probe.get('lp_certified', False) for probe in probes)
    if any('iterations' in probe for probe in probes):
        record['iterations'] = [dict(row, frames=probe['frames'])
                                for probe in probes for row in probe.get('iterations', [])]
    maximum_certified = lower == upper
    minimum_certified = best.get('integer_optimal', False)
    record.update(frames=lower, objective='max_frames_then_min_boards', mode='max_frames',
                  search_method='binary_search', search_history=history,
                  search_wall_seconds=perf_counter()-started,
                  frame_lower_bound=lower, frame_upper_bound=upper,
                  global_gap_frames=upper-lower, maximum_certified=maximum_certified,
                  min_boards_certified=minimum_certified,
                  status=0 if maximum_certified and minimum_certified else 1)
    if maximum_certified and minimum_certified:
        record['message'] = 'Maximum frames and minimum opened boards certified'
    elif maximum_certified:
        record['message'] = 'Maximum frames certified; minimum opened boards unresolved'
    else:
        record['message'] = 'Frame-count search unresolved; reporting feasible lower bound'
    return record
