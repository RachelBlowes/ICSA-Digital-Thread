# Binary frame count + column generation

Self-contained extraction of `cuttingstock_column.py`: using inventory from one tree, find maximimal number of complete frames that can be made while maximizing the number of intact boards.  

## Run an example

From this folder, with Python 3.9+:

```sh
python3 -m pip install -r requirements.txt
python3 main.py                        # R11
python3 main.py --example R38-20ftAB     # R38
```

- Input : `analyzed_frame.json`, `milled_tree.json`

- `--time-limit 300` is the default **per MILP** limit; LP/pricing is outside it. A 300-second limit gives the bundled R11 MILPs more time (than in the default time for scipy) to find a plan. The example can take several minutes. Solver version and time limits can change the incumbent and whether optimality is certified.

Custom inputs and output location:

```sh
python3 main.py --frame examples/R11-20ftAB/analyzed_frame.json \
  --tree examples/R11-20ftAB/milled_tree.json --out examples/custom/outputs --time-limit 300
```

Run the optimizer or visualization independently:

```sh
python3 cuttingstock_column.py --frame examples/R11-20ftAB/analyzed_frame.json \
  --tree examples/R11-20ftAB/milled_tree.json --out examples/R11-20ftAB/outputs

python3 visualize.py --frame examples/R11-20ftAB/analyzed_frame.json \
  --tree examples/R11-20ftAB/milled_tree.json \
  --solution examples/R11-20ftAB/outputs/solutions_column_max_frames.json \
  --out examples/R11-20ftAB/outputs
```

To preview the archived example without optimizing, use
`--solution examples/R11-20ftAB/ref_solution.json`.
Visualization requires the saved cutting plan as well as the frame and tree inputs;
it does not run the solver. It uses NumPy and Matplotlib, without importing SciPy.

## Algorithm

![Algorithm 1: Maximum frames from finite stock](assets/algorithm_summary.png)

## Decisions

- Read sized, between-joint members; one schedule entry is one required piece per frame. Structural analysis is supplied, not rerun. Convert feet to inches; each 2D piece is `(length, in-plane depth)` with a common out-of-plane thickness.
- **5 mm grouping:** process distinct lengths longest first; round each shorter length up to the category maximum only for a **strictly less than 5 mm** gap. Exactly 5 mm stays separate (comparison rounded to 9 decimal places in mm). Anchor each category at its maximum: no chaining of small consecutive gaps. Length categories span all depths, but merge quantities only when both grouped length and exact depth match. Depths are never rounded. Retain original demand.
- Treat each supplied milled board as finite stock. Combine exactly equal `(length, width)` boards into a size class with a finite capacity; map selected patterns back to physical zero-based board IDs afterward.
- Allow axis-aligned guillotine cuts only; no 90-degree rotation, cutting kerf, joint allowance, or end trim. All stock and members must share a thickness. Each board uses at most one selected pattern; no cross-board offcut reuse.
- Start the outer binary search at `[0, floor(stock area / grouped frame area)]`. Probe the upper midpoint. Every probe fixes the frame count and starts a fresh minimum-opened-board solve; no enumeration, saved baseline, or shared pattern pool.
- Seed feasible single-piece patterns. Phase I adds artificial demand variables and minimizes their sum. Price patterns using LP demand/capacity duals until no reduced cost is below `-1e-8`. A positive certified Phase I bound proves infeasibility for that frame count.
- Phase II minimizes fractional board count, subject to exact demand and finite size-class capacities. Generate negative-reduced-cost patterns on demand; deduplicate by size class and piece-count vector, keeping one layout per vector.
- Pricing uses exact unbounded guillotine dynamic programming on reachable sums of item dimensions. Equal-depth pieces use a one-dimensional row knapsack, repeated `floor(board width / depth)` times; mixed depths use rectangle splits.
- Solve a SciPy/HiGHS MILP over the generated columns: nonnegative integer pattern multiplicities, unit cost per opened board, demand **at least** the requested quantities, finite stock capacities, and zero requested relative MIP gap. Remove surplus pieces from the selected layouts, then validate exact counts, board boundaries, non-overlap, and unique physical-board use.
- LP column generation certifies the full guillotine **LP**, not the full integer pattern pool. Minimum board count is certified only when the plan matches the ceiling of the full LP lower bound (tolerance `1e-7`). Restricted MILP optimality alone is insufficient; there is no branch-and-price.
- A feasible plan raises the binary-search lower bound. Only certified infeasibility lowers its upper bound. A timeout/pool failure without a plan is **unknown**: stop and report the feasible lower bound and unresolved interval. Certify the maximum only when the interval closes. Zero frames is a valid plan.
- Group identical separable rows and greedily align their boundaries for display; this does not minimize saw passes. Sort boards by decreasing size and counts, then geometry and ID. Pattern SHA-256 hashes use normalized geometry rounded to `1e-6` inch. These steps preserve piece counts and packing feasibility.
- Report total optimization wall time including input loading, LP/pricing, MILPs, validation, and normalization; saving/plotting are excluded. Aggregate phase timings and search history across probes; selected layout/bounds refer to the best feasible probe. Unused opened-board area is reported, not optimized.

## Input and output formats

- `analyzed_frame.json`: `configuration`, `assumptions`, and one `specimen` extracted unchanged from `outputs/roof_20ft_pinned_uniform/roof_frame_analysis.json`. Optimization reads `specimen.sizing.boards` (`length_ft`, `depth_in`, `thickness_in`); visualization reads `specimen.frame` (nodes in feet, member endpoints/roles, function, span/rise parameters). R11 has 21 pieces per frame.
- `milled_tree.json`: American beech species metadata copied from the R11 example (species and source only); `logging` describes the cylindrical stem and logs; `milling` records the through-saw cross-section; `boards` explicitly lists every physical board (`id`, `log_id`, `length_in`, `width_in`, `thickness_in`). IDs follow list order. `cutting` is optional: omission means zero cutting kerf/trim and no rotation. Explicit incompatible settings are rejected.
- Both examples use an ideal **24 in diameter × 60 ft cylinder**, three 16 ft logs plus one retained 12 ft log, zero crosscut/milling kerf, and 1.5 in thickness. Center a board on the pith and saw symmetrically outward. Width is the minimum circular chord across the full board thickness: 15 edged rectangles per log, 60 total boards. Slabs and side edgings are excluded. These are the original cutting-stock assumptions; the separate tapered-tree study is not used.
- The supplied board list is authoritative; neither optimization nor visualization regenerates milling. Metadata supplies the stem/cross-section overview.
- Solution JSON retains the original plot-compatible keys: `stock_in`, `items_in`, `per_frame_quantities`, original ungrouped demand, grouping rule, areas, timings, and a single entry in `results`. Each `layout` entry is `[board_index, [[item_type, x_in, y_in, length_in, width_in], ...]]`.
- Inspect `maximum_certified`, `min_boards_certified`, `frame_lower_bound`, `frame_upper_bound`, and `search_history` before interpreting a result as optimal. The plot labels unresolved frame counts explicitly and shows intact stock.

