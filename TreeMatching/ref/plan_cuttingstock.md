# Cutting-stock formulation: one frame from one tree

Two separate optimizations are compared for each frame count: **minimum unused area in opened boards** (minimum waste) and **minimum number of master boards used**. These objectives can select different layouts; untouched boards remain reusable inventory.

## Standard pattern formulation

There are $m$ order types, each requiring $q_j$ pieces, and $C$ feasible cutting patterns. Let $a_{ij}$ be the number of pieces of order $j$ in pattern $i$, $c_i$ its cost, and $x_i$ the number of times it is used.

$$
\begin{aligned}
\min_x \quad & \sum_{i=1}^{C} c_i x_i \\
\text{subject to}\quad
& \sum_{i=1}^{C} a_{ij}x_i \ge q_j,
&& j=1,\ldots,m, \\
& x_i\in\mathbb{Z}_{\ge0},
&& i=1,\ldots,C.
\end{aligned}
$$

The demand inequalities allow overproduction. Exact demand replaces them with equality; bounded overproduction uses

$$
q_j\le\sum_{i=1}^{C}a_{ij}x_i\le Q_j,
\qquad j=1,\ldots,m.
$$

With $c_i=1$, the objective minimizes the number of master items used. For individually indexed items required exactly once, this gives a pattern formulation of bin packing.

## Adaptation to the frame and milled boards

Assume fixed milling of a cylindrical tree, yielding $B$ rectangular boards of dimensions $L_b\times W_b$ and a common required thickness. Each of the $m$ frame members is an individual order of dimensions $\ell_j\times w_j$, required once. Use consistent units; the figures express lengths in feet and widths in inches.

Let $\mathcal P_b$ contain all feasible patterns for board $b$. Each pattern places a subset of whole members within that board, without overlap, with member lengths along the grain. For this implementation, kerf and trim allowances are zero; the two versions differ in whether guillotine cuts are required. Define

$$
a_{bpj}=\begin{cases}
1 & \text{if pattern }p\text{ on board }b\text{ contains member }j,\\
0 & \text{otherwise},
\end{cases}
\qquad
x_{bp}\in\{0,1\}.
$$

The finite-stock pattern formulation is

$$
\begin{aligned}
\min_x\quad
& \sum_{b=1}^{B}\sum_{p\in\mathcal P_b}c_{bp}x_{bp} \\
\text{subject to}\quad
& \sum_{b=1}^{B}\sum_{p\in\mathcal P_b}a_{bpj}x_{bp}=1,
&& j=1,\ldots,m, \\
& \sum_{p\in\mathcal P_b}x_{bp}\le1,
&& b=1,\ldots,B, \\
& x_{bp}\in\{0,1\},
&& b=1,\ldots,B,\ p\in\mathcal P_b.
\end{aligned}
$$

Every member is produced exactly once, and each physical board is used at most once. Symmetric boards are separate inventory items, so duplicate widths require no special treatment.

Choose $c_{bp}=1$ to minimize boards used, or $c_{bp}=L_bW_b$ to minimize the area of boards opened. With exact demand, minimizing opened-board area is equivalent to minimizing unused area within opened boards:

$$
c_{bp}=L_bW_b-\sum_{j=1}^{m}a_{bpj}\ell_jw_j.
$$

This unused area includes reusable remnants; it is not necessarily discarded waste. Total tree stock area minus required member area is constant, so minimizing that total would not distinguish layouts.

## Modeling choice

This is a finite-stock, variable-size 2D cutting-and-packing problem. Patterns need not repeat: column generation addresses the number of possible patterns, not their reuse. For one frame, start with direct assignment and geometric placement constraints; use the pattern formulation above as the mathematical reference and consider column generation if scale warrants it. Ordinary matching is sufficient only if each board supplies at most one member. Optimizing log lengths or milling positions would add an upstream decision layer.


## Solver implementation plan

1. Read the five R01 members from `outputs/roof_20ft_pinned_uniform/roof_frame_boards.csv`. Aggregate identical dimensions into three types with demands $(2n,2n,n)$ for $n$ frames. Preserve exact source dimensions.
2. Reuse `logging_geometry.segment_stem` and `through_saw` for a 24-inch diameter, 60-foot cylindrical American beech stem: three 16-foot logs and one 12-foot log, 1.5-inch boards. The existing logging CSV describes tapered stock and is not the requested inventory. Assume zero kerf and trim, matching the cylindrical illustration; no rotation or splicing.
3. Compute the stock and frame face areas and the necessary area bound:

$$
A_S=\sum_b L_bW_b,\qquad A_F=\sum_j q_j\ell_jw_j,\qquad
0\le n_{\max}\le \left\lfloor A_S/A_F\right\rfloor.
$$

Area alone supplies no positive feasibility guarantee. Solve every positive integer count through this upper bound; the largest feasible count is a constructive lower bound, and proved infeasibility bounds capacity above.

4. For this small repeated-type instance, enumerate guillotine patterns by dynamic programming. Combine two smaller layouts horizontally or vertically, retaining nondominated bounding rectangles for each count vector. This enumerates slicing layouts with unrestricted numbers of cutting stages; optimality claims apply to this guillotine model, not unrestricted rectangle packing. Cache patterns for identical board sizes.
5. Solve the finite-stock binary program above using SciPy/HiGHS, separately with board-area and unit costs. Exact type demands replace individual-member coverage. Use a 60-second limit per solve; record status, incumbent, gap, dual bound, and **wall-clock MILP solve seconds**, excluding pattern enumeration and plotting. A time limit without an incumbent is not proof of infeasibility.
6. Independently validate every returned layout for exact demand, board containment, non-overlap, and unique physical board use. Save dimensions, layouts, objective statistics, and timings to `outputs/cuttingstock/solutions.json` and `summary.csv`.
7. Generate `comparison.png` and `comparison.pdf`: one row per frame count, minimum-waste and minimum-master-item columns. Stack used boards within each cell; color member types consistently and leave unused board area gray. Show solver status and elapsed solve time. Omit unopened boards. Rectangles retain their geometric proportions.

Run `python cuttingstock.py`. These are rectangular cutting blanks from the existing bending-only R01 sizing, not fabrication-ready joint details. Minimum waste means unused opened-board area, including reusable remnants.

### Two solver versions and timing

Run `python cuttingstock.py --version both` (the default), or select `guillotine` or `non_guillotine`. Each version writes its own `solutions.json`, `summary.csv`, `comparison.png`, and `comparison.pdf` under `outputs/cuttingstock/<version>/`. Both use **zero kerf and zero trim allowance**.

The guillotine version constructs patterns by recursively joining two rectangular layouts along a full horizontal or vertical cut. It then solves the binary board-pattern selection MILP for each frame count and each objective.

The non-guillotine version starts with these valid patterns and checks every additional area-admissible type-count vector using a geometric feasibility MILP. For pieces $i,k$ on a candidate board, continuous coordinates obey

$$
0\le x_i\le L-\ell_i,\qquad 0\le y_i\le W-w_i.
$$

Four binary separation variables enforce at least one of the following relationships:

$$
\begin{aligned}
x_i+\ell_i&\le x_k+L(1-d^1_{ik}),\\
x_k+\ell_k&\le x_i+L(1-d^2_{ik}),\\
y_i+w_i&\le y_k+W(1-d^3_{ik}),\\
y_k+w_k&\le y_i+W(1-d^4_{ik}),\\
\sum_{r=1}^4d^r_{ik}&\ge1,\qquad d^r_{ik}\in\{0,1\}.
\end{aligned}
$$

These constraints permit any axis-aligned non-overlapping packing, including layouts with no guillotine cutting sequence. Feasible patterns are added to the same finite-stock selection MILP. Infeasible count vectors eliminate their supersets. Feasibility checks have a 0.5-second limit each; unresolved patterns are recorded, never declared infeasible. If any remain unresolved, master optimality/infeasibility applies only to the known pattern pool and plots explicitly say so.

`solve_seconds` in the summary is elapsed time for each master MILP call, excluding enumeration and plotting. Non-guillotine pattern MILP timings and statuses are additionally recorded individually in JSON under `pattern_feasibility_checks`. Thus preprocessing costs remain visible, separately from the repeated frame-count solves. Exact demands, geometric containment, non-overlap, and physical board availability are independently checked for every incumbent.

The unrestricted pattern screen also rejects count vectors whose pieces longer than half the board collectively exceed its width: these longitudinal intervals necessarily share an intersection. The short pattern-check budget keeps this exploratory run bounded; unresolved patterns limit certification, not geometric validity of reported solutions.

### Frame-specific output directories

Use `python cuttingstock.py --frame R01 --version guillotine` or `--frame R02` for the corresponding 20-foot design. Outputs live under `outputs/cuttingstock/<frame>-20ftAB/<version>/`; existing R01 results have been moved to `R01-20ftAB`. Both designs use the same 24-inch diameter, 60-foot cylindrical American beech inventory. R02 has nine members; six top-chord/web members share one size, so the three size-type demands are $(6n,2n,n)$. Plot colors identify dimensions rather than structural roles when roles share a size.

Identical stock dimensions are grouped in the master MILP: a pattern variable is an integer count bounded by that group's board availability, and the sum of pattern counts cannot exceed the group inventory. This removes permutations of interchangeable boards without changing feasible packings. Selected copies are expanded back to unique physical board IDs before validation and plotting.
