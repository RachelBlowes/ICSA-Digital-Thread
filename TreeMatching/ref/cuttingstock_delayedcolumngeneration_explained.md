# Cutting stock: delayed column generation explained

Delayed column generation is an exact method for the **linear programming (LP) relaxation**, provided the pattern search can certify that no improving pattern remains. It does not, by itself, guarantee the best integer cutting plan.

The current `cuttingstock.py` implementation enumerates patterns before solving an integer master problem. Delayed column generation is an alternative that generates patterns as needed.

## How each iteration chooses patterns

A pattern is a feasible layout on one stock board. Its column records the number of pieces of each type, its stock use, and its cost.

### 1. Solve the restricted master LP

Start with a small set of patterns that can satisfy demand, or use a Phase I procedure with artificial variables to establish feasibility. Solve the master using only these columns, allowing fractional pattern quantities.

The LP returns both pattern quantities and **dual prices**. A demand dual price, denoted by $\pi_i$, represents the marginal objective cost of increasing demand for piece type $i$, within the applicable sensitivity range. These prices indicate which pieces are valuable to produce given the current pattern pool.

### 2. Solve the pricing problem

For unlimited identical boards with unit cost, a pattern $a=(a_1,\ldots,a_m)$ has reduced cost

$$
\bar c(a)=1-\sum_i\pi_i a_i.
$$

Pricing searches for the feasible pattern with the largest dual-weighted piece value:

$$
\max_{a\text{ is a feasible pattern}}\sum_i\pi_i a_i.
$$

If that value exceeds 1, the pattern has negative reduced cost and is a candidate to add.

For example, suppose $\pi_A=0.4$ and $\pi_B=0.3$. If a board can hold two A pieces and one B piece, that pattern has value

$$
2(0.4)+0.3=1.1,
\qquad \bar c=1-1.1=-0.1.
$$

The pattern is attractive because its pieces have a combined dual value greater than the cost of opening the board. These are optimization prices, not necessarily market prices.

In one-dimensional cutting stock, pricing is a knapsack problem. For this repository's two-dimensional boards, pricing must enforce feasible rectangular packing: a guillotine dynamic program for the guillotine model, or a suitable packing optimization for unrestricted layouts. Area alone does not establish that a pattern fits.

### 3. Add columns and reoptimize

Add one or more negative-reduced-cost patterns and solve the restricted LP again. The master reoptimizes **all** pattern quantities, and the dual prices change.

The algorithm need not add the single most negative column on every iteration. Any negative-reduced-cost column violates the current dual solution; several can be added together. Adding a column need not immediately lower the objective because of degeneracy.

Repeat until pricing certifies that no negative-reduced-cost pattern exists. If a pricing heuristic finds nothing, or a pricing solve times out without a sufficient bound, that alone does not justify stopping with an optimality claim.

## Finite inventory and multiple stock sizes

The repository uses finite board inventory and exact piece demands. Let $s$ identify a stock-size group, $B_s$ be its available board count, $a_i$ be the piece counts of a feasible pattern, and $x_{s,a}$ be the number of copies used. The LP relaxation is

$$
\begin{aligned}
\min\quad &\sum_{s,a} c_{s,a}x_{s,a}\\
\text{subject to}\quad
&\sum_{s,a}a_i x_{s,a}=d_i &&\text{for each piece type }i,\\
&\sum_a x_{s,a}\le B_s &&\text{for each stock size }s,\\
&x_{s,a}\ge0.
\end{aligned}
$$

Demand equality duals $\pi_i$ are unrestricted in sign. With this minimization convention, stock-capacity duals $\mu_s$ are nonpositive. The reduced cost becomes

$$
\bar c_{s,a}=c_{s,a}-\sum_i\pi_i a_i-\mu_s.
$$

The term $-\mu_s\ge0$ is a scarcity penalty for using stock of size $s$. Pricing must search every relevant stock size and use the current cost objective and geometry restrictions. Unit costs minimize boards used; opened-board area costs minimize unused opened area when exact demand fixes the total piece area.

This formulation needs no separate upper bounds on individual pattern variables: the stock-group capacity already bounds them.

## Is column generation a greedy heuristic?

Choosing a pattern with a favorable reduced cost is locally motivated, but the algorithm **does not commit to using it or permanently consume a board**. Every master solve can revise the entire allocation. A pattern added in one iteration may receive zero quantity later.

Furthermore, finding a good pattern can itself require an exact optimization problem. Column generation's LP guarantee comes from its final duality certificate, not from assuming that a sequence of locally attractive decisions must be globally optimal.

Heuristic pricing can accelerate the search:

1. Try a fast heuristic to find negative-reduced-cost patterns.
2. Add any it finds and reoptimize.
3. When it finds none, use exact pricing or a valid bound to certify whether any improving pattern remains.

For example, an upper bound of at most 1 on the maximum dual-weighted pattern value certifies termination for the unit-cost, unlimited-stock model, even if the pricing algorithm has not explicitly enumerated all patterns.

## Why the stopping condition proves LP optimality

For the simple unit-cost model, the dual includes the inequality

$$
\sum_i\pi_i a_i\le1
\qquad\text{for every feasible pattern }a.
$$

The restricted master enforces this only for columns already present. Pricing searches the full pattern space for a violated inequality.

When no violation exists:

1. The current dual prices are feasible for the **full** master, including all unseen patterns.
2. The restricted primal solution is also feasible for the full master: assign zero to all omitted patterns.
3. The restricted primal and dual objectives agree because the restricted LP was solved to optimality.
4. Therefore, a feasible solution and a valid lower bound have the same value. The solution is globally optimal for the full LP.

For finite stock, the same argument uses

$$
\sum_i\pi_i a_i+\mu_s\le c_{s,a}
$$

for every feasible pattern on every stock size. The dual lower bound is

$$
\sum_i d_i\pi_i+\sum_s B_s\mu_s.
$$

These certificates presume feasible master solutions, valid pricing bounds, and appropriate numerical tolerances. Artificial variables used for initialization must be eliminated before claiming a feasible cutting solution.

## Why the integer cutting plan needs another step

An LP optimum may use 2.4 copies of a pattern. Physical cutting plans require nonnegative integer pattern quantities.

Solving a MILP over only the generated columns gives an integer solution over that pool, if one exists. It is generally a **heuristic for the full integer problem**: a pattern unnecessary for the optimal fractional solution may still be essential to the best integer combination. Rounding fractional quantities is also insufficient, especially with exact demand and finite inventory.

Full integer optimality can be established by:

- **Branch-and-price:** run branch-and-bound and repeat column generation at search nodes, with pricing respecting branch decisions and any additional constraints. Correctly priced node bounds support pruning and a global proof when the search finishes.
- **Complete enumeration and a certified integer solve:** include the full feasible pattern pool, then solve the integer master to optimality.
- **Matching a valid lower bound:** find an integer plan whose cost matches a certified lower bound. For an integer-valued objective such as board count, the ceiling of the full LP optimum is a valid integer lower bound. A 13-board plan is optimal if the certified LP bound is 12.3 boards.

If the full LP optimum is already integral, it directly solves the integer problem. Otherwise, LP optimality and integer optimality are different claims.

## The nested loops

```text
For each demand scenario and objective:
    Initialize a restricted pattern pool
    Establish restricted-master feasibility (Phase I if needed)
    Repeat:                                  # column-generation loop
        Solve the restricted master LP       # internal LP iterations
        Read demand and stock dual prices
        For each stock size:                 # pricing loop
            Search feasible layouts for negative reduced cost
        If improving columns were found:
            Add them and repeat
        Else if pricing certifies none exist:
            Stop: full LP optimum established
        Else:
            Continue pricing or report incomplete certification
    Obtain an integer cutting plan
    If using branch-and-price:
        Repeat LP + pricing at search nodes  # outer integer-search loop
    Validate the physical cutting plan
```

The LP solver's internal simplex pivots or interior-point steps are distinct from the column-generation loop. During an individual LP solve, the supplied column set is fixed; pricing changes that set between solves.

## Diagram and references

- [Solve-loop diagram (PNG)](../outputs/cuttingstock/solve_loops.png)
- [Solve-loop diagram (SVG)](../outputs/cuttingstock/solve_loops.svg)
- [SCIP: How to add variable pricers](https://www.scipopt.org/doc/html/PRICER.php) — reduced-cost pricing, dual inputs, and incomplete-pricing behavior.
- [Gurobi: Column Generation for the Cutting Stock Problem](https://gurobi.github.io/modeling-examples/colgen-cutting_stock/) — cutting-stock modeling example using delayed column generation.
