# Tree-to-Truss Workflow

Run the complete current workflow from the repository root:

```powershell
python main.py
```

Use `python main.py --skip-analysis` to regenerate the tree inventory, truss
models, and topology image without calling Rhino.Compute/Karamba.

## Project layout

- `main.py` — stable entry point and project parameters.
- `workflow/` — geometry, inventory, Karamba interface, optimization, and visualization modules.
- `grasshopper/` — active Karamba/Rhino.Compute definition (`truss_evaluator.gh`).
- `outputs/` — generated models, inventories, benchmark reports, and images.
- `references/` — external source material, including `Tree_taper.pdf`.
- `TreeMatching/` — the original reference workflow retained for comparison.
- `archive/` — superseded exploratory Hops definition and manual Compute script.

The TreeMatching R01 comparison can be rerun with:

```powershell
python -m workflow.treematching_benchmark
```

## Production-capacity optimization

For every generated topology, the workflow first groups repeated structural
demand cases, then consolidates cases that require identical lumber-board
requirements. Interchangeable inventory slabs are solved using the
TreeFrameMatching delayed-column-generation approach: a binary search fixes a
candidate truss count, Phase-I/Phase-II LP solves price guillotine patterns on
demand, and a HiGHS integer master selects the generated columns. This avoids
storing an exhaustive pattern pool. The supplied TreeFrame formulation is
zero-kerf; the workflow conservatively pads both lumber-board dimensions when a saw
kerf is configured, so such results are feasible lower bounds. With zero kerf,
the report identifies the cases whose binary-search interval certifies the
maximum; the LP/integer bounds separately identify whether its secondary
minimum-board plan is certified. It is not a claim of optimality for
unrestricted non-guillotine packing or an unresolved restricted integer master.

## All-sampled-tree comparison

Run the species comparison after the Grasshopper sizing and selected-stock
validation definitions are available:

```powershell
python -m workflow.tree_capacity_comparison
```

It evaluates the taper-model species marked `Y` in
`CSV/Tree Species Groupings.csv`, using their corresponding NDS material
records, writes per-species workflow outputs to
`outputs/tree_capacity_comparison/`, and saves the grouped bar plot to
`outputs/visualizations/tree_topology_capacity.svg`. A topology whose
selected-section equivalence audit fails is plotted as zero. Use `--species`
and `--topologies` for a smaller trial run, and `--reuse-existing` to rebuild
the aggregate chart without recomputing completed species.

For a distribution rather than one sampled tree per species, run:

```powershell
python -m workflow.tree_capacity_distribution --samples 25
```

This creates independent taper-tree realizations per species and saves
`outputs/visualizations/tree_topology_capacity_violin.svg`. Initial
displacement-controlled section sizing is reused once per NDS-included species; inventory,
cutting capacity, and selected-section equivalence audit are still rerun for
every sample. The audit verifies that each selected lumber board meets or exceeds the
optimized Karamba section from the initial sizing run; use
`--verify-selected-stock` with `main.py` for an optional second Karamba audit.
Failed selected-stock checks are included as a zero in each violin
distribution. Start with a small subset, for example
`--species "Red maple" --samples 5`, before launching the full study.
