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
demand cases, then consolidates cases that require identical physical cutting
blanks. Interchangeable inventory boards share one guillotine-pattern pool.
One HiGHS MILP maximizes the number of complete trusses, and a second MILP
minimizes opened-board area at that count. Every topology in the selected
catalogue is evaluated independently; a time-limited result is labelled as a
feasible lower bound rather than a proven maximum.
