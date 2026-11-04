# TreeFrameMatching

Explore how many roof frames can be made from the boards sawn from a tree. The workflow connects **roof geometry → bending-sized members → finite-stock cutting layouts**, with American beech as the example material.

All current structural analyses use **pin connections at every member endpoint**. Each between-joint segment is a separate stock piece. Uniform sizing assigns one depth per piece; shaped sizing varies depth along its length. Unstable frames are reported without sizing results.

## Entry points

Run from the repository root. Install dependencies once:

```sh
python -m pip install -r requirements.txt
```

**Generate geometry and logging illustrations** (no structural analysis):

```sh
python generate_catalogues.py --output-dir outputs/catalogues
```

This writes the roof catalogue, cylindrical and tapered logging images, and logging data into the specified directory. The default roof geometry is 32 ft span × 8 ft rise; use `--span-ft` and `--peak-height-ft` to change it.

**Size the 20 ft pin-connected frames used by cutting stock:**

```sh
python generate_roof_analysis.py --span-ft 20 --peak-height-ft 5 \
  --sizing uniform --output-dir outputs/roof_20ft_pinned_uniform
```

**Compare shaped boards** in a separate output folder:

```sh
python generate_roof_analysis.py --span-ft 20 --peak-height-ft 5 \
  --sizing shaped --output-dir outputs/roof_20ft_pinned_shaped
```

The analysis CLI defaults to pinned joints, 20 psf dead + 20 psf imposed roof load, and 2 ft tributary width. At 20 ft span it also defaults to 800 lbf total ceiling load; override with `--bottom-total-lbf`. Use `--help` for material, section, load, and sampling options.

**Optimize cuts for a selected frame:**

```sh
python cuttingstock.py --frame R01 --version guillotine
python cuttingstock.py --frame R02 --version guillotine
```

These read `outputs/roof_20ft_pinned_uniform/roof_frame_boards.csv` and its companion analysis JSON. Frame choices are `R01` and `R02`; version choices are `guillotine`, `non_guillotine`, and `both`. Running without arguments selects `R01` and both versions. Results go to `outputs/cuttingstock/<frame>-20ftAB/<version>/`.

The packing example uses a 24 in diameter cylindrical stem, 60 ft long, split into three 16 ft logs and one 12 ft log. Boards are 1.5 in thick, with zero kerf/trim and no piece rotation. Each frame count is solved for minimum waste in opened boards and minimum boards used. Check solver status and `pattern_pool_complete` before interpreting a result as optimal.

## Repository map

```text
TreeFrameMatching/
├── README.md
├── requirements.txt
├── americanbeech.json
├── roof_frames.py
├── roof_analysis.py
├── logging_geometry.py
├── generate_catalogues.py
├── generate_roof_analysis.py
├── cuttingstock.py
├── metric_units.py
├── ref/
│   ├── NH_tree_catalogue.md
│   ├── PLAIN_SAWN_BOARD_CALCULATIONS.md
│   ├── plan_cuttingstock.md
│   ├── frame_catalogue/         # source roof diagrams
│   └── log_cut_catalogue/       # source sawing diagrams
└── outputs/
    ├── frame_catalogue/
    ├── logging/
    ├── roof_20ft_pinned_uniform/
    └── cuttingstock/
        ├── draw_solve_loops.py
        ├── solve_loops.png
        ├── R01-20ftAB/guillotine/
        └── R02-20ftAB/guillotine/
```

The tree above shows the current saved outputs. Commands can create additional folders; `generate_catalogues.py` writes directly into its `--output-dir`, rather than automatically splitting files into the saved `frame_catalogue/` and `logging/` folders.

| File | Purpose |
| --- | --- |
| [roof_frames.py](roof_frames.py) | Parametric roof topologies, intersection splitting, and catalogue specimen IDs. Geometry retains original board IDs until explicitly split into pin-ended pieces. |
| [roof_analysis.py](roof_analysis.py) | Pin-connected elastic analysis, gravity loads, mechanism detection, and uniform/shaped bending sizing. Main APIs: `pin_connected_members`, `analyze_frame`, `size_uniform_frame_boards`, `analyze_shaped_frame`, `size_shaped_frame_boards`. |
| [logging_geometry.py](logging_geometry.py) | Stem segmentation and parallel through-sawing of cylindrical or tapered logs; computes rectangular board dimensions and yields. |
| [generate_catalogues.py](generate_catalogues.py) | CLI and plotting functions for roof geometry and logging catalogues. |
| [generate_roof_analysis.py](generate_roof_analysis.py) | CLI for analysis/sizing across the roof catalogue; exports figures, detailed JSON, board schedules, and stability status. |
| [cuttingstock.py](cuttingstock.py) | Enumerates cutting patterns and uses SciPy MILP to allocate finite stock; validates layouts and renders objective comparisons. |
| [metric_units.py](metric_units.py) | SI conversion helpers used by exporters. `python metric_units.py` updates existing data with metric fields and redraws saved catalogues in place. Solver inputs remain imperial. |
| [americanbeech.json](americanbeech.json) | Example species dimensions, wood properties, source references, and metric equivalents for logging illustrations. Structural material assumptions are defined separately in `roof_analysis.py`. |
| [requirements.txt](requirements.txt) | NumPy, Matplotlib, and SciPy dependencies. |
| [.gitignore](.gitignore) | Excludes Python/Matplotlib caches and the `test` path. |
| [README.md](README.md) | Repository overview and runnable entry points. |
| [ref/NH_tree_catalogue.md](ref/NH_tree_catalogue.md) | Referenced tree dimensions, clear-wood properties, and New Hampshire abundance data. |
| [ref/PLAIN_SAWN_BOARD_CALCULATIONS.md](ref/PLAIN_SAWN_BOARD_CALCULATIONS.md) | Sawing geometry, derivations, assumptions, and worked examples. |
| [ref/plan_cuttingstock.md](ref/plan_cuttingstock.md) | Cutting-stock formulation and optimization objectives. |
| [outputs/cuttingstock/draw_solve_loops.py](outputs/cuttingstock/draw_solve_loops.py) | Standalone renderer for `solve_loops.png`; contrasts the implemented pattern-enumeration workflow with on-demand column generation. Run with `python outputs/cuttingstock/draw_solve_loops.py`; it does not solve an optimization. |

## Reading the outputs

| Location / files | What they show |
| --- | --- |
| `outputs/frame_catalogue/roof_frame_catalogue.png` | Roof topology catalogue with specimen labels and geometry. |
| `outputs/logging/american_beech_logging.png` | Cylindrical stem segmentation, saw bands, and resulting boards. |
| `outputs/logging/american_beech_logging_tapered.png` | Tapered-stem geometry and the resulting variable board lengths/widths. |
| `outputs/logging/american_beech_logging.json` | Detailed logging inputs, board inventories, and yield calculations. |
| `outputs/logging/american_beech_boards.csv` | Tabular sawn-board inventory. |
| `outputs/roof_20ft_pinned_uniform/roof_frame_analysis.png` / `.pdf` | Combined image / paginated report of frame geometry, moments, sized boards, and stock-size histograms. |
| `roof_frame_analysis.json` in an analysis folder | Configuration, geometry, loads, displacements, reactions, member forces, and sizing results for each specimen. |
| `roof_frame_boards.csv` in an analysis folder | Required member lengths and section sizes for stable specimens; the uniform schedule feeds cutting stock. |
| `roof_frame_status.csv` in an analysis folder | Stable/unstable status, mechanism reasons, and physical member counts. |
| `roof_frame_comparison.csv` in a shaped analysis folder | Uniform versus shaped maximum depths and volumes; generated only with `--sizing shaped`. |
| `outputs/cuttingstock/<frame>-20ftAB/<version>/comparison.png` / `.pdf` | Stock and frame inputs, selected cutting layouts, and comparisons between the two objectives. |
| `solutions.json` in a cutting-stock result folder | Stock sizes, piece demand, layouts, solver results, and pattern-completeness information. |
| `summary.csv` in a cutting-stock result folder | Per-frame-count objective results, boards used, unused opened area, solver gaps, and runtime. |
| `outputs/cuttingstock/solve_loops.png` | Diagram explaining pattern enumeration and optimization loops. |

Geometry uses feet, sections use inches, and analysis uses lbf; exports add SI fields and metric presentation where supported. These are exploratory, bending-only comparisons: axial capacity, buckling, shear, joint design, and construction suitability are not verified.
