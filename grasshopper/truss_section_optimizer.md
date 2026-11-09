# Truss section optimizer — Grasshopper setup

This definition is the first Karamba pass. It sizes members before the
compatibility and cutting stages. It is deliberately separate from
`truss_evaluator.gh`, which remains the final analysis of stock selected by
the production MILP.

## Create the definition

1. In Rhino/Grasshopper, open `truss_evaluator.gh`.
2. Use **File → Save As** and save the duplicate as
   `grasshopper/truss_section_optimizer.gh`.
3. Leave the existing `payload_json` input, JSON-import Py3 component,
   geometry, supports, loads, materials, and element assembly in place.
4. Keep a copy of the pre-optimization analysis/result path so the exporter
   can still emit `member_demands`.

The `.gh` format is a binary Grasshopper document, so it must be created by
Grasshopper rather than by editing this repository as a text file.

## Optimizer branch

After assembling the Karamba model, add this branch:

```text
Assemble model
  → Optimize Cross Section
      (candidate cross-section family + MaxDisp constraint)
  → optimized Karamba model / optimized cross sections
  → Analyse
  → result-export Py3
  → Context Print named result_json
```

Configure it as follows.

- Use the Red maple elastic material provided by the existing JSON import.
- Build an ordered family of filled rectangular candidate cross sections.
  Karamba selects the first sufficient section from its family; it does not
  create arbitrary continuous rectangles.
- Hold the out-of-plane breadth at the milling thickness, currently 3.81 cm.
- Use candidate in-plane depths at the intended manufacturing increment (for
  example 3.81 cm, 3.91 cm, 4.01 cm, ...), ordered from shallowest to deepest.
  Include no depth larger than the usable inventory width unless an intentional
  "no compatible stock" result is desired.
- Give every candidate the same Karamba cross-section *family* name and a
  unique section ID. Assign that family to every member that may be optimized
  independently.

### Family matching is required

`Optimize Cross Section` changes an element only by selecting from the family
of the cross section already assigned to that element. Set up the branch this
way:

```text
one starter rectangle (for example 38.1 x 38.1 mm)
    Family = TREE_RECT_38_1
    Elem|Id = &.*     # all imported beam/truss IDs
        └── Assemble Model → OptiCroSec Model

all ordered candidate rectangles
    Family = TREE_RECT_38_1
    Names = TREE_038_038, TREE_038_039, ...
        └── OptiCroSec CroSecs
```

Only the starter section should be assigned through `Assemble Model`; feeding
every candidate to `Assemble` makes the last matching section overwrite the
others. Feed the full, flattened candidate list exclusively to the
`CroSecs` input of `Optimize Cross Section`.

`Family`, `Name`, and `Elem|Id` are different properties. If the optimizer
reports that no elements are selected, use `Disassemble Model` followed by
`Disassemble Cross Section` to inspect the *Family* of an assembled member.
It must exactly equal the Family value on every candidate, including case.
- Minimize cross-sectional area/volume.
- Set the Optimize Cross Section component's `MaxDisp` input to a global-Z
  vector whose magnitude is `span_m / 180`. A vector limit controls only the
  displacement component in that direction. Use virtual load cases only when
  a specific node/direction, rather than the model-wide vertical limit, must
  govern.
- For this preliminary timber study, do not treat Karamba's Eurocode-style
  utilization result as a Wood Handbook design check. Use the optimizer for
  stiffness/deflection and retain the workflow's Wood Handbook
  strength/buckling screen.
- Maintain the JSON member IDs through the optimization branch. The exporter
  must be able to associate every optimized section with an original member.

Do not use the optimized section output in the final selected-stock branch.
The final evaluator must analyse the sections assigned by the MILP unchanged.

## Result JSON contract

The Context Print component must have the name `result_json`, as it does in
the existing evaluator. Its JSON payload must retain the existing fields used
by Python and add the following sizing fields:

```json
{
  "analysis_type": "cross_section_sizing",
  "optimizer": {
    "status": "success",
    "objective": "minimum cross-sectional area subject to L/180",
    "deflection_direction": "global_z",
    "deflection_limit_m": 0.0333333333,
    "governing_vertical_displacement_m": 0.031
  },
  "optimized_sections": [
    {
      "member_id": "TC0",
      "width_cm": 3.81,
      "depth_cm": 6.3
    }
  ],
  "member_demands": [],
  "max_displacement_cm": 3.1
}
```

Requirements:

- `member_demands` uses the same schema as the current evaluator: member ID,
  axial force, bending-moment samples, and shear-force samples.
- `optimized_sections` has exactly one item for every input member ID.
- `width_cm` is the out-of-plane breadth and `depth_cm` is the in-plane depth;
  this matches the current `stock_items` contract.
- Export the unrounded optimized depth. Python will round it upward to the
  selected machining increment before generating cutting demands.
- `governing_vertical_displacement_m` is the absolute global-Z displacement,
  not resultant nodal displacement.

## First manual test

Use one Howe model before connecting this definition to `main.py`:

1. Supply its existing model JSON to `payload_json`.
2. Verify all members appear in `optimized_sections`.
3. Verify `width_cm` remains 3.81 for every member.
4. Verify the reported vertical displacement is at or below `span / 180`.
5. Confirm the result exports through `result_json` without Grasshopper
   warnings.

Python can then call the definition with:

```python
from workflow.karamba_evaluator import evaluate_section_optimizer

result = evaluate_section_optimizer(model)
```

The next implementation step is to add the optimized depths to the
compatibility report and use them as the minimum cutting depths.
