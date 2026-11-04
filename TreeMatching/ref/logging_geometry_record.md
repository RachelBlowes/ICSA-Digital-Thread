# Plain-sawn board lengths and widths: coding-agent handoff

This records the geometry and calculation process implemented in
[logging_geometry.py](logging_geometry.py). Use its functions for calculations;
this document explains their assumptions, derivation, outputs, and verification.
The reference behavior is captured in [test_catalogues.py](test_catalogues.py).

The result is **one constant-width, constant-thickness rectangular board per
parallel saw band**, with an individual length. For a cylinder, each board runs
the full log length. For a tapered log, each board starts at the large end and
its width and length are chosen together to maximize that board's volume.

## 1. Define the shape, units, and objective

Model a straight stem with circular, concentric cross-sections. The saw planes
are parallel to the stem axis, and one board is centered on the pith. Each board
is centered horizontally within its saw band. This specifies the cut alignment;
the code does not optimize the alignment, log lengths, or residual-piece packing.

| Symbol | Meaning | Unit | Metric unit |
| --- | --- | --- | --- |
| `H` | Total modeled stem height/length | ft | m |
| `z` | Axial position measured from the stem base | ft | m |
| `D_base`, `D_tip` | Stem diameters at `z = 0` and `z = H` | in | mm |
| `B` | Length of one log after crosscutting | ft | m |
| `s` | Axial distance from that log's large end | ft | m |
| `R`, `r_tip` | Large- and small-end radii of that log | in | mm |
| `k` | Radial taper, `(R - r_tip) / B` | in/ft | mm/m |
| `t` | Board thickness, default `1.5` | in | mm |
| `q` | Longitudinal saw kerf, default `0` | in | mm |
| `c` | Board-band center offset from the pith | in | mm |
| `a` | Farthest band edge from the pith | in | mm |
| `L`, `w` | Selected rectangular board length and width | ft, in | m, mm |

The axial coordinate is in feet; both transverse coordinates are in inches.
The circle equation uses transverse coordinates only. Convert `L` to inches
when calculating volume: `volume_in3 = 12 * L * w * t`.

The common diameter model is:

```text
D(z) = D_base - (D_base - D_tip) * z / H
```

| Shape | Diameter inputs | Current API support |
|---|---|---|
| Cylinder | `D_base = D_tip > 0` | Supported; zero taper |
| Truncated cone / conical frustum | `D_base > D_tip > 0` | Supported; current tapered-tree study |
| Complete cone ending at a point | `D_base > 0`, `D_tip = 0` | Formulas apply, but current functions reject a zero tip diameter |

The existing example called a tapered/cone tree is a **truncated cone**, with
36 in base diameter and 24 in tip diameter over 64 ft. These are chosen geometric
inputs, not a measured species taper. Do not silently replace a complete cone's
zero tip with a small positive value. Supporting that case in the runtime API
would require an explicit validation change and tests, including the final log
near the apex. A positive-width, positive-thickness rectangle cannot reach the
apex itself.

## 2. Crosscut the stem into logs

Call `segment_stem(height_ft=H, log_length_ft=16)`. Starting at `z = 0`, retain
every full log and any positive final remainder. The existing numerical rule
retains a remainder only when it exceeds `1e-9` ft. Crosscut kerf is zero.

For each segment `[z_start, z_end]`:

```text
B = z_end - z_start
large_diameter = D(z_start)
small_diameter = D(z_end)
R = large_diameter / 2
r_tip = small_diameter / 2
k = (R - r_tip) / B
r(s) = R - k*s,     0 <= s <= B
```

Use each segment's actual length and diameters. For example, a 60 ft stem gives
`[16, 16, 16, 12]` ft logs. The final 12 ft log remains usable stock. Global `z`
and local `s` are different coordinates; the board formula uses local `s`.

## 3. Place the parallel saw bands

Call `through_saw(large_diameter, thickness_in=t, kerf_in=q)` to establish the
bands at the log's large end. The pitch is `p = t + q`. For integer index `i`:

```text
c_i = i*p
y_lower = c_i - t/2
y_upper = c_i + t/2
a_i = max(abs(y_lower), abs(y_upper)) = abs(c_i) + t/2
```

The candidate index range is `-n, ..., 0, ..., n`, where:

```text
n = max(0, floor((R - t/2) / (t + q)))
```

Keep a band only if `a_i < R`; the implementation skips
`a_i >= R - 1e-10` in. A band touching the circular tangent has zero rectangular
width at one face and is not a board. A log too small to contain even the central
band returns an empty board list. Kept bands receive one-based IDs in order from
negative to positive `y`.

Kerf is the gap **between** the retained bands. It changes their positions and
can change their count. Do not subtract kerf again from the computed width or
thickness. With `t = 1.5` in and `q = 0`, a 24 in diameter gives 15 bands and a
36 in diameter gives 23. With `q = 0.125` in, those counts become 13 and 21.

## 4. Derive the available width through the entire thickness

At local station `s`, the cross-section satisfies:

```text
x^2 + y^2 <= r(s)^2
```

For a rectangular board of width `w`, its corners have `x = +/- w/2` and
`y = y_lower` or `y_upper`. The corner farthest from the axis controls the fit:

```text
(w/2)^2 + a^2 <= r(s)^2
w_available(s) = 2 * sqrt(r(s)^2 - a^2),     r(s) >= a
```

This is the minimum chord across the full thickness. Using the band-center
chord `2 * sqrt(r(s)^2 - c^2)` overestimates the rectangular width. Curved wane
outside the rectangle is excluded.

The available width decreases along a tapered log. Therefore a constant-width
rectangle extending from `s = 0` to `s = L` is limited by its **far end**:

```text
w(L) = 2 * sqrt((R - k*L)^2 - a^2)
```

Checking the far-end corners suffices for this monotone taper: all earlier
cross-sections have equal or larger radii. This reasoning does not extend
unchanged to a bent stem or a non-monotone radius profile.

## 5. Select the individual board length

### Cylinder: `k = 0`

The width is independent of axial position, so increasing length always
increases volume:

```text
L = B
w = 2 * sqrt(R^2 - a^2)
V = 12 * t * L * w
```

Each band has its own width, and every retained board uses that log's full
length, including a short final log.

### Tapered log: `k > 0`

First distinguish the band's geometric reach from the selected rectangle:

```text
full_thickness_reach = min(B, (R - a) / k)
```

If the radius reaches `a` within the log, the available width at that endpoint
is zero. Geometric reach alone is therefore not a useful rectangular length.
Even a band that can reach the small end with positive width may yield more
volume when cut slightly shorter and wider.

For fixed thickness, maximize `L*w(L)` over the feasible length interval:

```text
V(L) = 24 * t * L * sqrt((R - k*L)^2 - a^2)
```

Let `r = R - k*L`. Dropping the positive constant `24*t`, differentiation gives:

```text
d/dL [L * sqrt(r^2 - a^2)]
    = sqrt(r^2 - a^2) - k*L*r / sqrt(r^2 - a^2)
```

Setting the derivative to zero and substituting `k*L = R - r`:

```text
r^2 - a^2 - (R - r)*r = 0
2*r^2 - R*r - a^2 = 0
r_star = (R + sqrt(R^2 + 8*a^2)) / 4
L_star = (R - r_star) / k
```

For a retained band, `a < R`, and the positive root lies between `a` and `R`.
It is the unique interior maximum before the band tapers to zero width. The
other root is outside the positive-radius domain. Limit the optimum to the log:

```text
L = min(B, L_star)
w = 2 * sqrt((R - k*L)^2 - a^2)
V = 12 * t * L * w
```

Handle `k = 0` before dividing. The implementation clamps the square-root
radicand to at least zero when evaluating `board_width_at`, to absorb roundoff
at the reach boundary. That is not permission to keep a physically invalid band.

This objective optimizes one rectangle per fixed band. It does not optimize
the value of boards, matching to a frame, a prescribed stock-length schedule,
or the number of additional pieces recoverable from the trimming residuals.

## 6. Function interface and runnable use

These functions already exist in [logging_geometry.py](logging_geometry.py):

| Function signature | Responsibility |
|---|---|
| `segment_stem(height_ft, log_length_ft=16)` | Return log positions and lengths, retaining the short final log |
| `through_saw(diameter_in, thickness_in=1.5, kerf_in=0)` | Place bands and compute their large-end rectangular widths; no axial length selection |
| `tapered_log_boards(base_diameter_in, tip_diameter_in, length_ft=16, thickness_in=1.5, kerf_in=0)` | Select each band's rectangular width and length for one log; equal diameters give a cylinder |
| `board_width_at(board, distance_ft)` | Evaluate available width at a local axial station within the band's full-thickness reach |
| `tapered_stem(height_ft=64, base_diameter_in=36, tip_diameter_in=24, log_length_ft=16, thickness_in=1.5, kerf_in=0)` | Segment a whole stem, calculate every board, and group equal sizes |

Run this example from the project directory. The wrapper is a copyable function
for returning individual board records; the geometry stays in the existing
module rather than being reimplemented in the wrapper.

```python
from logging_geometry import tapered_log_boards, tapered_stem


def plain_sawn_board_inventory(
    height_ft,
    base_diameter_in,
    tip_diameter_in,
    log_length_ft=16,
    thickness_in=1.5,
    kerf_in=0,
):
    """Return one record per physical board from a cylinder or conical frustum.

    Lengths are ft; diameters, widths, thicknesses, and kerf are in.
    Equal end diameters select a cylinder. Both diameters must be positive.
    Each record includes log_id, id, width_in, length_ft, and volume_in3,
    plus band placement and taper data needed to reproduce its calculation.
    """
    return tapered_stem(
        height_ft=height_ft,
        base_diameter_in=base_diameter_in,
        tip_diameter_in=tip_diameter_in,
        log_length_ft=log_length_ft,
        thickness_in=thickness_in,
        kerf_in=kerf_in,
    )["boards"]


# Cylinder: three 16 ft logs plus one 12 ft log, 15 boards per log.
cylinder_boards = plain_sawn_board_inventory(60, 24, 24)
assert len(cylinder_boards) == 60
assert sorted({b["length_ft"] for b in cylinder_boards}) == [12, 16]

# Truncated cone: four 16 ft logs, with dimensions chosen per board.
cone_boards = plain_sawn_board_inventory(64, 36, 24)
assert len(cone_boards) == 80
assert sum(b["full_log_length"] for b in cone_boards) == 64

# One log can be calculated directly, without a whole-stem inventory.
one_log = tapered_log_boards(36, 33, length_ft=16)
assert len(one_log["boards"]) == 23

for board in cone_boards:
    print(
        f"log={board['log_id']} board={board['id']} "
        f"width={board['width_in']:.6f} in "
        f"length={board['length_ft']:.6f} ft "
        f"thickness={board['thickness_in']:.3f} in"
    )
```

### Output meanings that must be preserved

| Field | Meaning | Added metric export field |
| --- | --- | --- |
| `log_id`, `id` | Log ID and board ID within that log; use the pair to identify a physical piece | — (unchanged) |
| `lower_y_in`, `upper_y_in`, `center_y_in` | Band placement in that log's transverse coordinate system | `lower_y_mm`, `upper_y_mm`, `center_y_mm` |
| `base_radius_in`, `radius_taper_in_per_ft` | Inputs sufficient to reconstruct local radius `r(s)` | `base_radius_mm`, `radius_taper_mm_per_m` |
| `base_width_in` | Available rectangular width at `s = 0`, before longitudinal trimming | `base_width_mm` |
| `width_in`, `length_ft`, `thickness_in` | Final constant rectangular dimensions | `width_mm`, `length_m`, `thickness_mm` |
| `full_thickness_reach_ft` | Geometric envelope reach, capped by log length; can exceed selected length | `full_thickness_reach_m` |
| `full_log_length` | Whether selected length equals the actual log length within `1e-9` ft, including a short log | — (unchanged) |
| `volume_in3` | Final retained rectangle volume, including the feet-to-inches factor of 12 | `volume_m3` |
| `status` | `retained_stock`; these boards are usable stock | — (unchanged) |
| `type_id` | Size-group label added by `tapered_stem` | — (unchanged) |

`tapered_stem` also returns `logs` and `board_types`. A size group uses the key
`(width_in, length_ft, thickness_in)`, with each value rounded to nine decimal
places, and records `quantity` and contributing `log_ids`. This is decimal-key
grouping, not a general geometric tolerance test. Physical-piece counts come
from `boards`, not the number of groups. Placement fields copied into a group
describe its first representative board; use `boards` for each piece's location.

`board_width_at(board, s)` describes the untrimmed width envelope. In a tapered
band it can exceed `board['width_in']` before the selected end, and it may be
queried beyond the selected length up to `full_thickness_reach_ft`. It does not
change the selected board's constant dimensions.

## 7. Worked values and expected inventory

For a 24 in diameter cylindrical log, `R = 12` in. The centered 1.5 in board has
edges at `+/- 0.75` in, so `a = 0.75` in:

```text
w = 2 * sqrt(12^2 - 0.75^2) = 23.953079134 in
L = 16 ft
V = 12 * 1.5 * 16 * 23.953079134 = 6898.486790594 in^3
```

For the first log of the 64 ft tapered example, the diameters are 36 and 33 in:

```text
R = 18 in
r_tip = 16.5 in
B = 16 ft
k = (18 - 16.5) / 16 = 0.09375 in/ft
```

Representative bands give the following results, rounded for display:

| Band center `c` (in) | Outer edge `a` (in) | Reach (ft) | Selected length (ft) | Selected width (in) |
|---|---|---|---|---|
| 0 | 0.75 | 16 | 16 | 32.965891 |
| +15 or -15 | 15.75 | 16 | 15.875061 | 9.914468 |
| +16.5 or -16.5 | 17.25 | 8 | 5.320513 | 5.909168 |

For the outer band, for example:

```text
r_star = (18 + sqrt(18^2 + 8*17.25^2)) / 4
L = (18 - r_star) / 0.09375 = 5.320513413 ft
w = 2 * sqrt((18 - 0.09375*L)^2 - 17.25^2) = 5.909168066 in
```

The `c = +/-15` bands illustrate why a board that fits the full log can still
be slightly shorter under the maximum-volume objective. Symmetric bands have
identical dimensions but are separate physical boards.

With default thickness and zero kerf, the complete tapered inventory is:

| Log | Global interval (ft) | Diameters, large to small (in) | Boards | Boards using the full 16 ft |
|---|---|---|---|---|
| 1 | 0–16 | 36 → 33 | 23 | 19 |
| 2 | 16–32 | 33 → 30 | 21 | 17 |
| 3 | 32–48 | 30 → 27 | 19 | 15 |
| 4 | 48–64 | 27 → 24 | 17 | 13 |
| Total | 0–64 | | 80 | 64 |

These 80 pieces form 39 unique size groups. Keep unrounded dimensions for
calculations; display rounding must not alter the inventory.

## 8. Verification and boundaries for future changes

Run the existing geometry tests from the project directory:

```sh
python -m unittest -v test_catalogues.LoggingTests test_catalogues.TaperedLoggingTests
```

They cover retained short logs, symmetric band widths, kerf spacing, area
accounting, rectangle corner containment, the cylinder limit, expected tapered
inventory counts, and the analytic volume optimum against an independent
sampled length search.

When changing or porting the calculation, preserve these properties:

1. Every retained board has positive width, length, and thickness; its length
   is at most its log length and full-thickness reach.
2. Both far-end faces fit: `(w/2)^2 + y_face^2 <= (R - k*L)^2`, allowing small
   floating-point error. Earlier sections must fit too.
3. Equal end diameters recover `through_saw` widths and full-log lengths.
4. Opposite band offsets produce equal sizes but remain separate pieces.
5. `volume_in3 = 12 * thickness_in * width_in * length_ft`, and grouped
   quantities sum to the number of physical boards.
6. Invalid, nonfinite, or nonpositive dimensions raise `ValueError`; kerf may
   be zero but cannot be negative. Small positive diameters can validly return
   no boards. The current API requires `base_diameter_in >= tip_diameter_in > 0`.

If the objective changes to **required length**, evaluate `w(L_required)` only
when that length lies within the log and gives positive full-thickness width.
For a **required width** `w_required > 0`, define
`r_required = sqrt(a^2 + (w_required/2)^2)`. The band cannot supply that width
if `r_required > R`; for `k > 0`, its maximum length is
`min(B, (R - r_required)/k)`, provided this is positive. For a cylinder, the
required width either fits for the whole log or does not fit. These are different
objectives from the current maximum-volume calculation.

Current exclusions are bark allowance, defects, grain constraints, drying and
planing allowances, minimum saleable width/length, stock-size increments,
nonzero crosscut kerf, and multiple rectangles per band. Saw rotation and taper
following are also outside this fixed parallel-plane model. The area accounting
in `through_saw` describes one cross-section; multiplying a tapered log's
large-end areas by length does not give its actual volume balance. No frame
matching or structural capacity conclusion follows from these dimensions alone.

Suggested handoff instruction: "Read `PLAIN_SAWN_BOARD_CALCULATIONS.md`, reuse
`logging_geometry.py`, preserve the stated shape and maximum-volume objective,
and run the logging tests before changing the geometry."
