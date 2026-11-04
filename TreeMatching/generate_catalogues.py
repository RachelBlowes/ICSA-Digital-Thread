"""Regenerate the roof catalogue and logging diagram as PNG images."""

import argparse
import json
import os
from pathlib import Path
import textwrap

# Keep Matplotlib's cache in the workspace; this script also runs without a GUI.
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from logging_geometry import segment_stem, tapered_stem, through_saw
from roof_frames import catalogue_examples
from metric_units import metric_figure, write_logging_data


INK = "#253c40"
TEAL = "#247d83"
RUST = "#b76b3b"
MUTED = "#65777a"
PALE = "#e5eef0"


def save_figure(fig, base):
    metric_figure(fig)
    fig.savefig(base.with_suffix(".png"), dpi=190, facecolor="white")
    plt.close(fig)


def plot_roofs(examples, out):
    cols, rows = 4, (len(examples) + 3) // 4
    fig, axes = plt.subplots(rows, cols, figsize=(19, 2.65 * rows + 1.8))
    fig.subplots_adjust(left=0.035, right=0.975, bottom=0.045, top=0.93, hspace=0.72, wspace=0.23)
    p = examples[0]["frame"].parameters
    span, height = p["span_ft"], p["peak_height_ft"]
    fig.text(0.04, 0.975, "ROOF FRAME CATALOGUE", fontsize=25, color=INK, weight="bold", va="top")
    fig.text(0.04, 0.951,
             f"{len(examples)} distinct specimens  /  span = {span:g} ft  /  peak height = {height:g} ft  /  shared scale",
             fontsize=12, color=MUTED)
    for ax, entry in zip(axes.flat, examples):
        frame = entry["frame"]
        for m in frame.members:
            a, b = np.array(frame.nodes[m["start"]]), np.array(frame.nodes[m["end"]])
            color = TEAL if "chord" in m["role"] else INK
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color,
                    lw=2.0 if "chord" in m["role"] else 1.3, solid_capstyle="round")
        xy = np.array(frame.nodes)
        ax.scatter(xy[:, 0], xy[:, 1], s=9, c=INK, zorder=4, linewidths=0)
        ax.plot([0, span], [-0.075 * height] * 2, color="#b7c5c8", lw=0.65)
        ax.plot([0, 0, np.nan, span, span],
                [-0.05 * height, -0.1 * height, np.nan, -0.05 * height, -0.1 * height],
                color="#b7c5c8", lw=0.65)
        ax.set_xlim(-span * 0.03, span * 1.03)
        ax.set_ylim(-height * 0.18, height * 1.1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        ax.text(0, 1.43, f"{entry['id']}  {frame.function}()", transform=ax.transAxes,
                fontfamily="monospace", fontsize=10, weight="bold", color=INK, va="top")
        extras = {k: v for k, v in frame.parameters.items() if k not in ("span_ft", "peak_height_ft")}
        params = ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in extras.items())
        ax.text(0, 1.23, textwrap.fill(params or "span_ft, peak_height_ft only", width=43),
                transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top", linespacing=1.3)
        sources = ["S" + (Path(key).stem.replace("image", "") or "1") for key in entry["source_labels"]]
        ax.text(0, -0.08, " + ".join(sources), transform=ax.transAxes, fontsize=8, color=MUTED)
    for ax in list(axes.flat)[len(examples):]:
        ax.set_axis_off()
    fig.text(0.04, 0.025,
             "Teal: chords   •   dark: webs / joints   |   S1–S4: supplied frame images   |   dimensions are envelope extents in metres [feet]",
             fontsize=10, color=MUTED)
    fig.text(0.04, 0.012,
             "Schematic geometry; source-label mappings are in roof_frames.py. Joints do not imply stock splices. Hip is a 2D elevation.",
             fontsize=9, color=MUTED)
    save_figure(fig, out / "roof_frame_catalogue")


def _draw_stem(ax, height, diameter, color):
    """Exploded wireframe cylinder in true feet; x/y scale exaggerated for legibility."""
    radius = diameter / 24
    logs = segment_stem(height)
    theta = np.linspace(0, 2 * np.pi, 100)
    gap = 1.5  # display-only explosion, not removed material
    for i, log in enumerate(logs):
        lo, hi = log["start_ft"] + i * gap, log["end_ft"] + i * gap
        line_color = color if log["full_length"] else RUST
        for z in (lo, hi):
            ax.plot(radius * np.cos(theta), radius * np.sin(theta), np.full_like(theta, z),
                    color=line_color, lw=1.0)
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            x, y = radius * np.cos(angle), radius * np.sin(angle)
            ax.plot([x, x], [y, y], [lo, hi], color=line_color, lw=0.65, alpha=0.65)
        ax.text(radius * 1.6, 0, (lo + hi) / 2, f"{log['length_ft']:g} ft",
                fontsize=10, color=line_color, va="center")
    top = height + (len(logs) - 1) * gap
    # Dimension annotation refers to actual length, excluding display gaps.
    ax.plot([-2.0 * radius] * 2, [0, 0], [0, top], color=MUTED, lw=0.7)
    ax.text(-2.3 * radius, 0, top / 2, f"{height:g} ft", fontsize=12, color=INK, ha="right")
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-2.2, 2.2)
    ax.set_zlim(0, 88)
    ax.set_box_aspect((1.5, 1, 7.5))
    ax.view_init(elev=13, azim=-65)
    ax.set_proj_type("ortho")
    ax.set_axis_off()


def _draw_section(ax, result, color, *, title=None, footer=None, tip_diameter_in=None):
    r = result["diameter_in"] / 2
    ax.add_patch(Circle((0, 0), r, facecolor="#f3ece1", edgecolor=INK, lw=1.2))
    for fraction in (0.25, 0.5, 0.75):
        ax.add_patch(Circle((0, 0), r * fraction, fill=False, edgecolor="#d5c9b7", lw=0.6))
    for board in result["boards"]:
        w, lo, hi = board["width_in"], board["lower_y_in"], board["upper_y_in"]
        ax.add_patch(Rectangle((-w / 2, lo), w, hi - lo, facecolor=color,
                               alpha=0.18, edgecolor="none"))
        # Saw lines traverse the round log; short end lines show rectangular edging.
        for y in (lo, hi):
            chord = np.sqrt(max(0, r * r - y * y))
            ax.plot([-chord, chord], [y, y], color=color, lw=0.7)
        ax.plot([-w / 2, -w / 2, np.nan, w / 2, w / 2], [lo, hi, np.nan, lo, hi],
                color=color, lw=0.8)
    center = result["boards"][len(result["boards"]) // 2] if result["boards"] else None
    if center:
        # Highlight one full-thickness width to define what is counted below.
        width = center["width_in"]
        ax.annotate("", (width / 2, 0), (-width / 2, 0),
                    arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1})
    for lo, hi in result["saw_slots_in"]:
        ys = np.linspace(lo, hi, 15)
        xs = np.sqrt(np.maximum(0, r * r - ys * ys))
        ax.fill_betweenx(ys, -xs, xs, color="white")
    if tip_diameter_in is not None:
        ax.add_patch(Circle((0, 0), tip_diameter_in / 2, fill=False,
                            edgecolor=INK, linestyle=(0, (4, 3)), lw=1.2, zorder=6))
    ax.set_xlim(-20, 20)
    ax.set_ylim(-21, 21)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title or f"Ø {result['diameter_in']:g} in  ·  {len(result['boards'])} boards",
                 fontsize=13, color=color, pad=3, weight="bold")
    ax.text(0, -20.5, footer or f"rectangular area: {100 * result['rectangular_area_fraction']:.1f}% of circle",
            ha="center", fontsize=9, color=MUTED)


def plot_logging(tree, saws, out):
    height = tree["height_ranges"][0]
    diameter = tree["diameter_ranges"][0]
    fig = plt.figure(figsize=(18, 11.5))
    fig.text(0.045, 0.955, "AMERICAN BEECH  /  STEM TO BOARDS", fontsize=24, weight="bold", color=INK)
    fig.text(0.045, 0.92,
             "Cylindrical stem study  ·  16 ft maximum logs  ·  1.5 in through-sawn boards  ·  source: NH_tree_catalogue.md, Final table",
             fontsize=11, color=MUTED)
    fig.text(0.045, 0.87, "01   LOG THE STEM", fontsize=14, weight="bold", color=INK)
    fig.text(0.49, 0.87, "02   SAW A LOG CROSS-SECTION", fontsize=14, weight="bold", color=INK)
    fig.add_artist(plt.Line2D([0.46, 0.46], [0.16, 0.88], transform=fig.transFigure, color=PALE, lw=1.5))
    for x, h, d, label, color in [(0.035, height["min"], diameter["min"], "LOW HEIGHT", TEAL),
                                 (0.235, height["max"], diameter["max"], "HIGH HEIGHT", RUST)]:
        ax = fig.add_axes([x, 0.245, 0.22, 0.59], projection="3d")
        _draw_stem(ax, h, d, color)
        fig.text(x + 0.11, 0.817, f"{label}  /  {h:g} ft", ha="center", color=INK, fontsize=12, weight="bold")
        lengths = segment_stem(h)
        full_count = sum(s["full_length"] for s in lengths)
        short = [s["length_ft"] for s in lengths if not s["full_length"]]
        summary = f"{full_count} × 16 ft" + (f" + {short[0]:g} ft retained" if short else " logs")
        fig.text(x + 0.11, 0.23, summary, ha="center", fontsize=11, color=color)
        fig.text(x + 0.11, 0.205, f"illustrated at Ø {d:g} in", ha="center", fontsize=9, color=MUTED)
    for x, result, color in [(0.49, saws[0], TEAL), (0.745, saws[1], RUST)]:
        ax = fig.add_axes([x, 0.53, 0.235, 0.285])
        _draw_section(ax, result, color)
    fig.text(0.49, 0.505, "Parallel cuts at 1.5 in thickness; short vertical edges show rectangular board limits.",
             fontsize=10, color=MUTED)
    bins = np.arange(0, max(s["diameter_in"] for s in saws) + 2.01, 2)
    widths = [[b["width_in"] for b in s["boards"]] for s in saws]
    max_count = max(np.histogram(values, bins=bins)[0].max() for values in widths)
    for x, result, values, color in zip((0.51, 0.765), saws, widths, (TEAL, RUST)):
        ax = fig.add_axes([x, 0.22, 0.2, 0.235])
        ax.hist(values, bins=bins, color=color, edgecolor="white", linewidth=0.6, rwidth=0.86)
        ax.set_title(f"Ø {result['diameter_in']:g} in  ·  board widths", fontsize=11, color=color, pad=10)
        ax.set_xlabel("Rectangular width (in)  /  2 in bins", fontsize=9, color=INK)
        ax.set_ylabel("Number of boards", fontsize=9, color=INK)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(0, bins[-1])
        ax.set_ylim(0, max_count + 1)
        ax.set_xticks(np.arange(0, bins[-1] + 0.1, 6))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=PALE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#a4b6b9")
        ax.tick_params(colors=MUTED, labelsize=9)
    fig.text(0.045, 0.145,
             "READING THE STUDY", fontsize=10, color=INK, weight="bold")
    assumptions = [
        "Height: 60–80 ft (Silvics); diameter: 24–36 in (New England). Pairing the two low/high endpoints is illustrative; correlation is unknown.",
        "Diagram-only gaps separate logs; trunk width is exaggerated. Total tree height is used as ideal stem length, not measured merchantable length.",
        f"Constant circular diameter, no bark allowance or taper; longitudinal kerf = {saws[0]['kerf_in']:g} in, crosscut kerf = 0. One board is centred on the pith.",
        "Whole boards and the 12 ft short log are retained stock. Histograms count full-thickness rectangular widths; curved edges and outer slabs are excluded.",
    ]
    for i, line in enumerate(assumptions):
        fig.text(0.045, 0.12 - i * 0.022, line, fontsize=9.5, color=MUTED)
    save_figure(fig, out / "american_beech_logging")


def _draw_tapered_stem(ax, height, color):
    """Project the 3D frusta into a tall diagram, avoiding a square 3D viewport."""
    theta = np.linspace(0, 2 * np.pi, 100)
    segments = segment_stem(height)
    for index, log in enumerate(segments):
        lo, hi = log["start_ft"] + 1.5 * index, log["end_ft"] + 1.5 * index
        rlo = (36 - 12 * log["start_ft"] / height) / 24
        rhi = (36 - 12 * log["end_ft"] / height) / 24
        for radius, z in ((rlo, lo), (rhi, hi)):
            x, y = radius * np.cos(theta), radius * np.sin(theta)
            ax.plot(x + 0.45 * y, z + 0.3 * y, color=color, lw=1)
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            x = np.array([rlo, rhi]) * np.cos(angle)
            y = np.array([rlo, rhi]) * np.sin(angle)
            ax.plot(x + 0.45 * y, np.array([lo, hi]) + 0.3 * y,
                    color=color, lw=0.65, alpha=0.75)
        ax.text(rlo * 1.8, (lo + hi) / 2, f"{log['length_ft']:g} ft",
                color=color, fontsize=9, va="center")
    ax.set_xlim(-2.5, 5)
    ax.set_ylim(-1, 88)
    ax.set_axis_off()


def _draw_rectangular_board(ax, board, color):
    # Common coordinates in feet. Only thickness is exaggerated (4x) for visibility.
    def wire(x, y, z):
        # Orthographic 3D projection; these two projection basis vectors are orthonormal.
        x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
        azimuth, elevation = np.deg2rad(20), np.deg2rad(30)
        u = np.cos(azimuth) * x - np.sin(azimuth) * y
        v = np.sin(azimuth) * np.sin(elevation) * x + np.cos(azimuth) * np.sin(elevation) * y + np.cos(elevation) * z
        ax.plot(u, v, color=color, lw=0.9)
    length = board["length_ft"]
    xs = np.array([0, length])
    half_widths = np.full(2, board["width_in"] / 24)
    thickness = board["thickness_in"] / 12 * 4
    for z in (0, thickness):
        for sign in (-1, 1):
            wire(xs, sign * half_widths, np.full_like(xs, z))
        for x, width in ((0, half_widths[0]), (length, half_widths[-1])):
            wire([x, x], [-width, width], [z, z])
    for x, width in ((0, half_widths[0]), (length, half_widths[-1])):
        for sign in (-1, 1):
            wire([x, x], [sign * width, sign * width], [0, thickness])
    ax.set_xlim(-1.6, 17)
    ax.set_ylim(-1.4, 4.6)
    ax.set_aspect("equal")
    ax.set_axis_off()


def plot_tapered_logging(tree, study, out):
    colors = [TEAL, "#558866", RUST, "#8066a0"]
    fig = plt.figure(figsize=(28, 18))
    fig.text(0.025, 0.963, "AMERICAN BEECH  /  TAPERED STEM TO BOARD CATALOGUE",
             fontsize=27, weight="bold", color=INK)
    fig.text(0.025, 0.937,
             f"36 → 24 in linear diameter taper  ·  16 ft maximum logs  ·  1.5 in through-sawn thickness  ·  kerf = {study['kerf_in']:g} in",
             fontsize=13, color=MUTED)
    for x in (0.218, 0.565):
        fig.add_artist(plt.Line2D([x, x], [0.125, 0.918], transform=fig.transFigure, color=PALE, lw=1.5))

    fig.text(0.025, 0.901, "01   TAPERED STEMS", fontsize=15, weight="bold", color=INK)
    fig.text(0.025, 0.88, "Both stems: Ø 36 in base → 24 in top", fontsize=11, color=MUTED)
    heights = tree["height_ranges"][0]
    for x, height, color in [(0.025, heights["min"], TEAL), (0.12, heights["max"], RUST)]:
        ax = fig.add_axes([x, 0.35, 0.09, 0.49])
        _draw_tapered_stem(ax, height, color)
        fig.text(x + 0.045, 0.843, f"{height:g} ft", color=color, fontsize=14, weight="bold", ha="center")
        segments = segment_stem(height)
        full = sum(log["full_length"] for log in segments)
        short = [log["length_ft"] for log in segments if not log["full_length"]]
        caption = f"{full} × 16 ft" + (f"\n+ {short[0]:g} ft retained" if short else "\nretained logs")
        fig.text(x + 0.045, 0.324, caption, color=color, fontsize=11, ha="center", linespacing=1.5)
    fig.text(0.025, 0.255, "EXAMPLE FOR SECTIONS 02–04", color=INK, fontsize=11, weight="bold")
    fig.text(0.025, 0.226, "64 ft stem  /  four 16 ft logs", color=INK, fontsize=13)
    fig.text(0.025, 0.198, "D(z) = 914.4 − 15.625 z (mm; z in m)\n[D(z) = 36 − (12 / 64) z; in, ft]",
             color=MUTED, fontsize=11, linespacing=1.6)
    fig.text(0.025, 0.143, f"{len(study['boards'])} boards  /  {len(study['board_types'])} unique types",
             color=TEAL, fontsize=13, weight="bold")

    fig.text(0.235, 0.901, "02   FOUR LOG CROSS-SECTIONS", fontsize=15, weight="bold", color=INK)
    fig.text(0.235, 0.88, "64 ft example  ·  selected rectangular sections at each large end", fontsize=11, color=MUTED)
    for index, log in enumerate(study["logs"]):
        x, y = 0.235 + (index % 2) * 0.165, 0.675 - (index // 2) * 0.225
        ax = fig.add_axes([x, y, 0.145, 0.18])
        full = sum(board["full_log_length"] for board in log["boards"])
        short = len(log["boards"]) - full
        title = (f"L{log['id']}  ·  z = {log['start_ft']:g}–{log['end_ft']:g} ft\n"
                 f"Ø {log['base_diameter_in']:g} → {log['tip_diameter_in']:g} in")
        footer = f"{len(log['boards'])} boards: {full} full length + {short} shorter"
        selected_section = {**log["base_section"], "boards": [
            {**band, "width_in": board["width_in"]}
            for band, board in zip(log["base_section"]["boards"], log["boards"])
        ]}
        _draw_section(ax, selected_section, colors[index], title=title,
                      footer=footer, tip_diameter_in=log["tip_diameter_in"])
    fig.text(0.235, 0.421, "Solid circle: large end  /  dashed circle: small end  /  same scale",
             fontsize=10, color=MUTED)

    fig.text(0.235, 0.384, "03   WIDTH × LENGTH HISTOGRAM", fontsize=15, weight="bold", color=INK)
    full = sum(board["full_log_length"] for board in study["boards"])
    fig.text(0.235, 0.363, f"{len(study['boards'])} boards total  ·  {full} full length + {len(study['boards']) - full} shorter",
             fontsize=11, color=MUTED)
    widths = [board["width_in"] for board in study["boards"]]
    lengths = [board["length_ft"] for board in study["boards"]]
    width_bins = np.arange(0, study["base_diameter_in"] + 2, 2)
    length_bins = np.arange(0, 18, 1)
    counts, _, _ = np.histogram2d(widths, lengths, bins=(width_bins, length_bins))
    ax = fig.add_axes([0.257, 0.175, 0.266, 0.16])
    mesh = ax.pcolormesh(width_bins, length_bins, np.ma.masked_equal(counts.T, 0),
                         cmap="YlGnBu", vmin=0, vmax=max(1, counts.max()),
                         edgecolors=PALE, linewidth=0.4)
    for i, j in zip(*np.nonzero(counts)):
        count = counts[i, j]
        ax.text((width_bins[i] + width_bins[i + 1]) / 2,
                (length_bins[j] + length_bins[j + 1]) / 2, f"{int(count)}",
                ha="center", va="center", fontsize=9,
                color="white" if count > counts.max() * 0.55 else INK)
    ax.set_xlim(width_bins[0], width_bins[-1])
    ax.set_ylim(0, 17)
    ax.set_xticks(np.arange(0, 37, 4))
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xlabel("Rectangular board width (in)  /  2 in bins", fontsize=10, color=INK)
    ax.set_ylabel("Cut length (ft)  /  1 ft bins", fontsize=10, color=INK)
    ax.tick_params(labelsize=9, colors=MUTED)
    cax = fig.add_axes([0.534, 0.175, 0.006, 0.16])
    colorbar = fig.colorbar(mesh, cax=cax)
    colorbar.set_label("Board count", fontsize=9, color=INK)
    colorbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    colorbar.ax.tick_params(labelsize=9)
    fig.text(0.235, 0.137, "Numbers count pieces. Exact dimensions appear in the board catalogue.",
             fontsize=10, color=MUTED)

    fig.text(0.585, 0.901, "04   UNIQUE BOARD TYPES  /  3D LINE DRAWINGS", fontsize=15, weight="bold", color=INK)
    fig.text(0.585, 0.88, "One rectangle per saw band, sized for maximum volume  ·  ×n = total quantity",
             fontsize=11, color=MUTED)
    fig.text(0.585, 0.861, "Common length / width scale; thickness exaggerated 4×. All boards are 1.5 in thick.",
             fontsize=10, color=MUTED)
    columns = 6
    rows = max(1, (len(study["board_types"]) + columns - 1) // columns)
    row_step = 0.712 / rows
    for index, board in enumerate(study["board_types"]):
        x, top = 0.585 + (index % columns) * 0.066, 0.835 - (index // columns) * row_step
        color = colors[board["log_id"] - 1]
        ax = fig.add_axes([x, top - row_step * 0.7, 0.065, row_step * 0.65])
        _draw_rectangular_board(ax, board, color)
        source_logs = "+".join(f"L{log_id}" for log_id in board["log_ids"])
        fig.text(x + 0.0325, top, f"{board['type_id']} · {source_logs} · ×{board['quantity']}",
                 ha="center", fontsize=10, color=color, weight="bold")
        fig.text(x + 0.0325, top - row_step * 0.76,
                 f"{board['width_in']:.2f} in wide\n{board['length_ft']:.3f} ft long",
                 ha="center", va="top", fontsize=9, color=INK, linespacing=1.25)

    footnotes = [
        "MODEL: straight circular frusta with the requested linear taper; the 36 in base and 24 in top are assumed endpoint diameters, not measured species taper data.",
        "BOARDS: one constant-width rectangle per parallel 1.5 in band, starting at the large end. Width and length maximize that rectangle's volume within the tapered log.",
        "Dimensions are continuous mathematical optima, rounded only in labels. Circular wane and trimming residuals are excluded; residual-piece recovery is not optimized. Crosscut kerf = 0.",
        "Stem views exaggerate diameter and separate logs for readability. Equal rectangular sizes are grouped across all four logs; whole selected pieces remain retained stock.",
    ]
    for index, line in enumerate(footnotes):
        fig.text(0.025, 0.093 - index * 0.019, line, fontsize=10.5, color=MUTED)
    save_figure(fig, out / "american_beech_logging_tapered")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--span-ft", type=float, default=32)
    parser.add_argument("--peak-height-ft", type=float, default=8)
    parser.add_argument("--kerf-in", type=float, default=0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    examples = catalogue_examples(args.span_ft, args.peak_height_ft)
    tree = json.loads((ROOT / "americanbeech.json").read_text())
    d = tree["diameter_ranges"][0]
    saws = [through_saw(value, kerf_in=args.kerf_in) for value in (d["min"], d["max"])]
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    plot_roofs(examples, out)
    plot_logging(tree, saws, out)
    taper = tapered_stem(kerf_in=args.kerf_in)
    plot_tapered_logging(tree, taper, out)
    write_logging_data(tree, saws, taper, out)
    print(f"Wrote 3 PNG images to {out}: roof catalogue, cylindrical logging and tapered logging")
    print(f"  tapered 64 ft stem: {len(taper['boards'])} boards, {len(taper['board_types'])} unique types")
    for result in saws:
        print(f"  diameter {result['diameter_in']:g} in: {len(result['boards'])} boards, "
              f"{result['rectangular_area_fraction']:.1%} rectangular cross-sectional area")


if __name__ == "__main__":
    main()
