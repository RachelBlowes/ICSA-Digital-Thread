"""Plot all default roof topologies, moments, bending-sized boards and stock counts."""

import argparse
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.patches import Circle, Polygon
import numpy as np

from roof_analysis import (BeechMaterial, UnstableFrameError, gravity_line_load, gravity_member_loads, pin_connected_members,
                           size_uniform_frame_boards, size_shaped_frame_boards, support_nodes)
from roof_frames import catalogue_examples
from metric_units import add_metric, add_metric_csv, metric_figure


INK, TEAL, MUTED = "#253c40", "#247d83", "#65777a"
POSITIVE, NEGATIVE, WOOD = "#2677b8", "#c85837", "#e3c48f"
SERVICE = "#80539b"


def _roof_load_sides(frame, analysis, component="top"):
    """Group contiguous rising, level or falling roof edges; integrate their UDL.

    Intermediate joints and pitch changes on the same rising/falling side do
    not split its load total. A horizontal plateau is reported separately.
    """
    edges = []
    for member in analysis["members"]:
        if component == "bottom":
            magnitude = member.get("bottom_load_plf_member", 0)
        else:
            magnitude = member.get("top_load_plf_member", member["vertical_load_plf_member"] if member["role"] == "top_chord" else 0)
        if magnitude <= 0:
            continue
        a, b = np.array(frame.nodes[member["start"]]), np.array(frame.nodes[member["end"]])
        if a[0] > b[0]:
            a, b = b, a
        edges.append((a, b, magnitude * member["length_ft"]))
    sides = []
    for a, b, total in sorted(edges, key=lambda edge: (edge[0][0], edge[1][0])):
        direction = int(np.sign(b[1]-a[1])) if abs(b[1]-a[1]) > 1e-8 else 0
        if sides and sides[-1]["direction"] == direction and np.allclose(sides[-1]["points"][-1], a):
            sides[-1]["points"].append(b)
            sides[-1]["total_lbf"] += total
        else:
            sides.append({"direction": direction, "points": [a, b], "total_lbf": total})
    return sides


def _load_annotations(ax, frame, analysis):
    span, height = frame.parameters["span_ft"], frame.parameters["peak_height_ft"]
    for component, color in (("top", MUTED), ("bottom", SERVICE)):
        bottom = component == "bottom"
        arrow_height = 0.13 if bottom else 0.175
        for side in _roof_load_sides(frame, analysis, component):
            points = np.array(side["points"])
            lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
            distance = np.r_[0, np.cumsum(lengths)]
            n = max(4, int(np.ceil(28*(points[-1, 0]-points[0, 0])/span)))
            # Equal horizontal spacing represents a uniform projected load.
            xs = points[0, 0]+(np.arange(n)+0.5)/n*(points[-1, 0]-points[0, 0])
            ys = np.interp(xs, points[:, 0], points[:, 1])
            for x, y in zip(xs, ys):
                ax.annotate("", xy=(x, y+0.015*height), xytext=(x, y+arrow_height*height),
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.65, "mutation_scale": 7})
            ax.plot(points[:, 0], points[:, 1]+arrow_height*height, color=color, lw=0.5)
            x, y = [np.interp(distance[-1]/2, distance, points[:, i]) for i in (0, 1)]
            dx, dy = points[-1]-points[0]
            label = (f"{side['total_lbf']:,.0f} lb · {analysis['bottom_line_load_plf_horizontal']:.3g} lb/ft"
                     if bottom else f"{side['total_lbf']:,.0f} lb total")
            ax.text(x, y+(-0.07 if bottom else 0.24)*height, label,
                    fontsize=7.5 if bottom else 8, color=color if bottom else INK,
                    ha="center", va="top" if bottom else "bottom",
                    rotation=np.degrees(np.arctan2(dy, dx)), rotation_mode="anchor",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7}, zorder=6)

    dimension_style = {"arrowstyle": "<->", "color": MUTED, "lw": 0.65,
                       "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7}
    dim_y = -0.28*height
    ax.annotate("", xy=(span, dim_y), xytext=(0, dim_y), arrowprops=dimension_style)
    for x in (0, span):
        ax.plot([x, x], [-0.18*height, -0.34*height], color=MUTED, lw=0.5)
    ax.text(span/2, dim_y, f"Span = {span:g} ft", ha="center", va="center",
            fontsize=8, color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.4})
    dim_x = -0.09*span
    ax.annotate("", xy=(dim_x, height), xytext=(dim_x, 0), arrowprops=dimension_style)
    for y in (0, height):
        ax.plot([dim_x-0.015*span, dim_x+0.025*span], [y, y], color=MUTED, lw=0.5)
    ax.text(dim_x-0.035*span, height/2, f"Height = {height:g} ft", ha="center", va="center",
            rotation=90, fontsize=8, color=INK)


def _geometry(ax, frame, analysis, *, boards=None, loads=False):
    symbol_scale = frame.parameters["peak_height_ft"] / 8
    if boards is not None:
        for board in boards:
            a, b = np.array(board["start"]), np.array(board["end"])
            tangent = (b - a) / np.linalg.norm(b - a)
            stations = np.array(board.get("profile_x_ft", [0, board["length_ft"]]))
            depths = np.array(board.get("profile_depth_in", [board["depth_in"]]*2))
            center = a + stations[:, None]*tangent
            offset = depths[:, None]/24 * np.array([-tangent[1], tangent[0]])
            outline = np.vstack([center+offset, (center-offset)[::-1]])
            ax.add_patch(Polygon(outline,
                                 facecolor=WOOD, edgecolor="#a77b3d", lw=0.55, zorder=1))
    for member in frame.members:
        a, b = np.array(frame.nodes[member["start"]]), np.array(frame.nodes[member["end"]])
        color = TEAL if "chord" in member["role"] else INK
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color,
                lw=1.15 if boards is None else 0.45, zorder=2)
    if loads:
        _load_annotations(ax, frame, analysis)
        xy = np.array(frame.nodes)
        if analysis.get("connections") in ("pinned", "pinned-partial"):
            ax.scatter(xy[:, 0], xy[:, 1], s=17, facecolor="white", edgecolor=INK, zorder=5, linewidths=0.7)
        else:
            ax.scatter(xy[:, 0], xy[:, 1], s=7, color=INK, zorder=5, linewidths=0)
    for key, roller in (("left_pin", False), ("right_roller", True)):
        x, y = frame.nodes[analysis["supports"][key]]
        ax.add_patch(Polygon([(x, y-0.08*symbol_scale),
                             (x-0.55*symbol_scale, y-0.8*symbol_scale),
                             (x+0.55*symbol_scale, y-0.8*symbol_scale)],
                             facecolor="white", edgecolor=INK, lw=0.75, zorder=5))
        if roller:
            for dx in (-0.3, 0.3):
                ax.add_patch(Circle((x+dx*symbol_scale, y-0.99*symbol_scale),
                                    0.14*symbol_scale, facecolor="white",
                                    edgecolor=INK, lw=0.7, zorder=5))
        ax.plot([x-0.8*symbol_scale, x+0.8*symbol_scale], [y-1.2*symbol_scale]*2,
                color=INK, lw=0.65)
    span, height = frame.parameters["span_ft"], frame.parameters["peak_height_ft"]
    ax.set_xlim((-0.17 if loads else -0.07)*span, 1.07*span)
    ax.set_ylim((-0.42 if loads else -0.38)*height, (1.52 if loads else 1.45)*height)
    ax.set_aspect("equal")
    ax.set_axis_off()


def _moments(ax, frame, analysis, scale, *, opacity=1.0):
    # Positive (sagging) is plotted on the -local-y / tensile side.
    for member in analysis["members"]:
        a, b = np.array(frame.nodes[member["start"]]), np.array(frame.nodes[member["end"]])
        tangent = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-tangent[1], tangent[0]])
        x = np.array(member["x_ft"])
        m = np.array(member["moment_lbft"])
        # Add interpolated zero crossings solely for clean diagram coloring.
        cross = np.flatnonzero(m[:-1] * m[1:] < 0)
        zero_x = [x[i] - m[i] * (x[i+1]-x[i]) / (m[i+1]-m[i]) for i in cross]
        xx = np.unique(np.r_[x, zero_x])
        mm = np.interp(xx, x, m)
        base = a + xx[:, None] * tangent
        for positive, color in ((True, POSITIVE), (False, NEGATIVE)):
            values = np.maximum(mm, 0) if positive else np.minimum(mm, 0)
            if np.max(np.abs(values)) < 1e-7:
                continue
            curve = base - values[:, None] / scale * normal
            ax.add_patch(Polygon(np.vstack([base, curve[::-1]]), facecolor=color,
                                 alpha=0.17*opacity, edgecolor="none", zorder=3))
            visible = np.where(values != 0, values, np.nan)
            # Include zero endpoints next to a visible segment.
            mask = np.isfinite(visible)
            adjacent = np.r_[False, mask[:-1]] | np.r_[mask[1:], False]
            visible[(values == 0) & adjacent] = 0
            line = base - visible[:, None] / scale * normal
            ax.plot(line[:, 0], line[:, 1], color=color, lw=1.0, alpha=opacity, zorder=4)
        for i in (0, -1):
            end = base[i] - mm[i] / scale * normal
            ax.plot([base[i, 0], end[0]], [base[i, 1], end[1]],
                    color=POSITIVE if mm[i] >= 0 else NEGATIVE, lw=0.55, alpha=opacity, zorder=3)


def _histogram(ax, boards, length_bins, depth_bins, norm, *, black_counts=False):
    counts, _, _ = np.histogram2d([b["length_ft"] for b in boards],
                                 [b["depth_in"] for b in boards],
                                 bins=(length_bins, depth_bins))
    masked = np.ma.masked_where(counts.T == 0, counts.T)
    ax.pcolormesh(length_bins, depth_bins, masked, cmap="YlGnBu", norm=norm,
                  edgecolors="#e4e9e9", linewidth=0.25)
    for i, j in zip(*np.nonzero(counts)):
        ax.text((length_bins[i]+length_bins[i+1])/2, (depth_bins[j]+depth_bins[j+1])/2,
                str(int(counts[i, j])), ha="center", va="center", fontsize=7,
                color="black" if black_counts else
                ("white" if norm(counts[i, j]) > 0.55 else INK))
    _histogram_axes(ax, length_bins, depth_bins)


def _histogram_axes(ax, length_bins, depth_bins):
    """Use identical bin boundaries and physical units for inventory comparisons."""
    ax.axvline(16, color=NEGATIVE, ls="--", lw=0.9)
    ax.set_xlim(length_bins[0], length_bins[-1])
    ax.set_ylim(depth_bins[0], depth_bins[-1])
    ax.set_xticks(length_bins)
    ax.set_yticks(depth_bins)
    ax.tick_params(labelsize=8, length=2, colors=MUTED)
    ax.set_xlabel("Continuous board length (ft)", fontsize=8, color=MUTED, labelpad=1)
    ax.set_ylabel("Depth / width (in)", fontsize=8, color=MUTED, labelpad=2)
    for spine in ax.spines.values():
        spine.set_color("#c9d4d5")


def _histogram_difference(ax, boards, uniform_boards, length_bins, depth_bins, norm):
    """Signed cell counts: shaped minus uniform; occupied unchanged cells show 0."""
    def counts(stock):
        return np.histogram2d([b["length_ft"] for b in stock], [b["depth_in"] for b in stock],
                              bins=(length_bins, depth_bins))[0]

    shaped_counts, uniform_counts = counts(boards), counts(uniform_boards)
    delta = shaped_counts-uniform_counts
    unchanged = (delta == 0) & ((shaped_counts+uniform_counts) > 0)
    ax.pcolormesh(length_bins, depth_bins, np.ma.masked_where(~unchanged.T, delta.T),
                  cmap=ListedColormap(["#e9e9e9"]), edgecolors="#e4e9e9", linewidth=0.25)
    cmap = LinearSegmentedColormap.from_list("board_count_change", ["#efb4a0", "#ffffff", "#9ac9e8"])
    ax.pcolormesh(length_bins, depth_bins, np.ma.masked_where(delta.T == 0, delta.T),
                  cmap=cmap, norm=norm, edgecolors="#e4e9e9", linewidth=0.25)
    for i, j in zip(*np.nonzero((shaped_counts+uniform_counts) > 0)):
        value = int(delta[i, j])
        ax.text((length_bins[i]+length_bins[i+1])/2, (depth_bins[j]+depth_bins[j+1])/2,
                f"{value:+d}" if value else "0", ha="center", va="center", fontsize=7, color="black")
    _histogram_axes(ax, length_bins, depth_bins)
    ax.set_ylabel("Stock blank max depth (in)", fontsize=8, color=MUTED, labelpad=2)
    return delta


def _assumptions(config):
    m = config["material"]
    shaped = config.get("sizing") == "shaped"
    pinned = config.get("connections") == "pinned"
    partial = config.get("connections") == "pinned-partial"
    section_model = (f"continuous linear depth profiles ({config['profile_stations']} regular stations + joints); "
                     "integrate variable EA/EI; enforce stress extrema between stations. Damped sizing heuristic."
                     if shaped else "Reanalyse until depths and moments agree; constant depth per continuous board.")
    material_basis = ("assumed dry Beech–Birch–Hickory No. 2 reference"
                      if (m["bending_stress_psi"], m["elastic_modulus_psi"]) == (1000, 1_500_000)
                      else "user-supplied comparison properties (grade/applicability unverified)")
    lines = [
        f"LOAD  {config['dead_psf']:g} psf dead + {config['imposed_psf']:g} psf imposed, "
        f"tributary width {config['tributary_width_ft']:g} ft = {config['line_load_plf']:g} lb/ft horizontal projection; "
        "vertical UDL on every upper roof edge. Illustrative service load; dead load includes framing allowance.",
        ("JOINTS  Bending continuity within every original board; separate pieces connect through pins, including webs to chords. Open circles = piece-to-piece connections. "
         if partial else "JOINTS  Hinges at EVERY analysis-segment endpoint; independent end rotations, M_end = 0. Open circles = hinges; each segment is a separate stock member. "
         if pinned else "JOINTS  Fully rigid, moment-transferring at every intersection; continuous boards through intermediate joints. ") +
        "Left pin: ux = uy = 0; right roller: uy = 0; both support rotations free.",
        "SUPPORTS / MODEL  Lowest node at each outer x extent (outer tie tips for extended ties); "
        + ("small-displacement elastic beams; one rotation per (node, board), shared translations; no artificial hinges within boards. Mechanisms receive NO sizing results."
           if partial else "small-displacement, elastic pin-ended beams; end rotations condensed; distributed-load bending retained. Mechanisms receive NO sizing results."
           if pinned else "linear elastic 2D Euler–Bernoulli frame, small displacements, axial + bending stiffness; no internal hinges or joint slip."),
        f"MATERIAL  American beech; {material_basis}: "
        f"Fb = {m['bending_stress_psi']:,.0f} psi, E = {m['elastic_modulus_psi']/1e6:g} million psi. "
        f"Clear-wood MOR = {m['clear_wood_mor_psi']:,.0f} psi at 12% MC (comparison only, NOT allowable Fb).",
        f"SECTIONS  Actual thickness t = {config['thickness_in']:g} in out of plane; "
        f"minimum in-plane depth = {config['min_depth_in']:g} in stock floor; "
        f"size for peak absolute bending stress ≤ Fb. {section_model}",
        "LIMITS  Bending-only comparison; grade unverified; dry service assumed (MC ≤ 19%). "
        "No design adjustment factors or checks for axial strength, buckling, shear, deflection, bearing, joints, snow/wind or fabrication.",
        "READING  Blue = positive / sagging; orange = negative / hogging; diagrams on tensile side. "
        "Moment offset scale varies BY SPECIMEN and is printed in row 2; row 3 uses that same scale. Tan board widths are to geometric scale.",
        ("INVENTORY  One board per between-joint segment (parent_piece_id preserves original provenance); 2 ft × 1 in bins; numbers = counts. "
         if pinned else "INVENTORY  One board per original piece_id; 2 ft length × 1 in depth bins; numbers = board counts. ")
        + ("Row 4 = shaped stock blanks at maximum profile depth; row 5 = shaped minus uniform counts. "
           if shaped else "") +
        "Dashed line = 16 ft stock limit; longer boards need separate stock/splice decisions. No joint or trim allowances.",
        "SOURCES  UT Extension, TNSL grading rules, Table 6 (2024 PDF), Fb/E; "
        "USDA Wood Handbook FPL–GTR–282, Table 5–3b, clear-wood MOR. Source URLs and full results accompany the plots in JSON.",
    ]
    if config.get("bottom_total_load_lbf", 0) > 0:
        lines.insert(1, f"CEILING  {config['bottom_total_load_lbf']:g} lb total per frame; "
                     f"{config.get('bottom_load_basis_note', 'prescribed service load')}. "
                     "Purple vertical UDLs: total / available bottom horizontal projection between supports; raised ties have higher q; crossed scissors use the lower web ceiling.")
    return lines


def plot_analysis_catalogue(results, config, out):
    """Write PNG/PDF: four rows for uniform boards, five for shaped comparisons."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shaped = config.get("sizing") == "shaped"
    pinned = config.get("connections") == "pinned"
    partial = config.get("connections") == "pinned-partial"
    connection_label = "PINNED-PARTIAL (CONTINUOUS BOARDS)" if partial else "ALL JOINTS PINNED" if pinned else "RIGID"
    valid_results = [entry for entry in results if entry.get("status") != "unstable"]
    comparisons = {}
    if shaped:
        for entry in valid_results:
            sizing = entry["sizing"]
            a = sizing["analysis"]
            # Reuse Version 0 with exactly the shaped run's inputs and supports.
            # Compute once per specimen, independent of pagination or rendering.
            comparisons[entry["id"]] = size_uniform_frame_boards(
                entry["frame"], thickness_in=a["thickness_in"], min_depth_in=sizing["min_depth_in"],
                material=BeechMaterial(**{k: v for k, v in a["material"].items() if k in BeechMaterial.__dataclass_fields__}), line_load_plf=a["line_load_plf"],
                load_basis=a["load_basis"],
                supports=(a["supports"]["left_pin"], a["supports"]["right_roller"]),
                connections=config.get("connections", "pinned"),
                bottom_total_load_lbf=a.get("bottom_total_load_lbf", 0))["boards"]
    all_boards = [b for entry in valid_results for b in entry["sizing"]["boards"]]
    all_boards += [b for boards in comparisons.values() for b in boards]
    if not all_boards:
        all_boards = [{**p, "depth_in": config["min_depth_in"]} for entry in results for p in entry["frame"].pieces]
    max_length = max(16, max(b["length_ft"] for b in all_boards))
    length_bins = np.arange(0, np.ceil(max_length/2)*2 + 2.01, 2)
    depth_bins = np.arange(0, np.ceil(max(b["depth_in"] for b in all_boards)) + 1.01, 1)
    max_count = max(np.histogram2d([b["length_ft"] for b in r["sizing"]["boards"]],
                                   [b["depth_in"] for b in r["sizing"]["boards"]],
                                   bins=(length_bins, depth_bins))[0].max() for r in valid_results) if valid_results else 1
    norm = Normalize(0, max(1, max_count))
    max_difference = 1
    if shaped:
        for entry in valid_results:
            histograms = [np.histogram2d([b["length_ft"] for b in stock], [b["depth_in"] for b in stock],
                                         bins=(length_bins, depth_bins))[0]
                          for stock in (entry["sizing"]["boards"], comparisons[entry["id"]])]
            max_difference = max(max_difference, float(np.abs(histograms[0]-histograms[1]).max()))
    difference_norm = Normalize(-max_difference, max_difference)
    row_count = 5 if shaped else 4
    # Keep every 1-inch tick legible when a flexible topology needs deep stock.
    histogram_ratio = max(1.03, 0.085*(len(depth_bins)-1))
    histogram_rows = 2 if shaped else 1
    band_height = (11.4 if shaped else 9.1)+histogram_rows*2.2*(histogram_ratio-1.03)

    def figure(entries, *, include_header=True):
        bands = (len(entries) + 3) // 4
        header_extra = 0.205 if config.get("bottom_total_load_lbf", 0) > 0 else 0
        width, height = 24, 5.15+header_extra+bands*band_height
        fig = plt.figure(figsize=(width, height), facecolor="white")
        if include_header:
            fig.text(0.035, 1-0.28/height, "ROOF FRAMES / MOMENTS / AMERICAN BEECH BOARDS",
                     fontsize=23, color=INK, weight="bold", va="top")
            subtitle = (f"{config['span_ft']:g} ft envelope × {config['peak_height_ft']:g} ft peak  |  "
                        f"{len(results)} specimens  |  "
                        f"{'VERSION 1: SHAPED DEPTH' if shaped else 'VERSION 0: UNIFORM DEPTH'}  |  "
                        f"{connection_label}  |  {len(valid_results)} stable, {len(results)-len(valid_results)} unstable  |  BENDING-ONLY STUDY")
            fig.text(0.035, 1-0.68/height, subtitle, fontsize=11, color=MUTED, va="top")
            for i, line in enumerate(_assumptions(config)):
                fig.text(0.035, 1-(0.99+i*0.205)/height, line, fontsize=8.8,
                         color=INK if i < 6 else MUTED, va="top")
            equation = (
                r"$S_i(x)=\frac{t h_i(x)^2}{6}"
                r",\qquad \frac{|M_i(x)|}{S_i(x)}\leq F_b"
                r"\quad\Rightarrow\quad "
                r"h_i(x)\geq\max\left[h_{\min},\sqrt{\frac{6|M_i(x)|}{t F_b}}\right]"
                r",\qquad A_i(x)=t h_i(x),\qquad I_i(x)=\frac{t h_i(x)^3}{12}$"
            ) if shaped else (
                r"$M_{\max}=\max_{x\in\mathrm{board}}|M(x)|"
                r",\qquad S=\frac{t h^2}{6}"
                r",\qquad \sigma_{\max}=\frac{M_{\max}}{S}\leq F_b"
                r"\quad\Rightarrow\quad "
                r"h=\max\left[h_{\min},\sqrt{\frac{6M_{\max}}{t F_b}}\right]"
                r",\qquad A=t h,\qquad I=\frac{t h^3}{12}$"
            )
            fig.text(0.035, 1-(3.04+header_extra)/height, equation, fontsize=20, color=INK, va="top")
            fig.text(0.035, 1-(3.73+header_extra)/height,
                     f"Equation units: M in N·mm [lb-in], dimensions in mm [in], Fb in MPa [psi]; plotted moments in N·m [lb-ft].  "
                     f"t = {config['thickness_in']:g} in; h_min = {config['min_depth_in']:g} in; "
                     f"Fb = {config['material']['bending_stress_psi']:,.0f} psi.  "
                     "h is the board's in-plane width/depth; t is its out-of-plane thickness.",
                     fontsize=10, color=MUTED, va="top")
        top_margin = 5.0+header_extra if include_header else 0.8
        outer = fig.add_gridspec(bands, 4, left=0.04, right=0.98,
                                 bottom=0.48/height, top=1-top_margin/height,
                                 hspace=0.14, wspace=0.20)
        for index, entry in enumerate(entries):
            frame = entry["frame"]
            inner = outer[index//4, index % 4].subgridspec(row_count, 1, hspace=0.37,
                                                        height_ratios=[1, 1, 1]+[histogram_ratio]*histogram_rows)
            axes = [fig.add_subplot(inner[i]) for i in range(row_count)]
            if entry.get("status") == "unstable":
                # Draw prescribed geometry/loading without inventing an analysis.
                left, right = support_nodes(frame)
                preview = gravity_member_loads(frame, line_load_plf=config["line_load_plf"],
                                                bottom_total_load_lbf=config.get("bottom_total_load_lbf", 0))
                preview.update(supports={"left_pin": left, "right_roller": right},
                               connections=config.get("connections", "pinned"))
                _geometry(axes[0], frame, preview, loads=True)
                axes[0].set_title(f"{entry['id']}  {frame.function}\nUNSTABLE WITH PIN RELEASES\n"
                                  f"01  Roof = {config['line_load_plf']:g} lb/ft"
                                  + (f"; ceiling = {config['bottom_total_load_lbf']:g} lb total" if header_extra else " (horizontal)"),
                                  loc="left", fontsize=10, color=NEGATIVE, pad=3, linespacing=1.4)
                row_names = ["02  Moment diagram unavailable", "03  Member sizing unavailable",
                             "04  Stock inventory unavailable", "05  Difference unavailable"]
                for ax, label in zip(axes[1:], row_names):
                    ax.set_axis_off()
                    ax.set_title(label, loc="left", fontsize=9, color=NEGATIVE)
                    ax.text(0.5, 0.5, "MECHANISM\n"+textwrap.fill(entry["reason"], 43),
                            ha="center", va="center", transform=ax.transAxes, fontsize=9, color=MUTED)
                continue
            sizing = entry["sizing"]
            analysis, boards = sizing["analysis"], sizing["boards"]
            for ax in axes[:3]:
                _geometry(ax, frame, analysis, boards=boards if ax is axes[2] else None,
                          loads=ax is axes[0])
            params = ", ".join(f"{k}={v}" for k, v in frame.parameters.items()
                               if k not in ("span_ft", "peak_height_ft", "span_m", "peak_height_m"))
            load_basis = "horizontal" if analysis["load_basis"] == "horizontal" else "roof length"
            axes[0].set_title(f"{entry['id']}  {frame.function}\n{params or 'default topology'}\n"
                              + (f"01  Roof = {analysis['line_load_plf']:g} lb/ft; ceiling = {analysis['bottom_total_load_lbf']:g} lb total"
                                 if analysis.get("bottom_total_load_lbf", 0) > 0 else
                                 f"01  Geometry | q = {analysis['line_load_plf']:g} lb/ft ({load_basis})"),
                              loc="left", fontsize=10,
                              color=INK, pad=3, linespacing=1.4)
            scale = max(analysis["peak_moment_lbft"] / (0.25*config["peak_height_ft"]), 1.0)
            _moments(axes[1], frame, analysis, scale)
            _moments(axes[2], frame, analysis, scale, opacity=0.4)
            axes[1].set_title(f"02  Moment  |  max |M| = {analysis['peak_moment_lbft']:,.0f} lb-ft\n"
                              f"Diagram offset: 1 ft = {scale:,.0f} lb-ft", loc="left",
                              fontsize=9, color=INK, pad=3)
            axes[2].set_title(f"03  Bending-sized boards + same moments\n"
                              f"Largest depth = {max(b['depth_in'] for b in boards):.2f} in  |  "
                              + (f"V change = {sizing['volume_change_percent']:+.1f}% vs uniform"
                                 if shaped else f"t = {config['thickness_in']:g} in"),
                              loc="left", fontsize=9, color=INK, pad=3)
            _histogram(axes[3], boards, length_bins, depth_bins, norm, black_counts=shaped)
            if shaped:
                axes[3].set_ylabel("Stock blank max depth (in)", fontsize=8, color=MUTED, labelpad=2)
            long_count = sum(b["exceeds_16ft"] for b in boards)
            inventory_label = "Stock blanks: length × max depth" if shaped else "Length × depth histogram"
            axes[3].set_title(f"04  {inventory_label}  |  {len(boards)} boards\n"
                              f"{long_count} boards > 16 ft  |  numbers = quantity", loc="left",
                              fontsize=9, color=INK, pad=5)
            if shaped:
                _histogram_difference(axes[4], boards, comparisons[entry["id"]],
                                       length_bins, depth_bins, difference_norm)
                axes[4].set_title("05  Count difference: shaped − uniform\n"
                                  "Blue = more; orange = fewer; grey 0 = unchanged",
                                  loc="left", fontsize=9, color=INK, pad=5)
        if include_header:
            fig.text(0.04, 0.10/height,
                     "Bending-sized sections are conditional on the stated model; they are not construction-ready member sizes. "
                     "See roof_frame_analysis.json and roof_frame_boards.csv for exact values.", fontsize=9, color=MUTED)
        metric_figure(fig)
        return fig

    combined = figure(results)
    combined.savefig(out / "roof_frame_analysis.png", dpi=130, facecolor="white")
    plt.close(combined)
    with PdfPages(out / "roof_frame_analysis.pdf") as pdf:
        for start in range(0, len(results), 4):
            fig = figure(results[start:start+4], include_header=start == 0)
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--span-ft", type=float, default=32)
    parser.add_argument("--peak-height-ft", type=float, default=8)
    parser.add_argument("--dead-psf", type=float, default=20)
    parser.add_argument("--imposed-psf", type=float, default=20)
    parser.add_argument("--tributary-width-ft", type=float, default=2)
    parser.add_argument("--thickness-in", type=float, default=1.5)
    parser.add_argument("--min-depth-in", type=float, default=3.5)
    parser.add_argument("--bending-stress-psi", type=float, default=1000)
    parser.add_argument("--elastic-modulus-psi", type=float, default=1_500_000)
    parser.add_argument("--bottom-total-lbf", dest="bottom_total_load_lbf", type=float,
                        help="Total bottom service load: defaults to 800 lb at 20 ft (20 psf × 2 ft tributary width); zero at other spans")
    parser.add_argument("--sizing", choices=("uniform", "shaped"), default="uniform",
                        help="Version 0 uniform boards or Version 1 longitudinal depth profiles")
    parser.add_argument("--connections", choices=("pinned",), default="pinned",
                        help="All analysis-segment endpoints are pinned")
    parser.add_argument("--profile-stations", type=int, default=25,
                        help="Regular depth stations per shaped board; geometry joints are also included")
    parser.add_argument("--output-dir", type=Path,
                        help="Defaults to outputs/roof_pinned_<sizing>")
    args = parser.parse_args()
    default_bottom = args.bottom_total_load_lbf is None and np.isclose(args.span_ft, 20, rtol=0, atol=1e-8)
    if args.bottom_total_load_lbf is None:
        args.bottom_total_load_lbf = gravity_line_load(10, 10, args.tributary_width_ft)*args.span_ft if default_bottom else 0.0
    if args.output_dir is None:
        args.output_dir = ROOT / "outputs" / f"roof_pinned_{args.sizing}"
    existing = args.output_dir / "roof_frame_analysis.json"
    if existing.exists():
        previous = json.loads(existing.read_text())["configuration"]
        if previous.get("sizing", "uniform") != args.sizing or previous.get("connections", "rigid") != args.connections:
            parser.error("Choose a separate --output-dir to preserve the other sizing/connection version")
    material = BeechMaterial(bending_stress_psi=args.bending_stress_psi,
                             elastic_modulus_psi=args.elastic_modulus_psi)
    if (args.bending_stress_psi, args.elastic_modulus_psi) != (1000, 1_500_000):
        from dataclasses import replace
        material = replace(material, reference="User-supplied comparison Fb/E; verify grade and applicability")
    line_load = gravity_line_load(args.dead_psf, args.imposed_psf, args.tributary_width_ft)
    results = []
    for entry in catalogue_examples(args.span_ft, args.peak_height_ft):
        if args.connections == "pinned":
            entry = {**entry, "frame": pin_connected_members(entry["frame"])}
        options = dict(thickness_in=args.thickness_in, min_depth_in=args.min_depth_in,
                       material=material, line_load_plf=line_load, connections=args.connections,
                       bottom_total_load_lbf=args.bottom_total_load_lbf)
        try:
            if args.sizing == "shaped":
                sizing = size_shaped_frame_boards(entry["frame"], profile_stations=args.profile_stations, **options)
            else:
                sizing = size_uniform_frame_boards(entry["frame"], **options)
        except UnstableFrameError as exc:
            results.append({**entry, "status": "unstable", "reason": str(exc)})
            print(f"{entry['id']} {entry['frame'].function}: UNSTABLE — {exc}", flush=True)
            continue
        results.append({**entry, "status": "stable", "sizing": sizing})
        print(f"{entry['id']} {entry['frame'].function}: "
              f"Mmax={sizing['analysis']['peak_moment_lbft']:.1f} lb-ft, "
              f"hmax={max(b['depth_in'] for b in sizing['boards']):.2f} in, "
              f"{sizing['iterations']} iterations", flush=True)
    config = {k: v for k, v in vars(args).items() if k != "output_dir"}
    config.update(line_load_plf=line_load, load_basis="horizontal",
                  material=asdict(material),
                  bottom_load_basis_note=(f"10 psf ceiling/services dead + 10 psf non-storage maintenance live, tributary width {args.tributary_width_ft:g} ft"
                                          if default_bottom else "user-prescribed total service load"),
                  bottom_load_reference="https://codes.iccsafe.org/content/IRC2021P1/chapter-3-building-planning")
    if args.connections == "pinned":
        config["connection_model_id"] = "all_segment_endpoints_pinned"
    elif args.connections == "pinned-partial":
        config["connection_model_id"] = "continuous_boards_pinned_between_pieces"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = {"configuration": config, "assumptions": _assumptions(config),
            "specimens": [{**r, "frame": r["frame"].to_dict()} for r in results]}
    (args.output_dir / "roof_frame_analysis.json").write_text(json.dumps(add_metric(data), indent=2, allow_nan=False)+"\n")
    fields = ["specimen", "function", "piece_id", "role", "length_ft", "thickness_in", "depth_in",
              "bending_only_min_depth_in", "peak_moment_lbft", "capacity_lbft", "bending_utilization", "exceeds_16ft"]
    if args.sizing == "shaped":
        fields = [f for f in fields if f not in ("bending_only_min_depth_in", "capacity_lbft")]
        fields += ["min_profile_depth_in", "volume_in3", "volume_board_ft", "blank_volume_in3"]
    with (args.output_dir / "roof_frame_boards.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in results:
            if r["status"] == "unstable":
                continue
            for board in r["sizing"]["boards"]:
                row = {k: board[k] for k in fields if k in board}
                row.update(specimen=r["id"], function=r["frame"].function, piece_id=board["id"])
                writer.writerow(row)
    if args.sizing == "shaped":
        with (args.output_dir / "roof_frame_comparison.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["specimen", "function", "uniform_max_depth_in",
                                    "shaped_max_depth_in", "uniform_volume_in3", "shaped_volume_in3",
                                    "volume_change_percent", "iterations"])
            writer.writeheader()
            for r in results:
                if r["status"] == "unstable":
                    continue
                s = r["sizing"]
                writer.writerow({"specimen": r["id"], "function": r["frame"].function,
                                 "uniform_max_depth_in": s["uniform_max_depth_in"],
                                 "shaped_max_depth_in": max(b["depth_in"] for b in s["boards"]),
                                 "uniform_volume_in3": s["uniform_volume_in3"],
                                 "shaped_volume_in3": s["volume_in3"],
                                 "volume_change_percent": s["volume_change_percent"], "iterations": s["iterations"]})
    with (args.output_dir / "roof_frame_status.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["specimen", "function", "status", "reason", "physical_members"])
        writer.writeheader()
        for r in results:
            writer.writerow({"specimen": r["id"], "function": r["frame"].function, "status": r["status"],
                             "reason": r.get("reason", ""), "physical_members": len(r["frame"].pieces)})
    for path in args.output_dir.glob("*.csv"):
        add_metric_csv(path)
    plot_analysis_catalogue(results, config, args.output_dir)
    print(f"Wrote combined PNG, paginated PDF, analysis JSON and board CSV to {args.output_dir}")


if __name__ == "__main__":
    main()
