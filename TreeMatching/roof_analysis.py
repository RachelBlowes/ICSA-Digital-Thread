"""Linear 2D pin-connected roof frames and bending-only board sizing.

Geometry is in feet; the stiffness calculation uses lbf, inches and radians.
Pinned connections release each analysis segment's two end moments and
share only nodal translations.
These functions do not check axial capacity, buckling, shear or connections.
"""

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np

from roof_frames import Frame


class UnstableFrameError(ValueError):
    """The specified supports and connection releases leave a mechanism."""


def pin_connected_members(frame):
    """Explicitly make each between-joint edge one separate pin-ended stock piece."""
    members, pieces = [], []
    for pid, member in enumerate(frame.members):
        parent = member.get("parent_piece_id", member["piece_id"])
        start, end = frame.nodes[member["start"]], frame.nodes[member["end"]]
        length = float(np.linalg.norm(np.asarray(end)-start))
        members.append({**member, "piece_id": pid, "parent_piece_id": parent, "length_ft": length})
        pieces.append({"id": pid, "start": list(start), "end": list(end), "role": member["role"],
                       "parent_piece_id": parent, "length_ft": length, "exceeds_16ft": length > 16+1e-9})
    return Frame(frame.function, dict(frame.parameters), [list(p) for p in frame.nodes],
                 members, pieces, frame.units)


@dataclass(frozen=True)
class BeechMaterial:
    """Illustrative dry, graded Beech-Birch-Hickory reference properties.

    American beech belongs to this group. Fb = 1,000 psi and E = 1.5e6 psi
    are No. 2 reference values, not verified properties of the project's boards.
    No size, duration, repetitive-member or stability adjustments are applied.
    Clear-wood MOR is retained for comparison ONLY, never used as allowable Fb.
    """

    bending_stress_psi: float = 1000.0
    elastic_modulus_psi: float = 1_500_000.0
    clear_wood_mor_psi: float = 14900.0
    reference: str = (
        "Beech-Birch-Hickory No. 2 reference, assumed for comparison; "
        "actual lumber grade and design adjustments unverified"
    )
    design_source: str = (
        "https://naturalresources.tennessee.edu/wp-content/uploads/sites/24/2024/02/"
        "UPDATED-Tennessee-Native-Species-Lumber-Act-Grading-Rules.pdf"
    )
    clear_wood_source: str = "https://research.fs.usda.gov/treesearch/62200"

    def __post_init__(self):
        for name in ("bending_stress_psi", "elastic_modulus_psi", "clear_wood_mor_psi"):
            _positive(getattr(self, name), name)


def _positive(value, name):
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def gravity_line_load(dead_psf=20.0, imposed_psf=20.0, tributary_width_ft=2.0):
    """Return downward load magnitude, lb/ft of HORIZONTAL roof projection.

    Defaults are an illustrative 40 psf service load at 2 ft frame spacing.
    The dead load includes a blanket framing allowance; no additional board
    self-weight is added. This is not a location-specific snow/load assessment.
    """
    _positive(tributary_width_ft, "tributary_width_ft")
    for name, value in (("dead_psf", dead_psf), ("imposed_psf", imposed_psf)):
        if not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    return (dead_psf + imposed_psf) * tributary_width_ft


def gravity_member_loads(frame, *, line_load_plf=80.0, load_basis="horizontal",
                         bottom_total_load_lbf=0.0, supports=None):
    """Prescribed vertical UDLs on roof and ceiling members, in lb/actual ft.

    The bottom input is a TOTAL load, spread uniformly per horizontal projected
    foot of the available bottom chord between supports. Raised/inset ties thus
    carry the same total over a shorter footprint. Vertical steps get no area
    load. Crossed-scissor specimens have no bottom_chord role: their lower web
    envelope is explicitly used as the ceiling instead. No roof member is
    silently substituted for a missing ceiling.
    """
    for name, value in (("line_load_plf", line_load_plf), ("bottom_total_load_lbf", bottom_total_load_lbf)):
        if not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if load_basis not in ("horizontal", "member_length"):
        raise ValueError("load_basis must be 'horizontal' or 'member_length'")
    members = []
    for m in frame.members:
        a, b = np.asarray(frame.nodes[m["start"]]), np.asarray(frame.nodes[m["end"]])
        length = float(np.linalg.norm(b-a))
        _positive(length, "member length")
        roof = line_load_plf if m["role"] == "top_chord" else 0.0
        if load_basis == "horizontal":
            roof *= abs(b[0]-a[0])/length
        members.append({**m, "length_ft": length, "top_load_plf_member": float(roof),
                        "bottom_load_plf_member": 0.0, "vertical_load_plf_member": float(roof)})
    selected, distribution, projection, q_bottom = [], "none", 0.0, 0.0
    if bottom_total_load_lbf > 0:
        left, right = support_nodes(frame) if supports is None else supports
        lo, hi = sorted((frame.nodes[left][0], frame.nodes[right][0]))
        def eligible(index):
            m = members[index]
            xs = [frame.nodes[m[key]][0] for key in ("start", "end")]
            if abs(xs[1]-xs[0]) <= 1e-9 or max(xs) <= lo+1e-9 or min(xs) >= hi-1e-9:
                return False
            if min(xs) < lo-1e-7 or max(xs) > hi+1e-7:
                raise ValueError("Bottom-load support boundaries must coincide with member joints")
            return True
        selected = [i for i, m in enumerate(members) if m["role"] == "bottom_chord" and eligible(i)]
        distribution = "bottom_chord_horizontal_projection"
        if not selected and frame.function == "scissor_crossed":
            candidates = [i for i, m in enumerate(members) if m["role"] == "web" and eligible(i)]
            breaks = sorted({lo, hi, *(frame.nodes[members[i][key]][0]
                                       for i in candidates for key in ("start", "end"))})
            lower = set()
            for a, b in zip(breaks[:-1], breaks[1:]):
                x = (a+b)/2
                heights = []
                for i in candidates:
                    m = members[i]
                    p, q = np.asarray(frame.nodes[m["start"]]), np.asarray(frame.nodes[m["end"]])
                    if min(p[0], q[0]) < x < max(p[0], q[0]):
                        heights.append((float(p[1]+(q[1]-p[1])*(x-p[0])/(q[0]-p[0])), i))
                if heights:
                    lower.add(min(heights)[1])
            selected = sorted(lower)
            distribution = "crossed_scissor_lower_web_ceiling"
        if not selected:
            raise ValueError("No bottom chord/defined ceiling members available for the requested service load")
        projection = sum(abs(frame.nodes[members[i]["end"]][0]-frame.nodes[members[i]["start"]][0]) for i in selected)
        _positive(projection, "loaded ceiling horizontal projection")
        q_bottom = bottom_total_load_lbf/projection
        for i in selected:
            m = members[i]
            dx = abs(frame.nodes[m["end"]][0]-frame.nodes[m["start"]][0])
            m["bottom_load_plf_member"] = float(q_bottom*dx/m["length_ft"])
            m["vertical_load_plf_member"] += m["bottom_load_plf_member"]
    return {"members": members, "bottom_total_load_lbf": float(bottom_total_load_lbf),
            "top_total_gravity_lbf": sum(m["top_load_plf_member"]*m["length_ft"] for m in members),
            "bottom_load_distribution": distribution, "bottom_loaded_projection_ft": float(projection),
            "bottom_line_load_plf_horizontal": float(q_bottom), "bottom_loaded_member_indices": selected}


def required_board_depth(moment_lbft, thickness_in=1.5, bending_stress_psi=1000.0):
    """Bending-only depth h = sqrt(6 |M| / (t Fb)); M input is in lb-ft.

    t is the out-of-plane thickness; h is the in-plane board width/depth.
    Accepts a scalar or array. Zero moment returns zero, before any stock floor.
    """
    _positive(thickness_in, "thickness_in")
    _positive(bending_stress_psi, "bending_stress_psi")
    moment = np.asarray(moment_lbft, dtype=float)
    if not np.all(np.isfinite(moment)):
        raise ValueError("moment_lbft must be finite")
    depth = np.sqrt(72 * np.abs(moment) / (thickness_in * bending_stress_psi))
    return float(depth) if depth.ndim == 0 else depth


def bending_capacity_lbft(depth_in, thickness_in=1.5, bending_stress_psi=1000.0):
    """Rectangular strong-axis capacity Fb t h² / 6, returned in lb-ft."""
    _positive(thickness_in, "thickness_in")
    _positive(bending_stress_psi, "bending_stress_psi")
    depth = np.asarray(depth_in, dtype=float)
    if not np.all(np.isfinite(depth)) or np.any(depth <= 0):
        raise ValueError("depth_in must be finite and positive")
    capacity = bending_stress_psi * thickness_in * depth**2 / 72
    return float(capacity) if capacity.ndim == 0 else capacity


def support_nodes(frame):
    """Lowest joint at each horizontal envelope end: left pin, right roller.

    This deliberately supports the OUTER tie ends on extended-tie frames.
    Sloping/inverted frames can have supports at different elevations.
    """
    xy = np.asarray(frame.nodes, dtype=float)
    ends = []
    for x in (xy[:, 0].min(), xy[:, 0].max()):
        candidates = np.flatnonzero(np.isclose(xy[:, 0], x, atol=1e-8, rtol=0))
        ends.append(int(candidates[np.argmin(xy[candidates, 1])]))
    if ends[0] == ends[1]:
        raise ValueError("Frame must have two distinct horizontal support positions")
    return tuple(ends)


def _element(length, c, s, area, inertia, elastic_modulus, q_global_y):
    """Euler-Bernoulli frame stiffness, global-to-local transform and UDL."""
    a = elastic_modulus * area / length
    b = elastic_modulus * inertia / length**3
    k = np.array([
        [a, 0, 0, -a, 0, 0],
        [0, 12*b, 6*length*b, 0, -12*b, 6*length*b],
        [0, 6*length*b, 4*length**2*b, 0, -6*length*b, 2*length**2*b],
        [-a, 0, 0, a, 0, 0],
        [0, -12*b, -6*length*b, 0, 12*b, -6*length*b],
        [0, 6*length*b, 2*length**2*b, 0, -6*length*b, 4*length**2*b],
    ])
    transform = np.zeros((6, 6))
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    transform[:3, :3] = transform[3:, 3:] = rotation
    qx, qy = s * q_global_y, c * q_global_y
    load = np.array([qx*length/2, qy*length/2, qy*length**2/12,
                     qx*length/2, qy*length/2, -qy*length**2/12])
    return k, transform, load, qx, qy


def analyze_frame(frame: Frame, depths_in=7.25, *, thickness_in=1.5,
                  material=None, line_load_plf=80.0, load_basis="horizontal",
                  supports=None, samples=41, connections="pinned", bottom_total_load_lbf=0.0):
    """Version 0 analysis: one constant depth per specified stock piece.

    Geometry is in feet, sections in inches, forces in lbf, moments in lb-ft.
    load_basis='horizontal' specifies load per horizontal roof projection;
    'member_length' specifies load per actual roof length. supports optionally
    supplies (left_pin_node, right_vertical_roller_node).
    connections='pinned' releases EVERY analysis-segment endpoint, including
    intermediate nodes of an original piece. Use pin_connected_members(frame)
    to count these segments as separate physical stock members.
    """
    return _solve_frame(frame, depths_in, thickness_in=thickness_in, material=material,
                        line_load_plf=line_load_plf, load_basis=load_basis,
                        supports=supports, samples=samples, connections=connections,
                        bottom_total_load_lbf=bottom_total_load_lbf)


def _solve_frame(frame: Frame, depths_in=7.25, *, thickness_in=1.5,
                  material=None, line_load_plf=80.0, load_basis="horizontal",
                  supports=None, samples=41, profiles_in=None, connections="pinned", bottom_total_load_lbf=0.0):
    """Solve hinges at every analysis-segment endpoint.

    depths_in is a scalar or {piece_id: depth} mapping; all edges of a board
    use the same section. load_basis='horizontal' converts q to q*|dx|/L on
    each slope. 'member_length' applies the stated lb/ft of actual roof edge.
    supports optionally overrides the (left pin node, right vertical roller).
    Returns JSON-compatible displacements, reactions and full moment curves,
    including exact interior extrema (not just sampled peaks).
    """
    material = material or BeechMaterial()
    if connections != "pinned":
        raise ValueError("Only connections='pinned' is supported")
    _positive(thickness_in, "thickness_in")
    if not isfinite(line_load_plf) or line_load_plf < 0:
        raise ValueError("line_load_plf must be finite and nonnegative")
    if load_basis not in ("horizontal", "member_length"):
        raise ValueError("load_basis must be 'horizontal' or 'member_length'")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise ValueError("samples must be an integer >= 2")
    if frame.units != "ft":
        raise ValueError("Frame geometry must be in feet")
    xy = np.asarray(frame.nodes, dtype=float) * 12
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.all(np.isfinite(xy)):
        raise ValueError("Frame nodes must be finite 2D coordinates")
    piece_ids = {p["id"] for p in frame.pieces}
    depths = dict(depths_in) if isinstance(depths_in, dict) else {p: depths_in for p in piece_ids}
    if set(depths) != piece_ids:
        raise ValueError("depths_in must contain exactly the frame's piece IDs")
    for value in depths.values():
        _positive(value, "piece depth")
    left, right = support_nodes(frame) if supports is None else supports
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or
           not 0 <= i < len(xy) for i in (left, right)) or left == right:
        raise ValueError("supports must identify two distinct valid nodes")
    load_case = gravity_member_loads(frame, line_load_plf=line_load_plf, load_basis=load_basis,
                                     bottom_total_load_lbf=bottom_total_load_lbf, supports=(left, right))
    ndof = 2 * len(xy)
    stiffness, force = np.zeros((ndof, ndof)), np.zeros(ndof)
    elements = []
    for index, member in enumerate(frame.members):
        u, v = member["start"], member["end"]
        dx, dy = xy[v] - xy[u]
        length = float(np.hypot(dx, dy))
        _positive(length, "member length")
        c, s = dx / length, dy / length
        depth = depths[member["piece_id"]]
        area, inertia = thickness_in * depth, thickness_in * depth**3 / 12
        q = -line_load_plf / 12 if member["role"] == "top_chord" else 0.0
        if load_basis == "horizontal":
            q *= abs(c)
        if bottom_total_load_lbf > 0:
            q = -load_case["members"][index]["vertical_load_plf_member"]/12
        if profiles_in is None:
            k, transform, load, qx, qy = _element(length, c, s, area, inertia,
                                                material.elastic_modulus_psi, q)
        else:
            piece = next(p for p in frame.pieces if p["id"] == member["piece_id"])
            start, end = _piece_coordinates(frame, member, piece)
            k, transform, load, qx, qy = _profile_element(
                length, c, s, thickness_in, material.elastic_modulus_psi, q,
                profiles_in[piece["id"]], start, end)
        # Condense each segment's independent end rotations, including its
        # distributed-load terms. Two ideal hinges leave only axial nodal
        # stiffness, while distributed loads still cause local bending.
        trans, rot = [0, 1, 3, 4], [2, 5]
        condensed_load = load[trans]-k[np.ix_(trans, rot)] @ np.linalg.solve(k[np.ix_(rot, rot)], load[rot])
        condensed_k = np.zeros((4, 4))
        condensed_k[np.ix_([0, 2], [0, 2])] = k[0, 0]*np.array([[1, -1], [-1, 1]])
        translation_transform = transform[np.ix_(trans, trans)]
        dofs = np.array([2*u, 2*u+1, 2*v, 2*v+1])
        stiffness[np.ix_(dofs, dofs)] += translation_transform.T @ condensed_k @ translation_transform
        force[dofs] += translation_transform.T @ condensed_load
        elements.append((member, length, k, transform, load, qx, qy, dofs, q))
    fixed = np.array([2*left, 2*left+1, 2*right+1])
    free = np.setdiff1d(np.arange(ndof), fixed)
    reduced = stiffness[np.ix_(free, free)]
    diagonal = np.diag(reduced)
    if np.any(diagonal <= 0):
        raise UnstableFrameError("Unrestrained or disconnected frame degree of freedom")
    # Diagonal scaling keeps the stiffness system well conditioned.
    scale = np.sqrt(diagonal)
    scaled = reduced / np.outer(scale, scale)
    eigenvalues = np.linalg.eigvalsh(scaled)
    mechanisms = int(np.count_nonzero(eigenvalues <= 1e-10))
    if mechanisms:
        raise UnstableFrameError(f"Pin-connected mechanism: {mechanisms} unrestrained mode(s) after supports")
    try:
        np.linalg.cholesky(scaled)
        displacement = np.zeros(ndof)
        displacement[free] = np.linalg.solve(scaled, force[free] / scale) / scale
    except np.linalg.LinAlgError as exc:
        raise UnstableFrameError("Frame is unstable or its stiffness is singular") from exc
    reaction = stiffness @ displacement - force
    residual = float(np.max(np.abs(reaction[free])))
    if residual > 1e-7 * max(1.0, float(np.max(np.abs(force)))):
        raise ValueError("Frame solution did not satisfy free-DOF equilibrium")
    results = []
    for index, (member, length, k, transform, load, qx, qy, dofs, q) in enumerate(elements):
        global_displacement = np.zeros(6)
        global_displacement[[0, 1, 3, 4]] = displacement[dofs]
        local_displacement = transform @ global_displacement
        local_displacement[[2, 5]] = np.linalg.solve(
            k[np.ix_([2, 5], [2, 5])], load[[2, 5]]-k[np.ix_([2, 5], [0, 1, 3, 4])] @ local_displacement[[0, 1, 3, 4]])
        end_force = k @ local_displacement-load
        end_force[[2, 5]] = 0
        end_force[[1, 4]] = -qy*length/2
        stations = list(np.linspace(0, length, samples))
        if abs(qy) > 1e-14:
            critical = -end_force[1] / qy
            if 0 < critical < length:
                stations.append(critical)
        x = np.unique(stations)
        moment = (-end_force[2] + end_force[1]*x + qy*x*x/2) / 12
        peak = int(np.argmax(np.abs(moment)))
        results.append({**member, "length_ft": length / 12,
                        "depth_in": float(depths[member["piece_id"]]),
                        "x_ft": (x / 12).tolist(), "moment_lbft": moment.tolist(),
                        "shear_lbf": (end_force[1] + qy*x).tolist(),
                        "axial_lbf": (-end_force[0] - qx*x).tolist(),
                        "end_actions_local": end_force.tolist(),
                        "vertical_load_plf_member": float(-q * 12),
                        "peak_moment_lbft": float(abs(moment[peak])),
                        "peak_x_ft": float(x[peak] / 12),
                        **({"top_load_plf_member": load_case["members"][index]["top_load_plf_member"],
                            "bottom_load_plf_member": load_case["members"][index]["bottom_load_plf_member"]}
                           if bottom_total_load_lbf > 0 else {}),
                        "end_rotations_rad": local_displacement[[2, 5]].tolist()})
    nodal_displacements = [[float(u), float(v), None] for u, v in displacement.reshape(-1, 2)]
    nodal_reactions = np.column_stack((reaction.reshape(-1, 2), np.zeros(len(xy)))).tolist()
    nodal_loads = np.column_stack((force.reshape(-1, 2), np.zeros(len(xy)))).tolist()
    return {"supports": {"left_pin": int(left), "right_roller": int(right)},
            "depths_in": {p: float(d) for p, d in depths.items()},
            "thickness_in": thickness_in, "material": asdict(material),
            "line_load_plf": line_load_plf, "load_basis": load_basis,
            "connection_model": "hinges at every analysis-segment endpoint; independent end rotations; zero end moments",
            "displacements_in_rad": nodal_displacements,
            "reactions_lbf_lbin": nodal_reactions,
            "applied_nodal_loads_lbf_lbin": nodal_loads,
            "total_gravity_lbf": float(-force[1::2].sum()),
            **({key: value for key, value in load_case.items() if key != "members"}
               if bottom_total_load_lbf > 0 else {}),
            "connections": "pinned", "connection_model_id": "all_segment_endpoints_pinned",
            "node_rotation_note": "No shared nodal rotation; see each member's end_rotations_rad",
            "free_dof_residual": residual, "members": results,
            "peak_moment_lbft": max(m["peak_moment_lbft"] for m in results)}


def size_uniform_frame_boards(frame, *, thickness_in=1.5, min_depth_in=3.5,
                      material=None, line_load_plf=80.0, load_basis="horizontal",
                      supports=None, tolerance=1e-5, max_iterations=400, connections="pinned", bottom_total_load_lbf=0.0):
    """Iterate EI and bending demands to a consistent depth for each board.

    h >= max(min_depth, sqrt(6 Mmax/(t Fb))). The stock floor prevents
    zero-moment ties/webs disappearing; it is NOT an axial capacity check.
    A damped fixed-point iteration is a conditional bending sizing, not a global
    minimum-volume optimization. Failure to converge raises, never exports a
    purported final design. Final curves are solved with the returned sections.
    """
    material = material or BeechMaterial()
    _positive(min_depth_in, "min_depth_in")
    _positive(tolerance, "tolerance")
    if tolerance > 0.01:
        raise ValueError("tolerance must not exceed 0.01")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    depths = {p["id"]: max(7.25, min_depth_in) for p in frame.pieces}
    for iteration in range(1, max_iterations + 1):
        analysis = analyze_frame(frame, depths, thickness_in=thickness_in, material=material,
                                 line_load_plf=line_load_plf, load_basis=load_basis, supports=supports,
                                 connections=connections, bottom_total_load_lbf=bottom_total_load_lbf)
        peaks = {p: 0.0 for p in depths}
        for member in analysis["members"]:
            p = member["piece_id"]
            peaks[p] = max(peaks[p], member["peak_moment_lbft"])
        required = {p: required_board_depth(m, thickness_in, material.bending_stress_psi)
                    for p, m in peaks.items()}
        # Tiny numerical margin permits a strict final capacity check.
        target = {p: max(min_depth_in, d * (1 + 2*tolerance)) for p, d in required.items()}
        change = max(abs(target[p] - depths[p]) / target[p] for p in depths)
        utilization = {p: peaks[p] / bending_capacity_lbft(depths[p], thickness_in,
                                                         material.bending_stress_psi)
                       for p in depths}
        if change <= tolerance and max(utilization.values()) <= 1:
            boards = [{**p, "thickness_in": thickness_in,
                       "depth_in": depths[p["id"]], "width_in": depths[p["id"]],
                       "bending_only_min_depth_in": required[p["id"]],
                       "peak_moment_lbft": peaks[p["id"]],
                       "capacity_lbft": bending_capacity_lbft(depths[p["id"]], thickness_in,
                                                               material.bending_stress_psi),
                       "bending_utilization": utilization[p["id"]]}
                      for p in frame.pieces]
            return {"analysis": analysis, "boards": boards, "iterations": iteration,
                    "relative_depth_residual": change, "min_depth_in": min_depth_in,
                    "scope": "bending only; stock floor; pin-ended segments; not construction design"}
        depths = {p: 0.5 * depths[p] + 0.5 * target[p] for p in depths}
    raise RuntimeError(f"Board sizing failed to converge after {max_iterations} iterations")


def size_frame_boards(frame, **kwargs):
    """Backward-compatible name for Version 0, size_uniform_frame_boards()."""
    return size_uniform_frame_boards(frame, **kwargs)


def _piece_coordinates(frame, member, piece):
    """Directed edge ends as distances along the original continuous board."""
    origin = np.asarray(piece["start"], dtype=float)
    tangent = np.asarray(piece["end"], dtype=float) - origin
    tangent /= np.linalg.norm(tangent)
    return tuple(float(np.clip(np.dot(np.asarray(frame.nodes[member[key]])-origin, tangent),
                               0, piece["length_ft"])) for key in ("start", "end"))


_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(10)


def _profile_element(length, c, s, thickness, elastic_modulus, q_global_y,
                     profile, start_ft, end_ft):
    """Elastic force-based beam: integrate section flexibility and UDL effects.

    Basic forces are N at the right end and the two nodal end moments. Their
    equilibrium fields are N(x)=N+qx(L-x) and
    M(x)=-(1-x/L)m_left+(x/L)m_right+qy*x*(x-L)/2.
    Integrating 1/EA and 1/EI gives the exact element flexibility up to Gaussian
    quadrature. Integration is split at every piecewise-linear profile knot.
    Consistent distributed-load end moments also depend on the profile.
    """
    profile_x = np.asarray(profile["x_ft"])
    profile_h = np.asarray(profile["depth_in"])
    interior = (profile_x-start_ft)/(end_ft-start_ft)*length
    breaks = np.r_[0, interior[(interior > 1e-9) & (interior < length-1e-9)], length]
    breaks = np.unique(breaks)
    half = np.diff(breaks)/2
    x = ((breaks[:-1]+breaks[1:])[:, None]/2 + half[:, None]*_GAUSS_X).ravel()
    weights = (half[:, None]*_GAUSS_W).ravel()
    z = x/length
    h = np.interp(start_ft+z*(end_ft-start_ft), profile_x, profile_h)
    inverse_ea = 1/(elastic_modulus*thickness*h)
    inverse_ei = 12/(elastic_modulus*thickness*h**3)
    qx, qy = s*q_global_y, c*q_global_y
    shape = np.vstack((-(1-z), z))
    flexibility = np.zeros((3, 3))
    flexibility[0, 0] = np.sum(weights*inverse_ea)
    flexibility[1:, 1:] = (shape*(weights*inverse_ei)) @ shape.T
    particular_m = qy*x*(x-length)/2
    load_deformation = np.r_[np.sum(weights*inverse_ea*qx*(length-x)),
                              shape @ (weights*inverse_ei*particular_m)]
    basic = np.array([[-1, 0, 0, 1, 0, 0],
                      [0, 1/length, 1, 0, -1/length, 0],
                      [0, 1/length, 0, 0, -1/length, 1]])
    solved = np.linalg.solve(flexibility, np.column_stack((basic, load_deformation)))
    k = basic.T @ solved[:, :6]
    particular_end = np.array([-qx*length, -qy*length/2, 0, 0, -qy*length/2, 0])
    load = basic.T @ solved[:, 6] - particular_end
    transform = np.zeros((6, 6))
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    transform[:3, :3] = transform[3:, 3:] = rotation
    return k, transform, load, qx, qy


def _validate_profiles(frame, profiles_in):
    if not isinstance(profiles_in, dict) or set(profiles_in) != {p["id"] for p in frame.pieces}:
        raise ValueError("profiles_in must map exactly the frame's piece IDs to profiles")
    profiles = {}
    for piece in frame.pieces:
        profile = profiles_in[piece["id"]]
        x, h = np.asarray(profile["x_ft"], dtype=float), np.asarray(profile["depth_in"], dtype=float)
        if (x.ndim != 1 or h.shape != x.shape or len(x) < 2 or
                not np.all(np.isfinite(x)) or not np.all(np.isfinite(h)) or
                np.any(h <= 0) or np.any(np.diff(x) <= 0) or
                abs(x[0]) > 1e-9 or abs(x[-1]-piece["length_ft"]) > 1e-6):
            raise ValueError("Profile stations must increase from 0 to board length with positive finite depths")
        profiles[piece["id"]] = {"x_ft": x.tolist(), "depth_in": h.tolist()}
    return profiles


def analyze_shaped_frame(frame, profiles_in, *, thickness_in=1.5, material=None,
                         line_load_plf=80.0, load_basis="horizontal", supports=None,
                         samples=41, connections="pinned", bottom_total_load_lbf=0.0):
    """Version 1 analysis of continuous piecewise-linear board depths.

    profiles_in = {piece_id: {'x_ft': [...], 'depth_in': [...]}}. Coordinates run
    from the piece's original start to end, independent of edge orientation.
    Profile stations introduce no new joints, hinges, stock pieces or offsets.
    connections='pinned' releases every existing analysis segment's end moments.
    """
    profiles = _validate_profiles(frame, profiles_in)
    result = _solve_frame(frame, {p: max(v["depth_in"]) for p, v in profiles.items()},
                          thickness_in=thickness_in, material=material,
                          line_load_plf=line_load_plf, load_basis=load_basis,
                          supports=supports, samples=samples, profiles_in=profiles, connections=connections,
                          bottom_total_load_lbf=bottom_total_load_lbf)
    result["depth_profiles_in"] = profiles
    result["section_model"] = "piecewise-linear depth; depths_in is the maximum-depth summary only"
    return result


def _moment_polynomial(frame, member):
    """M(x)=a+b*x+c*x² in lb-ft, with x in feet along the analysis edge."""
    dx = frame.nodes[member["end"]][0]-frame.nodes[member["start"]][0]
    return (-member["end_actions_local"][2]/12, member["end_actions_local"][1],
            -member["vertical_load_plf_member"]*dx/member["length_ft"]/2)


def _profile_utilizations(frame, analysis, profiles, thickness, bending_stress, *,
                          return_corrections=False, margin=0.0):
    """Exact continuous bending stress extrema for quadratic M / linear h².

    On each profile interval, stationary stress satisfies M'h - 2Mh' = 0,
    which is linear in x. Check its root AND both interval endpoints, on both
    sides of every joint. This prevents missed violations between stations.
    """
    pieces = {p["id"]: p for p in frame.pieces}
    peaks = {p: 0.0 for p in profiles}
    corrections = {p: np.ones(len(v["x_ft"])) for p, v in profiles.items()} if return_corrections else None
    for member in analysis["members"]:
        pid = member["piece_id"]
        profile = profiles[pid]
        start, end = _piece_coordinates(frame, member, pieces[pid])
        length = member["length_ft"]
        local = (np.asarray(profile["x_ft"])-start)/(end-start)*length
        breaks = np.unique(np.r_[0, local[(local > 1e-9) & (local < length-1e-9)], length])
        a, b, c = _moment_polynomial(frame, member)
        for lo, hi in zip(breaks[:-1], breaks[1:]):
            positions = start + np.array([lo, hi])/length*(end-start)
            h_lo, h_hi = np.interp(positions, profile["x_ft"], profile["depth_in"])
            slope = (h_hi-h_lo)/(hi-lo)
            intercept = h_lo-slope*lo
            numerator, denominator = b*intercept-2*a*slope, 2*c*intercept-b*slope
            stations = [lo, hi]
            if abs(denominator) > 1e-14:
                root = -numerator/denominator
                if lo < root < hi:
                    stations.append(root)
            x = np.array(stations)
            h = intercept+slope*x
            ratio = 72*np.abs(a+b*x+c*x*x)/(thickness*bending_stress*h*h)
            peak = float(np.max(ratio))
            peaks[pid] = max(peaks[pid], peak)
            if return_corrections:
                index = int(np.clip(np.searchsorted(profile["x_ft"], np.mean(positions))-1,
                                    0, len(profile["x_ft"])-2))
                corrections[pid][index:index+2] = np.maximum(
                    corrections[pid][index:index+2], peak**0.5*(1+margin))
    return (peaks, corrections) if return_corrections else peaks


def _profile_targets(frame, analysis, profiles, thickness, bending_stress, floor, tolerance):
    """Interpolate pointwise demands, then envelope inter-station stress peaks."""
    pieces = {p["id"]: p for p in frame.pieces}
    targets = {p: {"x_ft": list(v["x_ft"]), "depth_in": np.full(len(v["x_ft"]), floor)}
               for p, v in profiles.items()}
    for member in analysis["members"]:
        pid = member["piece_id"]
        start, end = _piece_coordinates(frame, member, pieces[pid])
        station = np.asarray(targets[pid]["x_ft"])
        local = (station-start)/(end-start)*member["length_ft"]
        mask = (local >= -1e-7) & (local <= member["length_ft"]+1e-7)
        x = np.clip(local[mask], 0, member["length_ft"])
        a, b, c = _moment_polynomial(frame, member)
        demand = required_board_depth(a+b*x+c*x*x, thickness, bending_stress)*(1+2*tolerance)
        targets[pid]["depth_in"][mask] = np.maximum(targets[pid]["depth_in"][mask], demand)
    _, corrections = _profile_utilizations(frame, analysis, targets, thickness, bending_stress,
                                           return_corrections=True, margin=2*tolerance)
    # Interpolating sqrt(|M|) can cut below the true demand between stations.
    # Raise BOTH endpoints of each violating interval. Shared vertices take the
    # largest neighboring uplift, so every corrected interval is feasible and
    # a local interpolation error does not unnecessarily deepen the whole board.
    for pid, target in targets.items():
        target["depth_in"] = (target["depth_in"]*corrections[pid]).tolist()
    return targets


def _profile_volume(profile, thickness):
    x, h = np.asarray(profile["x_ft"]), np.asarray(profile["depth_in"])
    return float(np.sum(np.diff(x)*(h[:-1]+h[1:])/2))*12*thickness


def size_shaped_frame_boards(frame, *, thickness_in=1.5, min_depth_in=3.5,
                             material=None, line_load_plf=80.0, load_basis="horizontal",
                             supports=None, profile_stations=25, tolerance=1e-4,
                             max_iterations=800, connections="pinned", bottom_total_load_lbf=0.0):
    """Version 1: damped fully stressed sizing of longitudinal depth profiles.

    Warm-start with Version 0, then update local h(x) from the reanalysed moment
    field. Profiles include regular stations and every actual geometry joint.
    A force-based elastic element integrates variable EA/EI. Every iteration
    checks continuous stress extrema, not just sampled peaks. The result is a
    feasible fixed point of a discretized sizing heuristic, not a volume optimum.
    """
    material = material or BeechMaterial()
    if isinstance(profile_stations, bool) or not isinstance(profile_stations, int) or profile_stations < 3:
        raise ValueError("profile_stations must be an integer >= 3")
    _positive(tolerance, "tolerance")
    if tolerance > 0.01:
        raise ValueError("tolerance must not exceed 0.01")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    baseline = size_uniform_frame_boards(frame, thickness_in=thickness_in, min_depth_in=min_depth_in,
                                         material=material, line_load_plf=line_load_plf,
                                         load_basis=load_basis, supports=supports, connections=connections,
                                         bottom_total_load_lbf=bottom_total_load_lbf)
    profiles = {}
    for board in baseline["boards"]:
        knots = list(np.linspace(0, board["length_ft"], profile_stations))
        for member in frame.members:
            if member["piece_id"] == board["id"]:
                knots.extend(_piece_coordinates(frame, member, board))
        knots.sort()
        distinct = [knots[0]]
        for x in knots[1:]:
            if x-distinct[-1] > 1e-7:
                distinct.append(x)
        distinct[0], distinct[-1] = 0.0, board["length_ft"]
        profiles[board["id"]] = {"x_ft": distinct, "depth_in": [board["depth_in"]]*len(distinct)}
    history = []
    uniform_volume = sum(b["thickness_in"]*b["depth_in"]*b["length_ft"]*12 for b in baseline["boards"])
    for iteration in range(1, max_iterations+1):
        analysis = analyze_shaped_frame(frame, profiles, thickness_in=thickness_in, material=material,
                                        line_load_plf=line_load_plf, load_basis=load_basis, supports=supports,
                                        connections=connections, bottom_total_load_lbf=bottom_total_load_lbf)
        target = _profile_targets(frame, analysis, profiles, thickness_in,
                                   material.bending_stress_psi, min_depth_in, tolerance)
        change = max(float(np.max(np.abs(np.asarray(target[p]["depth_in"])-v["depth_in"])
                                  / np.asarray(target[p]["depth_in"]))) for p, v in profiles.items())
        utilization = _profile_utilizations(frame, analysis, profiles, thickness_in, material.bending_stress_psi)
        volume = sum(_profile_volume(v, thickness_in) for v in profiles.values())
        history.append({"iteration": iteration, "volume_in3": volume,
                        "relative_depth_residual": change, "max_bending_utilization": max(utilization.values())})
        if change <= tolerance and max(utilization.values()) <= 1:
            boards = []
            for piece in frame.pieces:
                pid = piece["id"]
                profile = profiles[pid]
                depth = max(profile["depth_in"])
                piece_volume = _profile_volume(profile, thickness_in)
                moment = max(m["peak_moment_lbft"] for m in analysis["members"] if m["piece_id"] == pid)
                boards.append({**piece, "thickness_in": thickness_in, "depth_in": depth, "width_in": depth,
                               "min_profile_depth_in": min(profile["depth_in"]),
                               "profile_x_ft": profile["x_ft"], "profile_depth_in": profile["depth_in"],
                               "peak_moment_lbft": moment, "bending_utilization": utilization[pid],
                               "volume_in3": piece_volume, "volume_board_ft": piece_volume/144,
                               "blank_volume_in3": depth*thickness_in*piece["length_ft"]*12})
            return {"analysis": analysis, "boards": boards, "iterations": iteration,
                    "relative_depth_residual": change, "min_depth_in": min_depth_in,
                    "sizing": "shaped", "profile_stations": profile_stations,
                    "algorithm": "damped fully stressed fixed-point iteration (relaxation 0.3)",
                    "volume_in3": volume, "uniform_volume_in3": uniform_volume,
                    "volume_change_percent": 100*(volume/uniform_volume-1),
                    "uniform_max_depth_in": max(b["depth_in"] for b in baseline["boards"]),
                    "history": history,
                    "scope": "bending only; piecewise-linear symmetric depth profiles; not a volume optimum"}
        profiles = {p: {"x_ft": v["x_ft"],
                         "depth_in": (0.7*np.asarray(v["depth_in"])+0.3*np.asarray(target[p]["depth_in"])).tolist()}
                    for p, v in profiles.items()}
    raise RuntimeError(f"Shaped board sizing failed to converge after {max_iterations} iterations")
