"""Parametric, planar roof-frame centreline geometry (coordinates in feet).

These are geometric catalogue specimens, not engineered truss designs.
Intersections are joints. Analysis edges retain their original continuous piece ID;
inserting a joint does not silently turn a long chord into short stock pieces.
"""

from dataclasses import asdict, dataclass
from math import hypot, isfinite


@dataclass
class Frame:
    function: str
    parameters: dict
    nodes: list
    members: list
    pieces: list
    units: str = "ft"

    def to_dict(self):
        return asdict(self)


def _positive(value, name):
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _ratio(value, name, low=0, high=1):
    if not isfinite(value) or not low < value < high:
        raise ValueError(f"{name} must be between {low} and {high}, exclusively")


def _panels(value, minimum=2, even=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (even and value % 2):
        raise ValueError(f"panels must be an {'even ' if even else ''}integer >= {minimum}")


def _roof(x, apex=0.5):
    return x / apex if x <= apex else (1 - x) / (1 - apex)


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def _make(name, span, height, top, bottom, webs=(), extra=(), **parameters):
    """Build in unit coordinates, split at all joints, then scale to feet."""
    _positive(span, "span_ft")
    _positive(height, "peak_height_ft")
    raw = []
    for points, role in [(top, "top_chord"), (bottom, "bottom_chord")]:
        raw.extend((a, b, role) for a, b in zip(points, points[1:]))
    raw.extend((a, b, "web") for a, b in webs)
    raw.extend(extra)
    # Remove coincident, identical pieces; do not retain zero-length members.
    unique = {}
    for a, b, role in raw:
        a, b = tuple(a), tuple(b)
        if hypot(*_sub(b, a)) > 1e-10:
            unique.setdefault(tuple(sorted((a, b))), (a, b, role))
    raw = list(unique.values())
    cuts = [{0.0, 1.0} for _ in raw]
    for i, (a, b, _) in enumerate(raw):
        r = _sub(b, a)
        for j in range(i + 1, len(raw)):
            c, d, _ = raw[j]
            s, ca = _sub(d, c), _sub(c, a)
            den = _cross(r, s)
            if abs(den) > 1e-10:
                t, u = _cross(ca, s) / den, _cross(ca, r) / den
                if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
                    cuts[i].add(round(max(0, min(1, t)), 10))
                    cuts[j].add(round(max(0, min(1, u)), 10))
            elif abs(_cross(ca, r)) < 1e-10:
                # Collinear endpoints: split where a shorter member terminates.
                for k, origin, direction, points in [(i, a, r, [c, d]), (j, c, s, [a, b])]:
                    rr = sum(v * v for v in direction)
                    for p in points:
                        t = sum(v * w for v, w in zip(_sub(p, origin), direction)) / rr
                        if 0 < t < 1:
                            cuts[k].add(round(t, 10))
    node_ids, nodes, edges, pieces = {}, [], {}, []

    def node(p):
        key = tuple(round(v, 8) for v in p)
        if key not in node_ids:
            node_ids[key] = len(nodes)
            nodes.append([key[0] * span, key[1] * height])
        return node_ids[key]

    for piece_id, ((a, b, role), ts) in enumerate(zip(raw, cuts)):
        start, end = [a[0] * span, a[1] * height], [b[0] * span, b[1] * height]
        length = hypot(*_sub(end, start))
        pieces.append({"id": piece_id, "start": start, "end": end, "role": role,
                       "length_ft": length, "exceeds_16ft": length > 16 + 1e-9})
        ids = [node((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))) for t in sorted(ts)]
        for u, v in zip(ids, ids[1:]):
            key = tuple(sorted((u, v)))
            if u == v:
                continue
            if key in edges:
                raise ValueError(f"Overlapping pieces in {name}: {piece_id}")
            edges[key] = {"start": u, "end": v, "role": role, "piece_id": piece_id,
                          "length_ft": hypot(*_sub(nodes[v], nodes[u]))}
    return Frame(name, {"span_ft": span, "peak_height_ft": height, **parameters},
                 nodes, list(edges.values()), pieces)


TRIANGLE = [(0, 0), (0.5, 1), (1, 0)]
TIE = [(0, 0), (1, 0)]


def king_post(span_ft, peak_height_ft):
    return _make("king_post", span_ft, peak_height_ft, TRIANGLE, TIE, [((0.5, 0), (0.5, 1))])


def strutted_king_post(span_ft, peak_height_ft, strut_fraction=0.25):
    _ratio(strut_fraction, "strut_fraction", 0, 0.5)
    webs = [((0.5, 0), (0.5, 1))]
    webs += [((0.5, 0), (x, _roof(x))) for x in (strut_fraction, 1 - strut_fraction)]
    return _make("strutted_king_post", span_ft, peak_height_ft, TRIANGLE, TIE, webs,
                 strut_fraction=strut_fraction)


def queen_post(span_ft, peak_height_ft, post_fraction=0.3):
    _ratio(post_fraction, "post_fraction", 0, 0.5)
    a, b, y = post_fraction, 1 - post_fraction, 2 * post_fraction
    webs = [((a, 0), (a, y)), ((b, 0), (b, y)), ((a, y), (b, y))]
    return _make("queen_post", span_ft, peak_height_ft, TRIANGLE, TIE, webs,
                 post_fraction=post_fraction)


def fink(span_ft, peak_height_ft, subdivisions=1):
    """W web; a second subdivision inserts a smaller W in each outer bay."""
    if subdivisions not in (1, 2) or isinstance(subdivisions, bool):
        raise ValueError("subdivisions must be 1 or 2")
    webs = [((0.25, 0.5), (1 / 3, 0)), ((1 / 3, 0), (0.5, 1)),
            ((0.5, 1), (2 / 3, 0)), ((2 / 3, 0), (0.75, 0.5))]
    if subdivisions == 2:
        webs += [((0.125, 0.25), (1 / 6, 0)), ((1 / 6, 0), (0.25, 0.5)),
                 ((0.75, 0.5), (5 / 6, 0)), ((5 / 6, 0), (0.875, 0.25)),
                 ((5 / 12, 0.5), (0.5, 0)), ((0.5, 0), (7 / 12, 0.5))]
    return _make("fink", span_ft, peak_height_ft, TRIANGLE, TIE, webs,
                 subdivisions=subdivisions)


def howe(span_ft, peak_height_ft, panels=4):
    _panels(panels, 4, even=True)
    xs = [i / panels for i in range(panels + 1)]
    webs = [((x, 0), (x, _roof(x))) for x in xs[1:-1]]
    for i in range(1, panels - 1):
        left, right = xs[i:i + 2]
        webs.append(((left, _roof(left)), (right, 0)) if right <= 0.5 else
                    ((left, 0), (right, _roof(right))))
    return _make("howe", span_ft, peak_height_ft, TRIANGLE, TIE, webs, panels=panels)


def fan(span_ft, peak_height_ft):
    webs = [((0.3, 0), p) for p in [(0.15, 0.3), (0.3, 0.6), (0.5, 1)]]
    webs += [((0.7, 0), p) for p in [(0.5, 1), (0.7, 0.6), (0.85, 0.3)]]
    return _make("fan", span_ft, peak_height_ft, TRIANGLE, TIE, webs)


def modified_queen_post(span_ft, peak_height_ft):
    webs = [((0.5, 0), (0.5, 1)), ((0.3, 0), (0.3, 0.6)), ((0.7, 0), (0.7, 0.6)),
            ((0.3, 0), (0.15, 0.3)), ((0.7, 0), (0.85, 0.3)),
            ((0.3, 0.6), (0.5, 0)), ((0.5, 0), (0.7, 0.6))]
    return _make("modified_queen_post", span_ft, peak_height_ft, TRIANGLE, TIE, webs)


def attic(span_ft, peak_height_ft, room_width=0.42, room_height=0.5):
    _ratio(room_width, "room_width")
    _ratio(room_height, "room_height", 0, 1 - room_width)
    a, b, y = (1 - room_width) / 2, (1 + room_width) / 2, room_height
    webs = [((a, 0), (a, 2 * a)), ((b, 0), (b, 2 * a)),
            ((y / 2, y), (1 - y / 2, y)), ((0.5, y), (0.5, 1)),
            ((a / 2, a), (a, 0)), ((b, 0), (1 - a / 2, a))]
    return _make("attic", span_ft, peak_height_ft, TRIANGLE, TIE, webs,
                 room_width=room_width, room_height=room_height)


def asymmetric(span_ft, peak_height_ft, apex_fraction=0.65, panels=5):
    _ratio(apex_fraction, "apex_fraction", 0.1, 0.9)
    _panels(panels, 3)
    xs = sorted(set([i / panels for i in range(1, panels)] + [apex_fraction]))
    webs = [((x, 0), (x, _roof(x, apex_fraction))) for x in xs]
    webs += [((a, 0), (b, _roof(b, apex_fraction))) for a, b in zip(xs, xs[1:])]
    return _make("asymmetric", span_ft, peak_height_ft,
                 [(0, 0), (apex_fraction, 1), (1, 0)], TIE, webs,
                 apex_fraction=apex_fraction, panels=panels)


def hip(span_ft, peak_height_ft, plateau_width=0.4):
    _ratio(plateau_width, "plateau_width")
    a, b = (1 - plateau_width) / 2, (1 + plateau_width) / 2
    webs = [((a, 0), (a, 1)), ((b, 0), (b, 1)), ((0.5, 0), (0.5, 1)),
            ((a, 1), (0.5, 0)), ((0.5, 0), (b, 1)),
            ((a / 2, 0.5), (a, 0)), ((b, 0), (1 - a / 2, 0.5))]
    return _make("hip", span_ft, peak_height_ft, [(0, 0), (a, 1), (b, 1), (1, 0)],
                 TIE, webs, plateau_width=plateau_width)


def diamond_web(span_ft, peak_height_ft):
    webs = [((0.25, 0.5), (0.5, 0)), ((0.5, 0), (0.75, 0.5)),
            ((0.25, 0.5), (0.75, 0.5)), ((0.5, 0), (0.5, 1))]
    return _make("diamond_web", span_ft, peak_height_ft, TRIANGLE, TIE, webs)


def gable(span_ft, peak_height_ft, panels=10):
    _panels(panels, 2, even=True)
    webs = [((i / panels, 0), (i / panels, _roof(i / panels))) for i in range(1, panels)]
    return _make("gable", span_ft, peak_height_ft, TRIANGLE, TIE, webs, panels=panels)


def raised_tie(span_ft, peak_height_ft, tie_rise=0.3):
    _ratio(tie_rise, "tie_rise", 0, 0.8)
    a, b = tie_rise / 2, 1 - tie_rise / 2
    c, d = a + (b - a) / 3, a + 2 * (b - a) / 3
    webs = [((c, tie_rise), (0.5, 1)), ((d, tie_rise), (0.5, 1)),
            ((c, tie_rise), ((a + c) / 2, _roof((a + c) / 2))),
            ((d, tie_rise), ((b + d) / 2, _roof((b + d) / 2)))]
    return _make("raised_tie", span_ft, peak_height_ft, TRIANGLE,
                 [(a, tie_rise), (b, tie_rise)], webs, tie_rise=tie_rise)


def scissor(span_ft, peak_height_ft, ceiling_rise=0.45, braced=True):
    _ratio(ceiling_rise, "ceiling_rise")
    webs = [((0.5, ceiling_rise), (0.5, 1))]
    if braced:
        webs += [((0.25, ceiling_rise / 2), (0.25, 0.5)),
                 ((0.75, ceiling_rise / 2), (0.75, 0.5)),
                 ((0.25, 0.5), (0.75, 0.5))]
        # Keep horizontal webs above the ceiling for all accepted parameters.
        if ceiling_rise >= 0.5:
            raise ValueError("braced scissor requires ceiling_rise < 0.5")
    return _make("scissor", span_ft, peak_height_ft, TRIANGLE,
                 [(0, 0), (0.5, ceiling_rise), (1, 0)], webs,
                 ceiling_rise=ceiling_rise, braced=braced)


def scissor_crossed(span_ft, peak_height_ft, crossing_rise=0.4, braced=False):
    _ratio(crossing_rise, "crossing_rise", 0.1, 0.7)
    x = 1 / (1 + crossing_rise)
    left, right = (1 - x, 2 * (1 - x)), (x, 2 * (1 - x))
    webs = [((0, 0), right), ((1, 0), left)]
    if braced:
        webs += [((0.5, crossing_rise), (0.5, 1)), (left, right)]
    return _make("scissor_crossed", span_ft, peak_height_ft, TRIANGLE, [], webs,
                 crossing_rise=crossing_rise, braced=braced)


def cathedral(span_ft, peak_height_ft, vault_position=0.72, vault_rise=0.35):
    _ratio(vault_position, "vault_position", 0.5, 0.9)
    _ratio(vault_rise, "vault_rise", 0, _roof(vault_position))
    p = (vault_position, vault_rise)
    webs = [((0.3, vault_rise * 0.3 / vault_position), (0.5, 1)),
            ((0.3, vault_rise * 0.3 / vault_position), (0.18, 0.36)),
            (p, (0.5, 1)), (p, (0.85, 0.3))]
    return _make("cathedral", span_ft, peak_height_ft, TRIANGLE, [(0, 0), p, (1, 0)],
                 webs, vault_position=vault_position, vault_rise=vault_rise)


def coffer(span_ft, peak_height_ft, recess_width=0.4, recess_rise=0.25):
    _ratio(recess_width, "recess_width")
    _ratio(recess_rise, "recess_rise", 0, 1 - recess_width)
    a, b = (1 - recess_width) / 2, (1 + recess_width) / 2
    webs = [((a, recess_rise), (a, 2 * a)), ((b, recess_rise), (b, 2 * a)),
            ((0.5, recess_rise), (0.5, 1)),
            ((a / 2, a), (a, 0)), ((b, 0), (1 - a / 2, a))]
    return _make("coffer", span_ft, peak_height_ft, TRIANGLE,
                 [(0, 0), (a, 0), (a, recess_rise), (b, recess_rise), (b, 0), (1, 0)],
                 webs, recess_width=recess_width, recess_rise=recess_rise)


def studio(span_ft, peak_height_ft, step_position=0.65, step_rise=0.35):
    _ratio(step_position, "step_position", 0.5, 0.85)
    _ratio(step_rise, "step_rise", 0, _roof(step_position))
    a, y = step_position, step_rise
    webs = [((0.3, 0), (0.5, 1)), ((0.18, 0.36), (0.3, 0)),
            ((0.5, 1), (a, y)), ((a, y), (a, _roof(a))),
            (((a + 1) / 2, y / 2), ((a + 1) / 2, _roof((a + 1) / 2)))]
    return _make("studio", span_ft, peak_height_ft, TRIANGLE,
                 [(0, 0), (a, 0), (a, y), (1, 0)], webs,
                 step_position=step_position, step_rise=step_rise)


def cambered(span_ft, peak_height_ft, camber_rise=0.25):
    _ratio(camber_rise, "camber_rise", 0, 0.4)
    y = camber_rise
    webs = [((0.5, y), (0.5, 1)), ((0.5, y), (0.35, 0.7)),
            ((0.5, y), (0.65, 0.7)), ((0.35, 0.7), (0.3, y)),
            ((0.65, 0.7), (0.7, y)), ((0.2, 0.4), (0.3, y)),
            ((0.8, 0.4), (0.7, y))]
    return _make("cambered", span_ft, peak_height_ft, TRIANGLE,
                 [(0, 0), (0.2, y), (0.8, y), (1, 0)], webs, camber_rise=camber_rise)


def purlin_frame(span_ft, peak_height_ft, collar_rise=0.5, tie_extension=0):
    _ratio(collar_rise, "collar_rise")
    if not isfinite(tie_extension) or not 0 <= tie_extension < 0.25:
        raise ValueError("tie_extension must be in [0, 0.25)")
    e, y = tie_extension, collar_rise
    def p(x, z):
        return e + (1 - 2 * e) * x, z
    webs = [(p(0.5, 0), p(0.5, 1)), (p(y / 2, y), p(1 - y / 2, y)),
            (p(y / 2, 0), p(y / 2, y)), (p(1 - y / 2, 0), p(1 - y / 2, y))]
    return _make("purlin_frame", span_ft, peak_height_ft,
                 [p(0, 0), p(0.5, 1), p(1, 0)], TIE, webs,
                 collar_rise=collar_rise, tie_extension=tie_extension)


def extended_tie(span_ft, peak_height_ft, extension=0.15):
    _ratio(extension, "extension", 0, 0.3)
    e, w = extension, 1 - 2 * extension
    def p(x, y):
        return e + w * x, y
    webs = [(p(0.25, 0.5), p(1 / 3, 0)), (p(1 / 3, 0), p(0.5, 1)),
            (p(0.5, 1), p(2 / 3, 0)), (p(2 / 3, 0), p(0.75, 0.5))]
    return _make("extended_tie", span_ft, peak_height_ft,
                 [p(0, 0), p(0.5, 1), p(1, 0)], TIE, webs, extension=extension)


def bobtail(span_ft, peak_height_ft, end_inset=0.15, tie_rise=0.22):
    _ratio(end_inset, "end_inset", 0, 0.3)
    _ratio(tie_rise, "tie_rise", 0, 2 * end_inset)
    a, b, y = end_inset, 1 - end_inset, tie_rise
    webs = [((a, y), (a, 2 * a)), ((b, y), (b, 2 * a)),
            ((0.32, y), (0.5, 1)), ((0.68, y), (0.5, 1)),
            ((0.32, y), (0.24, 0.48)), ((0.68, y), (0.76, 0.48))]
    return _make("bobtail", span_ft, peak_height_ft, TRIANGLE, [(a, y), (b, y)], webs,
                 end_inset=end_inset, tie_rise=tie_rise)


def mono(span_ft, peak_height_ft, panels=3):
    _panels(panels)
    webs = [((i / panels, 0), (i / panels, i / panels)) for i in range(1, panels)]
    webs += [((i / panels, i / panels), ((i + 1) / panels, 0)) for i in range(1, panels)]
    return _make("mono", span_ft, peak_height_ft, [(0, 0), (1, 1)], TIE, webs,
                 extra=[((1, 0), (1, 1), "end_post")], panels=panels)


def mono_fan(span_ft, peak_height_ft):
    webs = [((0.55, 0), (0.25, 0.25)), ((0.55, 0), (0.5, 0.5)),
            ((0.55, 0), (0.75, 0.75))]
    return _make("mono_fan", span_ft, peak_height_ft, [(0, 0), (1, 1)], TIE, webs,
                 extra=[((1, 0), (1, 1), "end_post")])


def mono_hip(span_ft, peak_height_ft, knee_fraction=0.7):
    _ratio(knee_fraction, "knee_fraction")
    k = knee_fraction
    webs = [((k, 0), (k, 1)), ((k, 1), (1, 0))]
    return _make("mono_hip", span_ft, peak_height_ft, [(0, 0), (k, 1), (1, 1)], TIE,
                 webs, extra=[((1, 0), (1, 1), "end_post")], knee_fraction=knee_fraction)


def flat(span_ft, peak_height_ft, panels=6):
    _panels(panels, 2, even=True)
    webs = [((i / panels, 0), (i / panels, 1)) for i in range(1, panels)]
    for i in range(panels):
        a, b = i / panels, (i + 1) / panels
        webs.append(((a, 1), (b, 0)) if i < panels / 2 else ((a, 0), (b, 1)))
    return _make("flat", span_ft, peak_height_ft, [(0, 1), (1, 1)], TIE, webs,
                 extra=[((0, 0), (0, 1), "end_post"), ((1, 0), (1, 1), "end_post")], panels=panels)


def sloping_flat(span_ft, peak_height_ft, depth_ratio=0.35, panels=5):
    _ratio(depth_ratio, "depth_ratio")
    _panels(panels)
    d = depth_ratio
    webs = [((i / panels, (1 - d) * i / panels),
             (i / panels, d + (1 - d) * i / panels)) for i in range(1, panels)]
    webs += [((i / panels, d + (1 - d) * i / panels),
              ((i + 1) / panels, (1 - d) * (i + 1) / panels)) for i in range(panels)]
    return _make("sloping_flat", span_ft, peak_height_ft, [(0, d), (1, 1)],
                 [(0, 0), (1, 1 - d)], webs,
                 extra=[((0, 0), (0, d), "end_post"), ((1, 1 - d), (1, 1), "end_post")],
                 depth_ratio=depth_ratio, panels=panels)


def warren(span_ft, peak_height_ft, panels=6, left_height=0.55):
    _panels(panels, 2, even=True)
    _ratio(left_height, "left_height")
    points = [(i / panels, 0 if i % 2 == 0 else left_height + (1 - left_height) * i / panels)
              for i in range(panels + 1)]
    return _make("warren", span_ft, peak_height_ft, [(0, left_height), (1, 1)], TIE,
                 list(zip(points, points[1:])),
                 extra=[((0, 0), (0, left_height), "end_post"), ((1, 0), (1, 1), "end_post")],
                 panels=panels, left_height=left_height)


def inverted(span_ft, peak_height_ft, knee_fraction=0.55):
    _ratio(knee_fraction, "knee_fraction")
    k = knee_fraction
    webs = [((k, 0), (k, k))]
    return _make("inverted", span_ft, peak_height_ft, [(0, 0), (1, 1)],
                 [(0, 0), (k, 0), (1, 1)], webs, knee_fraction=knee_fraction)


def double_pitch(span_ft, peak_height_ft, knee_fraction=0.25, knee_height=0.35):
    _ratio(knee_fraction, "knee_fraction", 0, 0.5)
    _ratio(knee_height, "knee_height", 0, 2 * knee_fraction)
    a, y = knee_fraction, knee_height
    webs = [((a, 0), (a, y)), ((1 - a, 0), (1 - a, y)), ((0.5, 0), (0.5, 1)),
            ((a, y), (0.5, 0)), ((0.5, 0), (1 - a, y))]
    return _make("double_pitch", span_ft, peak_height_ft,
                 [(0, 0), (a, y), (0.5, 1), (1 - a, y), (1, 0)], TIE, webs,
                 knee_fraction=knee_fraction, knee_height=knee_height)


def gambrel(span_ft, peak_height_ft, knee_fraction=0.22, knee_height=0.7):
    _ratio(knee_fraction, "knee_fraction", 0, 0.5)
    _ratio(knee_height, "knee_height", 2 * knee_fraction, 1)
    a, y = knee_fraction, knee_height
    webs = [((a, 0), (a, y)), ((1 - a, 0), (1 - a, y)),
            ((a, y), (1 - a, y)), ((0.5, y), (0.5, 1)),
            ((a, 0), (0.5, y)), ((0.5, y), (1 - a, 0))]
    return _make("gambrel", span_ft, peak_height_ft,
                 [(0, 0), (a, y), (0.5, 1), (1 - a, y), (1, 0)], TIE, webs,
                 knee_fraction=knee_fraction, knee_height=knee_height)


def collar_truss(span_ft, peak_height_ft, collar_rise=0.5):
    _ratio(collar_rise, "collar_rise")
    y = collar_rise
    webs = [((y / 2, y), (1 - y / 2, y)), ((0.5, y), (0.5, 1))]
    return _make("collar_truss", span_ft, peak_height_ft, TRIANGLE, TIE, webs,
                 collar_rise=collar_rise)


def piggyback(span_ft, peak_height_ft, cap_base=0.65):
    _ratio(cap_base, "cap_base")
    y, a, b = cap_base, cap_base / 2, 1 - cap_base / 2
    webs = [((a, y), (b, y)), ((0.5, y), (0.5, 1)),
            ((a, 0), (a, y)), ((b, 0), (b, y)), ((0.5, 0), (0.5, y)),
            ((a, y), (0.5, 0)), ((0.5, 0), (b, y)),
            ((a / 2, y / 2), (a, 0)), ((b, 0), (1 - a / 2, y / 2))]
    # Explicitly split the roof pieces at the cap assembly boundary.
    return _make("piggyback", span_ft, peak_height_ft,
                 [(0, 0), (a, y), (0.5, 1), (b, y), (1, 0)], TIE, webs, cap_base=cap_base)


def stub(span_ft, peak_height_ft, right_heel=0.4):
    _ratio(right_heel, "right_heel")
    y = right_heel
    webs = [((0.5, 0), (0.5, 1)), ((0.5, 0), (0.25, 0.5)),
            ((0.5, 0), (0.75, (1 + y) / 2)), ((0.75, 0), (0.75, (1 + y) / 2))]
    return _make("stub", span_ft, peak_height_ft, [(0, 0), (0.5, 1), (1, y)], TIE,
                 webs, extra=[((1, 0), (1, y), "end_post")], right_heel=right_heel)


# Source IDs are the supplied local images, not asserted original publishers.
# Labels are retained verbatim, including source spelling. Repeated labels in one
# image are represented once. Parameters distinguish genuine geometric variants.
CATALOGUE = [
    ("king_post", {}, {1: ["King Post"], 3: ["Kingpost"]}),
    ("strutted_king_post", {}, {1: ["Queen Post"], 3: ["Queenpost"]}),
    ("queen_post", {}, {4: ["Queen Post"]}),
    ("fink", {}, {3: ["Fink"], 4: ["Fink"]}),
    ("fink", {"subdivisions": 2}, {3: ["Double Fink"]}),
    ("howe", {}, {3: ["Howe"]}),
    ("howe", {"panels": 6}, {2: ["Double Howe Truss"], 3: ["Double Howe"]}),
    ("fan", {}, {3: ["Fan"], 4: ["Fan"]}),
    ("modified_queen_post", {}, {3: ["Modified Queen Post Truss"]}),
    ("attic", {}, {1: ["Open Plan", "Storage"], 3: ["Attic"], 4: ["Attic"]}),
    ("asymmetric", {}, {1: ["Assymetric"], 3: ["Dual Pitch"]}),
    ("hip", {}, {4: ["Hip"]}),
    ("diamond_web", {}, {3: ["Hip"]}),
    ("gable", {}, {4: ["Gable"]}),
    ("raised_tie", {}, {4: ["Raise Tie"]}),
    ("scissor", {}, {2: ["Scissor Truss"], 3: ["Scissors"], 4: ["Scissor"]}),
    ("scissor", {"braced": False}, {3: ["King-Post Scissor Truss", "Cathedral"]}),
    ("scissor_crossed", {}, {3: ["Standard Scissor Truss System"]}),
    ("scissor_crossed", {"braced": True}, {3: ["Complex Scissor Truss"]}),
    ("cathedral", {}, {4: ["Cathedral"]}),
    ("coffer", {}, {3: ["Coffer", "unlabelled large upper diagram"]}),
    ("studio", {}, {2: ["Studio Truss"], 3: ["Studio"]}),
    ("cambered", {}, {2: ["Cambered Truss"]}),
    ("purlin_frame", {}, {1: ["A Frame & Purlin Beam"]}),
    ("purlin_frame", {"tie_extension": 0.15}, {1: ["Top Hat & Perlin Beam"]}),
    ("extended_tie", {}, {1: ["Extended Tie"]}),
    ("bobtail", {}, {1: ["Double Bobtail"]}),
    ("mono", {}, {1: ["Mono A"], 2: ["Jack Truss"]}),
    ("mono_fan", {}, {1: ["Mono B"]}),
    ("mono_hip", {}, {1: ["Flat Top Hip Mono"]}),
    ("flat", {}, {2: ["Flat Truss"], 3: ["Flat Truss"]}),
    ("sloping_flat", {}, {3: ["Sloping Flat"]}),
    ("warren", {}, {1: ["Warren"]}),
    ("inverted", {}, {1: ["Inverted"], 3: ["Inverted"]}),
    ("double_pitch", {}, {3: ["Double Pitch"]}),
    ("gambrel", {}, {3: ["Gambrel"]}),
    ("collar_truss", {}, {3: ["Double Truss"]}),
    ("piggyback", {}, {3: ["Piggyback"]}),
    ("stub", {}, {3: ["Stub"]}),
]


def catalogue_examples(span_ft=32, peak_height_ft=8):
    """Return distinct specimens and provenance; every example has the same extent."""
    examples = []
    for number, (function, kwargs, sources) in enumerate(CATALOGUE, 1):
        frame = globals()[function](span_ft, peak_height_ft, **kwargs)
        labels = {f"frame_catalogue/image{'' if i == 1 else i}.png": names
                  for i, names in sources.items()}
        examples.append({"id": f"R{number:02d}", "source_labels": labels, "frame": frame})
    return examples
