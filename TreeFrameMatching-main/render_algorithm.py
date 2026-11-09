"""Render the algorithm summary as a 600-dpi PNG and a vector SVG."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'],
                         'mathtext.fontset': 'stix', 'svg.fonttype': 'none'})
    # Indentation expresses control flow; unnumbered rows continue the previous step.
    rows = [
        (0, 'Input:', 'Member demand per frame $q$; finite board inventory $B$.'),
        (0, 'Output:', 'Best cutting plan $X$; frame bounds $[L,U]$; optimality flags.'),
        None,
        (0, '1', 'Group similar member lengths and identical stock sizes.'),
        (0, '2', r'$L\leftarrow0$; $U\leftarrow$ area-based frame bound; $X\leftarrow\varnothing$.'),
        (0, '3', r'$\mathbf{while}$ $L<U$ $\mathbf{do}$'),
        (1, '4', r'$n\leftarrow\lceil(L+U)/2\rceil$.'),
        (1, '5', r'For $n \cdot q$, generate patterns by LP column generation and guillotine pricing.'),
        (1, '6', r'$\mathbf{if}$ LP certifies infeasibility: $U\leftarrow n-1$; $\mathbf{continue}$.'),
        (1, '7', 'Solve a MILP minimizing opened boards over the generated patterns.'),
        (1, '8', r'$\mathbf{if}$ a feasible plan is found: $L\leftarrow n$; $X\leftarrow$ selected plan.'),
        (1, '9', r'$\mathbf{else}$ $\mathbf{break}$ (unresolved).'),
        (0, '10', r'$\mathbf{end\ while}$'),
        (0, '11', r'$\mathbf{return}$ $X$, $[L,U]$, and optimality flags.'),
        None,
        (0, 'Certify:', 'Maximum frames when $L=U$; minimum boards when the rounded LP bound is met.'),
    ]
    width, leading, top = 6.6, 0.235, 0.62
    height = top + leading*sum(0.45 if row is None else 1 for row in rows) + 0.24
    fig = plt.figure(figsize=(width, height), facecolor='white')
    artists = []

    def text(x, y, value, **kwargs):
        kwargs.setdefault('fontsize', 10.4)
        artist = fig.text(x/width, 1-y/height, value, va='top', **kwargs)
        artists.append(artist)

    def rule(y, weight):
        fig.add_artist(plt.Line2D([0.025, 0.975], [1-y/height]*2,
                                 transform=fig.transFigure, color='black', lw=weight))

    rule(0.12, 1.1)
    text(0.22, 0.20, 'Algorithm 1', fontweight='bold', fontsize=11.4)
    text(1.13, 0.20, 'Maximum frames from finite stock', fontsize=11.4)
    rule(0.46, 0.6)
    y = top
    for row in rows:
        if row is None:
            y += leading*0.45
            continue
        indent, label, content = row
        if label.isdigit():
            text(0.39, y, label, ha='right', color='#555555', fontsize=9.2)
            text(0.54+indent*0.17, y, content)
        else:
            if label:
                text(0.22, y, label, fontweight='bold')
            start = {'Input:': 0.80, 'Output:': 0.80, 'Certify:': 0.83}.get(label, 0.54+indent*0.17)
            text(start, y, content)
        y += leading
    rule(y+0.04, 1.1)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in artists:
        box = artist.get_window_extent(renderer)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), artist.get_text()
    out = Path(__file__).resolve().parent/'assets'
    out.mkdir(exist_ok=True)
    fig.savefig(out/'algorithm_summary.png', dpi=600, facecolor='white')
    fig.savefig(out/'algorithm_summary.svg', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    render()
