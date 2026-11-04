"""Additive SI exports and metric-first presentation; solver inputs remain imperial."""
import csv
import json
import re
from pathlib import Path

LBF_N = 4.4482216152605
# Longest/specific tokens first, so board feet cannot be mistaken for length.
UNITS = {
    'million ft^3': ('million m³', 0.3048**3),
    '10^6 psi': ('GPa', LBF_N / 0.0254**2 / 1000),
    'million psi': ('GPa', LBF_N / 0.0254**2 / 1000),
    'lb-ft': ('N·m', LBF_N * 0.3048),
    'lb-in': ('N·mm', LBF_N * 25.4),
    'lb/ft': ('N/m', LBF_N / 0.3048),
    'psf': ('kPa', LBF_N / 0.3048**2 / 1000),
    'psi': ('MPa', LBF_N / 0.0254**2 / 1e6),
    'lbf': ('N', LBF_N), 'lb': ('N', LBF_N),
    'ft': ('m', 0.3048), 'in': ('mm', 25.4),
}
FIELDS = {
    'volume_board_ft': ('volume_board_m3', 144 * 0.0254**3),
    'radius_taper_in_per_ft': ('radius_taper_mm_per_m', 25.4 / 0.3048),
}
SUFFIXES = {
    '_lbft': ('_Nm', LBF_N * 0.3048), '_lbin': ('_Nmm', LBF_N * 25.4),
    '_lbf': ('_N', LBF_N), '_psi': ('_MPa', UNITS['psi'][1]),
    '_psf': ('_kPa', UNITS['psf'][1]), '_in3': ('_m3', 0.0254**3),
    '_in2': ('_mm2', 25.4**2), '_in4': ('_mm4', 25.4**4),
    '_ft': ('_m', 0.3048), '_in': ('_mm', 25.4),
}

def metric_field(key):
    if key in FIELDS:
        return FIELDS[key]
    if '_plf' in key:
        return key.replace('_plf', '_N_per_m'), LBF_N / 0.3048
    for suffix, (replacement, factor) in SUFFIXES.items():
        if key.endswith(suffix):
            return key[:-len(suffix)] + replacement, factor
    return None


def scaled(value, factor):
    if isinstance(value, dict):
        return {k: scaled(v, factor) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scaled(v, factor) for v in value]
    if value is None or isinstance(value, bool):
        return value
    return float(value) * factor


def add_metric(data):
    """Return a copy preserving every source field, including mixed-unit vectors."""
    if isinstance(data, list):
        return [add_metric(v) for v in data]
    if not isinstance(data, dict):
        return data
    result = {k: add_metric(v) for k, v in data.items()}
    for key, value in data.items():
        conversion = metric_field(key)
        # Profiles contain explicitly unit-tagged x/depth fields, not homogeneous inches.
        if key == 'depth_profiles_in':
            result['depth_profiles_metric'] = add_metric(value)
        elif conversion and key not in ('reactions_lbf_lbin', 'applied_nodal_loads_lbf_lbin'):
            name, factor = conversion
            result[name] = scaled(value, factor)
    for old, new, factors in [
        ('displacements_in_rad', 'displacements_mm_rad', [25.4, 25.4, 1]),
        ('reactions_lbf_lbin', 'reactions_N_Nmm', [LBF_N, LBF_N, LBF_N*25.4]),
        ('applied_nodal_loads_lbf_lbin', 'applied_nodal_loads_N_Nmm', [LBF_N, LBF_N, LBF_N*25.4]),
    ]:
        if old in data:
            result[new] = [[scaled(v, f) for v, f in zip(row, factors)] for row in data[old]]
    if 'end_actions_local' in data:
        result['end_actions_local_N_Nmm'] = [scaled(v, f) for v, f in zip(
            data['end_actions_local'], [LBF_N, LBF_N, LBF_N*25.4]*2)]
    if data.get('units') == 'ft' and 'nodes' in data:
        result['nodes_m'] = scaled(data['nodes'], 0.3048)
    if data.get('unit') in UNITS:
        unit, factor = UNITS[data['unit']]
        result['metric_unit'] = unit
        for key in ('value', 'min', 'max'):
            if key in data:
                result[key + '_metric'] = scaled(data[key], factor)
    return result


def add_metric_csv(path):
    """Append metric columns without reformatting the original CSV cell strings."""
    path = Path(path)
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        fields, rows = list(reader.fieldnames), list(reader)
    conversions = [(key, *metric_field(key)) for key in fields if metric_field(key)]
    for key, name, factor in conversions:
        if name not in fields:
            fields.append(name)
        for row in rows:
            row[name] = '' if row[key] == '' else repr(float(row[key]) * factor)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


NUMBER = r'[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?'
QUANTITY = re.compile(r'(?<![\w.])(' + NUMBER + r'(?:\s*(?:–|→)\s*' + NUMBER + r')?)\s+('
                      + '|'.join(re.escape(u) for u in UNITS) + r')(?![\w/³^])')

def metric_text(text):
    """Format displayed quantities, including ranges, with imperial in brackets."""
    def replace(match):
        values, old = match.groups()
        unit, factor = UNITS[old]
        converted = re.sub(NUMBER, lambda m: f'{float(m[0].replace(",", ""))*factor:.4g}', values)
        return f'{converted} {unit} [{values} {old}]'
    return QUANTITY.sub(replace, text)


def metric_figure(fig):
    """Format dimensional tick values and all figure annotations exactly once.

    Artist coordinates stay in solver units; tick formatters perform the physical
    conversion, so histogram bins, geometry and their imperial references agree.
    """
    from matplotlib.text import Text
    from matplotlib.ticker import FuncFormatter
    if getattr(fig, '_metric_presented', False):
        return
    fig._metric_presented = True
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            label = axis.get_label_text()
            for old in ('ft', 'in'):
                if f'({old})' in label:
                    unit, factor = UNITS[old]
                    axis.set_major_formatter(FuncFormatter(
                        lambda v, pos, f=factor, sep=('\n' if axis is ax.xaxis else ' '): f'{v*f:.3g}{sep}[{v:g}]'))
                    axis.set_label_text(label.replace(f'({old})', f'({unit} [{old}])'))
                    axis.set_tick_params(labelsize=6)
    for artist in fig.findobj(Text):
        artist.set_text(metric_text(artist.get_text()))
    # Fit expanded annotations to their panel/page, preserving full values.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text() or artist.get_text().startswith('$'):
            continue
        box = artist.get_window_extent(renderer)
        available = artist.axes.bbox.width if artist.axes is not None else fig.bbox.width * .94
        if box.width > available:
            artist.set_fontsize(max(5, artist.get_fontsize() * available / box.width))


def write_logging_data(tree, saws, study, out):
    """Export logging dimensions with both unit systems, alongside the diagrams."""
    out = Path(out)
    records = {'tree': tree, 'cylindrical_sections': saws, 'tapered_stem': study}
    (out / 'american_beech_logging.json').write_text(
        json.dumps(add_metric(records), indent=2, allow_nan=False) + '\n')
    rows = [add_metric(board) for board in study['boards']]
    fields = list(dict.fromkeys(key for row in rows for key, value in row.items()
                               if not isinstance(value, (dict, list, tuple))))
    with (out / 'american_beech_boards.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


ROOT = Path(__file__).resolve().parent

def main():
    from generate_roof_analysis import plot_analysis_catalogue
    from generate_catalogues import plot_roofs, plot_logging, plot_tapered_logging
    from roof_frames import Frame, catalogue_examples
    from logging_geometry import through_saw, tapered_stem
    tree_path = ROOT / 'americanbeech.json'
    tree = add_metric(json.loads(tree_path.read_text()))
    tree_path.write_text(json.dumps(tree, indent=2) + '\n')
    for path in sorted((ROOT / 'outputs').rglob('*.csv')):
        add_metric_csv(path)
    for path in sorted((ROOT / 'outputs').rglob('roof_frame_analysis.json')):
        data = add_metric(json.loads(path.read_text()))
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        results = []
        for entry in data['specimens']:
            frame = Frame(**{k: v for k, v in entry['frame'].items() if k in Frame.__dataclass_fields__})
            results.append({**entry, 'frame': frame})
        print(f'Redrawing {path.parent.relative_to(ROOT)}', flush=True)
        plot_analysis_catalogue(results, data['configuration'], path.parent)
    plot_roofs(catalogue_examples(), ROOT / 'outputs/frame_catalogue')
    diameter = tree['diameter_ranges'][0]
    plot_logging(tree, [through_saw(diameter[k]) for k in ('min', 'max')], ROOT / 'outputs/logging')
    plot_tapered_logging(tree, tapered_stem(), ROOT / 'outputs/logging')
    write_logging_data(tree, [through_saw(diameter[k]) for k in ('min', 'max')],
                       tapered_stem(), ROOT / 'outputs/logging')

if __name__ == '__main__':
    main()
