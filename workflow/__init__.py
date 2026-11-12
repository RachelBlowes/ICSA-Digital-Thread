"""Tree-to-truss analysis, inventory, assignment, and visualization modules."""

# All Matplotlib-generated project figures use the same typeface. SVG-native
# visualizers specify the same Arial family directly in their text elements.
import matplotlib as _matplotlib

_matplotlib.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
})
