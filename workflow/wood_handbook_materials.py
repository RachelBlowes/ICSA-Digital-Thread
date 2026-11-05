"""Wood Handbook material-property registry.

The implementation remains in ``species_materials`` temporarily for backwards
compatibility; new callers should import from this explicit source module.
"""

from .species_materials import material_for_species

__all__ = ["material_for_species"]
