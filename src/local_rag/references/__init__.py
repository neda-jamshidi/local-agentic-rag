"""Reviewed, version-pinned structural references and bounded evidence expansion."""

from .expand import expand_dependencies
from .registry import StructuralRegistry

__all__ = ["StructuralRegistry", "expand_dependencies"]
