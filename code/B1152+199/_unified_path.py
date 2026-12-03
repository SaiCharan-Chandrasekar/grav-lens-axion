"""
_unified_path.py
================

Puts code/common on sys.path, so that the modules of this folder import the shared modules
(paths, unified_constants, unified_nuisances, microlens_stokes, ...) by plain name.

USAGE
    import _unified_path      (before importing a shared module; no options, no runtime cost)
"""
import os, sys

_COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common")
if _COMMON not in sys.path:
    sys.path.append(_COMMON)      # appended: modules of this folder (e.g. make_figures) take precedence
