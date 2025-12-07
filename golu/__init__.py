"""
Welcome to the gompertz-linear-units package

This package provides:
    - The `GoLU` activation module and its functional variant `golu`
    - Utilities for retrieving and replacing activation functions within PyTorch modules
    - Tools for updating GoLU layer parameters programmatically
"""
from .golu import GoLU, golu
from .activation_utils import (
    get_activation_function,
    replace_activation_by_torch_module,
    replace_activation_by_name,
    update_golu_parameters,
)


__all__ = [
    "GoLU",
    "golu",
    "get_activation_function",
    "replace_activation_by_torch_module",
    "replace_activation_by_name",
    "update_golu_parameters",
]


try:
    from importlib.metadata import version
    __version__ = version("gompertz-linear-units")
except Exception:
    # Fallback version (source tree usage or import error)
    __version__ = "0.0.0"
