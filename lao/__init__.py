from .__version__ import __version__
from .cvxpy_compat import has_cvxpy_fork
from .diffapqp.layer import Layer
from .diffapqp.value_layer import ValueFuncLayer

SolMapLayer = Layer

__all__ = [
    "Layer",
    "SolMapLayer",
    "ValueFuncLayer",
    "__version__",
    "has_cvxpy_fork",
]
