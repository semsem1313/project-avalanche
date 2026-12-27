"""Project Avalanche"""

from . import conv, data, losses, models, nn, optim, training
from .tensor import Tensor

__version__ = "0.1.0"
__all__ = [
    "Tensor",
    "conv",
    "data",
    "losses",
    "models",
    "nn",
    "optim",
    "training",
    "__version__",
]
