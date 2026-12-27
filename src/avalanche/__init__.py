"""Project Avalanche"""

from . import losses, nn
from .tensor import Tensor

__version__ = "0.1.0"
__all__ = ["Tensor", "nn", "losses", "__version__"]
