from abc import ABC, abstractmethod
from typing import Any
import warnings


class BaseOps(ABC):
    """
    [DEPRECATED] BaseOps is deprecated. Use BaseModule for Pipeline nodes,
    and use utility functions from framework.ops for low-level operations.
    
    This class is kept for backward compatibility only.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        warnings.warn(
            f"{cls.__name__} inherits from BaseOps which is deprecated. "
            "Use BaseModule instead for Pipeline nodes.",
            DeprecationWarning,
            stacklevel=2
        )

    @abstractmethod
    def __init__(self, **kwargs: Any):
        pass

    @abstractmethod
    def predict(self, *args: Any, **kwargs: Any):
        pass
