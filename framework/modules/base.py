from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseModule(ABC):
    @abstractmethod
    def __init__(self, **kwargs: Any):
        pass

    @abstractmethod
    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        pass

    def __call__(self, item: Dict[str, Any]) -> Dict[str, Any]:
        return self.process(item)
