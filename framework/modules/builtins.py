from typing import Any, Dict, Optional

from .base import BaseModule
from .registry import register_module


@register_module("Identity")
class IdentityModule(BaseModule):
    def __init__(self, **kwargs: Any):
        pass

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        return item


@register_module("RenameKey")
class RenameKeyModule(BaseModule):
    def __init__(self, src: str, dst: str, remove_src: bool = False, default: Optional[Any] = None, **kwargs: Any):
        self.src = src
        self.dst = dst
        self.remove_src = remove_src
        self.default = default

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if self.src in item:
            item[self.dst] = item[self.src]
            if self.remove_src and self.dst != self.src:
                item.pop(self.src, None)
        elif self.default is not None:
            item[self.dst] = self.default
        return item


@register_module("SetValue")
class SetValueModule(BaseModule):
    def __init__(self, key: str, value: Any, **kwargs: Any):
        self.key = key
        self.value = value

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        item[self.key] = self.value
        return item


@register_module("DeleteKeys")
class DeleteKeysModule(BaseModule):
    def __init__(self, keys: list, **kwargs: Any):
        self.keys = keys

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        for k in self.keys:
            item.pop(k, None)
        return item
