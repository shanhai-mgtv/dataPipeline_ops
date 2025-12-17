from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Type

from .base import BaseModule


_MODULE_REGISTRY: Dict[str, Type[BaseModule]] = {}


def register_module(name: Optional[str] = None) -> Callable[[Type[BaseModule]], Type[BaseModule]]:
    def _decorator(cls: Type[BaseModule]) -> Type[BaseModule]:
        key = name or cls.__name__
        if key in _MODULE_REGISTRY and _MODULE_REGISTRY[key] is not cls:
            raise ValueError(f"Module already registered: {key}")
        _MODULE_REGISTRY[key] = cls
        return cls

    return _decorator


def create_module(cfg: Dict[str, Any]) -> BaseModule:
    if not isinstance(cfg, dict):
        raise TypeError("Module config must be a dict")

    module_type = cfg.get("type")
    if not module_type or not isinstance(module_type, str):
        raise ValueError("Module config must include string field 'type'")

    params = cfg.get("params") or {}
    if not isinstance(params, dict):
        raise TypeError("Module config field 'params' must be a dict")

    cls = _MODULE_REGISTRY.get(module_type)
    if cls is None:
        raise KeyError(f"Unknown module type: {module_type}")

    return cls(**params)


def list_registered_modules() -> Dict[str, Type[BaseModule]]:
    return dict(_MODULE_REGISTRY)
