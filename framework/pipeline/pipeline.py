from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Sequence, Union

from framework.data_loader.base import BaseDataLoader
import framework.modules  # noqa: F401
from framework.modules.base import BaseModule
from framework.modules.registry import create_module


class Pipeline:
    def __init__(self, modules: Sequence[BaseModule]):
        self.modules: List[BaseModule] = list(modules)

    def run(self, item: Dict[str, Any]) -> Dict[str, Any]:
        cur = item
        for m in self.modules:
            cur = m(cur)
        return cur

    def run_iter(self, loader: Union[BaseDataLoader, Iterable[Dict[str, Any]]]) -> Iterable[Dict[str, Any]]:
        for item in loader:
            yield self.run(item)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "Pipeline":
        if not isinstance(cfg, dict):
            raise TypeError("Pipeline config must be a dict")

        modules_cfg = cfg.get("modules")
        if not isinstance(modules_cfg, list):
            raise ValueError("Pipeline config must include list field 'modules'")

        modules: List[BaseModule] = []
        for m_cfg in modules_cfg:
            modules.append(create_module(m_cfg))
        return cls(modules)

    @classmethod
    def from_json(cls, source: str) -> "Pipeline":
        try:
            with open(source, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except OSError:
            cfg = json.loads(source)
        return cls.from_config(cfg)
