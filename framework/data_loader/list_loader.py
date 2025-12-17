from typing import Any, Dict, Iterable, Iterator, List

from .base import BaseDataLoader


class ListDataLoader(BaseDataLoader):
    def __init__(self, items: Iterable[Dict[str, Any]]):
        self._items: List[Dict[str, Any]] = list(items)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        yield from self._items
