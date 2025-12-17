import json
from typing import Any, Dict, Iterator, Optional

from .base import BaseDataLoader


class JsonlDataLoader(BaseDataLoader):
    def __init__(self, jsonl_path: str, encoding: str = "utf-8", limit: Optional[int] = None):
        self.jsonl_path = jsonl_path
        self.encoding = encoding
        self.limit = limit

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        n = 0
        with open(self.jsonl_path, "r", encoding=self.encoding) as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                yield json.loads(s)
                n += 1
                if self.limit is not None and n >= self.limit:
                    break
