import csv
from typing import Any, Dict, Iterator, Optional

from .base import BaseDataLoader


class CsvDataLoader(BaseDataLoader):
    """
    Load data from CSV file.
    Each row becomes a dict with column names as keys.
    """
    def __init__(
        self,
        csv_path: str,
        encoding: str = "utf-8-sig",
        limit: Optional[int] = None,
    ):
        self.csv_path = csv_path
        self.encoding = encoding
        self.limit = limit

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        n = 0
        with open(self.csv_path, "r", encoding=self.encoding) as f:
            reader = csv.DictReader(f)
            for row in reader:
                yield dict(row)
                n += 1
                if self.limit is not None and n >= self.limit:
                    break
