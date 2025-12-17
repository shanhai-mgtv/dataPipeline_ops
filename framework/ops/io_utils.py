import json
import os
from typing import Any, Dict


def append_jsonl(path: str, data: Dict[str, Any], ensure_ascii: bool = False) -> bool:
    if not path or data is None:
        return False

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    serializable = {}
    for k, v in data.items():
        if k.startswith("_"):
            continue
        if isinstance(v, (str, int, float, bool, list, dict, type(None))):
            serializable[k] = v

    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(serializable, ensure_ascii=ensure_ascii) + "\n")
        return True
    except Exception:
        return False


def read_jsonl(path: str, limit: int = None):
    if not path or not os.path.exists(path):
        return

    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            yield json.loads(s)
            n += 1
            if limit is not None and n >= limit:
                break
