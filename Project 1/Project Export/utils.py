from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=None)
def read_source_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")