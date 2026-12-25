"""Persistent cumulative API usage counter for Batch 5+ so restarts never reset totals."""

import json
from pathlib import Path
from typing import Any, Dict


class PersistentAPICounters:
    """JSON-backed cumulative API counter that survives process restarts and HTTP 429/503/DNS pauses."""

    DEFAULT_FIELDS = {
        "chart_api_attempts": 0,
        "chart_api_success": 0,
        "chart_cache_hits": 0,
        "dasha_api_attempts": 0,
        "dasha_api_success": 0,
        "dasha_cache_hits": 0,
        "gemini_requests": 0,
        "gemini_success": 0,
        "gemini_retries": 0,
        "gemini_fallbacks": 0,
        "gemini_input_tokens": 0,
        "gemini_output_tokens": 0,
        "http_429_count": 0,
        "http_503_count": 0,
        "network_dns_errors": 0,
    }

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: Dict[str, int] = dict(self.DEFAULT_FIELDS)
        if self.path.exists():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            for k, v in loaded.items():
                if isinstance(v, int):
                    self.data[k] = v

    def increment(self, key: str, delta: int = 1) -> None:
        self.data[key] = int(self.data.get(key, 0)) + int(delta)
        self.save()

    def add_many(self, updates: Dict[str, int]) -> None:
        for k, v in updates.items():
            self.data[k] = int(self.data.get(k, 0)) + int(v)
        self.save()

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def snapshot(self) -> Dict[str, Any]:
        return dict(self.data)
