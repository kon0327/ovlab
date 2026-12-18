"""Common numeric summaries of recorded evaluation and training observations."""

from __future__ import annotations

import numpy as np


def _descriptive_statistics(values: list[float]) -> dict[str, int | float | None]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    count = int(finite.size)
    non_finite_count = int(array.size - finite.size)
    if count == 0:
        return {
            "n": 0, "non_finite_count": non_finite_count, "minimum": None,
            "p05": None, "median": None, "mean": None,
            "sample_standard_deviation": None, "p95": None, "maximum": None,
        }
    return {
        "n": count,
        "non_finite_count": non_finite_count,
        "minimum": float(np.min(finite)),
        "p05": float(np.quantile(finite, 0.05)),
        "median": float(np.median(finite)),
        "mean": float(np.mean(finite)),
        "sample_standard_deviation": float(np.std(finite, ddof=1)) if count >= 2 else None,
        "p95": float(np.quantile(finite, 0.95)),
        "maximum": float(np.max(finite)),
    }
