"""Plain-text tables and JSON helpers for run scripts (report.txt, summary.json)."""

from __future__ import annotations

import numpy as np


def jsonable(x):
    """json.dumps default= hook for numpy scalars and arrays."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON serializable: {type(x)}")


def stats(values) -> str:
    """One table cell for per-seed values: bools as y/n, ints per seed, floats as mean+-sd."""
    vals = [v for v in values if v is not None]
    if not vals:
        return "-"
    if all(isinstance(v, (bool, np.bool_)) for v in vals):
        return "/".join("y" if v else "n" for v in vals)
    if all(isinstance(v, (int, np.integer)) for v in vals):
        return str(vals[0]) if len(set(vals)) == 1 else "/".join(str(v) for v in vals)
    a = np.asarray(vals, dtype=float)
    return f"{a.mean():.4g}" if len(a) == 1 or a.std() == 0 else f"{a.mean():.4g}+-{a.std():.2g}"


def table(header: list[str], rows: list[list[str]]) -> str:
    """Right-aligned plain-text table."""
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    line = lambda cells: "  ".join(c.rjust(w) for c, w in zip(cells, widths))
    return "\n".join([line(header), line(["-" * w for w in widths])] + [line(r) for r in rows])
