"""Parsing and aggregation maths for the forecasting bot.

Pure functions, standard library only, so every rule here is unit tested.
Results from past seasons say code bugs, not weak models, sink most bots.
"""
from __future__ import annotations

import math
import re
import statistics
from typing import Sequence

CDF_SIZE = 201          # continuous questions take 201 points; discrete ones take outcomes + 1
MIN_STEP = 5e-5         # smallest allowed rise between points for 201 points (0.01 / 200)
MAX_STEP = 0.2          # largest allowed rise for 201 points


def limits(size: int) -> tuple[float, float]:
    """Smallest and largest legal step for a CDF with `size` points.

    201 points: 0.00005 and 0.2, as the API docs state. Other sizes are scaled by
    200 / (size - 1); the docs only say "a scaled value", so this scaling is my reading.
    """
    return 0.01 / (size - 1), min(1.0, 0.2 * 200 / (size - 1))
P_FLOOR, P_CEIL = 0.01, 0.99

_NUM = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"


def _to_float(text: str) -> float:
    return float(text.replace(",", ""))


# ---------- binary ----------

def parse_probability(text: str) -> float | None:
    """Return the last 'Probability: NN%' in the text as a fraction, else None."""
    hits = re.findall(r"probability\s*[:=]\s*\**\s*(" + _NUM + r")\s*%", text, flags=re.I)
    if not hits:
        return None
    value = _to_float(hits[-1]) / 100.0
    if not math.isfinite(value) or value < 0 or value > 1:
        return None
    return value


def clamp(p: float, lo: float = P_FLOOR, hi: float = P_CEIL) -> float:
    return max(lo, min(hi, p))


def aggregate_binary(probabilities: Sequence[float | None]) -> float:
    """Median of the usable forecasts, clamped away from 0 and 1."""
    usable = [p for p in probabilities if p is not None and math.isfinite(p)]
    if not usable:
        raise ValueError("no usable binary forecasts")
    return clamp(statistics.median(usable))


# ---------- multiple choice ----------

def parse_options(text: str, options: Sequence[str]) -> dict[str, float] | None:
    """Read 'Option name: NN%' lines. Every option must be present."""
    found: dict[str, float] = {}
    for option in options:
        pattern = re.escape(option) + r"\**\s*[:=]\s*\**\s*(" + _NUM + r")\s*%?"
        hits = re.findall(pattern, text, flags=re.I)
        if not hits:
            return None
        found[option] = max(0.0, _to_float(hits[-1]))
    total = sum(found.values())
    if total <= 0:
        return None
    return {k: v / total for k, v in found.items()}


def normalise_options(probs: dict[str, float], floor: float = P_FLOOR) -> dict[str, float]:
    """Every option at least `floor`, total exactly 1."""
    n = len(probs)
    if n * floor >= 1:
        raise ValueError("floor too high for the number of options")
    total = sum(max(0.0, v) for v in probs.values())
    if total <= 0:
        return {k: 1.0 / n for k in probs}
    spare = 1.0 - n * floor
    out = {k: floor + spare * max(0.0, v) / total for k, v in probs.items()}
    # fix float drift on the largest entry
    biggest = max(out, key=out.get)
    out[biggest] += 1.0 - sum(out.values())
    return out


def aggregate_options(forecasts: Sequence[dict[str, float] | None], options: Sequence[str]) -> dict[str, float]:
    usable = [f for f in forecasts if f]
    if not usable:
        raise ValueError("no usable multiple choice forecasts")
    mean = {o: sum(f.get(o, 0.0) for f in usable) / len(usable) for o in options}
    return normalise_options(mean)


# ---------- numeric ----------

def parse_percentiles(text: str) -> dict[float, float] | None:
    """Read 'Percentile 10: 1,234.5' lines into {10.0: 1234.5}. Needs 3 or more, rising."""
    hits = re.findall(r"percentile\s*(\d{1,2}(?:\.\d+)?)\s*[:=]\s*\**\s*(" + _NUM + r")", text, flags=re.I)
    if not hits:
        return None
    out: dict[float, float] = {}
    for pct, value in hits:           # later lines win
        out[float(pct)] = _to_float(value)
    pts = sorted(out.items())
    if len(pts) < 3:
        return None
    for (p0, v0), (p1, v1) in zip(pts, pts[1:]):
        if not (0 < p0 < p1 < 100) or v1 < v0:
            return None
    return dict(pts)


def location_to_value(x: float, lo: float, hi: float, zero_point: float | None) -> float:
    """Map a 0..1 location on the question's axis to a real value (linear or log axis)."""
    if zero_point is None:
        return lo + (hi - lo) * x
    ratio = (hi - zero_point) / (lo - zero_point)
    return lo + (hi - lo) * (ratio ** x - 1) / (ratio - 1)


def _interp_cdf(value: float, pts: list[tuple[float, float]]) -> float:
    """Piecewise linear CDF through (value, cumulative) points, flat outside them."""
    if value <= pts[0][0]:
        return pts[0][1]
    if value >= pts[-1][0]:
        return pts[-1][1]
    for (v0, c0), (v1, c1) in zip(pts, pts[1:]):
        if v0 <= value <= v1:
            if v1 == v0:
                return c1
            return c0 + (c1 - c0) * (value - v0) / (v1 - v0)
    return pts[-1][1]


def build_cdf(percentiles: dict[float, float], lo: float, hi: float,
              open_lower: bool, open_upper: bool, zero_point: float | None = None,
              size: int = CDF_SIZE) -> list[float]:
    """Turn percentile forecasts into a valid CDF for the question's range."""
    if not hi > lo:
        raise ValueError("range_max must exceed range_min")
    pts = sorted((v, p / 100.0) for p, v in percentiles.items())
    # extend the tails so mass outside the stated percentiles is spread, not dumped
    span = max(pts[-1][0] - pts[0][0], (hi - lo) * 1e-6)
    low_anchor = min(lo, pts[0][0]) - span
    high_anchor = max(hi, pts[-1][0]) + span
    pts = [(low_anchor, 0.0)] + pts + [(high_anchor, 1.0)]
    raw = [_interp_cdf(location_to_value(i / (size - 1), lo, hi, zero_point), pts)
           for i in range(size)]
    return standardise_cdf(raw, open_lower, open_upper)


def standardise_cdf(raw: Sequence[float], open_lower: bool, open_upper: bool) -> list[float]:
    """Force the CDF to obey the bounds, minimum step and maximum step rules.

    Closed bound: no mass outside it (starts at 0 / ends at 1).
    Open bound: mass outside is kept, but at least 0.001 stays beyond each open edge.
    A small uniform ramp is mixed in so every step is at least the minimum.
    """
    size = len(raw)
    if size < 3:
        raise ValueError("CDF needs at least 3 points")
    min_step, max_step = limits(size)
    cdf = [min(1.0, max(0.0, float(v))) for v in raw]
    for i in range(1, size):                          # make it non-decreasing
        cdf[i] = max(cdf[i], cdf[i - 1])
    low_to = 0.0 if open_lower else cdf[0]
    high_to = 1.0 if open_upper else cdf[-1]
    mass = high_to - low_to
    uniform = [i / (size - 1) for i in range(size)]
    shaped = uniform if mass <= 0 else [(v - low_to) / mass for v in cdf]
    lo_edge = 0.001 if open_lower else 0.0
    hi_edge = 0.999 if open_upper else 1.0
    weight = 0.0102                                   # just over the 1% that gives the minimum step
    while True:
        keep = hi_edge - lo_edge - weight
        out = [lo_edge + keep * s + weight * u for s, u in zip(shaped, uniform)]
        steps = [b - a for a, b in zip(out, out[1:])]
        if min(steps) >= min_step and max(steps) <= max_step:
            return out
        if weight >= hi_edge - lo_edge:
            return [lo_edge + (hi_edge - lo_edge) * u for u in uniform]
        weight = min(hi_edge - lo_edge, weight * 2)


def aggregate_cdfs(cdfs: Sequence[Sequence[float]], open_lower: bool, open_upper: bool) -> list[float]:
    usable = [c for c in cdfs if c is not None]
    if not usable:
        raise ValueError("no usable numeric forecasts")
    size = len(usable[0])
    mean = [statistics.fmean(c[i] for c in usable) for i in range(size)]
    return standardise_cdf(mean, open_lower, open_upper)


def check_cdf(cdf: Sequence[float], open_lower: bool, open_upper: bool, size: int = CDF_SIZE) -> list[str]:
    """Return a list of rule breaks; empty means the CDF is safe to submit."""
    problems = []
    if len(cdf) != size:
        problems.append("wrong length")
        return problems
    min_step, max_step = limits(size)
    steps = [b - a for a, b in zip(cdf, cdf[1:])]
    if min(steps) < min_step - 1e-12:
        problems.append("step below minimum")
    if max(steps) > max_step + 1e-12:
        problems.append("step above maximum")
    if open_lower and cdf[0] < 0.001 - 1e-12:
        problems.append("open lower bound needs at least 0.001")
    if not open_lower and abs(cdf[0]) > 1e-12:
        problems.append("closed lower bound must start at 0")
    if open_upper and cdf[-1] > 0.999 + 1e-12:
        problems.append("open upper bound needs at most 0.999")
    if not open_upper and abs(cdf[-1] - 1) > 1e-12:
        problems.append("closed upper bound must end at 1")
    return problems
