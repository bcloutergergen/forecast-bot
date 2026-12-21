"""Forecast one question: research, several independent forecasts, a critic round, then aggregate.

The LLM is any callable `ask(prompt) -> str`, so the whole flow runs offline in tests.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from . import core

Ask = Callable[[str], str]


@dataclass
class Question:
    id: int
    post_id: int
    type: str                      # "binary", "multiple_choice", "numeric", "discrete"
    title: str
    background: str = ""
    resolution_criteria: str = ""
    fine_print: str = ""
    options: list[str] = field(default_factory=list)
    range_min: float | None = None
    range_max: float | None = None
    zero_point: float | None = None
    open_lower: bool = False
    open_upper: bool = False
    unit: str = ""
    cdf_size: int = 201            # 201 for numeric; outcomes + 1 for discrete
    label: str = ""                # a subquestion's own name inside a group, such as "Dec 21 - Jan 1"
    group_title: str = ""
    close_time: str = ""
    resolve_time: str = ""
    status: str = "open"


@dataclass
class Result:
    question: Question
    forecast: object               # float, dict[str, float] or list[float]
    comment: str
    used: int                      # how many model answers were usable


SUPPORTED = ("binary", "multiple_choice", "numeric", "discrete")

FORMAT = {
    "binary": "End with one line exactly like: Probability: ZZ%",
    "multiple_choice": "End with one line per option, exactly like: <option name>: ZZ%",
    "continuous": ("End with these lines, values rising, plain numbers in the question's unit:\n"
                "Percentile 5: X\nPercentile 25: X\nPercentile 50: X\nPercentile 75: X\nPercentile 95: X"),
}


def _brief(q: Question, today: str) -> str:
    parts = [f"Today is {today}.", f"Question: {q.title}"]
    if q.background:
        parts.append(f"Background: {q.background}")
    if q.resolution_criteria:
        parts.append(f"Resolution criteria: {q.resolution_criteria}")
    if q.fine_print:
        parts.append(f"Fine print: {q.fine_print}")
    if q.type == "multiple_choice":
        parts.append("Options: " + " | ".join(q.options))
    if q.type in ("numeric", "discrete"):
        lo = "no lower limit" if q.open_lower else f"cannot be below {q.range_min}"
        hi = "no upper limit" if q.open_upper else f"cannot be above {q.range_max}"
        parts.append(f"Unit: {q.unit or 'see question'}. Display range {q.range_min} to {q.range_max}; {lo}; {hi}.")
    return "\n".join(parts)


def _parse(q: Question, text: str):
    if q.type == "binary":
        return core.parse_probability(text)
    if q.type == "multiple_choice":
        return core.parse_options(text, q.options)
    pct = core.parse_percentiles(text)
    if pct is None:
        return None
    return core.build_cdf(pct, q.range_min, q.range_max, q.open_lower, q.open_upper, q.zero_point, q.cdf_size)


def _aggregate(q: Question, parsed: list):
    if q.type == "binary":
        return core.aggregate_binary(parsed)
    if q.type == "multiple_choice":
        return core.aggregate_options(parsed, q.options)
    return core.aggregate_cdfs(parsed, q.open_lower, q.open_upper)


def forecast_question(q: Question, ask: Ask, research: Callable[[Question], str],
                      today: str, n_forecasters: int = 5, critic: bool = True,
                      parallel: bool = False) -> Result:
    if q.type not in SUPPORTED:
        raise ValueError(f"question type {q.type!r} not supported")
    fmt = FORMAT.get(q.type, FORMAT["continuous"])
    brief = _brief(q, today)
    news = research(q)
    base = (f"You are a careful professional forecaster.\n{brief}\n\nResearch notes:\n{news}\n\n"
            "Work through: (a) time left until resolution, (b) the outcome if nothing changes, "
            "(c) base rates for similar events, (d) the strongest case each way. "
            "Good forecasters weight the status quo heavily and avoid overconfidence.\n")
    def one(_i: int) -> str:
        try:
            draft = ask(base + fmt)
            if critic:
                review = ask(f"{brief}\n\nA forecaster wrote:\n{draft}\n\n"
                             "Act as a sceptical reviewer. Name the weakest assumption, anything "
                             "misread in the resolution criteria, and whether the forecast is too extreme.")
                draft = ask(f"{base}\nYour first draft:\n{draft}\n\nA reviewer said:\n{review}\n\n"
                            "Revise only where the reviewer is right. " + fmt)
            return draft
        except Exception as err:                      # one failed call must not sink the question
            return f"[model call failed: {err}]"

    if parallel and n_forecasters > 1:                # slow models: ask the forecasters side by side
        with ThreadPoolExecutor(max_workers=n_forecasters) as pool:
            texts = list(pool.map(one, range(n_forecasters)))
    else:
        texts = [one(i) for i in range(n_forecasters)]
    parsed = [_parse(q, t) for t in texts]
    used = sum(p is not None for p in parsed)
    forecast = _aggregate(q, parsed)                   # raises if nothing usable: caller skips
    if q.type in ("numeric", "discrete"):
        problems = core.check_cdf(forecast, q.open_lower, q.open_upper, q.cdf_size)
        if problems:
            raise ValueError("unsafe CDF: " + ", ".join(problems))
    best = next(t for t, p in zip(texts, parsed) if p is not None)
    how = "each revised after a critic pass " if critic else ""
    comment = (f"Aggregate of {used} independent model forecasts, {how}"
               f"(median for yes/no, mean otherwise).\n\nOne forecaster's reasoning:\n{best[:6000]}")
    return Result(q, forecast, comment, used)
