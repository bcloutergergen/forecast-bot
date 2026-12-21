"""Forecasts for Metaculus's Market Pulse questions from price history alone. No model, no key.

Each biweekly subquestion asks for a market figure over a two-week period: how much one asset's
return exceeds another's, where a yield or spread ends, or how high the VIX gets. The forecast is
the spread of what happened over windows of the same length in the past, scaled to how volatile
the last few months were and centred on no change. Markets give little away about direction, so a
well-calibrated spread is most of what can be had.

Rules read on the question pages (Dec 2026): Yahoo Finance daily data; return = 100 * (P1 - P0) / P0
with P0 the close of the last trading day before the period and P1 the close of its last day.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import urllib.parse
import urllib.request

from . import core

BROWSER = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) forecast-bot/1.0"}
PLAIN = {"User-Agent": "curl/8.5.0", "Accept": "*/*"}

# names as the question titles write them -> Yahoo Finance symbols
SYMBOLS = {
    "gold futures": "GC=F", "s&p 500 futures": "ES=F", "crude oil futures": "CL=F",
    "nasdaq-100 futures": "NQ=F", "nasdaq 100 futures": "NQ=F", "russell 2000 futures": "RTY=F",
    "dow futures": "YM=F", "silver futures": "SI=F", "copper futures": "HG=F",
    "natural gas futures": "NG=F", "bitcoin futures": "BTC=F", "bitcoin": "BTC-USD",
    "nvidia": "NVDA", "apple": "AAPL", "microsoft": "MSFT", "amazon": "AMZN", "meta": "META",
    "alphabet": "GOOGL", "google": "GOOGL", "tesla": "TSLA", "amd": "AMD", "broadcom": "AVGO",
    "netflix": "NFLX", "palantir": "PLTR", "intel": "INTC", "tsmc": "TSM", "oracle": "ORCL",
}
FRED_SERIES = {"BAMLH0A0HYM2", "DGS10", "VIXCLS"}
MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}


# ---------- data ----------

def _get(url: str, timeout: int = 40) -> bytes:
    last = None
    for headers in (BROWSER, PLAIN):                    # some hosts turn one kind of client away
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
                return resp.read()
        except Exception as err:
            last = err
    raise last


def parse_yahoo(raw: bytes) -> list[tuple[dt.date, float, float]]:
    """Daily (date, close, high) rows from Yahoo's chart data, oldest first, gaps dropped."""
    result = json.loads(raw)["chart"]["result"][0]
    offset = int(result.get("meta", {}).get("gmtoffset") or 0)
    quote = result["indicators"]["quote"][0]
    rows = {}
    for stamp, close, high in zip(result["timestamp"], quote["close"], quote.get("high") or quote["close"]):
        if close is None:
            continue
        day = dt.datetime.fromtimestamp(stamp + offset, dt.timezone.utc).date()
        rows[day] = (float(close), float(high if high is not None else close))
    return [(day, c, h) for day, (c, h) in sorted(rows.items())]


def yahoo(symbol: str, get=_get) -> list[tuple[dt.date, float, float]]:
    path = urllib.parse.quote(symbol)
    last = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            return parse_yahoo(get(f"https://{host}/v8/finance/chart/{path}?range=10y&interval=1d"))
        except Exception as err:
            last = err
    raise RuntimeError(f"no price data for {symbol}: {last}")


def parse_fred(text: str) -> list[tuple[dt.date, float, float]]:
    """Rows from either of FRED's plain downloads: 'date,value' or 'date   value'. Holidays ('.') are dropped."""
    rows = []
    for line in text.splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 2:
            continue
        try:
            rows.append((dt.date.fromisoformat(parts[0]), float(parts[1]), float(parts[1])))
        except ValueError:
            continue
    return rows[-2600:]


def fred(series: str, get=_get) -> list[tuple[dt.date, float, float]]:
    """Daily rows from a FRED series, in the same shape as the Yahoo rows."""
    last = None
    for url in (f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}",
                f"https://fred.stlouisfed.org/data/{series}.txt",
                f"https://fred.stlouisfed.org/data/{series}"):
        try:
            rows = parse_fred(get(url).decode("utf-8", "replace"))
            if len(rows) > 200:
                return rows
            last = f"only {len(rows)} rows at {url}"
        except Exception as err:
            last = err
    raise RuntimeError(f"no data for {series}: {last}")


# ---------- reading the question ----------

def parse_period(label: str, resolve: dt.date) -> tuple[dt.date, dt.date] | None:
    """'Dec 21 - Jan 1' or 'Nov 9-20 (wider range)' -> first and last day, years from the resolve date."""
    m = re.search(r"([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2})\s*[-–]\s*(?:([A-Za-z]{3})[a-z]*\.?\s+)?(\d{1,2})", label)
    if not m or m.group(1).lower() not in MONTHS:
        return None
    m1 = MONTHS[m.group(1).lower()]
    m2 = MONTHS.get((m.group(3) or m.group(1)).lower())
    if not m2:
        return None
    best = None
    for year in (resolve.year - 1, resolve.year, resolve.year + 1):
        try:
            end = dt.date(year, m2, int(m.group(4)))
            start = dt.date(year - 1 if m1 > m2 else year, m1, int(m.group(2)))
        except ValueError:
            continue
        if best is None or abs((end - resolve).days) < abs((best[1] - resolve).days):
            best = (start, end)
    return best


def kind_of(title: str) -> tuple[str, tuple[str, ...]] | None:
    """What a question group asks for, from its title: ('spread', (symbol, symbol)), ('level', ...) or ('vixmax', ())."""
    low = " ".join(title.lower().replace("’", "'").split())
    m = re.search(r"how much will (.+?)(?:'s)? (?:total )?(?:stock )?price returns exceed (.+?)(?:'s)? in these", low)
    if m:
        a = SYMBOLS.get(m.group(1).strip())
        b = SYMBOLS.get(re.sub(r" (total |stock )?price returns$", "", m.group(2).strip()))
        return ("spread", (a, b)) if a and b else None
    if "maximum intraday value of the vix" in low:
        return ("vixmax", ("^VIX",))
    if "ending value" in low and "10y" in low and "yield" in low:
        return ("level", ("DGS10|^TNX", "abs"))       # the Treasury's own figure, else Yahoo's index of it
    if "ending value" in low and "high yield" in low and "option-adjusted spread" in low:
        return ("level", ("BAMLH0A0HYM2", "log"))
    return None


def weekdays(first: dt.date, last: dt.date) -> int:
    """Trading days from `first` to `last` inclusive, counting Monday to Friday. Holidays are ignored."""
    days, day = 0, first
    while day <= last:
        days += day.weekday() < 5
        day += dt.timedelta(days=1)
    return days


# ---------- distributions ----------

def _vol_ratio(moves: list[float], recent: int = 60) -> float:
    """How lively the last few months were against the whole history, kept within sane limits."""
    if len(moves) < recent * 2:
        return 1.0
    def spread(xs):
        return math.sqrt(sum(x * x for x in xs) / len(xs))
    whole = spread(moves)
    return max(0.6, min(1.8, spread(moves[-recent:]) / whole)) if whole > 0 else 1.0


def _centre(samples: list[float]) -> list[float]:
    mean = sum(samples) / len(samples)
    return [s - mean for s in samples]


def spread_samples(a, b, as_of: dt.date, start: dt.date, end: dt.date) -> list[float]:
    """Possible values of 100 * (return of a - return of b) over the period, seen from `as_of`."""
    pa = {d: c for d, c, _ in a if d <= as_of}
    pb = {d: c for d, c, _ in b if d <= as_of}
    days = sorted(set(pa) & set(pb))[-1000:]
    if len(days) < 250:
        raise ValueError("too little shared price history")
    xa, xb = [pa[d] for d in days], [pb[d] for d in days]
    before = [i for i, d in enumerate(days) if d < start]
    done_a = done_b = 0.0
    if as_of >= start and before and before[-1] < len(days) - 1:    # part of the period has happened
        i0 = before[-1]
        done_a, done_b = xa[-1] / xa[i0] - 1, xb[-1] / xb[i0] - 1
        n = weekdays(as_of + dt.timedelta(days=1), end)
    else:
        n = weekdays(start, end)
    if n <= 0:
        return [100 * (done_a - done_b)] * 50
    daily = [(xa[i] / xa[i - 1] - 1) - (xb[i] / xb[i - 1] - 1) for i in range(1, len(days))]
    scale = _vol_ratio(daily)
    ra = [xa[i + n] / xa[i] - 1 for i in range(len(days) - n)]
    rb = [xb[i + n] / xb[i] - 1 for i in range(len(days) - n)]
    diff = _centre([x - y for x, y in zip(ra, rb)])
    # the part already done is fixed; the rest is added on top of it
    return [100 * (done_a - done_b) + 100 * scale * d for d in diff]


def level_samples(rows, as_of: dt.date, end: dt.date, mode: str) -> list[float]:
    """Possible end values of a yield or spread, from its last value and past moves of the same length."""
    xs = [c for d, c, _ in rows if d <= as_of][-1000:]
    last_day = max(d for d, _, _ in rows if d <= as_of)
    if len(xs) < 250:
        raise ValueError("too little history")
    n = max(1, weekdays(last_day + dt.timedelta(days=1), end))
    if mode == "log":
        daily = [math.log(xs[i] / xs[i - 1]) for i in range(1, len(xs))]
        moves = _centre([math.log(xs[i + n] / xs[i]) for i in range(len(xs) - n)])
        scale = _vol_ratio(daily)
        return [xs[-1] * math.exp(scale * m) for m in moves]
    daily = [xs[i] - xs[i - 1] for i in range(1, len(xs))]
    moves = _centre([xs[i + n] - xs[i] for i in range(len(xs) - n)])
    scale = _vol_ratio(daily)
    return [xs[-1] + scale * m for m in moves]


def vixmax_samples(rows, as_of: dt.date, start: dt.date, end: dt.date) -> list[float]:
    """Possible highest VIX readings in the period, from days when the VIX stood near today's level."""
    hist = [(d, c, h) for d, c, h in rows if d <= as_of][-2500:]
    if len(hist) < 250:
        raise ValueError("too little history")
    last_day, now = hist[-1][0], hist[-1][1]
    gap = max(0, weekdays(last_day + dt.timedelta(days=1), start - dt.timedelta(days=1)))
    span = weekdays(max(start, last_day + dt.timedelta(days=1)), end)
    seen = max([h for d, _, h in hist if d >= start] or [0.0])     # highs already made inside the period
    if span <= 0:
        return [seen] * 50
    ratios = []
    for i in range(len(hist) - gap - span):
        window = [h for _, _, h in hist[i + gap + 1:i + gap + 1 + span]]
        ratios.append((abs(math.log(hist[i][1] / now)), max(window) / hist[i][1]))
    ratios.sort()
    near = [r for _, r in ratios[:200]]                             # the 200 past days closest in level
    return [max(seen, now * r) for r in near]


def cdf_from_samples(samples: list[float], lo: float, hi: float, open_lower: bool, open_upper: bool,
                     size: int = 201, widen: float = 1.0) -> list[float]:
    """A smooth CDF on the question's grid: each past outcome becomes a small bell curve."""
    xs = sorted(samples)
    n = len(xs)
    mean = sum(xs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / n) or (hi - lo) / 100
    iqr = xs[(3 * n) // 4] - xs[n // 4]
    width = 0.9 * min(sd, iqr / 1.34 if iqr > 0 else sd) * n ** -0.2      # Silverman's rule
    width = max(width, (hi - lo) / 400)
    if widen != 1.0:
        xs = [mean + widen * (x - mean) for x in xs]
    step = max(1, n // 400)                                               # 400 curves are plenty
    pts = xs[::step]
    raw = []
    for i in range(size):
        x = lo + (hi - lo) * i / (size - 1)
        raw.append(sum(0.5 * (1 + math.erf((x - p) / (width * math.sqrt(2)))) for p in pts) / len(pts))
    return core.standardise_cdf(raw, open_lower, open_upper)


def quantiles(samples: list[float], marks=(0.05, 0.25, 0.5, 0.75, 0.95)) -> list[float]:
    xs = sorted(samples)
    return [xs[min(len(xs) - 1, int(m * len(xs)))] for m in marks]


# ---------- one question ----------

class Prices:
    """Fetches each series once per run."""

    def __init__(self, get=_get):
        self.get, self.cache = get, {}

    def rows(self, names: str):
        """Rows for the first of several '|'-separated series that can be fetched."""
        last = None
        for name in names.split("|"):
            if name not in self.cache:
                try:
                    self.cache[name] = fred(name, self.get) if name in FRED_SERIES else yahoo(name, self.get)
                except Exception as err:
                    self.cache[name] = err
            if not isinstance(self.cache[name], Exception):
                return self.cache[name]
            last = self.cache[name]
        raise RuntimeError(str(last))


def samples_for(title: str, label: str, resolve: dt.date, prices: Prices, as_of: dt.date) -> list[float] | None:
    """Sampled outcomes for one subquestion, or None when the bot does not cover this kind of question."""
    kind = kind_of(title)
    period = parse_period(label, resolve)
    if not kind or not period:
        return None
    start, end = period
    what, args = kind
    if what == "spread":
        return spread_samples(prices.rows(args[0]), prices.rows(args[1]), as_of, start, end)
    if what == "level":
        return level_samples(prices.rows(args[0]), as_of, end, args[1])
    return vixmax_samples(prices.rows(args[0]), as_of, start, end)


def realised(title: str, label: str, resolve: dt.date, prices: Prices) -> float | None:
    """What a finished subquestion came to, from the same data. Used to check the bot against past rounds."""
    kind, period = kind_of(title), parse_period(label, resolve)
    if not kind or not period:
        return None
    (what, args), (start, end) = kind, period
    if what == "spread":
        out = []
        for name in args[:2]:
            rows = prices.rows(name)
            p0 = [c for d, c, _ in rows if d < start]
            p1 = [c for d, c, _ in rows if start <= d <= end]
            if not p0 or not p1:
                return None
            out.append(100 * (p1[-1] - p0[-1]) / p0[-1])
        return out[0] - out[1]
    rows = [(d, c, h) for d, c, h in prices.rows(args[0]) if start <= d <= end]
    if not rows:
        return None
    return rows[-1][1] if what == "level" else max(h for _, _, h in rows)


def density_gain(cdf: list[float], lo: float, hi: float, value: float) -> float:
    """Log of the forecast's density at the outcome over a flat forecast's. Above 0 beats knowing nothing."""
    size = len(cdf)
    if value < lo:
        mass, width = cdf[0], (hi - lo) / (size - 1)
    elif value >= hi:
        mass, width = 1 - cdf[-1], (hi - lo) / (size - 1)
    else:
        i = min(size - 2, int((value - lo) / (hi - lo) * (size - 1)))
        mass, width = cdf[i + 1] - cdf[i], (hi - lo) / (size - 1)
    return math.log(max(mass, 1e-9) / width * (hi - lo))
