"""Recent headlines for a question, from free public sources. No key, no model call.

Google News's public RSS feed is tried first, then GDELT's open article search. Either can fail or
return nothing; the forecast then runs on the question text alone.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

AGENT = {"User-Agent": "forecast-bot/1.0 (Metaculus bot tournament entrant)"}
STOP = set("""a an the of in on at to for by from with and or but if will would could should can may might be is
are was were been being have has had do does did not no yes than then that this these those it its as into
over under after before between during about above below up down out off again more most less least any all
each how what when where which who whom why whether there their they them he she his her you your we our us
reach exceed greater fewer least many much new next last first one two three per according following least
question resolve resolves resolution date day days week weeks month months year years end start begin""".split())


def keywords(title: str, limit: int = 6) -> list[str]:
    """Names and distinctive words from a question title, in their original order."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9'&.-]*[A-Za-z0-9]|[A-Za-z]", title)
    keep, seen = [], set()
    for w in words:
        low = w.lower().strip(".")
        if low in STOP or len(low) < 3 or low in seen:
            continue
        seen.add(low)
        keep.append((0 if w[0].isupper() else 1, len(keep), w.strip(".")))
    best = sorted(keep)[:limit]
    return [w for _, _, w in sorted(best, key=lambda k: k[1])]


def _get(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers=AGENT)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_gdelt(raw: bytes) -> list[str]:
    try:
        articles = json.loads(raw).get("articles", [])
    except Exception:
        return []
    out = []
    for a in articles:
        seen = str(a.get("seendate", ""))
        day = f"{seen[:4]}-{seen[4:6]}-{seen[6:8]}" if len(seen) >= 8 else "undated"
        if a.get("title"):
            out.append(f"{day} | {a.get('domain', '')} | {' '.join(a['title'].split())}")
    return out


def parse_rss(raw: bytes) -> list[str]:
    try:
        root = ET.fromstring(raw)
    except Exception:
        return []
    out = []
    for item in root.iter("item"):
        title = " ".join((item.findtext("title") or "").split())
        when = " ".join((item.findtext("pubDate") or "").split()[1:4]) or "undated"
        source = (item.findtext("source") or "").strip()
        if title:
            out.append(f"{when} | {source} | {title}")
    return out


def headlines(title: str, limit: int = 12, get=_get) -> str:
    """Up to `limit` recent headlines as text lines, or a plain note that none were found."""
    words = keywords(title)
    if not words:
        return "No news search was possible for this question."
    lines: list[str] = []
    try:                                               # relevance-ranked, so it goes first
        q = urllib.parse.urlencode({"q": " ".join(words) + " when:30d", "hl": "en-US", "gl": "US", "ceid": "US:en"})
        lines = parse_rss(get(f"https://news.google.com/rss/search?{q}"))
    except Exception:
        lines = []
    if len(lines) < 3:
        try:
            q = urllib.parse.urlencode({"query": " ".join(words[:4]) + " sourcelang:english", "mode": "artlist",
                                        "format": "json", "maxrecords": str(limit), "sort": "datedesc", "timespan": "1m"})
            lines = parse_gdelt(get(f"https://api.gdeltproject.org/api/v2/doc/doc?{q}")) or lines
        except Exception:
            pass
    if not lines:
        return "A news search found no recent headlines. Rely on what you know and say what you do not know."
    seen, unique = set(), []
    for line in lines:
        key = line.split(" | ")[-1].lower()[:60]
        if key not in seen:
            seen.add(key)
            unique.append(line)
    return ("Recent headlines from a news search (date | source | headline). They are leads, not verified "
            "facts, and some will be off topic:\n" + "\n".join(unique[:limit]))
