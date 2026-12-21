"""Entry point: forecast every open question in the listed tournaments once.

  python -m forecast_bot.run --tournaments a,b            # dry run, prints only
  python -m forecast_bot.run --tournaments a,b --submit   # posts forecasts and comments

Tournaments that do not exist yet are skipped quietly, so next season's name can be
listed before the season opens and the bot picks it up with nobody touching it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time

from .clients import Metaculus, free_models, make_llm
from .news import headlines
from .pipeline import SUPPORTED, forecast_question


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tournaments", required=True, help="comma separated ids or slugs")
    ap.add_argument("--submit", action="store_true")
    free_only = not os.environ.get("LLM_API_KEY")       # free tiers allow only a few dozen calls a day
    ap.add_argument("--forecasters", type=int, default=int(os.environ.get("FORECASTERS") or (2 if free_only else 5)))
    ap.add_argument("--no-critic", action="store_true",
                    default=os.environ.get("CRITIC") == "0" or (free_only and os.environ.get("CRITIC") != "1"),
                    help="one model call per forecaster instead of three, for free model tiers with small daily limits")
    ap.add_argument("--max-questions", type=int, default=25, help="per run, so one run fits its time limit")
    ap.add_argument("--minutes", type=float, default=20, help="start no new question after this long")
    ap.add_argument("--check", action="store_true",
                    help="only test the Metaculus connection and list what is open; needs no model key")
    args = ap.parse_args(argv)

    if args.check:
        site = Metaculus()
        for name in [t.strip() for t in args.tournaments.split(",") if t.strip()]:
            print(site.describe(name))
            sample = site.open_questions(name)[:1]
            if sample:
                print(f"news for: {sample[0].title[:80]}\n{headlines(sample[0].title, limit=5)}")
        routes = [k for k in ("LLM_API_KEY", "FREE_API_KEY") if os.environ.get(k)]
        print(f"model keys present: {routes or 'none'}")
        base = (os.environ.get("FREE_BASE_URL") or os.environ.get("LLM_BASE_URL") or "https://openrouter.ai/api/v1")
        print(f"free models the bot would pick: {free_models(base)}")
        try:
            from .clients import _call
            rows = [(m.get("created") or 0, m.get("context_length") or 0, m["id"])
                    for m in _call(base.rstrip("/") + "/models", {}, timeout=40).get("data", [])
                    if str((m.get("pricing") or {}).get("prompt")) in ("0", "0.0")]
            print("all free models (id, context, created): " +
                  "; ".join(f"{i} {c} {dt.date.fromtimestamp(t).isoformat()}" for t, c, i in sorted(rows, reverse=True)))
        except Exception as err:
            print(f"model list unavailable: {err}")
        return 0

    site, ask = Metaculus(), make_llm()
    search_model = os.environ.get("RESEARCH_MODEL", "").strip()      # e.g. a model with built-in web search
    ask_research = ask
    if search_model and os.environ.get("LLM_API_KEY"):
        base = (os.environ.get("LLM_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
        searcher = make_llm([(base, os.environ["LLM_API_KEY"], search_model)])

        def ask_research(prompt):
            try:
                return searcher(prompt)
            except Exception:
                return ask(prompt)                                   # no search is better than no forecast
    today = dt.date.today().isoformat()

    def research(q):
        notes = headlines(q.title)                      # free, no model call
        if search_model and os.environ.get("LLM_API_KEY"):
            notes += "\n\nNotes from a model with web search:\n" + ask_research(
                "List the most relevant recent facts, base rates and scheduled events for this forecasting "
                f"question. Say plainly what you do not know.\n\n{q.title}\n{q.resolution_criteria}")
        return notes

    done = skipped = 0
    began = time.time()
    for name in [t.strip() for t in args.tournaments.split(",") if t.strip()]:
        for q in site.open_questions(name):
            if done + skipped >= args.max_questions or time.time() - began > args.minutes * 60:
                break
            if q.type not in SUPPORTED:
                continue
            try:
                result = forecast_question(q, ask, research, today, n_forecasters=args.forecasters,
                                           critic=not args.no_critic, parallel=True)
                shown = result.forecast if q.type in ("binary", "multiple_choice") else "CDF ok"
                print(f"[{name}/{q.id}] {q.type}: {q.title[:70]} -> {shown} ({result.used} usable)", flush=True)
                if args.submit:
                    site.submit(q, result.forecast, result.comment)
                done += 1
            except Exception as err:        # skip the question, never post a doubtful forecast
                skipped += 1
                print(f"[{name}/{q.id}] {q.type} skipped: {err}", flush=True)
    print(f"forecast {done}, skipped {skipped}")
    return 0                                # a skipped question must not mark the scheduled run as failed


if __name__ == "__main__":
    raise SystemExit(main())
