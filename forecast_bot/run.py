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

from .clients import Metaculus, make_llm
from .pipeline import SUPPORTED, forecast_question


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tournaments", required=True, help="comma separated ids or slugs")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--forecasters", type=int, default=int(os.environ.get("FORECASTERS") or 5))
    ap.add_argument("--no-critic", action="store_true", default=os.environ.get("CRITIC") == "0",
                    help="one model call per forecaster instead of three, for free model tiers with small daily limits")
    ap.add_argument("--max-questions", type=int, default=25, help="per run, so one run fits its time limit")
    ap.add_argument("--check", action="store_true",
                    help="only test the Metaculus connection and list what is open; needs no model key")
    args = ap.parse_args(argv)

    if args.check:
        site = Metaculus()
        for name in [t.strip() for t in args.tournaments.split(",") if t.strip()]:
            print(site.describe(name))
        routes = [k for k in ("LLM_API_KEY", "FREE_API_KEY") if os.environ.get(k)]
        print(f"model keys present: {routes or 'none'}")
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
        return ask_research("List the most relevant recent facts, base rates and scheduled events for this "
                   f"forecasting question. Say plainly what you do not know.\n\n{q.title}\n{q.resolution_criteria}")

    done = skipped = 0
    for name in [t.strip() for t in args.tournaments.split(",") if t.strip()]:
        for q in site.open_questions(name):
            if done >= args.max_questions:
                break
            if q.type not in SUPPORTED:
                continue
            try:
                result = forecast_question(q, ask, research, today, n_forecasters=args.forecasters,
                                           critic=not args.no_critic)
                shown = result.forecast if q.type in ("binary", "multiple_choice") else "CDF ok"
                print(f"[{name}/{q.id}] {q.title[:70]} -> {shown} ({result.used} usable)")
                if args.submit:
                    site.submit(q, result.forecast, result.comment)
                done += 1
            except Exception as err:        # skip the question, never post a doubtful forecast
                skipped += 1
                print(f"[{name}/{q.id}] skipped: {err}", file=sys.stderr)
    print(f"forecast {done}, skipped {skipped}")
    return 0                                # a skipped question must not mark the scheduled run as failed


if __name__ == "__main__":
    raise SystemExit(main())
