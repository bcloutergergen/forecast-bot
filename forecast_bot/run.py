"""Entry point: forecast every open question in the listed tournaments once.

  python -m forecast_bot.run --tournaments a,b            # dry run, prints only
  python -m forecast_bot.run --tournaments a,b --submit   # posts forecasts and comments

Tournaments that do not exist yet are skipped quietly, so next season's name can be
listed before the season opens and the bot picks it up with nobody touching it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

from .clients import GEMINI_MODELS, GEMINI_OPENAI, Metaculus, free_models, gemini_search, make_llm
from . import core, market
from .news import headlines
from .pipeline import SUPPORTED, forecast_question


SEARCH_ASK = ("Today is {today}. Search the web and report what matters for forecasting this question: the "
              "current state of play with dates and figures, scheduled events before it resolves, and how often "
              "similar things have happened. Say plainly what you could not find. Do not give a forecast.\n\n"
              "Question: {title}\nResolution criteria: {criteria}")


def load_done(path: str) -> set[int]:
    try:
        with open(path) as fh:
            return {int(line) for line in fh.read().split() if line.strip().isdigit()}
    except OSError:
        return set()


def mark_done(path: str, question_id: int) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as fh:                         # written at once, so a run cut short still keeps it
        fh.write(f"{question_id}\n")


MARKET_NOTE = ("Statistical forecast, no human in the loop: the spread of outcomes over past windows of the same "
               "length, scaled to recent volatility and centred on no change, from Yahoo Finance and FRED daily "
               "data. Updated automatically until the question closes. Code is public in the bot's repository.")


def closing_first(questions):
    """Questions in the order they close, so the ones about to shut are not missed."""
    return sorted(questions, key=lambda q: q.close_time or "9999")


def _when(text: str) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def market_due(last: str | None, close: dt.datetime | None, now: dt.datetime) -> bool:
    """Forecast a market question when it is new, twice a day after that, and often in its last hours."""
    seen = _when(last or "")
    if seen is None:
        return True
    age = (now - seen).total_seconds() / 3600
    if close is not None and 0 <= (close - now).total_seconds() / 3600 <= 8:
        return age >= 1.5
    return age >= 11.5


def run_market(site, name: str, submit: bool, state_path: str, now: dt.datetime, prices=None,
               errors: list | None = None) -> tuple[int, int]:
    """Forecast the open Market Pulse subquestions the bot covers. Returns (forecast, left alone)."""
    try:
        with open(state_path) as fh:
            state = json.load(fh)
    except (OSError, ValueError):
        state = {}
    prices = prices or market.Prices()
    done = left = 0
    questions = site.open_questions(name)
    if len(questions) > 150:                            # a round has about 65; more means the name matched nothing
        print(f"{name}: {len(questions)} questions came back, which is not one market round; nothing forecast")
        return 0, len(questions)
    for q in questions:
        close, resolve = _when(q.close_time), _when(q.resolve_time)
        if q.type not in ("numeric", "discrete") or resolve is None or q.range_min is None or q.range_max is None:
            left += 1
            continue
        if not market_due(state.get(str(q.id)), close, now):
            continue
        try:
            samples = market.samples_for(q.group_title, q.label, resolve.date(), prices, now.date())
            if samples is None:
                left += 1
                continue
            cdf = market.cdf_from_samples(samples, q.range_min, q.range_max, q.open_lower, q.open_upper, q.cdf_size)
            problems = core.check_cdf(cdf, q.open_lower, q.open_upper, q.cdf_size)
            if problems:
                raise ValueError("unsafe CDF: " + ", ".join(problems))
            marks = ", ".join(f"{v:.3g}" for v in market.quantiles(samples))
            print(f"[{name}/{q.id}] {q.group_title[:50]} | {q.label}: 5/25/50/75/95% = {marks}", flush=True)
            if submit:
                first = str(q.id) not in state
                site.submit(q, cdf, MARKET_NOTE + f"\n\n5/25/50/75/95% points: {marks}" if first else "")
                state[str(q.id)] = now.isoformat(timespec="minutes")
                os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
                with open(state_path, "w") as fh:
                    json.dump(state, fh, indent=0, sort_keys=True)
            done += 1
        except Exception as err:
            left += 1
            if errors is not None:
                errors.append(str(err)[:200])
            print(f"[{name}/{q.id}] {q.label} skipped: {str(err)[:200]}", flush=True)
    return done, left


def backtest(site, name: str) -> None:
    """Replay a finished round: forecast each subquestion from the data of the day before it closed."""
    prices, gains = market.Prices(), []
    for q in sorted(site.open_questions(name, any_status=True), key=lambda q: (q.group_title, q.close_time)):
        close, resolve = _when(q.close_time), _when(q.resolve_time)
        if resolve is None or close is None or q.range_min is None or market.kind_of(q.group_title) is None:
            continue
        try:
            as_of = close.date() - dt.timedelta(days=1)
            samples = market.samples_for(q.group_title, q.label, resolve.date(), prices, as_of)
            cdf = market.cdf_from_samples(samples, q.range_min, q.range_max, q.open_lower, q.open_upper, q.cdf_size)
            bad = core.check_cdf(cdf, q.open_lower, q.open_upper, q.cdf_size)
            actual = market.realised(q.group_title, q.label, resolve.date(), prices) if resolve.date() <= dt.date.today() else None
            gain = market.density_gain(cdf, q.range_min, q.range_max, actual) if actual is not None else None
            if gain is not None:
                gains.append(gain)
            marks = ", ".join(f"{v:.3g}" for v in market.quantiles(samples))
            print(f"BT {q.group_title[:34]} | {q.label[:16]} | as of {as_of} | {marks} | actual "
                  f"{'n/a' if actual is None else format(actual, '.4g')} | gain {'n/a' if gain is None else format(gain, '.2f')}"
                  f"{' | CDF PROBLEM ' + str(bad) if bad else ''}", flush=True)
        except Exception as err:
            print(f"BT {q.group_title[:34]} | {q.label[:16]} failed: {str(err)[:200]}", flush=True)
    if gains:
        print(f"BT mean gain over a flat forecast: {sum(gains) / len(gains):.3f} on {len(gains)} resolved subquestions")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tournaments", required=True, help="comma separated ids or slugs")
    ap.add_argument("--submit", action="store_true")
    free_only = not os.environ.get("LLM_API_KEY")       # free tiers allow only a few dozen calls a day
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    usual = 5 if not free_only else 3 if gemini_key else 2
    ap.add_argument("--forecasters", type=int, default=int(os.environ.get("FORECASTERS") or usual))
    ap.add_argument("--no-critic", action="store_true",
                    default=os.environ.get("CRITIC") == "0" or (free_only and os.environ.get("CRITIC") != "1"),
                    help="one model call per forecaster instead of three, for free model tiers with small daily limits")
    ap.add_argument("--max-questions", type=int, default=25, help="per run, so one run fits its time limit")
    ap.add_argument("--state", default="state/forecast.txt",
                    help="file listing the ids of questions already forecast; the workflow commits it")
    ap.add_argument("--minutes", type=float, default=20, help="start no new question after this long")
    ap.add_argument("--backtest", action="store_true", help="replay a finished market round, post nothing")
    ap.add_argument("--market-state", default="state/market.json")
    ap.add_argument("--dump", action="store_true", help="print a tournament's questions as the site returns them")
    ap.add_argument("--check", action="store_true",
                    help="only test the Metaculus connection and list what is open; needs no model key")
    args = ap.parse_args(argv)

    if args.dump:
        from .clients import METACULUS, _call
        import json
        import urllib.parse
        site = Metaculus()
        for post_id in [t.strip() for t in args.tournaments.split(",") if t.strip().isdigit()]:
            post = _call(f"{METACULUS}/posts/{post_id}/", site.headers)
            group = post.get("group_of_questions") or {}
            subs = group.get("questions") or ([post["question"]] if post.get("question") else [])
            print(f"DETAIL {post_id} {post.get('title')} keys {sorted(post.keys())}")
            for holder, label in ((group, "group"), (subs[0] if subs else {}, "first sub"), (subs[-1] if subs else {}, "last sub")):
                for text in ("description", "resolution_criteria", "fine_print"):
                    print(f"  {label} {text}: " + " ".join(str(holder.get(text) or "").split())[:3000])
                print(f"  {label} resolution: {holder.get('resolution')} label {holder.get('label')} keys {sorted(holder.keys())}")
        for name in [t.strip() for t in args.tournaments.split(",") if t.strip() and not t.strip().isdigit()]:
            query = urllib.parse.urlencode({"tournaments": name, "limit": 50, "with_cp": "false",
                                            "include_descriptions": "true"})
            page = _call(f"{METACULUS}/posts/?{query}", site.headers)
            print(f"DUMP {name}: {len(page.get('results', []))} posts")
            keep = ("id", "type", "title", "label", "status", "open_time", "scheduled_close_time",
                    "scheduled_resolve_time", "spot_scoring_time", "resolution", "scaling", "unit",
                    "open_lower_bound", "open_upper_bound", "inbound_outcome_count", "question_weight")
            for n, post in enumerate(page.get("results", [])):
                group = post.get("group_of_questions") or {}
                subs = group.get("questions") or ([post["question"]] if post.get("question") else [])
                print("POST " + json.dumps({"id": post.get("id"), "title": post.get("title"), "slug": post.get("slug"),
                                            "status": post.get("status"), "subquestions": len(subs),
                                            "group_keys": sorted(group.keys())}))
                for text in ("description", "resolution_criteria", "fine_print"):
                    body = group.get(text) or (subs[0].get(text) if subs else "") or ""
                    print(f"  {text}: " + " ".join(body.split())[:(2500 if n < 12 else 300)])
                for sub in subs:
                    print("  SUB " + json.dumps({k: sub.get(k) for k in keep}))
        return 0

    if args.backtest:
        site = Metaculus()
        for name in [t.strip() for t in args.tournaments.split(",") if t.strip()]:
            backtest(site, name)
        return 0

    names = [t.strip() for t in args.tournaments.split(",") if t.strip()]
    market_names = [n for n in names if n.startswith("market-pulse")]
    if market_names and not args.check:                 # price-history forecasts: no model needed
        site = Metaculus()
        now = dt.datetime.now(dt.timezone.utc)
        failed = False
        for name in market_names:
            errors: list[str] = []
            made, left = run_market(site, name, args.submit, args.market_state, now, errors=errors)
            print(f"{name}: forecast {made}, left alone {left}")
            failed = failed or (bool(errors) and made == 0)
        if failed:                                      # a red run is the only sign of trouble nobody has to look for
            print("open market questions could not be forecast; marking this run as failed")
            return 1
        names = [n for n in names if n not in market_names]
        if not names:
            return 0
        args.tournaments = ",".join(names)

    if args.check:
        site = Metaculus()
        for name in [t.strip() for t in args.tournaments.split(",") if t.strip()]:
            print(site.describe(name))
            sample = site.open_questions(name)[:1]
            if sample:
                print(f"news for: {sample[0].title[:80]}\n{headlines(sample[0].title, limit=5)}")
        print(f"questions this bot has on record as forecast: {len(load_done(args.state))}")
        routes = [k for k in ("LLM_API_KEY", "GEMINI_API_KEY", "FREE_API_KEY") if os.environ.get(k)]
        if os.environ.get("GEMINI_API_KEY"):            # one tiny call each, so a wrong key or model name shows here
            key = os.environ["GEMINI_API_KEY"]
            for model in (os.environ.get("GEMINI_MODEL") or GEMINI_MODELS).split(","):
                try:
                    text = make_llm([(GEMINI_OPENAI, key, model.strip())], pause=lambda s: None, timeout=60)("Reply with the word ready.")
                    print(f"gemini {model.strip()}: ok ({text.strip()[:20]!r})")
                except Exception as err:
                    print(f"gemini {model.strip()}: {str(err)[:200]}")
            try:
                print(f"gemini web search: ok ({len(gemini_search(key, 'What is the most recent rate decision by the Bank of Canada? One sentence.'))} characters)")
            except Exception as err:
                print(f"gemini web search: {str(err)[:200]}")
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
        if gemini_key:
            try:
                found = gemini_search(gemini_key, SEARCH_ASK.format(today=today, title=q.title,
                                                                    criteria=q.resolution_criteria[:3000]),
                                      os.environ.get("GEMINI_SEARCH_MODEL") or "gemini-2.5-flash")
                if found:
                    notes += "\n\nNotes from a web search made today:\n" + found[:6000]
            except Exception as err:
                print(f"  web search failed: {str(err)[:160]}", flush=True)
        if search_model and os.environ.get("LLM_API_KEY"):
            notes += "\n\nNotes from a model with web search:\n" + ask_research(
                "List the most relevant recent facts, base rates and scheduled events for this forecasting "
                f"question. Say plainly what you do not know.\n\n{q.title}\n{q.resolution_criteria}")
        return notes

    done = skipped = 0
    began = time.time()
    already = load_done(args.state)
    for name in [t.strip() for t in args.tournaments.split(",") if t.strip()]:
        for q in closing_first(site.open_questions(name)):
            if done + skipped >= args.max_questions or time.time() - began > args.minutes * 60:
                break
            if q.type not in SUPPORTED or q.id in already:      # one forecast per question, ever
                continue
            try:
                result = forecast_question(q, ask, research, today, n_forecasters=args.forecasters,
                                           critic=not args.no_critic, parallel=True)
                shown = result.forecast if q.type in ("binary", "multiple_choice") else "CDF ok"
                print(f"[{name}/{q.id}] {q.type}: {q.title[:70]} -> {shown} ({result.used} usable)", flush=True)
                if args.submit:
                    site.submit(q, result.forecast, result.comment)
                    mark_done(args.state, q.id)
                    already.add(q.id)
                done += 1
            except Exception as err:        # skip the question, never post a doubtful forecast
                skipped += 1
                print(f"[{name}/{q.id}] {q.type} skipped: {err}", flush=True)
    print(f"forecast {done}, skipped {skipped}")
    return 0                                # a skipped question must not mark the scheduled run as failed


if __name__ == "__main__":
    raise SystemExit(main())
