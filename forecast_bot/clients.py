"""Network clients. Standard library only. Secrets come from environment variables, never from files.

Checked on Dec 21, 2026 against the API docs generated from Metaculus's repository:
  GET  /api/posts/  (tournaments, statuses, limit, offset, with_cp, include_descriptions)
  POST /api/questions/forecast/  (a JSON list; probability_yes, probability_yes_per_category, continuous_cdf)
NOT confirmed in any docs I could read: the comment call, and the my_forecasts field used to
skip questions already forecast. Both follow Metaculus's public template as I remember it.
The first live run should be in the bot testing area.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from .pipeline import Question

METACULUS = "https://www.metaculus.com/api"


def _call(url: str, headers: dict, payload=None, timeout: int = 120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "Accept": "application/json",
                                          "User-Agent": "forecast-bot/1.0 (Metaculus bot tournament entrant)", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
    return json.loads(body) if body else {}


def questions_from_post(post: dict, any_status: bool = False) -> list[Question]:
    """Turn one post (single question or a group) into Question objects. Skips what is already forecast."""
    raw = []
    if post.get("question"):
        raw.append((post["question"], post))
    group = post.get("group_of_questions") or {}
    for sub in group.get("questions") or []:
        merged = {"description": group.get("description", ""),
                  "resolution_criteria": group.get("resolution_criteria", ""),
                  "fine_print": group.get("fine_print", ""), **sub}
        if sub.get("label") and post.get("title"):
            merged["title"] = f"{post['title']} ({sub['label']})"
        raw.append((merged, post))
    out = []
    for q, post in raw:
        if not any_status:
            if q.get("status", "open") != "open":
                continue
            if ((q.get("my_forecasts") or {}).get("latest") or {}).get("forecast_values"):
                continue
        scaling = q.get("scaling") or {}
        outcomes = scaling.get("inbound_outcome_count") or q.get("inbound_outcome_count")
        out.append(Question(
            id=q["id"], post_id=post["id"], type=q.get("type", ""), title=q.get("title") or post.get("title", ""),
            background=q.get("description") or "", resolution_criteria=q.get("resolution_criteria") or "",
            fine_print=q.get("fine_print") or "", options=list(q.get("options") or []),
            range_min=scaling.get("range_min"), range_max=scaling.get("range_max"),
            zero_point=scaling.get("zero_point"),
            open_lower=bool(scaling.get("open_lower_bound", q.get("open_lower_bound"))),
            open_upper=bool(scaling.get("open_upper_bound", q.get("open_upper_bound"))),
            unit=q.get("unit") or "", cdf_size=int(outcomes) + 1 if outcomes else 201,
            label=q.get("label") or "", group_title=post.get("title") or "",
            close_time=q.get("scheduled_close_time") or "", resolve_time=q.get("scheduled_resolve_time") or "",
            status=q.get("status") or "open"))
    return out


class Metaculus:
    def __init__(self, token: str | None = None):
        self.headers = {"Authorization": f"Token {token or os.environ['METACULUS_TOKEN']}"}

    def open_questions(self, tournament: str, limit: int = 100, any_status: bool = False) -> list[Question]:
        """Open questions in one tournament. A tournament that does not exist yet gives an empty list."""
        out, offset = [], 0
        while True:
            params = {"tournaments": tournament, "statuses": "open", "limit": limit,
                      "offset": offset, "with_cp": "false", "include_descriptions": "true"}
            if any_status:
                del params["statuses"]
            query = urllib.parse.urlencode(params)
            try:
                page = _call(f"{METACULUS}/posts/?{query}", self.headers)
            except urllib.error.HTTPError as err:
                if err.code in (400, 404):
                    return out
                raise
            posts = page.get("results", [])
            for post in posts:
                out.extend(questions_from_post(post, any_status))
            if len(posts) < limit or not page.get("next") or offset >= 4 * limit:   # never crawl the whole site
                return out
            offset += limit

    def describe(self, tournament: str) -> str:
        """One line on what the site returns for a tournament. Needs no model. Prints no secrets."""
        query = urllib.parse.urlencode({"tournaments": tournament, "statuses": "open", "limit": 20,
                                        "with_cp": "false", "include_descriptions": "true"})
        try:
            page = _call(f"{METACULUS}/posts/?{query}", self.headers)
        except urllib.error.HTTPError as err:
            try:
                body = " ".join(err.read().decode("utf-8", "replace").split())[:300]
            except Exception:
                body = ""
            token = os.environ.get("METACULUS_TOKEN", "")
            return (f"{tournament}: HTTP {err.code} (token {'set, ' + str(len(token)) + ' characters' if token else 'EMPTY'}) "
                    f"server said: {body}").rstrip()
        posts = page.get("results", [])
        questions = [q for post in posts for q in questions_from_post(post)]
        kinds: dict[str, int] = {}
        for q in questions:
            kinds[q.type] = kinds.get(q.type, 0) + 1
        fields = sorted((posts[0].get("question") or {}).keys()) if posts else []
        return (f"{tournament}: {len(posts)} open posts, {len(questions)} questions to forecast, "
                f"types {kinds}, question fields {fields}")

    def submit(self, q: Question, forecast, comment: str) -> None:
        entry = {"question": q.id}
        key = {"binary": "probability_yes", "multiple_choice": "probability_yes_per_category"}.get(q.type, "continuous_cdf")
        entry[key] = forecast
        _call(f"{METACULUS}/questions/forecast/", self.headers, [entry])
        if not comment:
            return
        try:        # the rules ask for a reasoning comment; a failed comment must not lose the forecast
            _call(f"{METACULUS}/comments/create/", self.headers,
                  {"text": comment, "parent": None, "included_forecast": True, "is_private": True, "on_post": q.post_id})
        except Exception as err:
            print(f"[{q.id}] forecast posted but comment failed: {err}")


GEMINI = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_OPENAI = GEMINI + "/openai"
GEMINI_MODELS = "gemini-3.5-flash,gemini-2.5-pro,gemini-2.5-flash"     # free-tier text models on Google's price list, Dec 2026


def gemini_search(key: str, prompt: str, model: str = "gemini-2.5-flash", timeout: int = 120) -> str:
    """One answer grounded in Google Search, through Gemini's own API. Free tier: some hundreds a day."""
    reply = _call(f"{GEMINI}/models/{model}:generateContent", {"x-goog-api-key": key},
                  {"contents": [{"parts": [{"text": prompt}]}], "tools": [{"google_search": {}}]}, timeout=timeout)
    parts = ((reply.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    return "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()


SMALL = ("nano", "mini", "small", "tiny", "lite", "fast", "lightning", "-1b", "-2b", "-3b", "-4b", "-7b", "-8b",
         "-9b", "-12b", "1.7b", "guard", "vision", "-vl", "omni", "embed", "coder", "code", "toolcall", "lyria")


def pick_free_models(listing: dict, limit: int = 4) -> list[str]:
    """Free text models from an OpenRouter-style model list, likely strongest first.

    Free model names change every few months, so the bot reads the live list instead of trusting
    names written here. Strength is a guess: small and special-purpose models are dropped, then
    newer and larger-context models come first, one per maker so the forecasts differ.
    """
    rows = []
    for m in listing.get("data", []):
        price = m.get("pricing") or {}
        mid = str(m.get("id", ""))
        if not mid or str(price.get("prompt")) not in ("0", "0.0") or str(price.get("completion")) not in ("0", "0.0"):
            continue
        low = mid.lower()
        if not low.endswith(":free") or low.startswith("~"):       # aliases and non-chat freebies
            continue
        if any(tag in low for tag in SMALL) or (m.get("context_length") or 0) < 30000:
            continue
        outputs = ((m.get("architecture") or {}).get("output_modalities")) or ["text"]
        if "text" not in outputs:
            continue
        rows.append((-(m.get("created") or 0), -(m.get("context_length") or 0), mid))
    picked, makers = [], set()
    for _, _, mid in sorted(rows):
        maker = mid.split("/")[0]
        if maker in makers:
            continue
        makers.add(maker)
        picked.append(mid)
        if len(picked) >= limit:
            break
    return picked


def free_models(base_url: str, limit: int = 4) -> list[str]:
    try:
        return pick_free_models(_call(f"{base_url.rstrip('/')}/models", {}, timeout=40), limit)
    except Exception as err:
        print(f"could not read the model list: {err}")
        return []


def make_llm(routes: list[tuple[str, str, str]] | None = None, rotate: bool | None = None, pause=time.sleep,
             timeout: int = 150):
    """Chat call for OpenAI-style endpoints. `routes` is a list of (base_url, key, model), tried in order.

    From the environment: the main route is LLM_BASE_URL + LLM_API_KEY with each model in LLM_MODEL
    (comma separated). An optional second route, FREE_API_KEY with FREE_MODEL, is used when the main
    one fails, for example when donated credits run out. With FREE_API_KEY and no FREE_MODEL, the
    free models are read from the service's live list. So the bot degrades instead of stopping.

    With `rotate`, each call starts at the next model, so several forecasts come from different
    models. That is the default when only free models are in use.
    """
    if routes is None:
        env = os.environ
        base = (env.get("LLM_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
        routes = [(base, env["LLM_API_KEY"], m.strip()) for m in env.get("LLM_MODEL", "").split(",")
                  if m.strip() and env.get("LLM_API_KEY")] if env.get("LLM_API_KEY") else []
        paid = len(routes)
        if env.get("GEMINI_API_KEY"):                  # Google's own free tier: stronger and faster than free routers
            names = [m.strip() for m in (env.get("GEMINI_MODEL") or GEMINI_MODELS).split(",") if m.strip()]
            routes += [(GEMINI_OPENAI, env["GEMINI_API_KEY"], m) for m in names]
        free_base = (env.get("FREE_BASE_URL") or base).rstrip("/")
        if env.get("FREE_API_KEY"):
            names = [m.strip() for m in env.get("FREE_MODEL", "").split(",") if m.strip()]
            for name in free_models(free_base) + ["openrouter/free"]:   # the last is the service's own free router
                if name not in names:
                    names.append(name)
            routes += [(free_base, env["FREE_API_KEY"], m) for m in names]
            print(f"free models in use: {names}")
        if rotate is None:
            rotate = paid == 0
    if not routes:
        raise RuntimeError("no model route configured")
    turn = [0]
    failures: dict[str, int] = {}

    def attempt(base_url: str, key: str, name: str, prompt: str):
        began = time.time()
        try:
            reply = _call(f"{base_url.rstrip('/')}/chat/completions", {"Authorization": f"Bearer {key}"},
                          {"model": name, "messages": [{"role": "user", "content": prompt}]}, timeout=timeout)
            text = (reply.get("choices") or [{}])[0].get("message", {}).get("content")
            if text:
                print(f"  model {name}: answered in {time.time() - began:.0f}s", flush=True)
                return text, None
            return None, f"{name}: empty reply {str(reply.get('error') or '')[:160]}"
        except urllib.error.HTTPError as err:
            try:
                detail = " ".join(err.read().decode("utf-8", "replace").split())[:160]
            except Exception:
                detail = ""
            return None, f"{name}: HTTP {err.code} {detail}"
        except Exception as err:
            return None, f"{name}: {err}"

    def ask(prompt: str) -> str:
        last = None
        start = turn[0] % min(3, len(routes)) if rotate else 0     # share the work among the three best only
        turn[0] += 1
        order = routes[start:] + routes[:start]
        for sweep in (1, 2):
            # a model that keeps failing in this run is left out while any other model still works
            live = [r for r in order if failures.get(r[2], 0) < 2] or order
            for base_url, key, name in live:
                text, last = attempt(base_url, key, name, prompt)
                if text:
                    failures[name] = 0
                    return text
                failures[name] = failures.get(name, 0) + 1
                print(f"  model call failed: {last}", flush=True)
            if sweep == 1:
                pause(25)                              # free tiers allow only a few calls a minute
        raise RuntimeError(f"all models failed: {last}")
    return ask
