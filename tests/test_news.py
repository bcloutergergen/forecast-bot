import json
import unittest
from unittest import mock

from forecast_bot import clients, news


class NewsTest(unittest.TestCase):
    def test_keywords_keep_names_and_drop_filler(self):
        words = news.keywords("Will the Bank of Canada cut its policy rate before March 1, 2027?")
        self.assertIn("Bank", words)
        self.assertIn("Canada", words)
        self.assertNotIn("the", [w.lower() for w in words])
        self.assertLessEqual(len(words), 6)

    def test_rss_first_and_enough(self):
        rss = (b"<rss><channel><item><title>Rate cut expected</title><pubDate>Mon, 14 Dec 2026 10:00:00 GMT</pubDate>"
               b"<source>Example Wire</source></item></channel></rss>")
        calls = []

        def get(url, timeout=25):
            calls.append(url)
            if "gdeltproject" in url:
                return b"not json"
            return rss
        text = news.headlines("Will the Bank of Canada cut rates?", get=get)
        self.assertEqual(len(calls), 2)                # one headline is too few, so the second source is asked
        self.assertIn("news.google.com", calls[0])
        self.assertIn("14 Dec 2026 | Example Wire | Rate cut expected", text)

    def test_gdelt_lines_and_duplicates(self):
        arts = [{"title": "Same story", "domain": "a.example", "seendate": "20261214T100000Z"}] * 3 + \
               [{"title": f"Story {i}", "domain": "b.example", "seendate": "20261213T100000Z"} for i in range(3)]
        text = news.headlines("Canada election", get=lambda url, timeout=25: (
            b"<rss/>" if "google" in url else json.dumps({"articles": arts}).encode()))
        self.assertEqual(text.count("Same story"), 1)
        self.assertIn("2026-12-14 | a.example | Same story", text)

    def test_everything_failing_gives_a_plain_note(self):
        def get(url, timeout=25):
            raise OSError("no network")
        self.assertIn("found no recent headlines", news.headlines("Canada election", get=get))


class FreeModelsTest(unittest.TestCase):
    LISTING = {"data": [
        {"id": "a/big:free", "pricing": {"prompt": "0", "completion": "0"}, "context_length": 128000, "created": 30},
        {"id": "a/older:free", "pricing": {"prompt": "0", "completion": "0"}, "context_length": 128000, "created": 10},
        {"id": "b/chat-mini:free", "pricing": {"prompt": "0", "completion": "0"}, "context_length": 128000, "created": 40},
        {"id": "c/paid", "pricing": {"prompt": "0.000001", "completion": "0.000002"}, "context_length": 128000, "created": 50},
        {"id": "d/good:free", "pricing": {"prompt": "0", "completion": "0"}, "context_length": 64000, "created": 20},
        {"id": "e/short:free", "pricing": {"prompt": "0", "completion": "0"}, "context_length": 8000, "created": 60},
    ]}

    def test_picks_free_large_models_one_per_maker(self):
        self.assertEqual(clients.pick_free_models(self.LISTING), ["a/big:free", "d/good:free"])

    def test_rotation_and_moving_on_after_a_failure(self):
        import urllib.error
        seen, waits = [], []
        state = {"first": True}

        def call(url, headers, payload=None, timeout=0):
            seen.append(payload["model"])
            if state["first"]:
                state["first"] = False
                raise urllib.error.HTTPError(url, 429, "slow down", {}, None)
            return {"choices": [{"message": {"content": "ok " + payload["model"]}}]}
        ask = clients.make_llm([("u", "k", "m1"), ("u", "k", "m2")], rotate=True, pause=waits.append)
        with mock.patch.object(clients, "_call", side_effect=call):
            self.assertEqual(ask("x"), "ok m2")        # m1 refused, so the next model answers
            self.assertEqual(ask("x"), "ok m2")        # the second call starts at m2
        self.assertEqual(seen, ["m1", "m2", "m2"])
        self.assertEqual(waits, [])

    def test_a_model_that_keeps_failing_is_left_out(self):
        seen = []

        def call(url, headers, payload=None, timeout=0):
            seen.append(payload["model"])
            if payload["model"] == "bad":
                raise OSError("down")
            return {"choices": [{"message": {"content": "ok"}}]}
        ask = clients.make_llm([("u", "k", "bad"), ("u", "k", "good")], rotate=False, pause=lambda s: None)
        with mock.patch.object(clients, "_call", side_effect=call):
            for _ in range(4):
                ask("x")
        self.assertEqual(seen.count("bad"), 2)

    def test_parallel_forecasters_give_the_same_count(self):
        from forecast_bot.pipeline import Question, forecast_question
        q = Question(id=1, post_id=1, type="binary", title="t")
        r = forecast_question(q, lambda p: "Probability: 30%", lambda q: "", "2026-12-21", n_forecasters=3,
                              critic=False, parallel=True)
        self.assertEqual(r.used, 3)
        self.assertAlmostEqual(r.forecast, 0.3)


class GeminiTest(unittest.TestCase):
    def test_search_reads_the_text_parts(self):
        reply = {"candidates": [{"content": {"parts": [{"text": "The rate is 2%."}, {"other": 1}, {"text": "Next meeting Jan 20."}]}}]}
        with mock.patch.object(clients, "_call", return_value=reply) as call:
            text = clients.gemini_search("k", "q")
        self.assertEqual(text, "The rate is 2%.\nNext meeting Jan 20.")
        self.assertIn("google_search", call.call_args[0][2]["tools"][0])
        self.assertEqual(call.call_args[0][1], {"x-goog-api-key": "k"})

    def test_gemini_routes_come_before_the_free_router(self):
        env = {"GEMINI_API_KEY": "g", "FREE_API_KEY": "f", "FREE_MODEL": "x:free"}
        seen = []

        def call(url, headers, payload=None, timeout=0):
            if url.endswith("/models"):
                return {"data": []}
            seen.append((url, payload["model"]))
            return {"choices": [{"message": {"content": "ok"}}]}
        with mock.patch.dict("os.environ", env, clear=True), mock.patch.object(clients, "_call", side_effect=call):
            clients.make_llm(pause=lambda s: None)("x")
        self.assertEqual(seen[0], (clients.GEMINI_OPENAI + "/chat/completions", "gemini-3.5-flash"))
