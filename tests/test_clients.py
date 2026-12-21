import unittest

from unittest import mock

from forecast_bot import clients
from forecast_bot.clients import questions_from_post


class PostParsingTests(unittest.TestCase):
    def test_single_numeric_question(self):
        post = {"id": 9, "title": "T", "question": {
            "id": 5, "type": "numeric", "title": "How many?", "status": "open",
            "scaling": {"range_min": 0, "range_max": 10, "zero_point": None,
                        "open_lower_bound": False, "open_upper_bound": True}}}
        (q,) = questions_from_post(post)
        self.assertEqual((q.id, q.post_id, q.cdf_size, q.open_lower, q.open_upper), (5, 9, 201, False, True))

    def test_discrete_size_and_top_level_bounds(self):
        post = {"id": 9, "question": {"id": 6, "type": "discrete", "title": "Count?", "open_upper_bound": True,
                                      "scaling": {"range_min": 0, "range_max": 10, "inbound_outcome_count": 10}}}
        (q,) = questions_from_post(post)
        self.assertEqual((q.cdf_size, q.open_upper), (11, True))

    def test_group_and_already_forecast(self):
        post = {"id": 3, "title": "Rates", "group_of_questions": {"resolution_criteria": "RC", "questions": [
            {"id": 1, "type": "binary", "label": "March", "status": "open"},
            {"id": 2, "type": "binary", "label": "June", "status": "open",
             "my_forecasts": {"latest": {"forecast_values": [0.4, 0.6]}}},
            {"id": 4, "type": "binary", "label": "Sept", "status": "closed"}]}}
        qs = questions_from_post(post)
        self.assertEqual([q.id for q in qs], [1])
        self.assertEqual((qs[0].title, qs[0].resolution_criteria), ("Rates (March)", "RC"))

    def test_notebook_post_gives_nothing(self):
        self.assertEqual(questions_from_post({"id": 1, "notebook": {"markdown": "x"}}), [])


class ModelRouteTests(unittest.TestCase):
    def test_falls_through_to_the_next_route(self):
        seen = []

        def fake(url, headers, payload=None, timeout=0):
            seen.append(payload["model"])
            if payload["model"] == "paid":
                raise RuntimeError("402 out of credit")
            return {"choices": [{"message": {"content": "Probability: 30%"}}]}
        with mock.patch.object(clients, "_call", fake):
            ask = clients.make_llm([("https://a", "k1", "paid"), ("https://a", "k2", "free")])
            self.assertEqual(ask("q"), "Probability: 30%")
        self.assertEqual(seen, ["paid", "free"])

    def test_missing_tournament_gives_empty_list(self):
        import urllib.error

        def fake(url, headers, payload=None, timeout=0):
            raise urllib.error.HTTPError(url, 404, "not found", None, None)
        with mock.patch.object(clients, "_call", fake):
            self.assertEqual(clients.Metaculus("t").open_questions("not-yet-open"), [])


if __name__ == "__main__":
    unittest.main()


class DescribeTest(unittest.TestCase):
    def test_describe_reports_http_errors_without_raising(self):
        import urllib.error
        from unittest import mock
        from forecast_bot import clients
        site = clients.Metaculus(token="x")
        err = urllib.error.HTTPError("u", 403, "forbidden", {}, None)
        with mock.patch.object(clients, "_call", side_effect=err):
            self.assertTrue(site.describe("bot-testing-area").startswith("bot-testing-area: HTTP 403"))

    def test_describe_counts_questions(self):
        from unittest import mock
        from forecast_bot import clients
        site = clients.Metaculus(token="x")
        page = {"results": [{"id": 1, "title": "t", "question": {"id": 2, "type": "binary", "status": "open"}}]}
        with mock.patch.object(clients, "_call", return_value=page):
            line = site.describe("bot-testing-area")
        self.assertIn("1 open posts, 1 questions to forecast", line)


class StateTest(unittest.TestCase):
    def test_done_record_round_trip(self):
        import os
        import tempfile
        from forecast_bot import run
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "state", "forecast.txt")
            self.assertEqual(run.load_done(path), set())
            run.mark_done(path, 12)
            run.mark_done(path, 34)
            self.assertEqual(run.load_done(path), {12, 34})
