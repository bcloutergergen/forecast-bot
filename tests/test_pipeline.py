import unittest

from forecast_bot import core
from forecast_bot.pipeline import Question, forecast_question


def scripted(answers):
    """Fake model: returns canned drafts, a fixed review, then the canned draft again."""
    state = {"i": 0}

    def ask(prompt):
        if "sceptical reviewer" in prompt:
            return "The draft may be slightly too confident."
        answer = answers[state["i"] // 2 % len(answers)]
        state["i"] += 1
        return answer
    return ask


class PipelineTests(unittest.TestCase):
    def test_binary_median_ignores_broken_answers(self):
        q = Question(1, 10, "binary", "Will X happen by March?")
        ask = scripted(["Probability: 20%", "garbage", "Probability: 30%"])
        r = forecast_question(q, ask, lambda q: "no news", "2027-01-05", n_forecasters=3)
        self.assertAlmostEqual(r.forecast, 0.25)
        self.assertEqual(r.used, 2)
        self.assertIn("Probability", r.comment)

    def test_numeric_gives_safe_cdf(self):
        q = Question(2, 20, "numeric", "How many?", range_min=0, range_max=500,
                     open_upper=True, unit="launches")
        text = "Percentile 5: 120\nPercentile 25: 160\nPercentile 50: 200\nPercentile 75: 260\nPercentile 95: 400"
        r = forecast_question(q, scripted([text]), lambda q: "", "2027-01-05", n_forecasters=2)
        self.assertEqual(core.check_cdf(r.forecast, False, True), [])

    def test_multiple_choice(self):
        q = Question(3, 30, "multiple_choice", "Who wins?", options=["A", "B", "C"])
        r = forecast_question(q, scripted(["A: 60%\nB: 30%\nC: 10%"]), lambda q: "", "2027-01-05", n_forecasters=2)
        self.assertAlmostEqual(sum(r.forecast.values()), 1.0)

    def test_all_broken_raises_so_caller_skips(self):
        q = Question(4, 40, "binary", "Will Y?")
        with self.assertRaises(ValueError):
            forecast_question(q, scripted(["nothing useful"]), lambda q: "", "2027-01-05", n_forecasters=2)

    def test_model_errors_do_not_sink_the_question(self):
        q = Question(5, 50, "binary", "Will Z?")
        calls = {"n": 0}

        def flaky(prompt):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise RuntimeError("timeout")
            return "Probability: 70%"
        r = forecast_question(q, flaky, lambda q: "", "2027-01-05", n_forecasters=3, critic=False)
        self.assertAlmostEqual(r.forecast, 0.7)


if __name__ == "__main__":
    unittest.main()
