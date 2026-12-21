import random
import unittest

from forecast_bot import core


class BinaryTests(unittest.TestCase):
    def test_parse_takes_last_and_handles_markup(self):
        text = "First thought Probability: 40%\nAfter review **Probability: 12.5%**"
        self.assertAlmostEqual(core.parse_probability(text), 0.125)

    def test_parse_rejects_missing_and_out_of_range(self):
        self.assertIsNone(core.parse_probability("no number here"))
        self.assertIsNone(core.parse_probability("Probability: 140%"))

    def test_aggregate_is_median_and_clamped(self):
        self.assertAlmostEqual(core.aggregate_binary([0.2, None, 0.4, 0.9]), 0.4)
        self.assertEqual(core.aggregate_binary([0.0, 0.0001]), 0.01)
        self.assertEqual(core.aggregate_binary([1.0]), 0.99)
        with self.assertRaises(ValueError):
            core.aggregate_binary([None])


class OptionTests(unittest.TestCase):
    OPTS = ["Yes, before June", "Yes, after June", "No"]

    def test_parse_and_normalise(self):
        text = "Yes, before June: 0%\nYes, after June: 30%\n**No**: 70%"
        parsed = core.parse_options(text, self.OPTS)
        out = core.aggregate_options([parsed], self.OPTS)
        self.assertAlmostEqual(sum(out.values()), 1.0, places=12)
        self.assertGreaterEqual(min(out.values()), 0.01 - 1e-12)
        self.assertGreater(out["No"], out["Yes, after June"])

    def test_missing_option_is_rejected(self):
        self.assertIsNone(core.parse_options("No: 70%", self.OPTS))

    def test_all_zero_falls_back_to_uniform(self):
        out = core.normalise_options({"a": 0, "b": 0})
        self.assertEqual(out, {"a": 0.5, "b": 0.5})


class NumericTests(unittest.TestCase):
    def test_parse_percentiles_with_commas_and_exponents(self):
        text = "Percentile 10: 1,200\nPercentile 50: 3.5e3\nPercentile 90: 12,000.5"
        self.assertEqual(core.parse_percentiles(text), {10.0: 1200.0, 50.0: 3500.0, 90.0: 12000.5})

    def test_parse_rejects_falling_values(self):
        self.assertIsNone(core.parse_percentiles("Percentile 10: 5\nPercentile 50: 4\nPercentile 90: 9"))

    def test_log_axis_endpoints(self):
        self.assertAlmostEqual(core.location_to_value(0, 1, 1000, 0), 1)
        self.assertAlmostEqual(core.location_to_value(1, 1, 1000, 0), 1000)
        self.assertAlmostEqual(core.location_to_value(0.5, 1, 1000, 0), 1000 ** 0.5, places=6)

    def test_cdf_is_legal_for_every_bound_type(self):
        pct = {5: 12, 25: 20, 50: 31, 75: 45, 95: 80}
        for lower in (True, False):
            for upper in (True, False):
                cdf = core.build_cdf(pct, 0, 100, lower, upper)
                self.assertEqual(core.check_cdf(cdf, lower, upper), [], (lower, upper))
        # the median should sit near the 50th percentile value (31 of 100 -> index 62)
        cdf = core.build_cdf(pct, 0, 100, False, False)
        self.assertAlmostEqual(cdf[62], 0.5, delta=0.02)

    def test_spike_forecast_is_spread_to_a_legal_step(self):
        pct = {10: 49.99, 50: 50.0, 90: 50.01}          # nearly all mass in one bin
        cdf = core.build_cdf(pct, 0, 100, False, False)
        self.assertEqual(core.check_cdf(cdf, False, False), [])

    def test_forecast_outside_the_range(self):
        pct = {10: 150, 50: 200, 90: 300}               # all above an open upper bound
        cdf = core.build_cdf(pct, 0, 100, False, True)
        self.assertEqual(core.check_cdf(cdf, False, True), [])
        self.assertLess(cdf[-1], 0.2)                    # most mass stays above the range
        closed = core.build_cdf(pct, 0, 100, False, False)
        self.assertEqual(core.check_cdf(closed, False, False), [])

    def test_random_forecasts_always_legal(self):
        rng = random.Random(7)
        for _ in range(500):
            lo = rng.uniform(-1e4, 1e4)
            hi = lo + rng.uniform(1e-3, 1e6)
            vals = sorted(rng.uniform(lo - (hi - lo), hi + (hi - lo)) for _ in range(5))
            pct = dict(zip([5, 25, 50, 75, 95], vals))
            lower, upper = rng.random() < 0.5, rng.random() < 0.5
            zero = lo - rng.uniform(1, 100) if rng.random() < 0.3 else None
            cdf = core.build_cdf(pct, lo, hi, lower, upper, zero)
            self.assertEqual(core.check_cdf(cdf, lower, upper), [])

    def test_aggregate_cdfs(self):
        a = core.build_cdf({10: 10, 50: 20, 90: 30}, 0, 100, True, True)
        b = core.build_cdf({10: 40, 50: 60, 90: 80}, 0, 100, True, True)
        mean = core.aggregate_cdfs([a, None, b], True, True)
        self.assertEqual(core.check_cdf(mean, True, True), [])


if __name__ == "__main__":
    unittest.main()


class DiscreteTests(unittest.TestCase):
    def test_small_cdf_is_legal(self):
        for size in (3, 11, 51):
            for lower in (True, False):
                for upper in (True, False):
                    cdf = core.build_cdf({10: 2, 50: 4, 90: 7}, 0, 10, lower, upper, None, size)
                    self.assertEqual(core.check_cdf(cdf, lower, upper, size), [], (size, lower, upper))
