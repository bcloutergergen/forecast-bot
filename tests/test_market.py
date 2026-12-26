import datetime as dt
import json
import math
import random
import unittest

from forecast_bot import core, market, run


def series(vol, n=1300, start=100.0, seed=1):
    rng, day, rows, price = random.Random(seed), dt.date(2021, 12, 20), [], start
    while len(rows) < n:
        day += dt.timedelta(days=1)
        if day.weekday() < 5:
            price *= math.exp(rng.gauss(0, vol))
            rows.append((day, price, price * 1.01))
    return rows


class MarketTest(unittest.TestCase):
    def test_period_labels(self):
        self.assertEqual(market.parse_period("Dec 21 - Jan 1", dt.date(2027, 1, 1)), (dt.date(2026, 12, 21), dt.date(2027, 1, 1)))
        self.assertEqual(market.parse_period("Nov 9-20 (wider range)", dt.date(2026, 11, 20)), (dt.date(2026, 11, 9), dt.date(2026, 11, 20)))
        self.assertIsNone(market.parse_period("Apple", dt.date(2026, 11, 20)))

    def test_titles(self):
        self.assertEqual(market.kind_of("How much will Gold Futures total price returns exceed S&P 500 Futures in these biweekly periods of Q1 2027?"), ("spread", ("GC=F", "ES=F")))
        self.assertEqual(market.kind_of("How much will Nvidia's stock price returns exceed Apple's in these biweekly periods of Q1 2027?"), ("spread", ("NVDA", "AAPL")))
        self.assertEqual(market.kind_of("What will be the maximum intraday value of the VIX over these biweekly periods in Q1 2027?")[0], "vixmax")
        self.assertIsNone(market.kind_of("What will the first reported revenues after December 2026 be for the following companies?"))
        self.assertIsNone(market.kind_of("How much will Unknown Corp's stock price returns exceed Apple's in these biweekly periods?"))

    def test_spread_is_centred_and_cdf_is_legal(self):
        a, b = series(0.012, seed=1), series(0.009, seed=2)
        as_of = a[-1][0]
        samples = market.spread_samples(a, b, as_of, as_of + dt.timedelta(days=3), as_of + dt.timedelta(days=14))
        self.assertAlmostEqual(sum(samples) / len(samples), 0, places=6)
        for size in (201, 252, 302):
            cdf = market.cdf_from_samples(samples, -10, 10, True, True, size)
            self.assertEqual(core.check_cdf(cdf, True, True, size), [])
        self.assertTrue(0.4 < market.cdf_from_samples(samples, -10, 10, True, True)[100] < 0.6)

    def test_spread_keeps_what_already_happened(self):
        a, b = series(0.012, seed=1), series(0.009, seed=2)
        as_of = a[-1][0]
        start = a[-4][0]                                   # the period began three trading days ago
        samples = market.spread_samples(a, b, as_of, start, as_of + dt.timedelta(days=9))
        done = 100 * ((a[-1][1] / a[-5][1] - 1) - (b[-1][1] / b[-5][1] - 1))
        self.assertAlmostEqual(sum(samples) / len(samples), done, places=6)

    def test_level_and_vix(self):
        rows = series(0.01, seed=3, start=4.5)
        as_of = rows[-1][0]
        level = market.level_samples(rows, as_of, as_of + dt.timedelta(days=14), "abs")
        self.assertAlmostEqual(sum(level) / len(level), rows[-1][1], places=6)
        vix = market.vixmax_samples(rows, as_of, as_of + dt.timedelta(days=3), as_of + dt.timedelta(days=14))
        self.assertTrue(min(vix) > rows[-1][1] * 0.7)

    def test_yahoo_and_fred_parsers(self):
        raw = json.dumps({"chart": {"result": [{"meta": {"gmtoffset": -18000}, "timestamp": [1797830400, 1797916800],
                                                "indicators": {"quote": [{"close": [10.0, None], "high": [11.0, None]}]}}]}}).encode()
        self.assertEqual(len(market.parse_yahoo(raw)), 1)
        rows = market.parse_fred("observation_date,DGS10\n2026-12-17,4.98\n2026-12-18,.\n2026-12-21  5.01\n")
        self.assertEqual([r[1] for r in rows], [4.98, 5.01])

    def test_fallback_series(self):
        def get(url, timeout=40):
            if "fred" in url:
                raise OSError("blocked")
            return json.dumps({"chart": {"result": [{"meta": {}, "timestamp": [1797830400],
                                                     "indicators": {"quote": [{"close": [4.9], "high": [5.0]}]}}]}}).encode()
        self.assertEqual(market.Prices(get).rows("DGS10|^TNX")[0][1], 4.9)

    def test_due_rule(self):
        now = dt.datetime(2027, 1, 10, 12, 0, tzinfo=dt.timezone.utc)
        close = dt.datetime(2027, 1, 11, 4, 0, tzinfo=dt.timezone.utc)
        self.assertTrue(run.market_due(None, close, now))
        self.assertFalse(run.market_due("2027-01-10T06:00+00:00", close, now))
        self.assertTrue(run.market_due("2027-01-09T23:00+00:00", close, now))
        late = dt.datetime(2027, 1, 11, 3, 37, tzinfo=dt.timezone.utc)
        self.assertTrue(run.market_due("2027-01-11T01:37+00:00", close, late))
        self.assertFalse(run.market_due("2027-01-11T03:07+00:00", close, late))

    def test_run_market_posts_once_and_reports_errors(self):
        import tempfile
        from forecast_bot.pipeline import Question
        rows = series(0.012)
        now = dt.datetime.combine(rows[-1][0], dt.time(12), tzinfo=dt.timezone.utc)
        end = rows[-1][0] + dt.timedelta(days=14)
        start = end - dt.timedelta(days=11)
        q = Question(id=7, post_id=1, type="numeric", title="t", range_min=-10, range_max=10, open_lower=True, open_upper=True,
                     label=f"{start:%b} {start.day} - {end:%b} {end.day}",
                     group_title="How much will Gold Futures total price returns exceed S&P 500 Futures in these biweekly periods of Q1 2027?",
                     close_time=(now + dt.timedelta(days=3)).isoformat(), resolve_time=dt.datetime.combine(end, dt.time(21), tzinfo=dt.timezone.utc).isoformat())

        class Site:
            sent = []
            def open_questions(self, name): return [q]
            def submit(self, q, cdf, comment): self.sent.append((q.id, len(cdf), bool(comment)))

        class Good:
            def rows(self, name): return rows if name.startswith("GC") else series(0.009, seed=2)

        class Bad:
            def rows(self, name): raise RuntimeError("no data")
        with tempfile.TemporaryDirectory() as tmp:
            path, errors = tmp + "/market.json", []
            self.assertEqual(run.run_market(Site(), "m", True, path, now, Bad(), errors), (0, 1))
            self.assertEqual(len(errors), 1)
            self.assertEqual(run.run_market(Site(), "m", True, path, now, Good()), (1, 0))
            self.assertEqual(run.run_market(Site(), "m", True, path, now, Good()), (0, 0))
        self.assertEqual(Site.sent, [(7, 201, True)])


class ClosingFirst(unittest.TestCase):
    def test_soonest_to_close_comes_first_and_unknown_last(self):
        from types import SimpleNamespace as Q
        from forecast_bot.run import closing_first
        qs = [Q(id=1, close_time=None), Q(id=2, close_time="2026-12-28T09:00:00Z"), Q(id=3, close_time="2026-12-28T07:00:00Z")]
        self.assertEqual([q.id for q in closing_first(qs)], [3, 2, 1])
