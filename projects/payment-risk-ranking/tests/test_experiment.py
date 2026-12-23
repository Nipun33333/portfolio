import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from riskrank.evaluate import periods, rank_daily
from riskrank.experiment import fit_experiment, score_batch
from riskrank.features import build_features, ordered_events
from riskrank.simulate import simulate


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame({
            "event_id": ["a", "b", "c", "d"], "account": ["1"]*4,
            "device": ["A", "B", "A", "B"], "merchant": ["m"]*4,
            "region": ["r"]*4, "amount": [10, 20, 30, 40],
            "timestamp": ["2025-01-01T00:00Z", "2025-01-01T00:00Z",
                          "2025-01-01T01:00Z", "2025-01-01T01:00:01Z"]})

    def test_no_future_or_label_leakage(self):
        full = build_features(self.events.assign(fraud=[1, 0, 1, 0]))
        prefix = build_features(self.events.iloc[:3].sample(frac=1, random_state=9))
        pd.testing.assert_frame_equal(full.iloc[:3], prefix)

    def test_tied_events_share_no_state(self):
        features = build_features(self.events)
        self.assertEqual(list(features.known_merchant), [0, 0, 1, 1])
        self.assertEqual(list(features.recent_payments_1h), [0, 0, 2, 1])
        self.assertAlmostEqual(features.loc["c", "amount_vs_history"], np.log(2))

    def test_bad_input(self):
        for frame in (self.events.assign(amount=np.inf), self.events.assign(event_id="one"),
                      self.events.assign(device=None), self.events.drop(columns="region")):
            with self.subTest(columns=list(frame)), self.assertRaises(ValueError):
                ordered_events(frame)

    def test_per_day_budget_and_ties(self):
        frame = ordered_events(self.events).assign(score=0.2)
        frame.loc[3, "timestamp"] += pd.Timedelta(days=1)
        ranked = rank_daily(frame.iloc[::-1], 2)
        self.assertEqual(list(ranked.loc[ranked.review, "event_id"]), ["a", "b", "d"])

    def test_label_delay_before_both_boundaries(self):
        days = pd.Series(pd.date_range("2025-01-01", periods=90, tz="UTC"))
        masks = periods(days, 3)
        self.assertEqual(sum(mask.sum() for mask in masks.values()), 84)
        for left, right in [("train", "validation"), ("validation", "test")]:
            gap = days[masks[right]].min() - days[masks[left]].max()
            self.assertEqual(gap, pd.Timedelta(days=4))


class ReplayTest(unittest.TestCase):
    def test_exported_model_reproduces_last_test_queue(self):
        frame = simulate(days=50, per_day=150, seed=24)
        with tempfile.TemporaryDirectory() as tmp:
            report = fit_experiment(frame, tmp, budget=4, delay=2)
            bundle = joblib.load(Path(tmp) / "model.joblib")
            daily = pd.read_csv(Path(tmp) / "daily_test.csv")
            final = frame.timestamp.dt.floor("D") == frame.timestamp.max().floor("D")
            rows = score_batch(bundle, frame.loc[~final], frame.loc[final].drop(columns="fraud"))
            flags = rows.loc[rows.review].merge(frame[["event_id", "fraud"]], on="event_id")
            self.assertEqual(len(flags), 4)
            self.assertEqual(flags.fraud.sum(), daily.iloc[-1].caught)
            self.assertEqual(int(daily.caught.sum()), report["test"][report["selected_model"]]["caught"])
            with self.assertRaisesRegex(ValueError, "history must end"):
                score_batch(bundle, frame, frame.loc[final])
            with self.assertRaisesRegex(ValueError, "predate"):
                score_batch(bundle, frame.iloc[:0], frame.iloc[:1])


if __name__ == "__main__":
    unittest.main()
