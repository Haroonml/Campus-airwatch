import unittest
from datetime import date, timedelta

from app import MIN_TRAIN, aqi_category, build_features, load_data, walk_forward_eval


class ModelTests(unittest.TestCase):
    def test_category_boundaries(self):
        for value, expected in [(0, "Good"), (30, "Good"), (31, "Satisfactory"),
                                (60, "Satisfactory"), (61, "Moderate"), (90, "Moderate"),
                                (91, "Poor"), (120, "Poor"), (121, "Very Poor"),
                                (250, "Very Poor"), (251, "Severe")]:
            with self.subTest(value=value):
                self.assertEqual(aqi_category(value), expected)

    def test_gap(self):
        start = date(2025, 1, 1)
        data = {start + timedelta(days=i): (20, 12) for i in (0, 1, 2, 4, 5, 6, 7)}
        self.assertEqual([r.day for r in build_features(data)], [start + timedelta(days=7)])

    def test_walk_forward_has_no_future_information(self):
        start = date(2025, 1, 1)
        data = {start + timedelta(days=i): (10 + (7*i) % 29, 16) for i in range(60)}
        pivot = start + timedelta(days=48)
        altered = {d: (v if d < pivot else (v[0] + 200, 16)) for d, v in data.items()}
        full = walk_forward_eval(build_features(data))
        changed = walk_forward_eval(build_features(altered))
        self.assertIsNone(full[MIN_TRAIN-1]["ridge"])
        self.assertIsNotNone(full[MIN_TRAIN]["ridge"])
        for a, b in zip(full, changed):
            if a["date"] <= pivot:
                for field in ("ridge", "persistence", "recent_mean", "forecast", "forecast_method"):
                    self.assertEqual(a[field], b[field])
        cutoff = [r for r in full if r["date"] < pivot]
        earlier = {d: v for d, v in data.items() if d < pivot}
        self.assertEqual(walk_forward_eval(build_features(earlier)), cutoff)

    def test_constant_and_short_series(self):
        start = date(2025, 1, 1)
        self.assertEqual(walk_forward_eval(build_features({start: (8, 12)})), [])
        data = {start + timedelta(days=i): (8, 12) for i in range(50)}
        last = walk_forward_eval(build_features(data))[-1]
        self.assertEqual((last["ridge"], last["forecast_method"]), (8, "persistence"))

    def test_ingestion(self):
        with self.assertRaises(ValueError):
            load_data(b"")
        with self.assertRaises(ValueError):
            load_data(b"date,pm25\n")
        data, counts = load_data(b"date,pm25,hours\n2026-01-04,2,5\n\n"
                                 b"bad,1,12\n2026-01-01,12,10\n2026-01-01,30,9\n")
        self.assertEqual(list(data.values()), [(12, 10)])
        self.assertEqual([counts[k] for k in ("short","blank","malformed","duplicate","missing")],
                         [1, 1, 1, 1, 2])


if __name__ == "__main__":
    unittest.main()
