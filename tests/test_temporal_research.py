"""FR-009 regression tests. Synthetic inputs only, no saved artifacts needed."""

import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit


def replay_rows():
    parts = []
    counts = [5036, 4819, 4913, 4783, 4912, 4759, 4670, 4853]
    for month, n in enumerate(counts, start=3):
        label = ["Mar-Apr", "May-Jun", "Jul-Aug", "Sep-Oct"][(month - 3) // 2]
        start = pd.Timestamp(2025, month, 1)
        days = pd.date_range(start, start + pd.DateOffset(months=1), inclusive="left")
        parts.append(pd.DataFrame({"date": np.resize(days.to_numpy(), n), "period": label}))
    rows = pd.concat(parts, ignore_index=True)
    return rows.assign(
        load_id=rows.index,
        actual=100.0,
        EN=120.0,
        RPM_OLS=90.0,
        B_market=100.0,
        A_no_market=81.0,
        V2=90.0,
    )


def shipments():
    dates = pd.date_range("2025-01-01", "2025-06-30")
    return pd.DataFrame(
        {
            "date": dates,
            "pickup": "P",
            "delivery": "D",
            "equipment": "Dry Van",
            "weight": 32000.0,
            "distance": 360.0,
            "market_index": 1.0,
            "posted_rate": 720.0,
            "pickup_lat": 34.0,
            "pickup_lon": -83.0,
            "delivery_lat": 35.0,
            "delivery_lon": -84.0,
        }
    )


class TestTemporalResearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        sys.path.insert(0, scripts)
        try:
            cls.replay = importlib.import_module("replay_v2")
            cls.paired = importlib.import_module("compare_replay")
            cls.controls = importlib.import_module("ablate_temporal")
            cls.choice = importlib.import_module("check_temporal_choice")
            cls.market = importlib.import_module("check_market_components")
            cls.window = importlib.import_module("check_training_window")
            cls.assess = importlib.import_module("assess_temporal")
        finally:
            sys.path.remove(scripts)
        cls.rows = replay_rows()
        cls.metrics = pd.DataFrame(
            [
                {"period": period, "model": model, "n": len(group), "mae": loss}
                for period, group in cls.rows.groupby("period")
                for model, loss in zip(cls.paired.MODELS, [20, 10, 0, 19, 10], strict=True)
            ]
        )

    def test_feature_contract(self):
        d = shipments()
        x = self.replay.features(d.assign(quote_signal=999), d, ["P", "D"], False)
        self.assertFalse({"posted_rate", "quote_signal", "load_id", "mkt"} & set(x))

    def test_training_weight_median(self):
        d = shipments()
        test = d.iloc[:2].copy()
        test["weight"] = [np.nan, -40000]
        x = self.replay.features(test, d, [], False)
        np.testing.assert_allclose(x.w, [0, 0.8])

    def test_daily_median(self):
        d = shipments()
        test = d.iloc[:3].assign(date=d.date.iloc[0], market_index=[1.0, np.nan, 1.4])
        x = self.replay.features(test, d, [], True)
        np.testing.assert_allclose(x.mkt, 0.2)

    def test_scoring_units(self):
        d = pd.DataFrame({"actual": [100, 100], "p": [90, 120]})
        s = self.replay.scores(d, ["p"]).loc["p"]
        self.assertEqual(s.mae, 15)
        self.assertEqual(s.bias, 5)
        self.assertEqual(s.within_10_pct, 50)
        self.assertEqual(s.top_1pct_mae_contribution, 10)

    def test_weekly_sign_and_coverage(self):
        result = self.paired.compare(self.rows, self.metrics)
        r = result["summary"].loc["B_market vs EN"]
        self.assertEqual(r.weeks_won, 35)
        self.assertEqual(r.months_won, 8)
        self.assertEqual(r.omit_week_min, 20)
        self.assertEqual(r.loads_won_pct, 100)

    def test_duplicate_identifier(self):
        with self.assertRaises(ValueError):
            self.paired.validate(self.rows.assign(load_id=1), self.metrics)

    def test_broken_blend(self):
        with self.assertRaises(AssertionError):
            self.paired.validate(self.rows.assign(V2=91), self.metrics)

    def test_stale_metrics(self):
        with self.assertRaises(AssertionError):
            self.paired.validate(self.rows, self.metrics.assign(mae=99))

    def test_contrast_sign(self):
        d = self.rows.assign(none120=125, none30=110, daily120=105, daily_equal=115)
        _, _, gains, _ = self.controls.summarize(d)
        self.assertEqual(gains.loc["Add daily market at 120d", "Mar-Oct"], 20)
        self.assertEqual(gains.loc["Add LightGBM without market at 120d", "Mar-Oct"], 6)

    def test_no_empty_history(self):
        with self.assertRaises(ValueError):
            self.choice.choose(self.rows.iloc[:0])

    def test_tie_break(self):
        self.assertEqual(self.choice.choose(self.rows.assign(V2=100)), "B_market")

    def test_decision_uses_past_only(self):
        d = self.rows.copy()
        d.loc[d.date.dt.month >= 7, "actual"] = 81
        choices, out = self.choice.simulate(d)
        self.assertEqual(choices.previous_block.tolist(), ["B_market", "B_market", "A_no_market"])
        self.assertEqual(choices.all_previous.tolist(), ["B_market"] * 3)
        self.assertEqual(len(out), 28890)
        self.assertTrue(out.load_id.is_unique)

    def test_trailing_seven_days(self):
        d = shipments().iloc[:8].assign(market_index=np.arange(1, 9))
        parts = self.market.market_parts(d)
        self.assertEqual(parts.level.iloc[0], 1)
        self.assertEqual(parts.level.iloc[-1], 5)
        self.assertEqual(parts.departure.iloc[-1], 3)

    def test_future_market_isolation(self):
        d = shipments()
        before = self.market.market_parts(d)
        d.loc[90:, "market_index"] = 10
        pd.testing.assert_frame_equal(before.iloc[:90], self.market.market_parts(d).iloc[:90])

    def test_missing_day(self):
        with self.assertRaises(ValueError):
            self.market.market_parts(shipments().drop(index=7))

    def test_no_valid_daily_index(self):
        with self.assertRaises(ValueError):
            self.market.market_parts(shipments().assign(market_index=0))

    def test_window_cutoff_and_leads(self):
        start = pd.Timestamp("2025-05-01")

        def predict(train, new, target, market):
            self.assertLess(train.date.max(), start)
            self.assertTrue(train.index.equals(target.index))
            self.assertNotIn("posted_rate", new)
            self.assertTrue(market)
            return new.distance.to_numpy() * 2

        with patch.object(self.window, "component", side_effect=predict) as model:
            out = self.window.forecast(shipments(), start)
        self.assertEqual([len(call.args[0]) for call in model.call_args_list], [120, 90])
        self.assertEqual(out.lead.value_counts().to_dict(), {1: 31, 2: 30})

    def test_short_history_rejected(self):
        with self.assertRaises(ValueError):
            self.window.forecast(shipments(), pd.Timestamp("2025-03-01"))

    def test_window_gain_direction(self):
        d = pd.DataFrame({"actual": [100], "recent90": [90], "expanding": [120]})
        self.assertEqual(self.window.measure(d)["gain_usd"], 10)

    def test_alignment_by_identifier(self):
        d = self.rows.head(5)
        ref = d.set_index("load_id")
        pd.testing.assert_frame_equal(self.assess.aligned(d.iloc[::-1], ref), ref)

    def test_mismatched_prices(self):
        d = self.rows.head(5)
        with self.assertRaises(AssertionError):
            self.assess.aligned(d.assign(actual=101), d.set_index("load_id"))

    def test_invalid_prices(self):
        for value in [np.nan, np.inf, 0, -1]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.assess.check_prices(pd.DataFrame({"x": [value]}))

    def test_matched_horizons(self):
        ref = self.rows.set_index("load_id")
        blocks = []
        for start in pd.date_range("2025-05-01", "2025-09-01", freq="MS"):
            block = ref.loc[
                ref.date.between(start, start + pd.DateOffset(months=2), inclusive="left")
            ]
            lead = 1 + (block.date.dt.month > start.month).astype(int)
            blocks.append(
                block.assign(
                    origin=start.strftime("%Y-%m"), lead=lead, expanding=100.0, recent90=100 + lead
                )
            )
        data = pd.concat(blocks).reset_index()
        primary, paired = self.assess.windows(data, ref)
        self.assertEqual(len(primary), 28890)
        result = paired.set_index(["model", "month"]).loc[("recent90", "Jun-Sep")]
        self.assertEqual(result.n, 19124)
        self.assertEqual(result.extra_mae_2, 1)
        with self.assertRaises(AssertionError):
            self.assess.windows(data.assign(lead=1), ref)

    def test_control_half_lives(self):
        d = shipments()
        train, test = d.iloc[:121], d.iloc[121:]
        with patch.object(self.controls, "HuberRegressor") as model:
            model.return_value.predict.return_value = np.full(len(test), np.log(2))
            prices = self.controls.fit_controls(train, test, train.posted_rate, "synthetic")
        calls = model.return_value.fit.call_args_list
        self.assertEqual(len(calls), 4)
        for call, days in zip(calls[:3], [120, 30, 120], strict=True):
            weights = call.kwargs["sample_weight"]
            self.assertAlmostEqual(weights.iloc[-1], 1.0)
            self.assertAlmostEqual(weights.iloc[-1 - days], 0.5)
        self.assertIsNone(calls[3].kwargs["sample_weight"])
        np.testing.assert_allclose(prices.to_numpy(), 720.0)

    def test_assessment_weights_shipments(self):
        d = self.rows.iloc[[0, 1, -1]].copy()
        d["EN"] = [100, 100, 130]
        result = self.assess.compare(d, ["EN", "B_market"])
        self.assertEqual(result.loc["EN", "mae"], 10)
        self.assertEqual(result.loc["EN", "worst_block"], 30)
        self.assertEqual(result.loc["EN", "gain_vs_B"], -10)
