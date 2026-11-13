"""Offline checks for label-window leakage across Search and rolling OOD splits."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from experiments.base.label_boundary import (
    label_horizon, load_label_availability, mask_labels_at_cutoff, split_label_views,
)


def fixture(root, horizon=5):
    calendar = pd.bdate_range("2021-01-04", periods=100, name="date")
    dates = calendar.strftime("%Y%m%d").astype(int).to_numpy()
    index = pd.MultiIndex.from_product([dates, [f"S{i:02}" for i in range(32)]],
                                      names=["date", "stock_code"])
    rng = np.random.default_rng(7)
    x = pd.DataFrame(rng.normal(size=(len(index), 2)), index=index, columns=["close", "volume"])
    y = pd.DataFrame({f"return{horizon}": rng.normal(0, .03, len(index))}, index=index)
    w = pd.DataFrame({"w": np.ones(len(index))}, index=index)
    paths = {name: str(root / f"{name}.parquet") for name in ("x", "y", "w", "calendar")}
    for name, frame in (("x", x), ("y", y), ("w", w)):
        frame.to_parquet(paths[name])
    pd.DataFrame({"date": calendar}).to_parquet(paths["calendar"])
    benchmark = root / "index.csv"
    pd.DataFrame({"datetime": calendar, "open": 100., "close": 100., "high": 101.,
                  "low": 99., "volume": 1.}).to_csv(benchmark, index=False)
    split = {"train_range": [int(dates[0]), int(dates[39])],
             "valid_range": [int(dates[40]), int(dates[69])]}
    dataset = {"x_path": paths["x"], "y_path": paths["y"], "w_path": paths["w"],
               "index_path": str(benchmark), "label_calendar_path": paths["calendar"],
               "label_horizon": horizon, "lookback_window": 1, "dilation": 1,
               "search_range": [int(dates[0]), int(dates[69])],
               "evaluate_range": [int(dates[70]), int(dates[89])], "splits": [split]}
    return dataset, dates, x, y, w


class LabelBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="dash-label-boundary-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dataset, self.dates, self.x, self.y, self.w = fixture(self.root)
        self.available = load_label_availability(self.dataset, self.y.index)

    def views(self, split=None):
        return split_label_views(self.y.iloc[:, 0], self.w.iloc[:, 0], self.available,
                                 split or self.dataset["splits"][0], self.dataset)

    def test_horizon_is_explicit_and_positive(self):
        for value in (None, 0, -1, True, 5.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                label_horizon({"label_horizon": value})

    def test_holiday_calendar_not_calendar_days_or_per_stock_rows(self):
        calendar = [20221219, 20221220, 20221221, 20221222, 20221223, 20221227,
                    20221228, 20221229, 20221230, 20230103, 20230104, 20230105,
                    20230106, 20230109]
        index = pd.MultiIndex.from_tuples([(20221222, "A"), (20221222, "B"),
                                          (20221230, "A"), (20230109, "A")],
                                         names=["date", "stock_code"])
        actual = load_label_availability({"label_horizon": 5}, index, calendar=calendar)
        self.assertEqual(actual.iloc[0], 20221230)
        self.assertEqual(actual.iloc[1], 20221230)
        self.assertEqual(actual.iloc[2], 20230109)
        self.assertTrue(pd.isna(actual.iloc[3]))

    def test_longer_horizons_use_same_calendar_contract(self):
        for horizon in (5, 20, 60):
            actual = load_label_availability({**self.dataset, "label_horizon": horizon}, self.y.index)
            self.assertEqual(actual.iloc[0], self.dates[horizon])
            self.assertEqual(int(actual.isna().sum()), horizon * 32)

    def test_explicit_maturity_can_be_later_but_not_earlier(self):
        frame = self.available.to_frame()
        key = self.y.index[0]
        frame.loc[key, "available_on"] = self.dates[6]
        path = self.root / "availability.parquet"
        frame.to_parquet(path)
        cfg = {**self.dataset, "label_available_on_path": str(path)}
        self.assertEqual(load_label_availability(cfg, self.y.index).loc[key], self.dates[6])
        frame.loc[key, "available_on"] = self.dates[4]
        frame.to_parquet(path)
        with self.assertRaisesRegex(ValueError, "horizon"):
            load_label_availability(cfg, self.y.index)

    def test_search_cutoff_cannot_overlap_ood(self):
        cfg = {**self.dataset, "evaluate_range": [int(self.dates[69]), int(self.dates[89])]}
        with self.assertRaisesRegex(ValueError, "Search end"):
            load_label_availability(cfg, self.y.index)

    def test_explicit_maturity_requires_full_calendar(self):
        path = self.root / "availability.parquet"
        frame = self.available.to_frame()
        frame.iloc[-1, 0] = 20300102
        frame.to_parquet(path)
        with self.assertRaisesRegex(ValueError, "full label calendar"):
            load_label_availability({**self.dataset, "label_available_on_path": str(path)}, self.y.index)

    def test_date_level_maturity_and_missing_keys(self):
        frame = self.available.groupby(level="date").first().to_frame()
        path = self.root / "availability.parquet"
        frame.to_parquet(path)
        cfg = {**self.dataset, "label_available_on_path": str(path)}
        pd.testing.assert_series_equal(load_label_availability(cfg, self.y.index), self.available)
        frame.iloc[1:].to_parquet(path)
        with self.assertRaisesRegex(ValueError, "every origin"):
            load_label_availability(cfg, self.y.index)

    def test_training_and_validation_tails_are_purged_not_deleted(self):
        views = self.views()
        for name, total in (("train", 40), ("valid", 30)):
            view = views[name]
            self.assertEqual(int(view.row_mask.sum()), total * 32)
            self.assertEqual(int(view.eligible_mask.sum()), (total - 5) * 32)
            self.assertEqual(int(view.y.isna().sum()), 5 * 32)
            self.assertEqual(int(view.w.eq(0).sum()), 5 * 32)
            self.assertEqual(view.audit["immature_rows"], 5 * 32)

    def test_rolling_ood_purges_both_internal_boundaries_not_test_truth(self):
        split = {"train_range": [int(self.dates[0]), int(self.dates[59])],
                 "valid_range": [int(self.dates[60]), int(self.dates[79])],
                 "test_range": [int(self.dates[80]), int(self.dates[89])]}
        views = self.views(split)
        self.assertEqual(views["train"].audit["cutoff"], self.dates[59])
        self.assertEqual(views["valid"].audit["cutoff"], self.dates[79])
        self.assertEqual(views["valid"].audit["eligible_rows"], 15 * 32)
        self.assertEqual(views["test"].audit["eligible_rows"], 10 * 32)
        self.assertIsNone(views["test"].audit["cutoff"])
        self.assertEqual(views["test"].y.isna().sum(), 0)

    def test_search_cutoff_masks_even_later_configured_validation_rows(self):
        self.dataset["search_range"][1] = int(self.dates[65])
        views = self.views()
        self.assertEqual(views["valid"].audit["cutoff"], self.dates[65])
        self.assertEqual(views["valid"].audit["eligible_rows"], 21 * 32)

    def test_overlap_and_empty_after_purge_fail_closed(self):
        for split in (
            {"train_range": [self.dates[0], self.dates[40]],
             "valid_range": [self.dates[40], self.dates[69]]},
            {"train_range": [self.dates[0], self.dates[3]],
             "valid_range": [self.dates[40], self.dates[69]]},
        ):
            with self.assertRaises(ValueError):
                self.views(split)

    def test_global_mask_preserves_inputs_and_hides_future_values(self):
        source = self.y.copy(deep=True)
        actual_y, actual_w = mask_labels_at_cutoff(self.y, self.w, self.available, self.dates[69])
        immature = self.available.isna() | self.available.gt(self.dates[69])
        self.assertTrue(actual_y.loc[immature].isna().all().all())
        self.assertTrue(actual_w.loc[immature].eq(0).all().all())
        pd.testing.assert_frame_equal(source, self.y)

    def test_factorbase_reads_only_mature_search_labels_and_invalidates_cache(self):
        from dash.data.loading import read_init_data

        def load(horizon=5, read_cache=False):
            cfg = {**self.dataset, "label_horizon": horizon}
            return read_init_data(cfg["x_path"], cfg["y_path"], cfg["w_path"],
                                  cfg["search_range"], cfg["evaluate_range"], cfg["index_path"],
                                  dataset_config=cfg, cache_dir=str(self.root / "cache"),
                                  read_cache=read_cache, write_cache=True)

        features, _, y, w = load()
        self.assertEqual(features.index.get_level_values("date").max(), self.dates[69])
        self.assertTrue(y.loc[self.dates[65]:].isna().all().all())
        self.assertTrue(w.loc[self.dates[65]:].eq(0).all().all())
        cached = load(read_cache=True)
        pd.testing.assert_frame_equal(cached[2], y)
        changed = load(horizon=6, read_cache=True)
        self.assertTrue(changed[2].loc[self.dates[64]].isna().all().all())
        self.assertTrue(y.loc[self.dates[64]].notna().all().all())

    def test_ml_fitting_and_reports_are_invariant_to_boundary_label_poisoning(self):
        from experiments.base.backends.ml import trainer

        class Model:
            def fit(self, x, y, **kwargs):
                self.fit_labels = np.array(y, copy=True)
                return self

            def predict(self, x):
                return x[:, 0]

        cfg = {"dataset": self.dataset, "model": {"family": "ridge"},
               "trainer": {"outdir": str(self.root / "original")}}
        first, second = Model(), Model()
        with patch.object(trainer, "build_model", return_value=first):
            before = trainer.run_backend(cfg)
        poison = self.y.copy()
        dates = poison.index.get_level_values("date")
        mask = ((dates <= self.dates[39]) & self.available.gt(self.dates[39]))
        mask |= self.available.gt(self.dates[69])
        poison.loc[mask] = 999.
        poison.to_parquet(self.dataset["y_path"])
        cfg["trainer"]["outdir"] = str(self.root / "poisoned")
        with patch.object(trainer, "build_model", return_value=second):
            after = trainer.run_backend(cfg)
        np.testing.assert_array_equal(first.fit_labels, second.fit_labels)
        self.assertTrue(np.isfinite(first.fit_labels).all())
        for name in ("train_metrics", "valid_metrics", "label_boundary"):
            self.assertEqual(before["split_logs"][0][name], after["split_logs"][0][name])
        tail = pd.read_csv(self.root / "poisoned" / "fit" / "split_1" / "valid" / f"{self.dates[69]}.csv")
        self.assertEqual(len(tail), 32)
        self.assertTrue(tail.yhat.notna().all())
        self.assertTrue(tail.y.isna().all())
        self.assertTrue(tail.weight.eq(0).all())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_dl_fitting_datasets_exclude_purged_rows(self):
        from experiments.base.data import load_window_dataset
        from experiments.base.backends.dl.trainer import _build_split_datasets

        data = load_window_dataset({"dataset": self.dataset})
        split = self.dataset["splits"][0]
        views = split_label_views(data.y, data.w, data.available_on, split, self.dataset)
        fitting = _build_split_datasets(data, split, views, for_fitting=True)
        predicting = _build_split_datasets(data, split, views)
        for name in ("train", "valid"):
            self.assertEqual(len(fitting[name]), views[name].audit["eligible_rows"])
            self.assertEqual(len(predicting[name]) - len(fitting[name]), 5 * 32)
            self.assertTrue(all(np.isfinite(fitting[name][i][1].item()) for i in range(len(fitting[name]))))

    def test_sandbox_preserves_controlled_policy_and_mounts_metadata_read_only(self):
        from dash.execution.sandbox import _build_runtime_experiment_config, _build_container_dataset_mapping, _build_smoke_splits
        from dash.execution.edit_scope import MODEL_EDIT_PATHS

        protocol = {"dataset": self.dataset}
        runtime = _build_runtime_experiment_config({"dataset": {"label_horizon": 1}}, protocol)
        self.assertEqual(runtime["dataset"]["label_horizon"], 5)
        self.assertNotIn("label_boundary.py", MODEL_EDIT_PATHS)
        metadata = self.root / "availability.parquet"
        self.available.to_frame().to_parquet(metadata)
        runtime["dataset"]["label_available_on_path"] = str(metadata)
        mounts, paths = _build_container_dataset_mapping(runtime, ("y_path", "w_path", "index_path"))
        self.assertIn("label_available_on_path", paths)
        self.assertIn("label_calendar_path", paths)
        self.assertTrue(all(mount.endswith(":ro") for mount in mounts))
        smoke = _build_smoke_splits(runtime, list(map(int, self.dates)), 20)[0]
        self.assertLess(smoke["train_range"][1], smoke["valid_range"][0])
        self.views(smoke)

    def test_all_shipped_configs_have_correct_explicit_horizon(self):
        repo = Path(__file__).resolve().parents[1]
        configs = list((repo / "scripts").rglob("config.yaml"))
        self.assertEqual(len(configs), 5)
        for path in configs:
            with self.subTest(path=str(path)):
                raw = yaml.safe_load(path.read_text())
                self.assertEqual(label_horizon(raw["TASK PROTOCOL CONFIG"]["dataset"]), 5)


if __name__ == "__main__":
    unittest.main()
