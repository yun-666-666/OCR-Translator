import types
import unittest
from unittest.mock import Mock

import gui_builder
from runtime_metrics import RuntimeMetrics


class RuntimeMetricsTests(unittest.TestCase):
    def test_timing_snapshot_reports_latest_p50_and_p90(self):
        metrics = RuntimeMetrics(max_events=10, clock=lambda: 100.0)

        for value in [0.10, 0.20, 0.30, 0.40, 0.50]:
            metrics.record_timing("capture_duration", value)

        timing = metrics.snapshot()["timings"]["capture_duration"]
        self.assertEqual(timing["count"], 5)
        self.assertAlmostEqual(timing["latest"], 0.50)
        self.assertAlmostEqual(timing["p50"], 0.30)
        self.assertAlmostEqual(timing["p90"], 0.50)

    def test_counters_gauges_and_reset(self):
        metrics = RuntimeMetrics(max_events=10, clock=lambda: 100.0)

        metrics.increment("instant_cache_hit")
        metrics.increment("instant_cache_hit", 2)
        metrics.set_gauge("active_translation_calls", 2)
        metrics.set_gauge("translation_concurrency_limit", 6)

        snapshot = metrics.snapshot()
        self.assertEqual(snapshot["counters"]["instant_cache_hit"], 3)
        self.assertEqual(snapshot["gauges"]["active_translation_calls"], 2)
        self.assertEqual(snapshot["gauges"]["translation_concurrency_limit"], 6)

        metrics.reset()

        reset_snapshot = metrics.snapshot()
        self.assertEqual(reset_snapshot["timings"], {})
        self.assertEqual(reset_snapshot["counters"], {})
        self.assertEqual(reset_snapshot["gauges"], {})
        self.assertEqual(reset_snapshot["labels"], {})

    def test_event_window_is_bounded_by_count_and_age(self):
        current_time = [100.0]
        metrics = RuntimeMetrics(max_events=3, max_age_seconds=5.0, clock=lambda: current_time[0])

        for index, value in enumerate([1.0, 2.0, 3.0, 4.0]):
            current_time[0] = 100.0 + index
            metrics.record_timing("ocr_duration", value)

        timing = metrics.snapshot()["timings"]["ocr_duration"]
        self.assertEqual(timing["count"], 3)
        self.assertAlmostEqual(timing["latest"], 4.0)
        self.assertAlmostEqual(timing["p50"], 3.0)

        current_time[0] = 110.0

        self.assertEqual(metrics.snapshot()["timings"], {})

    def test_labels_are_redacted_before_snapshot_and_summary(self):
        metrics = RuntimeMetrics(clock=lambda: 100.0)
        metrics.set_label(
            "race_winner",
            "Fast profile sk-test-secret Authorization: Bearer abc123XYZ",
        )

        snapshot_value = metrics.snapshot()["labels"]["race_winner"]
        summary = metrics.summary_text()

        self.assertIn("Fast profile", snapshot_value)
        self.assertNotIn("sk-test-secret", snapshot_value)
        self.assertNotIn("Bearer abc123XYZ", snapshot_value)
        self.assertNotIn("Authorization:", summary)
        self.assertNotIn("sk-test-secret", summary)


class RuntimeMetricsPanelTests(unittest.TestCase):
    class TextWidget:
        def __init__(self, mapped):
            self.mapped = mapped
            self.config = Mock()
            self.delete = Mock()
            self.insert = Mock()

        def winfo_exists(self):
            return True

        def winfo_ismapped(self):
            return self.mapped

    def test_hidden_panel_skips_snapshot_but_keeps_refresh_scheduled(self):
        text_widget = self.TextWidget(mapped=False)
        metrics = types.SimpleNamespace(
            snapshot=Mock(side_effect=AssertionError("hidden panel must not snapshot")),
            set_gauge=Mock(),
        )
        root = types.SimpleNamespace(after=Mock(return_value="metrics-after"))
        app = types.SimpleNamespace(
            runtime_metrics=metrics,
            runtime_metrics_text=text_widget,
            runtime_metrics_refresh_after_id=None,
            root=root,
        )

        gui_builder._refresh_runtime_metrics_panel(app)

        metrics.snapshot.assert_not_called()
        metrics.set_gauge.assert_not_called()
        text_widget.config.assert_not_called()
        text_widget.delete.assert_not_called()
        text_widget.insert.assert_not_called()
        root.after.assert_called_once_with(
            1000,
            gui_builder._refresh_runtime_metrics_panel,
            app,
        )
        self.assertEqual(app.runtime_metrics_refresh_after_id, "metrics-after")

    def test_force_refresh_renders_initial_hidden_panel(self):
        text_widget = self.TextWidget(mapped=False)
        metrics = RuntimeMetrics(max_age_seconds=0)
        metrics.record_timing("capture_duration", 0.125)
        app = types.SimpleNamespace(
            runtime_metrics=metrics,
            runtime_metrics_text=text_widget,
            runtime_metrics_refresh_after_id=None,
            root=types.SimpleNamespace(after=Mock(return_value="metrics-after")),
            active_translation_calls=set(),
            active_ocr_calls=set(),
            ocr_queue=None,
            translation_handler=None,
            max_concurrent_translation_calls=1,
        )

        gui_builder._refresh_runtime_metrics_panel(
            app,
            schedule_next=False,
            force=True,
        )

        text_widget.delete.assert_called_once()
        text_widget.insert.assert_called_once()
        rendered = text_widget.insert.call_args.args[1]
        self.assertIn("Capture", rendered)
        self.assertIn("0.125s", rendered)


if __name__ == "__main__":
    unittest.main()
