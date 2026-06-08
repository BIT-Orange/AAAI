import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cache_grpo.aggregate import aggregate_run  # noqa: E402
from cache_grpo.io_utils import write_jsonl  # noqa: E402


class AggregatePlotTest(unittest.TestCase):
    def test_aggregate_writes_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            samples = [
                {
                    "label": "cache_grpo",
                    "correct": True,
                    "reward": 0.9,
                    "completion_tokens": 5,
                    "kv_pages": 2,
                    "kv_bytes": 128,
                    "generation_seconds": 0.2,
                },
                {
                    "label": "cache_grpo",
                    "correct": False,
                    "reward": -0.1,
                    "completion_tokens": 7,
                    "kv_pages": 3,
                    "kv_bytes": 192,
                    "generation_seconds": 0.4,
                },
            ]
            write_jsonl(os.path.join(tmpdir, "samples.cache_grpo.jsonl"), samples)
            rows = aggregate_run(tmpdir)
            self.assertEqual(rows[0]["label"], "cache_grpo")
            self.assertEqual(rows[0]["num_samples"], 2)
            self.assertAlmostEqual(rows[0]["accuracy"], 0.5)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "metrics.csv")))

    def test_plot_writes_figure_when_matplotlib_available(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib not installed")

        from cache_grpo.plot import plot_run  # noqa: E402

        with tempfile.TemporaryDirectory() as tmpdir:
            write_jsonl(
                os.path.join(tmpdir, "samples.cache_grpo.jsonl"),
                [
                    {
                        "label": "cache_grpo",
                        "correct": True,
                        "reward": 0.9,
                        "completion_tokens": 5,
                        "kv_pages": 2,
                        "kv_bytes": 128,
                        "generation_seconds": 0.2,
                    }
                ],
            )
            aggregate_run(tmpdir)
            figure = plot_run(tmpdir)
            self.assertTrue(figure.exists())


if __name__ == "__main__":
    unittest.main()

