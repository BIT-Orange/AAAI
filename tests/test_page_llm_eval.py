import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cache_grpo.config import load_config  # noqa: E402
from cache_grpo.page_data import generate_synthetic_page_sample  # noqa: E402
from cache_grpo.page_gpu_pipeline import main as gpu_pipeline_main  # noqa: E402
from cache_grpo.page_prompt import build_page_selection_prompt  # noqa: E402


class PageLLMEvalTest(unittest.TestCase):
    def test_prompt_contains_only_selected_pages(self):
        import random

        sample = generate_synthetic_page_sample(10, random.Random(10), num_pages=12)
        selected = [0, sample.support_page_ids[0], 10, 11]
        prompt = build_page_selection_prompt(sample, selected)
        self.assertIn("[Page %03d" % sample.support_page_ids[0], prompt)
        self.assertIn(sample.question, prompt)
        unselected = next(page.page_id for page in sample.pages if page.page_id not in selected)
        self.assertNotIn("[Page %03d" % unselected, prompt)

    def test_mock_gpu_pipeline_writes_llm_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            gpu_pipeline_main(
                [
                    "--config",
                    str(ROOT / "configs" / "page_rlvr_llm_mock.yaml"),
                    "--run-dir",
                    tmpdir,
                    "--override",
                    "data.train.samples=12",
                    "--override",
                    "data.eval.samples=6",
                    "--override",
                    "rl.max_steps=12",
                    "--override",
                    "llm.labels=[\"full\",\"sliding\",\"page_rlvr\"]",
                ]
            )
            metrics = Path(tmpdir) / "page_llm_metrics.csv"
            self.assertTrue(metrics.exists())
            with metrics.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            labels = {row["label"] for row in rows}
            self.assertEqual(labels, {"full", "sliding", "page_rlvr"})
            self.assertTrue((Path(tmpdir) / "page_llm_samples.page_rlvr.jsonl").exists())


if __name__ == "__main__":
    unittest.main()

