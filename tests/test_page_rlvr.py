import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cache_grpo.config import load_config  # noqa: E402
from cache_grpo.page_data import generate_synthetic_page_sample  # noqa: E402
from cache_grpo.page_policy import LinearPagePolicy, select_lexical, total_budget  # noqa: E402
from cache_grpo.page_reward import PageSelectionReward  # noqa: E402
from cache_grpo.page_train import train_page_rlvr  # noqa: E402


class PageRLVRTest(unittest.TestCase):
    def test_generated_sample_has_forced_and_support_pages(self):
        import random

        sample = generate_synthetic_page_sample(1, random.Random(1), num_pages=16)
        self.assertEqual(len(sample.pages), 16)
        self.assertTrue(sample.support_page_ids)
        self.assertTrue(set(sample.forced_page_ids).isdisjoint(set(sample.support_page_ids)))

    def test_policy_selection_respects_budget_and_forced_pages(self):
        import random

        sample = generate_synthetic_page_sample(2, random.Random(2), num_pages=16)
        policy = LinearPagePolicy()
        trace = policy.select(sample, 0.5, rng=random.Random(3), stochastic=True)
        self.assertLessEqual(len(trace.selected_page_ids), total_budget(sample, 0.5))
        for page_id in sample.forced_page_ids:
            self.assertIn(page_id, trace.selected_page_ids)

    def test_reward_requires_support_page(self):
        import random

        sample = generate_synthetic_page_sample(3, random.Random(3), num_pages=16)
        reward = PageSelectionReward.from_dict({"page_penalty": 0.1, "token_penalty": 0.0})
        missing = reward.score(sample, sample.forced_page_ids)
        selected = reward.score(sample, sample.forced_page_ids + sample.support_page_ids)
        self.assertFalse(missing["correct"])
        self.assertTrue(selected["correct"])
        self.assertGreater(selected["reward"], missing["reward"])

    def test_lexical_baseline_selects_support_for_easy_sample(self):
        import random

        sample = generate_synthetic_page_sample(4, random.Random(4), num_pages=16, distractor_overlap_prob=0.0)
        selected = select_lexical(sample, 0.5)
        for page_id in sample.support_page_ids:
            self.assertIn(page_id, selected)

    def test_train_smoke_writes_policy_and_metrics(self):
        config = load_config(str(ROOT / "configs" / "page_rlvr_smoke.yaml"))
        config["data"]["train"]["samples"] = 12
        config["data"]["eval"]["samples"] = 8
        config["rl"]["max_steps"] = 12
        config["rl"]["logging_steps"] = 4
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = train_page_rlvr(config, run_dir_arg=tmpdir)
            self.assertTrue((run_dir / "page_policy.json").exists())
            self.assertTrue((run_dir / "page_metrics.csv").exists())
            with (run_dir / "page_metrics.csv").open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            labels = {row["label"] for row in rows}
            self.assertIn("page_rlvr", labels)
            self.assertIn("random", labels)


if __name__ == "__main__":
    unittest.main()

