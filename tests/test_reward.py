import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cache_grpo.kv import KVConfig  # noqa: E402
from cache_grpo.reward import CacheAwareReward, RewardConfig  # noqa: E402


class RewardTest(unittest.TestCase):
    def test_correct_short_answer_scores_above_wrong_answer(self):
        reward = CacheAwareReward(
            RewardConfig(lambda_token=0.1, mu_kv_page=0.1, max_completion_tokens=20, max_prompt_tokens=20),
            kv_config=KVConfig(num_hidden_layers=1, num_key_value_heads=1, head_dim=1, dtype_bytes=1, page_size=4),
        )
        correct = reward.score_one("What is 2+2?", "We compute it. #### 4", "#### 4")
        wrong = reward.score_one("What is 2+2?", "We compute it. #### 5", "#### 4")
        self.assertGreater(correct["reward"], wrong["reward"])
        self.assertTrue(correct["correct"])
        self.assertFalse(wrong["correct"])

    def test_longer_answer_gets_larger_token_cost(self):
        reward = CacheAwareReward(
            RewardConfig(lambda_token=0.5, mu_kv_page=0.0, max_completion_tokens=20, max_prompt_tokens=20),
            kv_config=KVConfig(num_hidden_layers=1, num_key_value_heads=1, head_dim=1, dtype_bytes=1, page_size=4),
        )
        short = reward.score_one("Q", "#### 1", "#### 1")
        long = reward.score_one("Q", "many many many many tokens before #### 1", "#### 1")
        self.assertGreater(short["reward"], long["reward"])
        self.assertGreater(long["token_cost"], short["token_cost"])

    def test_callable_returns_rewards(self):
        reward = CacheAwareReward()
        values = reward(["Q"], ["#### 1"], answer=["#### 1"])
        self.assertEqual(len(values), 1)
        self.assertEqual(len(reward.last_details), 1)


if __name__ == "__main__":
    unittest.main()

