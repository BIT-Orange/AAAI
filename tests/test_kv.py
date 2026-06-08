import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cache_grpo.kv import KVConfig, estimate_kv_cache  # noqa: E402


class KVEstimateTest(unittest.TestCase):
    def test_estimates_pages_and_bytes(self):
        config = KVConfig(
            num_hidden_layers=2,
            num_key_value_heads=1,
            head_dim=4,
            dtype_bytes=2,
            page_size=4,
        )
        estimate = estimate_kv_cache(3, 2, config)
        self.assertEqual(estimate.total_tokens, 5)
        self.assertEqual(estimate.pages, 2)
        self.assertEqual(estimate.reserved_tokens, 8)
        self.assertEqual(estimate.kv_bytes, 256)

    def test_zero_tokens_use_zero_pages(self):
        estimate = estimate_kv_cache(0, 0, KVConfig(page_size=16))
        self.assertEqual(estimate.pages, 0)
        self.assertEqual(estimate.kv_bytes, 0)


if __name__ == "__main__":
    unittest.main()

