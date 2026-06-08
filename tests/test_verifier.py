import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cache_grpo.verifier import (  # noqa: E402
    extract_final_number,
    extract_gsm8k_gold,
    is_correct_completion,
    numeric_answers_equal,
)


class VerifierTest(unittest.TestCase):
    def test_extracts_gsm8k_gold(self):
        self.assertEqual(extract_gsm8k_gold("reasoning\n#### 1,234"), "1234")

    def test_extracts_boxed_answer(self):
        self.assertEqual(extract_final_number("Therefore \\boxed{42}."), "42")

    def test_numeric_fraction_equality(self):
        self.assertTrue(numeric_answers_equal("1/2", "0.5"))

    def test_completion_correctness(self):
        self.assertTrue(is_correct_completion("steps\n#### 18", "work\n#### 18"))
        self.assertFalse(is_correct_completion("steps\n#### 17", "work\n#### 18"))


if __name__ == "__main__":
    unittest.main()

