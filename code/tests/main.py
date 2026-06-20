from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from main import extract_claim_facts, ordered_flags, sniff_mime


class EvidenceReviewTests(unittest.TestCase):
    def test_magic_bytes_override_extension(self) -> None:
        self.assertEqual(sniff_mime(b"\xff\xd8\xff\xe0rest"), "image/jpeg")
        self.assertEqual(
            sniff_mime(b"RIFF\x00\x00\x00\x00WEBPrest"), "image/webp"
        )
        self.assertEqual(
            sniff_mime(b"\x00\x00\x00\x18ftypavifrest"), "image/avif"
        )

    def test_multilingual_claim_extraction(self) -> None:
        issue, part = extract_claim_facts(
            "Cliente: parachoques trasero dented", "car"
        )
        self.assertEqual(issue, "dent")
        self.assertEqual(part, "rear_bumper")

    def test_risk_flag_order_is_stable(self) -> None:
        self.assertEqual(
            ordered_flags(
                [
                    "manual_review_required",
                    "claim_mismatch",
                    "claim_mismatch",
                    "user_history_risk",
                ]
            ),
            "claim_mismatch;user_history_risk;manual_review_required",
        )


if __name__ == "__main__":
    unittest.main()