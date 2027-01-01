"""Fast CPU-only offline regression test for the day15-community addendum evaluator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import evaluate_community as ec


class TestCommunityAddendum(unittest.TestCase):
    def test_community_report_reproduction_and_lf(self) -> None:
        pred_dir = ROOT / "eval" / "predictions" / "day15-community"
        if not pred_dir.exists():
            self.skipTest("day15-community predictions not present")
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            rc = ec.main(["--verify-mode", "release", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            for fname in ("community_summary.json", "community_report.md"):
                raw = (out_dir / fname).read_bytes()
                self.assertNotIn(b"\r\n", raw, f"Expected canonical LF in {fname}")
                committed = (ROOT / "eval" / "reports" / "day15-community" / fname).read_bytes()
                self.assertEqual(raw, committed, f"Report drift in {fname}")
            summary = json.loads((out_dir / "community_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["audit"]["counts_exact"])
            self.assertEqual(summary["audit"]["total_records"], 360)
            self.assertEqual(summary["audit"]["runtime_input_mismatches"], 0)
            self.assertEqual(set(summary["community_methods"]), {"rtk_pipe", "headroom", "llmlingua2"})


if __name__ == "__main__":
    unittest.main()
