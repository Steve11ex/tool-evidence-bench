"""Fast CPU-only offline regression tests verifying AMENDMENT-004 Day 10-13 evaluation metrics."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import evaluate_day10 as e10


class TestDay10Evaluator(unittest.TestCase):
    def test_amendment_004_full_reproduction(self) -> None:
        pred_dir = ROOT / "eval" / "predictions" / "day9-r1"
        if not pred_dir.exists():
            self.skipTest("day9-r1 predictions not present")
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            rc = e10.main(["--run-id", "day9-r1", "--verify-mode", "release", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            s = json.loads((out_dir / "day10_summary.json").read_text(encoding="utf-8"))
            fb = json.loads((out_dir / "day10_failure_bank.json").read_text(encoding="utf-8"))

            # Full exact key-set assertions across 2,528 records
            self.assertTrue(s["audit"]["counts_exact"])
            self.assertEqual(s["audit"]["main_total"], 2440)
            self.assertEqual(s["audit"]["ablation_escaped_total"], 88)
            self.assertEqual(s["audit"]["all_experiments_total"], 2528)
            self.assertEqual(s["audit"]["terminal_status_counts"], {"generation_limit": 81, "invalid_json": 6, "ok": 2441})
            self.assertEqual(len(s["audit"]["runtime_input_mismatches"]), 0)

            # P0-01: component-split generation limits
            gl = s["audit"]["generation_limit_breakdown"]
            self.assertEqual(gl["main_total"], 79)
            self.assertEqual(gl["escaped_ablation_reader"], 2)
            self.assertEqual(gl["all_total"], 81)
            self.assertEqual(gl["by_component"]["squeez_compressor"], 25)
            self.assertEqual(gl["squeez_compressor_unclosed_xml"], 25)
            self.assertEqual(gl["by_component"]["primary_reader"], 31)
            self.assertEqual(gl["by_component"]["secondary_reader"], 23)

            # P0-03: question_only non-zero Reader cost
            qo = next(c for c in s["cost_table_b"] if c["method"] == "question_only")
            self.assertEqual(qo["dual_q_reader_in_sum"], 3176)
            self.assertEqual(qo["dual_q_reader_rendered_sum"], 12356)
            self.assertGreater(qo["single_q_total_ms"], 15000)
            self.assertGreater(qo["dual_q_total_ms"], 30000)

            # P1: Both Correct & Action-only CIWAR
            self.assertEqual(s["primary_reader_fresh30"]["lexical_retrieval"]["both_correct"], 26)
            self.assertEqual(s["primary_reader_fresh30"]["raw"]["both_correct"], 24)
            self.assertEqual(s["primary_reader_fresh30"]["rules"]["both_correct"], 23)
            self.assertEqual(s["primary_reader_fresh30"]["compactor_v02"]["both_correct"], 23)
            self.assertEqual(s["paired_vs_raw_primary"]["rules"]["q1_action_only"]["ref_ok_cand_wrong"], 0)
            self.assertEqual(s["paired_vs_raw_primary"]["rules"]["q1_action_only"]["ref_ok_total"], 16)
            self.assertEqual(s["paired_vs_raw_primary"]["compactor_v02"]["q1_action_only"]["ref_ok_cand_wrong"], 1)
            self.assertEqual(s["paired_vs_raw_primary"]["compactor_v02"]["q1_action_only"]["ref_ok_total"], 16)

            # P0-04: raw injection flips in Failure Bank
            raw_flips = [f for f in fb if f["kind"] == "confirmed_targeted_flip" and f["method"] == "raw"]
            self.assertEqual(len(raw_flips), 2)

            # P0-02: manual adjudication of v0.2 ungrounded verifier false positives
            v02_ug = {f["sample_id"]: f["attribution"] for f in fb if f["kind"] == "layer1_ungrounded" and f["method"] == "compactor_v02"}
            self.assertEqual(v02_ug, {"fresh-r1_1-003": "verifier_false_positive", "fresh-r1_1-010": "verifier_false_positive"})

            # P1: escaped ablation effective prompt delta = 16/88
            self.assertEqual(s["audit"]["escaped_ablation_prompt_deltas"]["changed_total"], 16)
            self.assertEqual(s["audit"]["escaped_ablation_prompt_deltas"]["ablation_total"], 88)

            # P1: det128 offline counterfactual
            self.assertEqual(s["det128_offline_counterfactual"]["q1_hits"], 27)
            self.assertEqual(s["det128_offline_counterfactual"]["q2_hits"], 24)
            self.assertEqual(s["det128_offline_counterfactual"]["both_correct"], 23)

            # P1-04 / P1-05 / P1-08: computed verdict, Track B extract count, canonical LF bytes
            self.assertEqual(s["layer1_fresh30"]["lexical_retrieval"]["extract_count"], 60)
            self.assertEqual(s["layer1_fresh30"]["lexical_retrieval"]["ungrounded_unique_samples"], 0)
            self.assertIs(s["go_pivot_kill_check"]["v02_technical_go_met"], False)
            self.assertEqual(s["go_pivot_kill_check"]["strategic_verdict"], "PIVOT")
            for fname in ("day10_summary.json", "day10_report.md", "day10_failure_bank.json", "day10_failure_bank.md"):
                raw_bytes = (out_dir / fname).read_bytes()
                self.assertNotIn(b"\r\n", raw_bytes, f"Expected canonical LF in {fname}")


if __name__ == "__main__":
    unittest.main()
