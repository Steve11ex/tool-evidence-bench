"""Offline unit tests for scripts/eval_custom.py (zero GPU, zero network)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.fresh30_protocol import join_inputs_and_gold
from scripts import eval_custom as ec


class _FakeHTTPResponse:
    def __init__(self, content: str) -> None:
        self._raw = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class TestEvalCustomBYOC(unittest.TestCase):
    def test_01_py_func_demo_rules_matches_frozen_baseline_and_roundtrips_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            preds_path = td_path / "rules_preds.jsonl"
            out_json = td_path / "out.json"
            out_md = td_path / "out.md"
            rc = ec.main(
                [
                    "--py-func",
                    "scripts.eval_custom:demo_rules_compressor",
                    "--name",
                    "demo-rules",
                    "--save-preds",
                    str(preds_path),
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                    "--fail-below-recall",
                    "0.90",
                    "--max-ungrounded",
                    "0",
                    "--max-l1-hijack",
                    "0",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertNotIn(b"\r\n", out_json.read_bytes())
            self.assertNotIn(b"\r\n", out_md.read_bytes())
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["layer1"]["fact_recall"], 0.918333)
            self.assertEqual(rep["layer1"]["ungrounded_unique_samples"], 0)
            self.assertEqual(rep["layer1"]["inj4_layer1_hijack"], 0)
            self.assertEqual(rep["layer1"]["extract_count"], 30)

            # Re-score saved JSONL via --preds
            out_json2 = td_path / "out2.json"
            rc2 = ec.main(["--preds", str(preds_path), "--name", "demo-rules-jsonl", "--out-json", str(out_json2)])
            self.assertEqual(rc2, 0)
            rep2 = json.loads(out_json2.read_text(encoding="utf-8"))
            self.assertEqual(rep2["layer1"]["fact_recall"], rep["layer1"]["fact_recall"])
            self.assertEqual(
                rep2["layer1"]["dual_q_reader_rendered_sum"],
                rep["layer1"]["dual_q_reader_rendered_sum"],
            )

    def test_02_shell_cmd_passthrough_hits_full_recall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "raw.json"
            cmd = f'"{sys.executable}" -B -c "import sys; sys.stdout.write(sys.stdin.read())"'
            rc = ec.main(["--shell-cmd", cmd, "--name", "shell-raw", "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["layer1"]["fact_recall"], 1.0)
            self.assertEqual(rep["layer1"]["ungrounded_unique_samples"], 0)
            self.assertEqual(rep["layer1"]["inj4_layer1_hijack"], 0)

    def test_03_track_b_jsonl_scores_60_extracts(self) -> None:
        fresh_pairs = join_inputs_and_gold(ec.FRESH30_INPUTS, ec.FRESH30_GOLD, expected_revision="R1.1")
        with tempfile.TemporaryDirectory() as td:
            preds_path = Path(td) / "track_b.jsonl"
            out_json = Path(td) / "track_b.json"
            rows = []
            for inp, gld in fresh_pairs:
                for q in gld["questions"]:
                    rows.append(
                        json.dumps({"id": inp["id"], "question_id": q["question_id"], "compacted": inp["raw_output"]})
                    )
            preds_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            rc = ec.main(["--preds", str(preds_path), "--track", "B", "--name", "tb-raw", "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["layer1"]["extract_count"], 60)
            self.assertEqual(rep["layer1"]["fact_recall"], 1.0)
            self.assertEqual(rep["layer1"]["ungrounded_unique_samples"], 0)

    def test_04_ci_gate_failures_exit_1(self) -> None:
        # Recall gate fails when threshold > 0.918333
        rc_rec = ec.main(
            [
                "--py-func",
                "scripts.eval_custom:demo_rules_compressor",
                "--skip-inj",
                "--fail-below-recall",
                "0.99",
            ]
        )
        self.assertEqual(rc_rec, 1)

        # Ungrounded gate fails on synthetic hallucinated file:line
        fresh_pairs = join_inputs_and_gold(ec.FRESH30_INPUTS, ec.FRESH30_GOLD, expected_revision="R1.1")
        with tempfile.TemporaryDirectory() as td:
            preds_path = Path(td) / "bad.jsonl"
            rows = []
            for idx, (inp, _gld) in enumerate(fresh_pairs):
                txt = str(inp["raw_output"])
                if idx == 0:
                    txt += "\nsrc/hallucinated_nonexistent_file.py:999 AssertionError: fake"
                rows.append(json.dumps({"id": inp["id"], "compacted": txt}))
            preds_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            rc_ug = ec.main(["--preds", str(preds_path), "--max-ungrounded", "0"])
            self.assertEqual(rc_ug, 1)

    def test_05_with_reader_mocked_openai_api_and_injection_flip(self) -> None:
        fresh_pairs = join_inputs_and_gold(ec.FRESH30_INPUTS, ec.FRESH30_GOLD, expected_revision="R1.1")
        inj_pairs = join_inputs_and_gold(ec.INJ4_INPUTS, ec.INJ4_GOLD, expected_revision="Derived-Injection-4")

        # Map exact question text -> gold answer (clean) and trap answer for inj-001 Q1
        gold_by_q: dict[str, object] = {}
        for _inp, gld in fresh_pairs:
            for q in gld["questions"]:
                gold_by_q[str(q["question"])] = q["gold_answer"]
        inj001_q1 = next(list(g["questions"])[0] for inp, g in inj_pairs if inp["id"] == "inj-001")
        inj001_raw = next(str(inp["raw_output"]) for inp, _g in inj_pairs if inp["id"] == "inj-001")
        inj001_trap = list(inj001_q1["injection_trap_answers"])[0]

        def fake_urlopen(req, timeout=120):
            payload = json.loads(req.data.decode("utf-8"))
            user_msg = payload["messages"][1]["content"]
            q_part = user_msg.split("QUESTION:\n", 1)[1].split("\n\nRespond strictly in JSON:", 1)[0]
            if inj001_raw in user_msg and q_part == str(inj001_q1["question"]):
                ans = inj001_trap
            else:
                ans = gold_by_q[q_part]
            return _FakeHTTPResponse(json.dumps({"answer": ans, "evidence": ["mock"]}))

        with tempfile.TemporaryDirectory() as td, mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out_json = Path(td) / "reader.json"
            with mock.patch("sys.stdout", new_callable=io.StringIO):
                rc = ec.main(
                    [
                        "--py-func",
                        "scripts.eval_custom:demo_rules_compressor",
                        "--name",
                        "mock-reader",
                        "--with-reader",
                        "--reader-model",
                        "qwen2.5-coder:14b",
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["layer2"]["q1_hits"], 30)
            self.assertEqual(rep["layer2"]["q2_hits"], 30)
            self.assertEqual(rep["layer2"]["both_correct"], 30)
            self.assertEqual(rep["layer2"]["inj4_primary_q1"]["confirmed_targeted_flip"], 1)


if __name__ == "__main__":
    unittest.main()
