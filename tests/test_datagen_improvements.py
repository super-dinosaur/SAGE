"""Tests for the 5 data-generation quality, efficiency, and resilience improvements."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from commtree import APIError, BudgetExceeded, iter_nodes  # noqa: E402
from commtree.backends import OpenAICompatBackend, Request, _resolve_api_key  # noqa: E402
from commtree.config import build_datatree, build_task  # noqa: E402
from commtree.report import check_leakage  # noqa: E402
from commtree.utils import read_json  # noqa: E402

BASE_CFG = {
    "run": {"seed": 0, "n": 2, "m": 3, "K": 4, "max_steps": 10, "keep_pruned_scores": True, "lam_gen": 0.05},
    "exploration": {"p_high": 0.8, "p_low": 0.5, "p_root": 1.0, "max_roots_per_scenario": 3},
    "scenarios": {"n": 8, "seed": 2},
    "pruner": {"type": "threshold", "thr": 0.0, "lam": 0.05},
    "backends": {"default": {"type": "mock"}},
}


class _RateLimitedHandler(BaseHTTPRequestHandler):
    calls = 0
    fail_forever = False

    def log_message(self, *a):
        pass

    def do_POST(self):
        _RateLimitedHandler.calls += 1
        if _RateLimitedHandler.fail_forever or _RateLimitedHandler.calls <= 2:
            self.send_response(429)
            self.send_header("Retry-After", "0.02")
            self.end_headers()
            self.wfile.write(b'{"error": "rate limit"}')
            return
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "NO_COMM"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class TestDataGenImprovements(unittest.TestCase):
    def test_1_responder_grounding_and_triple_hallucination_detector(self):
        task = build_task(BASE_CFG)
        sc = task.make_instance(0, 123, scenario_type="B_key")
        st = task.initial_state(sc)
        proj = next(e for e in sc["entities"] if e.startswith("Project "))
        msgs = task.responder_messages(st, "C", f"Who leads {proj}?")
        self.assertIn(f"Records mentioning {proj}:", msgs[-1]["content"])

        # Verify triple-level hallucination check catches pilot_qwen3_v2's cross-entity bug!
        pilot_dir = Path(__file__).resolve().parents[1] / "runs" / "pilot_qwen3_v2"
        if pilot_dir.exists():
            from commtree.utils import read_jsonl

            raw = read_json(pilot_dir / "tree.json")
            scs = read_jsonl(pilot_dir / "scenarios.jsonl")
            # Inject the exact hallucination from pilot_qwen3_v2 trajectories into a node history
            raw_copy = copy.deepcopy(raw)
            n0 = next(iter_nodes(raw_copy))
            n0["policy_input"] = n0["policy_input"].replace(
                "(none yet)",
                "1. ASK_C: Who leads Project Quill?\n   C replied: Project Quill is led by Omar Haddad.",
            )
            rep = check_leakage(raw_copy, scs, task)
            self.assertGreater(rep["n_reply_warnings"], 0)
            self.assertTrue(any("triple_hallucination" in w["where"] for w in rep["reply_warnings"]))

    def test_2_repeated_lookup_loop_warning(self):
        task = build_task(BASE_CFG)
        sc = task.make_instance(1, 456)
        st = task.initial_state(sc)
        task.step(st, {"type": "lookup", "content": "Zara Ahmed"})
        first_res = st["history"][-1]["result"]
        self.assertNotIn("Already searched", first_res)

        task.step(st, {"type": "lookup", "content": "Zara Ahmed"})
        second_res = st["history"][-1]["result"]
        self.assertIn("Already searched 'Zara Ahmed'", second_res)

    def test_3_state_deduplication_saves_redundant_nodes(self):
        c_nodedup = copy.deepcopy(BASE_CFG)
        c_nodedup["run"]["dedup_states"] = False
        dt_no = build_datatree(c_nodedup).build()

        c_dedup = copy.deepcopy(BASE_CFG)
        c_dedup["run"]["dedup_states"] = True
        dt_yes = build_datatree(c_dedup).build()

        nodes_no = list(iter_nodes(dt_no.raw()))
        nodes_yes = list(iter_nodes(dt_yes.raw()))
        self.assertLessEqual(len(nodes_yes), len(nodes_no))
        self.assertLessEqual(dt_yes.api.calls, dt_no.api.calls)
        # Every (scenario_id, policy_input) in deduped tree is strictly unique!
        pairs = [(n["scenario_id"], n["policy_input"]) for n in nodes_yes]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_4_rate_limit_retry_after_strict_api_error_and_dotenv(self):
        srv = HTTPServer(("127.0.0.1", 0), _RateLimitedHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as d:
                env_file = Path(d) / ".env"
                env_file.write_text("TEST_DOTENV_KEY='sk-dotenv-123'\n", encoding="utf-8")
                old_cwd = Path.cwd()
                import os

                os.chdir(d)
                try:
                    self.assertEqual(_resolve_api_key("TEST_DOTENV_KEY"), "sk-dotenv-123")
                finally:
                    os.chdir(old_cwd)

                _RateLimitedHandler.calls = 0
                _RateLimitedHandler.fail_forever = False
                b = OpenAICompatBackend(
                    model="fake",
                    base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                    api_key="sk-test",
                    max_retries=4,
                    max_retry_delay=0.05,
                    logprobs=False,
                )
                req = Request("A", "decide", [{"role": "user", "content": "Label:"}], seed=1, max_tokens=4)
                res = b.batch([req])[0]
                self.assertEqual(res.text, "NO_COMM")
                self.assertEqual(_RateLimitedHandler.calls, 3)

                # Persistent failure raises APIError instead of returning corrupted empty text
                _RateLimitedHandler.calls = 0
                _RateLimitedHandler.fail_forever = True
                b_fail = OpenAICompatBackend(
                    model="fake",
                    base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                    api_key="sk-test",
                    max_retries=1,
                    max_retry_delay=0.02,
                    logprobs=False,
                )
                with self.assertRaises(APIError):
                    b_fail.batch([req])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_5_incremental_partial_checkpoint_and_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            c = copy.deepcopy(BASE_CFG)
            c["run"]["max_api_calls"] = 120  # Enough for behavior layer (~60 calls), fails mid-layer 0
            dt = build_datatree(c, checkpoint_dir=d)
            with self.assertRaises(BudgetExceeded):
                dt.build()
            self.assertTrue((Path(d) / "scenarios.jsonl").exists())
            self.assertTrue((Path(d) / "tree.partial.json").exists())

            # Full build cleans up tree.partial.json upon save()
            c2 = copy.deepcopy(BASE_CFG)
            dt2 = build_datatree(c2, checkpoint_dir=d).build()
            dt2.save(d)
            self.assertTrue((Path(d) / "tree.json").exists())
            self.assertFalse((Path(d) / "tree.partial.json").exists())


if __name__ == "__main__":
    unittest.main()
