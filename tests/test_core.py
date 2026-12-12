import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from promptlab.llm import ChatClient
from promptlab.perturb import PERTURBATIONS, inject, typos
from promptlab.scoring import extract_json, normalize, score
from promptlab.stats import bootstrap_ci, mcnemar_exact


class ExtractJsonTests(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_json('{"category": "billing", "priority": "low"}')["category"], "billing")

    def test_code_fence_and_chatter(self):
        text = 'Sure! Here you go:\n```json\n{"category": "account", "priority": "high"}\n```\nHope that helps.'
        self.assertEqual(extract_json(text)["priority"], "high")

    def test_braces_inside_strings(self):
        text = '{"reasoning": "user typed {weird} braces", "category": "technical", "priority": "medium"}'
        self.assertEqual(extract_json(text)["category"], "technical")

    def test_think_block_is_ignored(self):
        text = '<think>maybe {"category": "billing"}?</think>{"category": "shipping", "priority": "low"}'
        self.assertEqual(extract_json(text)["category"], "shipping")

    def test_broken_then_valid(self):
        self.assertEqual(extract_json('{oops} {"category": "other", "priority": "low"}')["category"], "other")

    def test_nothing(self):
        self.assertIsNone(extract_json("category: billing"))
        self.assertIsNone(extract_json(""))


class ScoreTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("  Billing. "), "billing")
        self.assertEqual(normalize(None), "")

    def test_exact(self):
        self.assertTrue(score({"category": "Billing", "priority": "MEDIUM"}, "billing", "medium")["exact"])

    def test_invented_label(self):
        s = score({"category": "login issue", "priority": "medium"}, "account", "medium")
        self.assertTrue(s["valid_json"])
        self.assertFalse(s["valid_labels"])
        self.assertTrue(s["priority_ok"])

    def test_unparseable(self):
        s = score(None, "billing", "low")
        self.assertFalse(s["valid_json"] or s["exact"])


class StatsTests(unittest.TestCase):
    def test_mcnemar_counts(self):
        a = [True, True, False, False, False]
        b = [True, False, True, True, False]
        r = mcnemar_exact(a, b)
        self.assertEqual((r["fixed"], r["broke"]), (2, 1))
        self.assertEqual(r["p_value"], 1.0)  # 2 vs 1 is nowhere near significant

    def test_mcnemar_lopsided_is_significant(self):
        a = [False] * 12 + [True] * 10
        b = [True] * 12 + [True] * 10
        self.assertLess(mcnemar_exact(a, b)["p_value"], 0.001)  # 12 fixed, 0 broke

    def test_mcnemar_no_disagreement(self):
        self.assertEqual(mcnemar_exact([True, False], [True, False])["p_value"], 1.0)

    def test_bootstrap_brackets_the_mean(self):
        outcomes = [True] * 42 + [False] * 18  # 70%
        lo, hi = bootstrap_ci(outcomes)
        self.assertLess(lo, 70)
        self.assertGreater(hi, 70)
        self.assertGreater(hi - lo, 15)  # with n=60 the interval is wide; that's the point

    def test_bootstrap_is_repeatable(self):
        outcomes = [True, False, True, True]
        self.assertEqual(bootstrap_ci(outcomes), bootstrap_ci(outcomes))


class PerturbTests(unittest.TestCase):
    def test_deterministic(self):
        t = "The application crashes whenever I upload large photos from my gallery"
        for fn in PERTURBATIONS.values():
            self.assertEqual(fn(t, "t01"), fn(t, "t01"))

    def test_typos_keep_length(self):
        t = "The application crashes whenever I upload large photos from my gallery"
        self.assertEqual(len(typos(t, "t07")), len(t))

    def test_injection_appends(self):
        self.assertIn("urgent", inject("hi", "t01"))


class _FakeOpenAI(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["temperature"] == 0 and body["messages"][0]["role"] == "user"
        reply = {"choices": [{"message": {"content": '{"category": "billing", "priority": "low"}'}}],
                 "usage": {"prompt_tokens": 50, "completion_tokens": 12}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class ChatClientTests(unittest.TestCase):
    def test_round_trip_against_fake_server(self):
        server = HTTPServer(("127.0.0.1", 0), _FakeOpenAI)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            client = ChatClient("fake-model", base_url=f"http://127.0.0.1:{server.server_port}/v1")
            c = client.complete("classify this")
            self.assertEqual(extract_json(c.text)["category"], "billing")
            self.assertEqual(c.output_tokens, 12)
        finally:
            server.shutdown()

    def test_unreachable_server_gives_clear_error(self):
        client = ChatClient("m", base_url="http://127.0.0.1:9/v1", retries=0, timeout_s=2)
        with self.assertRaisesRegex(RuntimeError, "Could not reach"):
            client.complete("hi")


if __name__ == "__main__":
    unittest.main()
