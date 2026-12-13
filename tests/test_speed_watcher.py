#!/usr/bin/env python3
"""Passive tok/s watcher: windowed rate math, restart handling, sidecar
persistence, loopback fetch and the console cell fallback.

Pure module tests only — no Qt, no real home, no engine.  The sidecar and
the loopback server live in temp dirs / ephemeral ports under /tmp/opencode.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Repo convention: throwaway state lives under /tmp/opencode (see
# test_install.py); create it when missing so the suite runs anywhere.
os.makedirs("/tmp/opencode", exist_ok=True)

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


speeds = load_module("local_model_speeds_watcher", ROOT / "src/local_model_speeds.py")


def metrics_payload(model="qwen4-test", gen=1, requests=10, output=1000,
                    decode_ms=5000.0, prompt=2000, prompt_ms=1000.0):
    return {
        "engine": {"model": model, "gen": gen},
        "totals": {"requests": requests, "output_tokens": output,
                   "decode_ms": decode_ms, "prompt_tokens": prompt,
                   "prompt_ms": prompt_ms},
    }


def sample(now, **overrides):
    base = {"t": now, "model": "m1", "gen": 1, "requests": 1,
            "output_tokens": 100, "decode_ms": 1000.0}
    base.update(overrides)
    return base


class TotalsSampleTests(unittest.TestCase):
    def test_extracts_counters_and_identity(self):
        got = speeds.totals_sample(metrics_payload(), now=123.0)
        self.assertEqual(got["model"], "qwen4-test")
        self.assertEqual(got["t"], 123.0)
        self.assertEqual(got["gen"], 1)
        self.assertEqual(got["output_tokens"], 1000)
        self.assertEqual(got["decode_ms"], 5000.0)
        # Prompt counters are deliberately not tracked (reuse-contaminated).
        self.assertNotIn("prompt_tokens", got)
        self.assertNotIn("prompt_ms", got)

    def test_rejects_malformed_payloads(self):
        for bad in (None, {}, {"engine": {}}, {"totals": {}},
                    {"engine": {"model": ""}, "totals": {}},
                    {"engine": {"model": "m"}, "totals": {"output_tokens": -1}}):
            self.assertIsNone(speeds.totals_sample(bad), bad)


class WindowRateTests(unittest.TestCase):
    def test_rate_is_delta_over_engine_decode_time(self):
        samples = [sample(0.0, output_tokens=100, decode_ms=1000.0),
                   sample(60.0, output_tokens=9100, decode_ms=61000.0)]
        rate = speeds.window_rate(samples, now=60.0)
        # 9000 tokens over 60s of engine decode time = 150 tok/s.
        self.assertEqual(rate["decode_tok_s"], 150.0)
        self.assertEqual(rate["samples"], 2)
        # No prefill is reported (reuse-contaminated counters).
        self.assertNotIn("prefill_tok_s", rate)

    def test_needs_two_samples_and_min_decode(self):
        self.assertIsNone(speeds.window_rate([sample(0.0)], now=0.0))
        # Only 500ms of decode time in the window: not an honest rate.
        few = [sample(0.0, output_tokens=10, decode_ms=100.0),
               sample(1.0, output_tokens=20, decode_ms=600.0)]
        self.assertIsNone(speeds.window_rate(few, now=1.0))

    def test_expired_window_reports_nothing(self):
        old = [sample(0.0), sample(1.0, output_tokens=900, decode_ms=9000.0)]
        self.assertIsNone(speeds.window_rate(old, now=10_000.0))


class RecordTests(unittest.TestCase):
    def test_appends_prunes_and_reports(self):
        doc = {"models": {}}
        rates = []
        for i in range(5):
            rates.append(speeds.record(
                doc, sample(float(i * 10), output_tokens=100 * (i + 1),
                            decode_ms=float(1000 * (i + 1)))))
        self.assertEqual(len(doc["models"]["m1"]["samples"]), 5)
        self.assertIsNotNone(rates[-1])

    def test_prunes_samples_outside_window(self):
        doc = {"models": {}}
        speeds.record(doc, sample(0.0))
        speeds.record(doc, sample(1000.0))  # far outside the 600s window
        samples = doc["models"]["m1"]["samples"]
        self.assertEqual([s["t"] for s in samples], [1000.0])

    def test_restart_detection_resets_chain(self):
        doc = {"models": {}}
        speeds.record(doc, sample(0.0, gen=1, output_tokens=5000))
        # Same engine, new generation: counters start over.
        speeds.record(doc, sample(1.0, gen=2, output_tokens=10))
        samples = doc["models"]["m1"]["samples"]
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["output_tokens"], 10)

    def test_counter_rollback_resets_chain(self):
        doc = {"models": {}}
        speeds.record(doc, sample(0.0, output_tokens=5000, decode_ms=9000.0))
        speeds.record(doc, sample(1.0, output_tokens=5, decode_ms=2.0))
        self.assertEqual(len(doc["models"]["m1"]["samples"]), 1)

    def test_record_rejects_junk(self):
        self.assertIsNone(speeds.record({"models": {}}, None))
        self.assertIsNone(speeds.record({"models": {}}, {"t": 1}))


class SidecarTests(unittest.TestCase):
    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "state" / "speeds.json"
            doc = {"models": {"m1": {"samples": [sample(1.0)]}}}
            self.assertTrue(speeds.save(doc, path))
            self.assertEqual(speeds.load(path), doc)
            # Atomic write leaves no temp files behind.
            self.assertEqual([p.name for p in path.parent.iterdir()],
                             ["speeds.json"])

    def test_load_of_garbage_is_empty_doc(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "speeds.json"
            path.write_text("not json")
            self.assertEqual(speeds.load(path), {"models": {}})
            path.write_text('{"models": 5}')
            self.assertEqual(speeds.load(path), {"models": {}})
            self.assertEqual(speeds.load(Path(tmp) / "missing.json"),
                             {"models": {}})

    def test_save_failure_is_silent(self):
        # A directory sitting where the file should go: save must not raise.
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            target = Path(tmp) / "speeds.json"
            target.mkdir()
            self.assertFalse(speeds.save({"models": {}}, target))

    def test_observed_reads_window(self):
        doc = {"models": {}}
        speeds.record(doc, sample(0.0, output_tokens=100, decode_ms=1000.0))
        speeds.record(doc, sample(10.0, output_tokens=1600, decode_ms=11000.0))
        rate = speeds.observed(doc, "m1", now=10.0)
        self.assertEqual(rate["decode_tok_s"], 150.0)
        self.assertIsNone(speeds.observed(doc, "unknown"))
        self.assertIsNone(speeds.observed(None, "m1"))


class FetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        payload = json.dumps(metrics_payload()).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server naming
                if self.path == "/metrics":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_fetches_loopback_metrics(self):
        port = self.server.server_address[1]
        got = speeds.totals_sample(speeds.fetch_metrics(port, timeout=2))
        self.assertIsNotNone(got)
        self.assertEqual(got["model"], "qwen4-test")

    def test_unreachable_port_is_none(self):
        # Port 1 on loopback: nothing serves there.
        self.assertIsNone(speeds.fetch_metrics(1, timeout=0.5))


class DisplayTests(unittest.TestCase):
    def entry(self, measured=198.1):
        return {"id": "m1", "measured_tok_s": measured}

    def test_running_with_observed_wins_without_estimate(self):
        doc = {"models": {}}
        speeds.record(doc, sample(0.0, output_tokens=100, decode_ms=1000.0))
        speeds.record(doc, sample(10.0, output_tokens=1600, decode_ms=11000.0))
        value, estimate, tip = speeds.display(self.entry(), doc, True, now=10.0)
        self.assertEqual(value, 150.0)
        self.assertFalse(estimate)
        self.assertIn("Observed", tip)

    def test_stopped_falls_back_to_benchmark(self):
        doc = {"models": {}}
        speeds.record(doc, sample(0.0, output_tokens=100, decode_ms=1000.0))
        speeds.record(doc, sample(10.0, output_tokens=1600, decode_ms=11000.0))
        value, estimate, tip = speeds.display(self.entry(), doc, False, now=10.0)
        self.assertEqual(value, 198.1)
        self.assertTrue(estimate)
        self.assertIn("benchmark", tip)

    def test_running_without_window_falls_back(self):
        value, estimate, tip = speeds.display(self.entry(), {"models": {}},
                                              True, now=10.0)
        self.assertEqual(value, 198.1)
        self.assertTrue(estimate)

    def test_no_measurement_at_all(self):
        value, estimate, tip = speeds.display({"id": "m2"}, {"models": {}},
                                              True, now=10.0)
        self.assertIsNone(value)
        self.assertTrue(estimate)
        self.assertEqual(tip, "Not measured.")


if __name__ == "__main__":
    unittest.main()