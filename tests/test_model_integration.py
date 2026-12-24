#!/usr/bin/env python3
"""NInfer/Prism integration: context presets, tray probes, switcher presets,
speed normalization, discovery signatures and widget identity/speed.

Pure module tests only: no live engine, no display, temp files under
/tmp/opencode.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.makedirs("/tmp/opencode", exist_ok=True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adaptive-inference"))


def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


context = load_module("local_model_context_it", ROOT / "src/local_model_context.py")
tray = load_module("local_model_tray_it", ROOT / "src/local-model-tray.py")
switcher = load_module("local_model_switcher_it", ROOT / "src/local-model-switcher.py")
speeds = load_module("local_model_speeds_it", ROOT / "src/local_model_speeds.py")
discovery = load_module("discovery_it", ROOT / "adaptive-inference/discovery.py")
vitals = load_module("model_vitals_it", ROOT / "src/model-vitals.py")

NINFER_CMD = (
    "/home/fay/.local/opt/ninfer/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-"
    "9d125d2b48dd/ninfer-serve /mnt/bigdata/Models/store/bonsai/"
    "Ternary-Bonsai-2.5-27B-Uncensored/"
    "Qrusher-Bonsai-2.5-27B-Uncensored-PTQ1_0-MTP-VL-v3.ninfer "
    "--model-id bonsai-2.5-27b-uncensored-ninfer --host 127.0.0.1 "
    "--port 18097 --max-context 262144 --kv-capacity 262144 "
    "--kv-dtype rk8v4"
)


class ContextAdapterTests(unittest.TestCase):
    def test_ninfer_default_and_larger_presets(self):
        row = {"id": "bonsai", "engine": "ninfer-all", "args": []}
        choices = context.options(row)
        self.assertEqual(choices[0], context.SCRIPT_DEFAULT["ninfer-all"])
        self.assertGreater(len(choices), 2)
        self.assertEqual(max(choices), context.SCRIPT_CONTEXT["ninfer-all"][0])
        self.assertEqual(len(set(choices)), len(choices))
        biggest = max(choices)
        self.assertEqual(context.prepare(row, biggest, Path("/tmp/opencode")),
                         {"ninfer_ctx": str(biggest)})
        with self.assertRaises(ValueError):
            context.prepare(row, biggest + 1, Path("/tmp/opencode"))

    def test_prism_stays_fixed_at_32k(self):
        row = {"id": "prism", "engine": "prism-bonsai-27b", "args": []}
        self.assertEqual(context.options(row), [32768])
        self.assertIn("Fixed 32K", context.preview(row, 32768))

    def test_preview_tolerates_legacy_string_validation(self):
        row = {"id": "legacy", "engine": "llama.cpp", "args": ["-c", "32768"],
               "vram_mib": 1000, "ram_mib": 1000,
               "validation": "2026-12-01: legacy string"}
        self.assertIn("Budget", context.preview(row, 32768))


class TrayProbeTests(unittest.TestCase):
    def test_engine_names_cover_new_script_engines(self):
        self.assertEqual(tray.ENGINE_NAMES["ninfer-all"], "NInfer-all")
        self.assertEqual(tray.ENGINE_NAMES["prism-bonsai-27b"], "PrismML fork")
        self.assertEqual(tray.ENGINE_NAMES["prism-bonsai"], "Prism Bonsai")

    def test_script_context_uses_adapter_default(self):
        row = {"id": "bonsai", "engine": "ninfer-all", "args": []}
        self.assertEqual(tray.model_context(row),
                         context.SCRIPT_DEFAULT["ninfer-all"])

    def test_script_context_falls_back_to_launcher_env(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            script = Path(tmp) / "run.sh"
            script.write_text('CTX="${NINFER_CTX:-196608}"\n')
            row = {"id": "custom", "engine": "unknown-engine",
                   "args": [], "start_script": str(script)}
            self.assertEqual(tray.model_context(row), 196608)

    def test_health_context_and_id_cover_ninfer_shapes(self):
        self.assertEqual(
            tray._health_context({"default_generation_settings": {"n_ctx": 524288}}),
            524288)
        self.assertEqual(
            tray._health_context({"capacity": {"max_context": 786432}}), 786432)
        models_doc = {"data": [{"id": "bonsai", "context_length": 1019904}]}
        self.assertEqual(tray._health_context(models_doc), 1019904)
        self.assertEqual(tray._served_id(models_doc), "bonsai")
        self.assertEqual(tray._served_id({"model": "bonsai"}), "bonsai")

    def test_enrich_backend_tops_up_terse_health(self):
        replies = [
            {"default_generation_settings": {"n_ctx": 524288}},
            {"model": "bonsai-2.5-27b-uncensored-ninfer",
             "capacity": {"max_context": 524288}},
        ]
        requested = []

        def fake_http(url, key="", timeout=0):
            requested.append(url)
            return replies.pop(0)

        with patch.object(tray, "read_backend_key", return_value=""), \
                patch.object(tray, "http_json", side_effect=fake_http):
            got = tray.enrich_backend({"status": "ok"}, 18097)
        self.assertEqual(got["context_length"], 524288)
        self.assertEqual(got["model"], "bonsai-2.5-27b-uncensored-ninfer")
        self.assertTrue(requested[0].endswith("/props"))
        self.assertTrue(requested[1].endswith("/stats"))

    def test_header_uses_display_name_and_live_context(self):
        text = tray.format_header({"id": "bonsai", "engine": "ninfer-all",
                                   "context": 524288})
        self.assertIn("NInfer-all", text)
        self.assertIn("524288", text)


class SwitcherPresetTests(unittest.TestCase):
    def test_preset_items_label_default_and_sizes(self):
        items = switcher.context_preset_items(
            {"m": [262144, 16384, 524288, 1019904]}, "m")
        self.assertEqual([label for label, _ in items],
                         ["256K · default", "16K", "512K", "996K"])
        self.assertEqual([size for _, size in items],
                         [262144, 16384, 524288, 1019904])

    def test_unknown_model_gets_placeholder(self):
        self.assertEqual(switcher.context_preset_items({}, "missing"),
                         [("Engine default", None)])


class SpeedNormalizationTests(unittest.TestCase):
    def test_prometheus_counters_become_metrics_payload(self):
        text = ("# HELP llama\n"
                "llamacpp:tokens_predicted_total 882\n"
                "llamacpp:tokens_predicted_seconds_total 4.191994711\n"
                "ninfer:requests_total 4\n")
        parsed = speeds.parse_prometheus_metrics(text)
        self.assertEqual(parsed["totals"]["requests"], 4.0)
        self.assertEqual(parsed["totals"]["output_tokens"], 882.0)
        self.assertAlmostEqual(parsed["totals"]["decode_ms"], 4191.994711)
        self.assertIsNone(speeds.parse_prometheus_metrics("not metrics"))

    def test_fetch_metrics_resolves_served_model(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/metrics":
                    body = ("llamacpp:tokens_predicted_total 100\n"
                            "llamacpp:tokens_predicted_seconds_total 0.5\n"
                            "ninfer:requests_total 2\n").encode()
                    ctype = "text/plain"
                elif self.path == "/stats":
                    body = json.dumps({"model": "bonsai-test"}).encode()
                    ctype = "application/json"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            payload = speeds.fetch_metrics(port, timeout=2)
            self.assertEqual(payload["engine"]["model"], "bonsai-test")
            self.assertEqual(payload["totals"]["output_tokens"], 100.0)
        finally:
            server.shutdown()
            server.server_close()


class DiscoveryAndWidgetTests(unittest.TestCase):
    def test_native_journal_rates_and_peak(self):
        messages = [
            "req#2 done | prompt 8,000 | output 9 | TTFT 2.4s | prefill 3.34k tok/s | decode 420 tok/s",
            "req#1 done | prompt 100 | output 512 | prefill 2k tok/s | decode 218.5 tok/s",
        ]
        replies = []
        with patch.object(vitals, "run") as run:
            run.return_value.stdout = "\n".join(json.dumps(
                {"MESSAGE": msg, "__REALTIME_TIMESTAMP": 2000000 - i})
                for i, msg in enumerate(messages))
            speed = vitals.model_speed(42, "a.service", "ninfer-all", replies=replies)
        self.assertIn("3340 prefill", vitals.widget_rate(speed))
        doc = {}
        self.assertTrue(speeds.keep_peak(doc, "a", "ninfer-all", replies))
        self.assertFalse(speeds.keep_peak(doc, "a", "ninfer-all", [(170, 1000)]))
        self.assertEqual(doc["models"]["a"]["tps"], 218.5)

    def test_llama_same_timestamp_interleaved_tasks(self):
        with patch.object(vitals, "run") as run:
            run.return_value.stdout = "\n".join(json.dumps(
                {"MESSAGE": msg, "__REALTIME_TIMESTAMP": 1000000}) for msg in (
                "task 7 | eval time = 800 ms / 80 tokens (10 ms per token, 100 tokens per second)",
                "task 8 | prompt eval time = 1 ms, 400 tokens per second",
                "task 7 | prompt eval time = 2 ms, 200 tokens per second"))
            speed = vitals.model_speed(42, "a.service", "llama.cpp")
        self.assertEqual((speed["tps"], speed["prefill_tps"]), (100, 200))

    def test_json_engines_exclude_cache_hits(self):
        payload = dict(time=10, engine={}, live={}, requests=[dict(
            time=5, duration_s=4, prompt_tokens=1000, reused=900,
            prompt_ms=50, engine_generated=100, decode_tok_s=25)])
        with patch.object(vitals, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = json.dumps(payload)
            for engine in ("maya", "polystrata", "strata", "xolotl"):
                replies = []
                speed = vitals.model_speed(42, "a.service", engine, replies=replies)
                self.assertEqual(speed["prefill_tps"], 2000)
                self.assertEqual(replies, [(25, 100)])

    def test_discovery_recognizes_ninfer(self):
        self.assertEqual(discovery.detect_engine(NINFER_CMD), "ninfer-all")
        weights = discovery.weight_paths(NINFER_CMD)
        self.assertTrue(weights and weights[0].endswith(".ninfer"))
        self.assertEqual(discovery.served_name(NINFER_CMD),
                         "bonsai-2.5-27b-uncensored-ninfer")

    def test_widget_detects_ninfer_identity_and_speed(self):
        self.assertEqual(vitals.detect_engine(NINFER_CMD), "ninfer-all")
        self.assertEqual(vitals.model_identity(NINFER_CMD, "ninfer-all"),
                         "bonsai-2.5-27b-uncensored-ninfer")
        self.assertEqual(vitals.ENGINE_LABELS["ninfer-all"], "NInfer-all")
        stats = {"counters": {"committed_decode_tokens": 200},
                 "host_work": {"work_class_seconds": {
                     "decode_device_wait": 0.8, "decode_host": 0.2}}}
        with patch.object(vitals, "http_json", return_value=stats):
            got = vitals.ninfer_speed(18097)
        self.assertAlmostEqual(got["tps"], 200.0)
        self.assertEqual(got["kind"], "session average")


if __name__ == "__main__":
    unittest.main()
