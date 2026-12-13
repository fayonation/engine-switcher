"""SSE tap: split frames, CRLF, multiline data, UTF-8, usage, unavailable."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
import unittest

from admit.clock import FakeClock
from admit.sse import SSETap, json_usage_metrics


def event(payload, eol=b"\n\n"):
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + eol


def content(text):
    return {"id": "x", "choices": [{"delta": {"content": text}}]}


def role():
    return {"id": "x", "choices": [{"delta": {"role": "assistant"}}]}


def usage_event(tokens):
    return {"id": "x", "choices": [], "usage": {"completion_tokens": tokens}}


def build_stream():
    return b"".join(
        [
            event(role()),
            event(content("a")),
            event(content("b")),
            event(content("c")),
            event(usage_event(3)),
            b"data: [DONE]\n\n",
        ]
    )


class SSETapTests(unittest.TestCase):
    def test_timing_and_usage(self):
        clock = FakeClock(100.0)
        tap = SSETap(clock=clock, started_at=100.0, window_s=10.0)
        role_bytes = event(role())
        tap.feed(role_bytes)
        clock.advance(0.1)
        tap.feed(event(content("a")))
        clock.advance(0.1)
        tap.feed(event(content("b")))
        clock.advance(0.2)
        tap.feed(event(content("c")))
        tap.feed(event(usage_event(3)))
        tap.feed(b"data: [DONE]\n\n")
        tap.finish()
        result = tap.result()
        self.assertTrue(result["done"])
        self.assertEqual(result["measurement"], "available")
        self.assertEqual(result["method"], "usage")
        self.assertEqual(result["tokens"], 3)
        self.assertEqual(result["delta_frames"], 3)
        self.assertAlmostEqual(result["ttft_ms"], 100.0, places=3)
        self.assertAlmostEqual(result["decode_ms"], 300.0, places=3)
        self.assertAlmostEqual(result["stream_tps"], 2 / 0.3, places=3)
        self.assertAlmostEqual(result["itl_ms_p50"], 150.0, places=3)
        self.assertIsNone(result["tap_error"])

    def test_every_byte_split(self):
        clock = FakeClock(100.0)
        tap = SSETap(clock=clock, started_at=100.0)
        data = build_stream()
        for byte in data:
            tap.feed(bytes([byte]))
            clock.advance(0.001)
        tap.finish()
        result = tap.result()
        self.assertIsNone(result["tap_error"])
        self.assertEqual(result["tokens"], 3)
        self.assertEqual(result["events"], 6)
        self.assertTrue(result["done"])

    def test_crlf_split_and_multiline_data(self):
        clock = FakeClock(100.0)
        tap = SSETap(clock=clock, started_at=100.0)
        multiline = (
            b'data: {"choices":[{"delta":\r\n'
            b'data: {"content":"x"}}]}\r\n\r\n'
        )
        data = multiline + event(content("y"), eol=b"\r\n\r\n") + b"data: [DONE]\r\n\r\n"
        for byte in data:
            tap.feed(bytes([byte]))
        tap.finish()
        result = tap.result()
        self.assertIsNone(result["tap_error"])
        self.assertEqual(result["tokens"], 2)
        self.assertEqual(result["method"], "delta_chunks")
        self.assertTrue(result["done"])

    def test_utf8_codepoint_split(self):
        clock = FakeClock(100.0)
        tap = SSETap(clock=clock, started_at=100.0)
        data = event(content("héllo")).replace(b"h\xc3\xa9", b"h\xc3\xa9")
        split = data.index(b"\xc3\xa9") + 1
        tap.feed(data[:split])
        tap.feed(data[split:])
        tap.feed(b"data: [DONE]\n\n")
        result = tap.result()
        self.assertIsNone(result["tap_error"])
        self.assertEqual(result["tokens"], 1)
        self.assertEqual(result["method"], "delta_chunks")

    def test_malformed_event_marks_unavailable_without_guessing(self):
        clock = FakeClock(100.0)
        tap = SSETap(clock=clock, started_at=100.0)
        tap.feed(b"data: {not-json}\n\n")
        tap.feed(event(content("x")))
        result = tap.result()
        self.assertEqual(result["tap_error"], "malformed_json")
        self.assertEqual(result["measurement"], "unavailable")
        self.assertEqual(result["method"], "unavailable")
        self.assertIsNone(result["tokens"])
        self.assertIsNone(result["stream_tps"])
        self.assertEqual(result["floor_status"], "unknown")

    def test_role_only_stream_is_unavailable_not_zero(self):
        tap = SSETap(clock=FakeClock(100.0), started_at=100.0)
        tap.feed(event(role()))
        tap.feed(b"data: [DONE]\n\n")
        result = tap.result()
        self.assertIsNone(result["tokens"])
        self.assertEqual(result["measurement"], "unavailable")
        self.assertEqual(result["sample"], "unavailable")
        self.assertIsNone(result["tps_window"])

    def test_usage_without_deltas_is_count_only(self):
        tap = SSETap(clock=FakeClock(100.0), started_at=100.0)
        tap.feed(event(usage_event(7)))
        tap.feed(b"data: [DONE]\n\n")
        result = tap.result()
        self.assertEqual(result["tokens"], 7)
        self.assertEqual(result["method"], "usage")
        self.assertEqual(result["measurement"], "available")
        self.assertIsNone(result["ttft_ms"])
        self.assertIsNone(result["tps_window"])
        self.assertEqual(result["sample"], "insufficient")

    def test_window_rate_and_floor(self):
        clock = FakeClock(100.0)
        tap = SSETap(clock=clock, started_at=100.0, window_s=10.0)
        for index in range(30):
            clock.advance(1.0)
            tap.feed(event(content(str(index))))
        tap.feed(b"data: [DONE]\n\n")
        result = tap.result()
        self.assertEqual(result["tokens"], 30)
        self.assertEqual(result["sample"], "sufficient")
        self.assertIsNotNone(result["tps_window"])
        self.assertLessEqual(result["tokens_in_window"], 11)
        self.assertEqual(result["rate_method"], "delta_chunks")
        self.assertIn(result["floor_status"], ("ok", "violation"))

    def test_incomplete_chunked_event_at_eof_is_not_counted(self):
        tap = SSETap(clock=FakeClock(100.0), started_at=100.0)
        tap.feed(b'data: {"choices":[{"delta":{"content":"x"}}]}')
        tap.finish()
        result = tap.result()
        self.assertIsNone(result["tokens"])
        self.assertEqual(result["measurement"], "unavailable")

    def test_json_usage_metrics(self):
        body = json.dumps({"usage": {"completion_tokens": 12}}).encode()
        metrics = json_usage_metrics(body, 100.0, 101.0)
        self.assertEqual(metrics["tokens"], 12)
        self.assertEqual(metrics["method"], "usage")
        self.assertIsNone(metrics["stream_tps"])
        bad = json_usage_metrics(b"{oops", 100.0, 101.0)
        self.assertEqual(bad["measurement"], "unavailable")
        self.assertIsNone(bad["tokens"])


if __name__ == "__main__":
    unittest.main()
