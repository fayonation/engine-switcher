"""Byte-preserving SSE tap.

The tap receives the same chunks that are forwarded to the client.  It never
rewrites or buffers them for output; it only assembles complete SSE events in a
bounded parser to count token events and timing.  Prompt/completion text is
parsed transiently and never stored, logged or returned.
"""

from __future__ import annotations

import json
import math
import statistics

from .clock import RealClock

TOKEN_KEYS = ("content", "reasoning_content")
MAX_EVENT_BYTES = 1 * 1024 * 1024


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(0.0, min(1.0, fraction)) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


class SSETap:
    """Count token events and timing from an SSE byte stream.

    ``started_at`` is the request start in the same clock domain as the tap's
    clock (usually admission time).  ``feed`` may be called with arbitrarily
    split chunks, including a chunk boundary in the middle of a UTF-8
    codepoint or a CRLF pair.
    """

    def __init__(self, clock=None, started_at: float | None = None, window_s: float = 10.0):
        self.clock = clock or RealClock()
        self.started_at = self.clock.now() if started_at is None else float(started_at)
        self.window_s = max(1.0, float(window_s))

        self.sse_bytes = 0
        self.events = 0
        self.data_events = 0
        self.token_times: list[float] = []
        self.first_token_at: float | None = None
        self.last_token_at: float | None = None
        self.first_byte_at: float | None = None
        self.done = False
        self.tap_error: str | None = None
        self.disabled = False
        self.usage: dict | None = None
        self.finish_reasons: list[str] = []

        self._buf = bytearray()
        self._lines: list[bytes] = []

    # -- feeding ---------------------------------------------------------

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        now = self.clock.now()
        if self.first_byte_at is None:
            self.first_byte_at = now
        self.sse_bytes += len(chunk)
        if self.disabled:
            return
        self._buf.extend(chunk)
        if len(self._buf) > MAX_EVENT_BYTES and b"\n" not in self._buf and b"\r" not in self._buf:
            self._fail("event_too_large")
            return
        self._consume_lines(now)
        if len(self._buf) > MAX_EVENT_BYTES:
            self._fail("event_too_large")

    def finish(self) -> None:
        """Flush a trailing bare-CR line at end of stream."""
        if self.disabled:
            return
        if self._buf:
            # A final CR or unterminated line can still form a valid event
            # only if the stream ended; treat CR as a terminator and leave
            # other unterminated data unparsed.
            if self._buf.endswith(b"\r"):
                self._buf.extend(b"\n")
                self._consume_lines(self.clock.now())

    def _fail(self, reason: str) -> None:
        if self.tap_error is None:
            self.tap_error = reason
        self.disabled = True
        self._buf.clear()
        self._lines.clear()

    def _consume_lines(self, now: float) -> None:
        while self._buf and not self.disabled:
            buf = self._buf
            index = -1
            sep_len = 0
            for pos, byte in enumerate(buf):
                if byte == 0x0A:  # LF
                    index = pos
                    sep_len = 1
                    break
                if byte == 0x0D:  # CR; wait for a possible CRLF split
                    if pos + 1 < len(buf):
                        index = pos
                        sep_len = 2 if buf[pos + 1] == 0x0A else 1
                        break
                    return
            if index < 0:
                return
            line = bytes(buf[:index])
            del buf[: index + sep_len]
            self._line(line, now)

    def _line(self, line: bytes, now: float) -> None:
        if line == b"":
            self._dispatch(now)
            return
        if line.startswith(b":"):
            return
        if line.startswith(b"data:"):
            value = line[5:]
            if value.startswith(b" "):
                value = value[1:]
            self._lines.append(value)
            if sum(len(item) for item in self._lines) > MAX_EVENT_BYTES:
                self._fail("event_too_large")

    def _dispatch(self, now: float) -> None:
        if not self._lines:
            return
        payload = b"\n".join(self._lines)
        self._lines = []
        self.events += 1
        if payload.strip() == b"[DONE]":
            self.done = True
            self._buf.clear()
            return
        self.data_events += 1
        try:
            data = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._fail("malformed_json")
            return
        if not isinstance(data, dict):
            return

        usage = data.get("usage")
        if isinstance(usage, dict):
            tokens = usage.get("completion_tokens")
            if isinstance(tokens, int) and tokens >= 0:
                self.usage = {"completion_tokens": tokens}

        choices = data.get("choices")
        if not isinstance(choices, list):
            return
        event_tokens = 0
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            finish = choice.get("finish_reason")
            if isinstance(finish, str) and finish:
                self.finish_reasons.append(finish)
            delta = choice.get("delta")
            if isinstance(delta, dict):
                for key in TOKEN_KEYS:
                    value = delta.get(key)
                    if isinstance(value, str) and value:
                        event_tokens += 1
                        break
            text = choice.get("text")
            if isinstance(text, str) and text:
                event_tokens += 1
        for _ in range(event_tokens):
            self.token_times.append(now)
        if event_tokens:
            if self.first_token_at is None:
                self.first_token_at = now
            self.last_token_at = now

    # -- result ----------------------------------------------------------

    def result(self) -> dict:
        tokens = None
        if self.usage is not None:
            tokens = self.usage.get("completion_tokens")
        delta_frames = len(self.token_times)
        method = "unavailable"
        if isinstance(tokens, int):
            method = "usage"
        elif delta_frames:
            tokens = delta_frames
            method = "delta_chunks"

        ttft_ms = None
        if self.first_token_at is not None:
            ttft_ms = max(0.0, (self.first_token_at - self.started_at) * 1000.0)

        decode_ms = None
        if self.first_token_at is not None and self.last_token_at is not None:
            if self.last_token_at >= self.first_token_at:
                decode_ms = max(0.0, (self.last_token_at - self.first_token_at) * 1000.0)

        intervals = [
            (later - earlier) * 1000.0
            for earlier, later in zip(self.token_times, self.token_times[1:])
            if later > earlier
        ]
        itl_p50 = _percentile(intervals, 0.50)
        itl_p95 = _percentile(intervals, 0.95)

        stream_tps = None
        if (
            isinstance(tokens, int)
            and tokens >= 2
            and decode_ms is not None
            and decode_ms > 0
        ):
            stream_tps = (tokens - 1) / (decode_ms / 1000.0)

        tps_window = None
        tokens_in_window = 0
        window_ms = None
        if self.token_times:
            last = self.token_times[-1]
            start = last - self.window_s
            in_window = [item for item in self.token_times if item >= start]
            tokens_in_window = len(in_window)
            if len(in_window) >= 2:
                duration = last - in_window[0]
                if duration > 0:
                    tps_window = (len(in_window) - 1) / duration
                    window_ms = duration * 1000.0

        measurement = "available"
        if tokens is None:
            measurement = "unavailable"
        elif self.tap_error is not None:
            measurement = "partial"

        sample = "unavailable"
        if isinstance(tokens, int):
            sample = "sufficient" if tokens >= 16 and (decode_ms or 0) > 0 else "insufficient"

        floor_status = "unknown"
        if tps_window is not None:
            if sample == "sufficient":
                floor_status = "ok" if tps_window >= 50.0 else "violation"
            else:
                floor_status = "insufficient_sample"

        return {
            "measurement": measurement,
            "method": method,
            "rate_method": "delta_chunks" if tps_window is not None else None,
            "tokens": tokens,
            "delta_frames": delta_frames,
            "events": self.events,
            "data_events": self.data_events,
            "sse_bytes": self.sse_bytes,
            "first_byte": self.first_byte_at is not None,
            "done": self.done,
            "finish_reasons": list(self.finish_reasons[-4:]),
            "ttft_ms": None if ttft_ms is None else round(ttft_ms, 3),
            "decode_ms": None if decode_ms is None else round(decode_ms, 3),
            "itl_ms_p50": None if itl_p50 is None else round(itl_p50, 3),
            "itl_ms_p95": None if itl_p95 is None else round(itl_p95, 3),
            "stream_tps": None if stream_tps is None else round(stream_tps, 3),
            "tps_window": None if tps_window is None else round(tps_window, 3),
            "window_s": self.window_s,
            "window_ms": None if window_ms is None else round(window_ms, 3),
            "tokens_in_window": tokens_in_window,
            "sample": sample,
            "floor_status": floor_status,
            "tap_error": self.tap_error,
        }


def json_usage_metrics(body: bytes, started_at: float, ended_at: float, window_s: float = 10.0) -> dict:
    """Extract ``usage`` from a non-streaming JSON response, counts only."""
    metrics = {
        "measurement": "unavailable",
        "method": "unavailable",
        "tokens": None,
        "ttft_ms": None,
        "decode_ms": None,
        "stream_tps": None,
        "tps_window": None,
        "window_s": window_s,
        "sample": "unavailable",
        "floor_status": "unknown",
        "tap_error": None,
    }
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return metrics
    if not isinstance(data, dict):
        return metrics
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return metrics
    tokens = usage.get("completion_tokens")
    if not isinstance(tokens, int) or tokens < 0:
        return metrics
    metrics.update(
        {
            "measurement": "available",
            "method": "usage",
            "tokens": tokens,
            "sample": "sufficient" if tokens >= 16 else "insufficient",
        }
    )
    return metrics
