#!/usr/bin/env python3
"""ES2 discovery fixture tests — no live host, no GPU, no network.

Every fixture lives under /tmp/opencode: a fake /proc tree, fake
nvidia-smi output and fake model roots. Nothing here reads the real
machine, writes outside that directory or calls an engine.

Covers the ES2 pass list: unseen checkpoint, CPU-only model, two weights in
one process, PID reuse, unknown Python GPU user, failed probe, unplugged
library, plus symlink/shard dedupe, the discovery cache, and widget/tray
sample-ID agreement.
"""

import importlib.machinery
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path("/tmp/opencode/es2-discovery-fixtures")
FIXTURES.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(REPO / "adaptive-inference"))
import discovery  # noqa: E402


def load_memory_view():
    import memory_view
    return memory_view


def load_model_vitals():
    loader = importlib.machinery.SourceFileLoader(
        "model_vitals_es2", str(REPO / "src" / "model-vitals.py"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class Fixtures(unittest.TestCase):
    """Build one fake host per test; the directory is removed afterwards."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="case-", dir=FIXTURES))
        self.proc = self.root / "proc"
        self.proc.mkdir()
        (self.proc / "sys/kernel/random").mkdir(parents=True)
        (self.proc / "sys/kernel/random/boot_id").write_text("boot-A\n")
        (self.proc / "meminfo").write_text(
            "MemTotal:       65536000 kB\n"
            "MemAvailable:   32768000 kB\n"
            "SwapTotal:       8388608 kB\n"
            "SwapFree:        7340032 kB\n")
        (self.proc / "vmstat").write_text("pswpin 11\npswpout 22\n")
        for name, text in (("cpu", "some avg10=1.20 avg60=0.50 avg300=0.10 total=9\n"),
                           ("memory", "some avg10=2.00 avg60=1.00 avg300=0.20 total=19\n"),
                           ("io", "some avg10=0.00 avg60=0.00 avg300=0.00 total=1\n")):
            (self.proc / "pressure").mkdir(exist_ok=True)
            (self.proc / "pressure" / name).write_text(text)
        self.models = self.root / "models"
        self.models.mkdir()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    # -- fake /proc ------------------------------------------------------
    def proc_entry(self, pid, argv=None, start="1000", unit="", comm=None):
        base = self.proc / str(pid)
        if base.exists():
            shutil.rmtree(base)
        base.mkdir(parents=True)
        if argv is not None:
            (base / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        name = comm or (Path(argv[0]).name if argv else "worker")
        fields = ["S", "1"] + ["0"] * 17 + [start] + ["0"] * 10
        (base / "stat").write_text(f"{pid} ({name}) " + " ".join(fields) + "\n")
        if unit:
            (base / "cgroup").write_text(
                f"0::/user.slice/user-1000.slice/user@1000.service/app.slice/{unit}\n")
        (base / "status").write_text("Name:\t" + name + "\nVmRSS:\t 204800 kB\n")
        (base / "smaps_rollup").write_text(
            "Rss:             204800 kB\nPss:             102400 kB\n"
            "Private_Clean:    40960 kB\nPrivate_Dirty:    20480 kB\n")
        return pid

    def maps_entry(self, pid, weights):
        """Fake /proc/<pid>/maps naming the mapped weight files."""
        base = self.proc / str(pid)
        lines = ["7f0000000000-7f0000001000 r--p 00000000 00:01 101 /usr/lib/engine"]
        for index, weight in enumerate(weights):
            lines.append(
                f"7f100000{index:04x}-7f100001{index:04x} r--p 00000000 "
                f"08:02 {200 + index} {weight}")
        (base / "maps").write_text("\n".join(lines) + "\n")

    def gpu_text(self, clients, cards=(("GPU-1", 16384, 4096, "RTX"),)):
        totals = "".join(f"{u}, {t}, {used}, {n}\n" for u, t, used, n in cards)
        apps = "".join(f"{u}, {pid}, {name}, {mib}\n" for u, pid, name, mib in clients)
        pmon = "# gpu pid type sm mem command\n" + "".join(
            f"0 {pid} C - {mib} {name}\n" for _, pid, name, mib in clients)
        return totals, apps, pmon

    def runner(self, totals, apps, pmon):
        def run(cmd, timeout=1.5):
            joined = " ".join(cmd)
            if "pmon" in joined:
                return SimpleNamespace(returncode=0, stdout=pmon, stderr="")
            if "--query-compute-apps" in joined:
                return SimpleNamespace(returncode=0, stdout=apps, stderr="")
            if "--query-gpu" in joined:
                return SimpleNamespace(returncode=0, stdout=totals, stderr="")
            return SimpleNamespace(returncode=127, stdout="", stderr="")
        return run

    def gpu_runner(self, *clients):
        return self.runner(*self.gpu_text(list(clients)))


class SampleIdentityAgreement(Fixtures):
    def test_widget_and_tray_agree_on_sample_id(self):
        self.proc_entry(4242, ["/opt/engines/llama-server", "--model",
                               "/m/models/qwen.gguf", "--port", "18080"],
                        unit="local-model@qwen.service", comm="llama-server")
        runner = self.gpu_runner(("GPU-1", 4242, "llama-server", 6000))
        tray_id = discovery.current_sample_id(run=runner, proc_root=self.proc)
        widget_id = discovery.current_sample_id(run=runner, proc_root=self.proc)
        self.assertEqual(tray_id, widget_id)
        self.assertRegex(tray_id, r"^es-[0-9a-f]{12}$")
        # Deterministic for an unchanged client set; a different start time
        # (reload) is a different sample.
        snapshot = discovery.sample(proc_root=self.proc, run=runner, registry=[],
                                    probe=None, memory=False)
        self.assertEqual(snapshot["sample_id"], tray_id)

    def test_both_views_emit_the_shared_sample_id(self):
        for name in ("local-model-tray-state.py", "model-vitals.py"):
            source = (REPO / "src" / name).read_text()
            self.assertTrue("current_sample_id" in source
                            or "discovery.sample(" in source, name)
            self.assertIn('"sample_id"', source, name)
            self.assertIn("adaptive-inference", source, name)

    def test_sample_id_changes_when_clients_change(self):
        one = discovery.sample_id([{"pid": 1, "start": "10", "boot": "b",
                                    "engine": "llama.cpp", "models": ["a.gguf"]}])
        two = discovery.sample_id([{"pid": 1, "start": "10", "boot": "b",
                                    "engine": "llama.cpp", "models": ["a.gguf"]},
                                   {"pid": 2, "start": "11", "boot": "b",
                                    "engine": "llama.cpp", "models": ["b.gguf"]}])
        self.assertNotEqual(one, two)


class ClientFixtures(Fixtures):
    def test_two_weights_in_one_process_share_the_process_identity(self):
        self.proc_entry(500, ["/opt/llama-server", "--model", "/m/main.gguf",
                              "--draft", "/m/draft.gguf", "--port", "18080"],
                        unit="local-model@pair.service", comm="llama-server")
        runner = self.gpu_runner(("GPU-1", 500, "llama-server", 8000))
        snapshot = discovery.sample(proc_root=self.proc, run=runner, registry=[],
                                    probe=None, memory=False)
        record = snapshot["clients"][0]
        self.assertEqual(record["models"], ["main.gguf", "draft.gguf"])
        self.assertEqual(record["placement"], "gpu")
        self.assertEqual(record["state"], "resident")
        self.assertEqual(snapshot["sample_id"],
                         discovery.sample_id(snapshot["clients"]))

    def test_pid_reuse_is_a_different_identity(self):
        runner = self.gpu_runner(("GPU-1", 600, "llama-server", 5000))
        self.proc_entry(600, ["/opt/llama-server", "--model", "/m/first.gguf"],
                        start="1111", comm="llama-server")
        first = discovery.sample(proc_root=self.proc, run=runner, registry=[],
                                 probe=None, memory=False)
        # Same PID, same process tree path, restarted process: new starttime.
        self.proc_entry(600, ["/opt/llama-server", "--model", "/m/second.gguf"],
                        start="2222", comm="llama-server")
        second = discovery.sample(proc_root=self.proc, run=runner, registry=[],
                                  probe=None, memory=False)
        self.assertNotEqual(first["sample_id"], second["sample_id"])
        self.assertNotEqual(discovery.identity_of(first["clients"][0]),
                            discovery.identity_of(second["clients"][0]))

    def test_unknown_python_gpu_user_is_process_only_read_only(self):
        self.proc_entry(700, ["python3", "/home/other/train_lora.py",
                              "--device", "cuda"], unit="", comm="python3")
        runner = self.gpu_runner(("GPU-1", 700, "python3", 9000))
        snapshot = discovery.sample(proc_root=self.proc, run=runner, registry=[],
                                    probe=None, memory=False)
        record = snapshot["clients"][0]
        self.assertIsNone(record["engine"])
        self.assertTrue(record["report_only"])
        self.assertIn(record["pid"],
                      [row["pid"] for row in snapshot["process_only"]])
        self.assertNotIn("cmdline", record)

    def test_graphics_and_compute_client_is_not_double_counted(self):
        self.proc_entry(800, ["python3", "ComfyUI/main.py"], comm="python3")
        totals, apps, pmon = self.gpu_text(
            [("GPU-1", 800, "comfy", 7000)])
        pmon += "0 800 G - 7000 comfy\n"          # same PID, graphics side too
        snapshot = discovery.sample(proc_root=self.proc,
                                    run=self.runner(totals, apps, pmon),
                                    registry=[], probe=None, memory=False)
        self.assertEqual(len(snapshot["gpu"]["clients"]), 1)
        self.assertEqual(snapshot["gpu"]["client_mib"], 7000)

    def test_failed_gpu_probe_is_unknown_and_still_sampled(self):
        def broken(cmd, timeout=1.5):
            return SimpleNamespace(returncode=9, stdout="", stderr="boom")

        self.proc_entry(900, ["/opt/llama-server", "--model", "/m/x.gguf"],
                        unit="local-model@x.service", comm="llama-server")
        snapshot = discovery.sample(proc_root=self.proc, run=broken, registry=[],
                                    units={"local-model@x.service": "active"},
                                    extra_pids=[900], probe=None, memory=False)
        self.assertIsNone(snapshot["gpu"])
        self.assertTrue(snapshot["errors"])
        self.assertEqual(snapshot["clients"][0]["state"], "resident")
        self.assertRegex(snapshot["sample_id"], r"^es-")

    def test_verified_busy_endpoint_marks_an_engine_active(self):
        self.proc_entry(902, ["/opt/llama-server", "--model", "/m/z.gguf"],
                        unit="local-model@z.service", comm="llama-server")
        (self.proc / "902" / "fd").mkdir()
        (self.proc / "902" / "fd" / "4").symlink_to("socket:[67890]")
        (self.proc / "net").mkdir(exist_ok=True)
        (self.proc / "net" / "tcp").write_text(
            "  sl  local_address rem_address   st ...\n"
            "   0: 0100007F:46A1 00000000:0000 0A 00000000:00000000 "
            "00:00000000 00000000     0        0 67890 1\n")
        runner = self.gpu_runner(("GPU-1", 902, "llama-server", 5000))

        def probe(url):
            return {"status": "ok", "model": "qwen-z", "in_flight": 1}

        snapshot = discovery.sample(proc_root=self.proc, run=runner,
                                    registry=[], probe=probe, memory=False)
        record = snapshot["clients"][0]
        self.assertEqual(record["state"], "active")
        self.assertEqual(record["served"], "qwen-z")
        self.assertTrue(record["endpoint"]["busy"])

    def test_unreachable_endpoint_does_not_claim_residency(self):
        self.proc_entry(901, ["/opt/llama-server", "--model", "/m/y.gguf"],
                        unit="local-model@y.service", comm="llama-server")
        # Listening socket owned by the process, but the probe fails.
        (self.proc / "901" / "fd").mkdir()
        (self.proc / "901" / "fd" / "3").symlink_to("socket:[12345]")
        (self.proc / "net").mkdir()
        (self.proc / "net" / "tcp").write_text(
            "  sl  local_address rem_address   st ...\n"
            "   0: 0100007F:46A0 00000000:0000 0A 00000000:00000000 "
            "00:00000000 00000000     0        0 12345 1\n")
        runner = self.gpu_runner(("GPU-1", 901, "llama-server", 5000))
        snapshot = discovery.sample(proc_root=self.proc, run=runner,
                                    registry=[], probe=lambda url: None,
                                    memory=False)
        self.assertNotEqual(snapshot["clients"][0]["state"], "active")
        self.assertNotIn("endpoint", snapshot["clients"][0])


class LibraryFixtures(Fixtures):
    def test_unseen_checkpoint_is_installed_not_resident(self):
        (self.models / "unseen-v2-Q4_K_M.gguf").write_bytes(b"gguf")
        index = discovery.index_models([self.models])
        self.assertEqual(len(index["models"]), 1)
        self.assertEqual(index["missing_roots"], [])
        rows = discovery.classify_models(index, records=[], referenced=[])
        self.assertEqual(rows[0]["state"], "installed")

    def test_referenced_checkpoint_is_not_resident_without_a_process(self):
        (self.models / "wanted.gguf").write_bytes(b"gguf")
        index = discovery.index_models([self.models])
        rows = discovery.classify_models(index, records=[], referenced=["wanted"])
        self.assertEqual(rows[0]["state"], "referenced")

    def test_symlinks_and_shards_dedupe_by_identity(self):
        shard = self.models / "big-00001-of-00002.gguf"
        shard.write_bytes(b"part1")
        (self.models / "big-00002-of-00002.gguf").write_bytes(b"part2")
        link = self.models / "big-alias.gguf"
        link.symlink_to(shard)
        index = discovery.index_models([self.models])
        self.assertEqual(len(index["models"]), 1, index["models"])
        self.assertEqual(len(index["models"][0]["shards"]), 2)
        self.assertTrue(index["models"][0]["name"].startswith("big"))
        self.assertTrue(index["duplicates"])

    def test_live_tok_s_is_preserved_and_skips_prefill(self):
        log = self.root / "engine.log"
        log.write_text(
            "loading weights\n"
            "serve: prompt 128 tokens at 55.00 tok/s\n"
            "decode: (14.53 tok/s)\n"
            "42.50 tokens per second\n")
        speed = discovery.live_tok_s("maya", 0, "", "", extra_logs=(str(log),))
        self.assertEqual(speed, 42.50)
        log.write_text("serve: prompt 128 tokens at 55.00 tok/s\n"
                       "decode: (14.53 tok/s)\n")
        self.assertEqual(discovery.live_tok_s("maya", 0, "", "",
                                              extra_logs=(str(log),)), 14.53)

    def test_served_model_uses_engine_endpoints(self):
        calls = []

        def probe(url):
            calls.append(url)
            if url.endswith("/api/ps"):
                return {"models": [{"name": "qwen", "maya": {"title": "Qwen 35B"}}]}
            return None

        self.assertEqual(discovery.served_model(18080, probe=probe), "Qwen 35B")
        self.assertTrue(calls[0].endswith("/api/ps"))

    def test_comfyui_adapter_is_verified_from_queue_only(self):
        state = discovery.comfyui_state(
            probe=lambda url: {"queue_running": [[0, "job-1", {}, {}, []]],
                               "queue_pending": []})
        self.assertTrue(state["verified"])
        self.assertEqual(state["job"], "job-1")
        self.assertIsNone(state["progress"])
        unverified = discovery.comfyui_state(probe=lambda url: None)
        self.assertFalse(unverified["verified"])

    def test_maestro_adapter_requires_a_verified_url(self):
        self.assertFalse(discovery.maestro_state(probe=lambda url: {}).get("verified"))

    def test_cached_is_only_a_caller_supplied_state(self):
        (self.models / "warm.gguf").write_bytes(b"gguf")
        index = discovery.index_models([self.models])
        self.assertEqual(discovery.classify_models(index, [])[0]["state"],
                         "installed")
        self.assertEqual(discovery.classify_models(
            index, [], cached=["warm"])[0]["state"], "cached")
        # Live residency evidence outranks a cached hint.
        live = [{"pid": 1, "state": "resident", "models": ["warm.gguf"]}]
        self.assertEqual(discovery.classify_models(
            index, live, cached=["warm"])[0]["state"], "resident")

    def test_unplugged_library_is_flagged_not_fatal(self):
        (self.models / "local.gguf").write_bytes(b"gguf")
        missing = self.root / "unplugged"
        index = discovery.index_models([self.models, missing])
        self.assertEqual(index["missing_roots"], [str(missing)])
        self.assertEqual(len(index["models"]), 1)
        self.assertTrue(any("library missing" in e for e in index["errors"]))

    def test_incremental_index_reuses_unchanged_entries(self):
        (self.models / "cached.gguf").write_bytes(b"gguf")
        first = discovery.index_models([self.models], now=1000.0)
        second = discovery.index_models([self.models], previous=first, now=2000.0)
        self.assertTrue(second["models"][0]["unchanged"])
        self.assertEqual(second["models"][0]["checked_at"], 1000.0)
        (self.models / "cached.gguf").write_bytes(b"gguf-new")
        third = discovery.index_models([self.models], previous=second, now=3000.0)
        self.assertFalse(third["models"][0]["unchanged"])
        self.assertEqual(third["models"][0]["checked_at"], 3000.0)


class MemoryAndCache(Fixtures):
    def test_memavailable_pressure_and_swap_are_separate(self):
        state = discovery.memory_state(self.proc)
        self.assertEqual(state["total_mib"], 64000)
        self.assertEqual(state["available_mib"], 32000)
        self.assertEqual(state["used_mib"], 32000)
        self.assertEqual(state["swap_in"], 11)
        self.assertIn("memory", state["pressure"])

    def test_idle_cache_reuses_the_sample_without_writing(self):
        discovery._CACHE.clear()
        runner = self.gpu_runner(("GPU-1", 4242, "llama-server", 1000))
        self.proc_entry(4242, ["/opt/llama-server", "--model", "/m/a.gguf"],
                        comm="llama-server")
        first = discovery.cached_sample(idle=True, proc_root=self.proc,
                                        run=runner, registry=[],
                                        probe=None, memory=False)
        second = discovery.cached_sample(idle=True, proc_root=self.proc,
                                         run=runner, registry=[],
                                         probe=None, memory=False)
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(first["sample_id"], second["sample_id"])
        self.assertEqual(list(self.root.rglob("*.json")), [])

    def test_lightweight_but_safe_public_records(self):
        secret = "sk-SENTINEL-es2"
        self.proc_entry(950, ["/opt/llama-server", "--model", "/m/s.gguf",
                              "--api-key", secret], comm="llama-server")
        runner = self.gpu_runner(("GPU-1", 950, "llama-server", 1000))
        snapshot = discovery.sample(proc_root=self.proc, run=runner, registry=[],
                                    probe=None, memory=False)
        blob = json.dumps(snapshot)
        self.assertNotIn(secret, blob)
        self.assertNotIn("--api-key", blob)
        self.assertEqual(snapshot["clients"][0]["argv0"], "llama-server")


class LibrarySnapshot(Fixtures):
    def test_default_root_is_portable_models_dir(self):
        home = self.root / "home"
        home.mkdir()
        with patch.dict(os.environ, {"HOME": str(home)}), \
             patch.dict(os.environ, {"ES_MODEL_ROOTS": "", "LOCAL_MODEL_ROOTS": ""}):
            os.environ.pop("ES_MODEL_ROOTS", None)
            os.environ.pop("LOCAL_MODEL_ROOTS", None)
            self.assertEqual(discovery.model_roots(), (home / "ai-workspace" / "Models",))

    def test_configured_roots_override_the_default(self):
        first, second = self.root / "a", self.root / "b"
        with patch.dict(os.environ, {"ES_MODEL_ROOTS": f"{first}:{second}"}):
            self.assertEqual(discovery.model_roots(), (first, second))

    def test_library_snapshot_is_bounded_and_private(self):
        for name in ("one.gguf", "two.gguf", "three.gguf"):
            (self.models / name).write_bytes(b"gguf")
        payload = discovery.library_snapshot(
            roots=[self.models], limit=2, registry=[], units={},
            run=self.gpu_runner(("GPU-1", 4242, "llama-server", 1000)),
            proc_root=self.proc)
        blob = json.dumps(payload)
        self.assertEqual(payload["total"], 3)
        self.assertEqual(payload["installed"], 3)
        self.assertEqual(payload["resident"], 0)
        self.assertEqual(len(payload["models"]), 2)
        self.assertTrue(payload["truncated"])
        self.assertEqual(payload["missing_roots"], [])
        self.assertNotIn("reals", blob)
        self.assertNotIn("cmdline", blob)
        self.assertEqual(set(payload["models"][0]),
                         {"name", "state", "size_mib", "shards", "pids",
                          "root", "relative"})
        self.assertNotIn(str(self.models / "one.gguf"), blob)
        self.assertEqual(payload["models"][0]["root"], str(self.models))
        self.assertFalse(payload["models"][0]["relative"].startswith("/"))

    def test_library_snapshot_counts_resident_and_missing_root(self):
        (self.models / "live.gguf").write_bytes(b"gguf")
        self.proc_entry(4242, ["/opt/llama-server", "--model",
                               str(self.models / "live.gguf"), "--port", "18080"],
                        unit="local-model@live.service", comm="llama-server")
        payload = discovery.library_snapshot(
            roots=[self.models, self.root / "unplugged"], registry=[], units={},
            run=self.gpu_runner(("GPU-1", 4242, "llama-server", 5000)),
            proc_root=self.proc)
        self.assertEqual(payload["installed"], 0)
        self.assertEqual(payload["resident"], 1)
        self.assertEqual(payload["counts"].get("resident"), 1)
        self.assertEqual(payload["missing_roots"], [str(self.root / "unplugged")])
        self.assertEqual(payload["models"][0]["state"], "resident")
        self.assertEqual(payload["models"][0]["pids"], [4242])

    def test_small_unknown_clients_stay_available_but_not_prominent(self):
        secret = "sk-SENTINEL-minor"
        self.proc_entry(4300, ["kwin_wayland", "--api-key", secret],
                        comm="kwin_wayland")
        runner = self.gpu_runner(("GPU-1", 4300, "kwin_wayland", 20))
        payload = discovery.library_snapshot(
            roots=[self.models], registry=[], units={},
            run=runner, proc_root=self.proc)
        self.assertEqual(payload["unknown_total"], 0)
        self.assertEqual(payload["minor_total"], 1)
        self.assertEqual(payload["minor_clients"][0]["pid"], 4300)
        self.assertEqual(payload["minor_clients"][0]["mib"], 20)
        self.assertNotIn(secret, json.dumps(payload))
        self.assertNotIn("--api-key", json.dumps(payload))


class CpuOnlyDiscovery(Fixtures):
    """Strict CPU-only identification: mapping or unit evidence, not argv."""

    def test_mapped_weight_makes_a_cpu_model_resident(self):
        weight = self.models / "cpu-q4.gguf"
        weight.write_bytes(b"gguf")
        secret = "sk-SENTINEL-cpu"
        self.proc_entry(5100, ["/opt/llama-server", "--model", str(weight),
                               "--port", "18080", "--api-key", secret],
                        comm="llama-server")
        self.maps_entry(5100, [str(weight)])
        payload = discovery.library_snapshot(
            roots=[self.models], registry=[], units={},
            run=self.gpu_runner(), proc_root=self.proc)
        self.assertEqual(payload["resident"], 1)
        self.assertEqual(payload["installed"], 0)
        self.assertEqual(payload["models"][0]["state"], "resident")
        self.assertEqual(payload["models"][0]["pids"], [5100])
        blob = json.dumps(payload)
        self.assertNotIn(secret, blob)
        self.assertNotIn("--api-key", blob)
        self.assertNotIn(str(weight), blob)

    def test_argv_only_model_is_not_resident(self):
        weight = self.models / "claim.gguf"
        weight.write_bytes(b"gguf")
        self.proc_entry(5101, ["/opt/llama-server", "--model", str(weight)],
                        comm="llama-server")
        payload = discovery.library_snapshot(
            roots=[self.models], registry=[], units={},
            run=self.gpu_runner(), proc_root=self.proc)
        self.assertEqual(payload["resident"], 0)
        self.assertEqual(payload["installed"], 1)
        self.assertEqual(payload["models"][0]["state"], "installed")

    def test_unknown_executable_is_not_a_model_process(self):
        weight = self.models / "other.gguf"
        weight.write_bytes(b"gguf")
        self.proc_entry(5102, ["python3", "/home/other/train.py"],
                        comm="python3")
        self.maps_entry(5102, [str(weight)])
        payload = discovery.library_snapshot(
            roots=[self.models], registry=[], units={},
            run=self.gpu_runner(), proc_root=self.proc)
        self.assertEqual(payload["resident"], 0)
        self.assertEqual(payload["models"][0]["state"], "installed")

    def test_registered_unit_state_is_evidence_without_a_mapping(self):
        weight = self.models / "maya.gguf"
        weight.write_bytes(b"gguf")
        unit = "local-model@maya.service"
        self.proc_entry(5103, ["/opt/maya/maya.py", "--serve"], unit=unit)
        registry = [{"id": "maya", "unit": unit, "model_path": str(weight)}]
        payload = discovery.library_snapshot(
            roots=[self.models], registry=registry, units={unit: "active"},
            run=self.gpu_runner(), proc_root=self.proc)
        self.assertEqual(payload["resident"], 1)
        self.assertEqual(payload["models"][0]["state"], "resident")
        self.assertEqual(payload["models"][0]["pids"], [5103])

    def test_activating_unit_is_loading_not_resident(self):
        weight = self.models / "maya2.gguf"
        weight.write_bytes(b"gguf")
        unit = "local-model@maya2.service"
        self.proc_entry(5104, ["/opt/maya/maya.py", "--serve"], unit=unit)
        registry = [{"id": "maya2", "unit": unit, "model_path": str(weight)}]
        payload = discovery.library_snapshot(
            roots=[self.models], registry=registry, units={unit: "activating"},
            run=self.gpu_runner(), proc_root=self.proc)
        self.assertEqual(payload["resident"], 0)
        self.assertEqual(payload["counts"].get("loading"), 1)
        self.assertEqual(payload["models"][0]["state"], "loading")

    def test_inactive_unit_without_mapping_is_skipped(self):
        weight = self.models / "maya3.gguf"
        weight.write_bytes(b"gguf")
        unit = "local-model@maya3.service"
        self.proc_entry(5105, ["/opt/maya/maya.py", "--serve"], unit=unit)
        registry = [{"id": "maya3", "unit": unit, "model_path": str(weight)}]
        payload = discovery.library_snapshot(
            roots=[self.models], registry=registry, units={unit: "inactive"},
            run=self.gpu_runner(), proc_root=self.proc)
        self.assertEqual(payload["resident"], 0)
        self.assertEqual(payload["models"][0]["state"], "installed")

    def test_gpu_client_is_not_counted_twice_by_cpu_scan_or_extra_pids(self):
        weight = self.models / "shared.gguf"
        weight.write_bytes(b"gguf")
        self.proc_entry(5106, ["/opt/llama-server", "--model", str(weight)],
                        comm="llama-server")
        self.maps_entry(5106, [str(weight)])
        runner = self.gpu_runner(("GPU-1", 5106, "llama-server", 4000))
        snapshot = discovery.sample(
            proc_root=self.proc, run=runner, registry=[], units={},
            probe=None, memory=False, cpu_scan=True, extra_pids=[5106])
        pids = [record["pid"] for record in snapshot["clients"]]
        self.assertEqual(pids, [5106])
        self.assertEqual(snapshot["clients"][0]["placement"], "gpu")
        payload = discovery.library_snapshot(
            roots=[self.models], registry=[], units={}, run=runner,
            proc_root=self.proc)
        self.assertEqual(payload["models"][0]["pids"], [5106])
        self.assertEqual(payload["resident"], 1)

    def test_cpu_scan_is_bounded_and_says_so(self):
        weights = []
        for index in range(2):
            weight = self.models / f"cpu{index}.gguf"
            weight.write_bytes(b"gguf")
            weights.append(weight)
        for index, weight in enumerate(weights):
            pid = 5110 + index
            self.proc_entry(pid, ["/opt/llama-server", "--model", str(weight)],
                            comm="llama-server")
            self.maps_entry(pid, [str(weight)])
        with patch.object(discovery, "CPU_CLIENTS_MAX", 1):
            payload = discovery.library_snapshot(
                roots=[self.models], registry=[], units={},
                run=self.gpu_runner(), proc_root=self.proc)
        self.assertEqual(payload["resident"], 1)
        self.assertTrue(any("capped at 1" in note for note in payload["errors"]))

    def test_unit_states_are_only_trusted_when_read(self):
        def runner(cmd, timeout=1.0):
            return SimpleNamespace(
                returncode=0,
                stdout="Id=local-model@a.service\nActiveState=active\n\n"
                       "Id=local-model@b.service\nActiveState=inactive\n",
                stderr="")

        states = discovery.unit_states(
            {"local-model@a.service", "local-model@b.service"}, run=runner)
        self.assertEqual(states["local-model@a.service"], "active")
        self.assertEqual(states["local-model@b.service"], "inactive")
        self.assertEqual(discovery.unit_states(
            {"local-model@c.service"},
            run=lambda cmd, timeout=1.0: SimpleNamespace(
                returncode=1, stdout="", stderr="boom")), {})

    def test_mapped_weights_ignores_non_weights_and_deleted_suffix(self):
        base = self.proc / "5120"
        base.mkdir()
        (base / "maps").write_text(
            "7f00-7f10 r--p 00000000 00:01 1 /usr/lib/libc.so\n"
            "7f20-7f30 r--p 00000000 08:02 2 /m/weights.gguf (deleted)\n"
            "7f40-7f50 r--p 00000000 08:02 3 /m/notes.txt\n")
        self.assertEqual(discovery.mapped_weights(5120, self.proc),
                         ["/m/weights.gguf"])

    def test_live_unknown_state_is_not_classified_resident(self):
        (self.models / "s.gguf").write_bytes(b"gguf")
        index = discovery.index_models([self.models])
        rows = discovery.classify_models(
            index, [{"pid": 1, "state": "unknown", "models": ["s.gguf"]}])
        self.assertEqual(rows[0]["state"], "unknown")


class MemoryViewLibrary(Fixtures):
    """Offscreen checks of the library render helpers; no workers are started."""

    def setUp(self):
        super().setUp()
        try:
            from PyQt6.QtWidgets import QApplication
        except ImportError:
            self.skipTest("PyQt6 unavailable")
        self.app = QApplication.instance() or QApplication([])
        self.view = load_memory_view()

    def payload(self, **overrides):
        base = {
            "total": 5, "installed": 3, "resident": 2,
            "counts": {"installed": 3, "resident": 2},
            "roots": [{"path": "/tmp/opencode/Models", "exists": True}],
            "missing_roots": [], "models": [], "truncated": False,
            "unknown_total": 0, "minor_total": 0, "minor_threshold_mib": 256,
            "minor_clients": [], "errors": [],
        }
        base.update(overrides)
        return base

    def test_summary_shows_installed_resident_and_missing_roots(self):
        text = self.view.library_summary(self.payload(
            missing_roots=["/tmp/opencode/unplugged"]))
        self.assertIn("3 installed", text)
        self.assertIn("2 resident", text)
        self.assertIn("Missing root: /tmp/opencode/unplugged", text)
        self.assertIn("ES_MODEL_ROOTS", text)

    def test_table_is_bounded_and_marks_omitted_rows(self):
        models = [{"name": f"m{index}.gguf", "state": "installed",
                   "size_mib": 1.0, "shards": 1, "pids": [],
                   "root": "/tmp/opencode/Models",
                   "relative": f"m{index}.gguf"} for index in range(300)]
        payload = self.payload(total=300, installed=300, resident=0,
                               counts={"installed": 300}, models=models,
                               truncated=True)
        from PyQt6.QtWidgets import QTreeWidget
        table = QTreeWidget()
        drawn = self.view.render_library(table, payload, limit=50)
        self.assertEqual(drawn, 50)
        self.assertEqual(table.topLevelItemCount(), 51)
        self.assertIn("more not shown", table.topLevelItem(50).text(0))
        self.assertEqual(table.topLevelItem(0).text(1), "installed")
        self.assertEqual(table.topLevelItem(0).text(2), "1.0 MiB")

    def test_empty_library_renders_one_explanatory_row(self):
        from PyQt6.QtWidgets import QTreeWidget
        table = QTreeWidget()
        self.assertEqual(self.view.render_library(table, self.payload(
            total=0, installed=0, resident=0, counts={}, models=[])), 0)
        self.assertEqual(table.topLevelItemCount(), 1)
        self.assertIn("No models found", table.topLevelItem(0).text(0))

    def test_minor_clients_are_visible_below_the_prominent_floor(self):
        text = self.view.minor_clients_text(self.payload(
            minor_total=3,
            minor_clients=[{"pid": 1, "argv0": "kwin_wayland", "mib": 0},
                           {"pid": 2, "argv0": "Xwayland", "mib": 12}]),
            limit=2)
        self.assertIn("below 256 MiB: 3", text)
        self.assertIn("kwin_wayland", text)
        self.assertIn("+1 more", text)

    def test_dialog_constructs_offscreen_and_scans_only_on_tab_open(self):
        from unittest.mock import patch
        with patch.object(self.view.QProcess, "start") as start:
            dialog = self.view.MemoryView()
            self.assertFalse(dialog.library_loaded)
            self.assertEqual(dialog.library_table.columnCount(), 4)
            self.assertFalse(any("--library" in str(call.args)
                                 for call in start.call_args_list))
            dialog.tabs.setCurrentWidget(dialog.library_page)
            self.assertTrue(any("--library" in str(call.args)
                                for call in start.call_args_list))
            dialog.close()

    def test_format_size_is_bounded_text(self):
        self.assertEqual(self.view.format_size(2048), "2.0 GiB")
        self.assertEqual(self.view.format_size(12.5), "12.5 MiB")
        self.assertEqual(self.view.format_size(None), "—")


class WidgetSecurity(Fixtures):
    """model-vitals must not serialize raw argv (which can hold --api-key)."""

    def test_collect_output_never_contains_a_secret_sentinel(self):
        # Isolated HOME: module import must not depend on (or touch) the real
        # user state directory.
        home = self.root / "home"
        home.mkdir()
        with patch.dict(os.environ, {"HOME": str(home),
                                     "XDG_CACHE_HOME": str(home / ".cache"),
                                     "XDG_CONFIG_HOME": str(home / ".config")}):
            mv = load_model_vitals()
        secret = "sk-SENTINEL-mv-777"
        cmdline = ("/opt/llama-server --model /m/qwen.gguf --port 18080 "
                   f"--api-key {secret} --api-key-file /run/user/1000/key")
        entry = {"id": "qwen", "unit": "local-model@qwen.service",
                 "port": 18080, "engine": "llama.cpp"}
        with patch.object(mv, "nvidia",
                          return_value=(64000, 8000, {4242: 6000},
                                        {"temp": 40, "power": 100, "name": "GPU"})), \
             patch.object(mv, "managed_processes",
                          return_value=[(4242, entry, "active")]), \
             patch.object(mv, "proc_info",
                          return_value=(cmdline, "llama.cpp", "qwen.gguf",
                                        2048, entry["unit"])), \
             patch.object(mv, "selected_profile",
                          return_value=("main", {"engine": "llama.cpp"})), \
             patch.object(mv, "llama_api_model", return_value=None), \
             patch.object(mv, "model_speed", return_value=None), \
             patch.object(mv.discovery, "sample",
                          return_value={"sample_id": "es-fixture0001",
                                        "process_only": []}):
            sample = mv.collect()
        blob = json.dumps(sample)
        self.assertNotIn(secret, blob)
        self.assertNotIn("--api-key", blob)
        self.assertNotIn("cmdline", sample["models"][0])
        self.assertEqual(sample["sample_id"], "es-fixture0001")
        # Internal parsing still works: redaction keeps the key out but keeps
        # the model identity available.
        self.assertEqual(sample["models"][0]["engine"], "llama.cpp")
        self.assertIn("qwen.gguf", sample["models"][0]["model"])
        self.assertEqual(sample["models"][0]["argv0"], "llama-server")

    def test_redact_argv_hides_only_secret_values(self):
        text = discovery.redact_argv(
            "/opt/llama-server --model /m/a.gguf --api-key sk-x "
            "--token=abc --port 18080")
        self.assertNotIn("sk-x", text)
        self.assertNotIn("abc", text)
        self.assertIn("--model /m/a.gguf", text)
        self.assertIn("--port 18080", text)
        self.assertIn("/opt/llama-server", text)


if __name__ == "__main__":
    FIXTURES.mkdir(parents=True, exist_ok=True)
    unittest.main(verbosity=2)
