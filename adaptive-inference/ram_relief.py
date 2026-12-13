"""Explicit, bounded RAM relief inside local-model's transition lock."""
import errno
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

MIB = 1024 * 1024
MAX_MIB = 768
UNITS = ("local-embed.service", "loki-plan-b-chat.service", "loki-plan-b-tts.service")
CGROUP = Path("/sys/fs/cgroup")
PENDING = Path.home() / ".local/state/local-model/restore-loki.json"


def _stats(path):
    return {line.split()[0].rstrip(":"): int(line.split()[1])
            for line in path.read_text().splitlines() if len(line.split()) >= 2}


def _idle(unit):
    """Only our named, sleeping CPU servers with no connected TCP sockets."""
    if unit not in UNITS:
        return None
    result = subprocess.run(["systemctl", "--user", "show", unit, "-p", "ControlGroup",
                             "-p", "MainPID", "-p", "ActiveState"],
                            capture_output=True, text=True, timeout=2, check=True)
    props = dict(line.split("=", 1) for line in result.stdout.splitlines())
    group = CGROUP / props["ControlGroup"].lstrip("/")
    pid = int(props["MainPID"])
    if (props["ActiveState"] != "active" or pid <= 1 or group.name != unit
            or not group.is_relative_to(CGROUP / "user.slice" / f"user-{os.getuid()}.slice")
            or (group / "cgroup.procs").read_text().split() != [str(pid)]):
        return None
    proc = Path("/proc") / str(pid)
    if (proc / "comm").read_text().strip() != "llama-server":
        return None
    sockets = {os.readlink(fd) for fd in (proc / "fd").iterdir()}
    listener = False
    for table in ("tcp", "tcp6"):
        for line in (proc / "net" / table).read_text().splitlines()[1:]:
            fields = line.split()
            if f"socket:[{fields[9]}]" in sockets:
                if fields[3] != "0A":
                    return None
                listener = True
    if not listener:
        return None
    return group, pid, _stats(group / "cpu.stat")["usage_usec"]


def cold_budget(unit):
    """Cap a single pass; do not use swap when the host is under pressure."""
    before = _idle(unit)
    if not before:
        return None, 0
    time.sleep(.35)
    after = _idle(unit)
    if not after or before[:2] != after[:2] or not 0 <= after[2] - before[2] < 5000:
        return None, 0
    group = after[0]
    mem = _stats(group / "memory.stat")
    cold = min(mem["inactive_anon"], mem["anon"]) // MIB
    swapped = int((group / "memory.swap.current").read_text()) // MIB
    spare = _stats(Path("/proc/meminfo"))["SwapFree"] // 1024 - 4096
    pressure = Path("/proc/pressure/memory").read_text().splitlines()
    if any(float(line.split()[1].split("=")[1]) > 0.1 for line in pressure):
        return None, 0
    return group, max(0, min(cold * 3 // 4, spare, MAX_MIB - swapped))


def reclaim(gap, available, units=UNITS):
    """Request cold anonymous page-out, never stop or reconfigure a server."""
    remaining = MAX_MIB
    for unit in units:
        missing = gap()
        if missing <= 0 or remaining < 32:
            break
        try:
            group, budget = cold_budget(unit)
            amount = min(budget, remaining, missing + 96)
            if amount < 32:
                continue
            before = available()
            if not before or gap() <= 0:
                break
            remaining -= amount
            try:
                (group / "memory.reclaim").write_text(f"{amount * MIB} swappiness=max")
            except OSError as exc:
                if exc.errno != errno.EAGAIN:
                    raise
            time.sleep(.3)
            after = available()
            if not after:
                break
            print(f"{unit}: available system RAM changed by {after-before:+,} MiB. "
                  "Cold pages return on demand.", flush=True)
        except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError):
            print(f"{unit}: cold memory unavailable; skipped.", flush=True)


def _save(data):
    PENDING.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=PENDING.parent, delete=False) as out:
        json.dump(data, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, PENDING)


def recover(ctl):
    """Called under the controller mutation lock. Back off rather than thrash."""
    if not PENDING.exists():
        return
    try:
        data = json.loads(PENDING.read_text())
        if data["tries"] >= 3 or time.time() < data["next"]:
            return
        import loki_relief
        rows, error = ctl.read_reservations()
        if error:
            return
        _, reserved = ctl.reserved_totals(ctl.active_reservations(rows))
        need = max(11264, int(data["token"]["restart_mib"])) + reserved + ctl.RAM_RESERVE_MIB
        if (ctl.ram_available_mib() or 0) < need:
            print("Loki restoration pending: waiting for safe RAM headroom.")
            return
        data["tries"] += 1
        data["next"] = time.time() + 60 * data["tries"]
        _save(data)
        if loki_relief.restore(data["token"]):
            PENDING.unlink()
            print("Loki CPU backend restored and verified.")
        else:
            print("Loki restart not verified; check loki-web.service.")
    except (ImportError, OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        print("Loki restoration unverified; check loki-web.service.")


def make_room(ctl, registry, target, switch, dry_run=False):
    model = registry[target]
    if not model.get("enabled") or ctl.unit_active(model["unit"]):
        return switch()
    if any(ctl.unit_active_state(row["unit"]) not in {"active", "inactive", "failed"}
           for row in registry.values()):
        print("Model state is changing. No memory was reclaimed.")
        return 1
    others = ctl.other_running(registry, target)
    ram = ctl.observed_reclaimable_ram_mib(registry, others) if others else 0
    gpu = ctl.observed_reclaimable_mib(registry, others) if others else 0
    rows, error = ctl.read_reservations()
    free = ctl.vram_free_mib()
    if error or None in (free, ram, gpu):
        print("Memory or reservations could not be verified; no changes made.")
        return 1
    held_gpu, held_ram = ctl.reserved_totals(ctl.active_reservations(rows))
    tolerance = 0 if held_gpu else ctl.SWITCH_TOLERANCE_MIB
    if model["vram_mib"] + ctl.VRAM_RESERVE_MIB + held_gpu > free + gpu + tolerance:
        print("VRAM is also short. RAM relief alone cannot fit this GPU placement.")
        return 1
    # Measurements drift by tens of MiB between the relief check and the
    # controller's own preflight. Reclaim a cushion so the two cannot
    # disagree on a borderline fit; cold pages cost nothing when unused.
    required = model["ram_mib"] + ctl.RAM_RESERVE_MIB + held_ram - ram + 256

    def gap():
        value = ctl.ram_available_mib()
        if not value:
            raise ValueError("RAM unavailable")
        return max(0, required - value)

    try:
        missing = gap()
        if dry_run:
            print(f"RAM gap: {missing:,} MiB. Cold-page budget: up to {MAX_MIB} MiB; "
                  "idle Loki handoff only if still needed. No changes.")
            return 0
        if not missing:
            return switch()
        print(f"Making room for {target}: {missing:,} MiB short. Keeping GPU placement.", flush=True)
        if missing <= MAX_MIB:
            reclaim(gap, ctl.ram_available_mib)
        missing = gap()
        if missing and not PENDING.exists():
            try:
                import loki_relief
            except ImportError:
                loki_relief = None
            plan = loki_relief.preview() if loki_relief else {}
            if plan.get("eligible") and plan["reclaim_mib"] >= missing:
                token = loki_relief.pause()
                if token:
                    try:
                        _save({"token": token, "tries": 0, "next": 0})
                    except (OSError, TypeError, ValueError):
                        loki_relief.restore(token)
                        raise
                    print("Paused idle Loki CPU backend for this load.", flush=True)
            else:
                print(plan.get("reason") or "Idle Loki cannot cover the remaining gap.")
        for _ in range(6):
            if gap() == 0:
                time.sleep(.25)
                if gap() == 0:
                    break
            time.sleep(.25)
        else:
            print(f"Still short by {gap():,} MiB. Safety reserve retained; no model switched.")
            return 1
    except (OSError, ImportError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Could not verify safe RAM relief ({type(exc).__name__}); no model switched.")
        return 1
    return switch()
