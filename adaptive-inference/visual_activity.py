"""Read-only, bounded adapter for the installed visual controller."""
import json
from pathlib import Path
import subprocess
import urllib.request


def snapshot():
    try:
        data = subprocess.run([str(Path.home() / ".local/bin/visual-ai-control"),
                               "--json", "status"], capture_output=True,
                              text=True, timeout=4, check=True)
        engines = json.loads(data.stdout)["engines"]
        rows = {}
        for key, label in (("comfy", "ComfyUI"), ("maestro", "Maestro")):
            info = engines[key]
            if info["lifecycle"] == "down" and not info["running"] and not info["unknown"]:
                continue
            if info["busy"] or any(s["active"] for s in info["sessions"]):
                state = "busy"
            elif not info["ready"] or (info["unknown"] and key != "maestro"):
                state = "unverified"
            else:
                # Maestro intentionally marks shutdown safety unknown even
                # when the jobs API is ready. Never treat this as stop consent.
                state = "no active jobs"
            rows[key] = dict(label=label, state=state, pids=info["pids"], url=info["url"])
        return rows
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError):
        return None


def gate_holder():
    try:
        import gpu_gate
        return gpu_gate.holder()
    except Exception:
        return None


def allocation_block():
    held = gate_holder()
    if held and held.get("purpose", "").startswith("render:"):
        return f'GPU busy with {held["purpose"]}'
    rows = snapshot()
    if rows is None:
        return "Visual engine activity unavailable; retry before changing GPU workloads."
    for row in rows.values():
        if row["state"] != "no active jobs":
            return f'{row["label"]} {row["state"]}: wait for the visual job or check its queue.'
    return None


def descriptions(gpu):
    rows = snapshot()
    if rows is None:
        return ["Visual status unavailable"]
    result = []
    for key, row in rows.items():
        parts = [row["label"], row["state"]]
        held = sum(gpu.get(pid) or 0 for pid in row["pids"])
        if held:
            parts.append(f"{held:,} MiB")
        if key == "comfy" and row["state"] == "busy":
            try:
                with urllib.request.urlopen(row["url"].rstrip("/") + "/queue", timeout=.6) as response:
                    queue = json.load(response)
                graph = queue["queue_running"][0][2]
                for node in graph.values():
                    inputs = node.get("inputs", {})
                    name = inputs.get("unet_name") or inputs.get("ckpt_name")
                    if isinstance(name, str):
                        parts.append(Path(name).stem[:32])
                        break
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
                pass
        result.append(" · ".join(parts))
    return result
