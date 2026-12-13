#!/usr/bin/python3
"""Model picker and direct tray actions; all lifecycle decisions stay in local-model."""
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

from PyQt6.QtCore import QProcess, Qt
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QVBoxLayout,
)


def running_ids(list_output):
    """Ids `local-model list` reports as running (second word == running)."""
    ids = set()
    for line in (list_output or "").splitlines():
        words = line.split()
        if len(words) >= 2 and words[1] == "running":
            ids.add(words[0])
    return ids


def decide_autocheck(check):
    """Pure decision behind the pre-switch VRAM prompt (WI-3, 2026-12-05).

    Input is the pinned JSON of `local-model freevram check <id> --json`:
    {model, needed, free_projected, shortfall, tolerance, coverable:
    [{name, mib, guard}], covers, running_others}. A gap inside `tolerance`
    is estimate noise: cmd_switch attempts the load and restores the previous
    model if it fails. Returns (decision, explanation) with decision in
    {"proceed", "prompt-free", "prompt-choice", "block"}:
      * proceed       — fits after the switch's own unload; no dialog
      * prompt-choice — freeing the unguarded allowlisted holders covers the
                        gap and other models are running; three-button dialog
      * prompt-free   — same dialog when nothing else is running (freeing is
                        the only automatic remedy, no resident will be asked
                        about)
      * block         — cannot fit even after freeing; information dialog,
                        nothing starts
    Any malformed or missing document degrades to proceed: a failed check
    must never block switching — the controller still refuses before
    unloading anything when the load truly cannot fit.
    """
    if not isinstance(check, dict):
        return "proceed", ""
    try:
        shortfall = int(check.get("shortfall") or 0)
        tolerance = max(0, int(check.get("tolerance") or 0))
        shortfall = max(0, shortfall - tolerance)
        covers = bool(check.get("covers"))
        model = str(check.get("model") or "model")
        rows = [row for row in (check.get("coverable") or [])
                if isinstance(row, dict)]
        others = [name for name in (check.get("running_others") or [])]
    except (TypeError, ValueError, AttributeError):
        return "proceed", ""
    block = check.get("budget_block") or check.get("ram_block")
    if isinstance(block, str) and block:
        return "block", block
    if shortfall <= 0:
        return "proceed", ""
    free_rows = [row for row in rows if row.get("guard") is None]
    if not covers:
        blocked = ", ".join(
            f"{row.get('name')} ({row.get('guard')})" for row in rows
            if row.get("guard") and row.get("name")) \
            or "the busy desktop apps"
        explanation = (
            f"{model} is {shortfall} MiB short even after unloading the "
            f"running models and freeing everything freeable. The desktop "
            f"VRAM holders are busy ({blocked}); lower the model's context "
            "or close the other apps holding VRAM, then try again.")
        return "block", explanation
    names = ", ".join(f"{row.get('name')} ({row.get('mib')} MiB)"
                      for row in free_rows if row.get("name")) \
        or "the desktop VRAM holders"
    explanation = (
        f"{model} needs {shortfall} MiB more than will be free. Freeing "
        f"{names} covers it; they restart automatically after the load.")
    return ("prompt-free" if not others else "prompt-choice"), explanation


MAKE_ROOM_EXPLANATION = (
    "Make room && load reclaims cold RAM from idle local services and "
    "temporarily pauses the idle Loki CPU backend only when it is verified "
    "safe. Loki reloads after the load if headroom permits; GPU placement "
    "and the safety reserve stay unchanged.")


def make_room_offer(check):
    """True only for a genuine, reclaimable RAM deficit.

    Never offered for a pure VRAM shortfall, a manual reservation, unknown
    samples or an unverifiable budget."""
    if not isinstance(check, dict):
        return False
    try:
        ram_shortfall = int(check.get("ram_shortfall") or 0)
    except (TypeError, ValueError):
        return False
    if ram_shortfall <= 0:
        return False
    block = check.get("ram_block") or check.get("budget_block")
    if not isinstance(block, str) or not block.strip():
        return False
    text = block.casefold()
    if "system ram" not in text:
        return False
    if "gpu budget short" in text:
        return False
    for unrelated in ("cannot verify reserved memory",
                      "cannot read available system ram"):
        if unrelated in text:
            return False
    held = re.search(r"([\d,]+)\s*mib reserved for other work", text)
    if held and int(held.group(1).replace(",", "")) > 0:
        return False
    return True


def make_room_arguments(model_id, existing=()):
    """One switch with --make-room; keeps drain flags. The controller rejects
    --make-room combined with --fit/--free-vram/--queue, so those are dropped."""
    preserved = [flag for flag in (existing or ())
                 if isinstance(flag, str) and "drain" in flag]
    return ["switch", model_id, "--yes", *preserved, "--make-room"]


def ask_make_room(explanation, offer, parent=None):
    """Blocked-load dialog in the picker: Make room && load (only for a
    reclaimable RAM deficit) or Close. Returns True when the owner chose
    the relief action."""
    text = explanation
    if offer:
        text += "\n\n" + MAKE_ROOM_EXPLANATION
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle("Not enough memory")
    box.setText(text)
    make_button = (box.addButton("Make room && load",
                                 QMessageBox.ButtonRole.AcceptRole)
                   if offer else None)
    box.addButton(QMessageBox.StandardButton.Close)
    if make_button is not None:
        box.setDefaultButton(make_button)
    box.exec()
    return bool(make_button is not None
                and box.clickedButton() == make_button)


def main():
    app = QApplication(sys.argv)
    app.setDesktopFileName("local-inference-switch")
    app.setWindowIcon(QIcon(str(Path.home() / ".local/share/icons/hicolor/scalable/apps/engine-switcher.svg")))
    home = Path.home()
    runtime = f"/run/user/{os.getuid()}"
    os.environ.setdefault("XDG_RUNTIME_DIR", runtime)
    os.environ.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={runtime}/bus")
    try:
        entries = json.loads((home / ".config/local-models/models.json").read_text())["models"]
        models = {entry["id"]: entry for entry in entries}
    except (OSError, ValueError, KeyError) as exc:
        QMessageBox.critical(None, "Local Models", f"Cannot read model list: {exc}")
        return 1
    # The tray's pure helpers give every row the same engine/port/context
    # derivation the menu header uses; the dialog degrades gracefully
    # (plain labels, no suffix) if that import ever fails.
    try:
        loader = importlib.machinery.SourceFileLoader(
            "local_model_tray_helpers", str(home / ".local/bin/local-model-tray"))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        helpers = importlib.util.module_from_spec(spec)
        loader.exec_module(helpers)
    except Exception:
        helpers = None
    port_state = helpers.read_secondary_ports() if helpers else {}

    def row_suffix(entry):
        """Engine, effective port and context per row, like the tray header."""
        if helpers is None:
            return ""
        parts = []
        engine = helpers.choose_engine_label(entry)
        if isinstance(engine, str) and engine:
            parts.append(helpers.ENGINE_NAMES.get(engine, engine))
        port = helpers.effective_row_port(entry, port_state)
        if isinstance(port, int):
            parts.append(str(port))
        context = helpers.model_context(entry)
        if isinstance(context, int) and context > 0:
            parts.append(f"{context} ctx")
        return " — " + " · ".join(parts) if parts else ""

    # Fresh controller observation at dialog open: mark the resident rows.
    running = set()
    check = QProcess()
    check.start(str(home / ".local/bin/local-model"), ["list"])
    if check.waitForFinished(3000) and check.exitCode() == 0:
        running = running_ids(
            bytes(check.readAllStandardOutput()).decode(errors="replace"))
    dialog = QDialog()
    dialog.setWindowTitle("Local Models")
    # Explicit baseline 600 x 400, enlarged 10% in both dimensions.
    dialog.resize(660, 440)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel("Double-click a model to switch. Errors are shown; success stays silent."))
    listing = QListWidget()
    for entry in entries:
        label = re.sub(r"\s*\(Basalt default, Strata fallback\)", "", entry.get("label", ""))
        if entry.get("id") in running:
            label = "● " + label
        label += row_suffix(entry)
        gguf = entry.get("gguf")
        # A disabled row whose artifact is gone can never load; say so.
        if entry.get("enabled") is False and isinstance(gguf, str) and gguf \
                and not Path(gguf).exists():
            label += " (GGUF removed)"
        item = QListWidgetItem(label)
        item.setData(Qt.ItemDataRole.UserRole, entry["id"])
        item.setToolTip(entry.get("notes", ""))
        if not entry.get("enabled"):
            item.setText(item.text() + " [disabled]")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
        listing.addItem(item)
    layout.addWidget(listing)
    status = QLabel("Switching replaces loaded models. To keep them, choose "
                    "“Add a model alongside resident…” in the tray menu.")
    status.setWordWrap(True)
    layout.addWidget(status)
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    layout.addWidget(buttons)
    process = QProcess(app)
    process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
    direct = len(sys.argv) == 3 and sys.argv[1] == "--select"
    output = bytearray()

    def finished(code, exit_status):
        output.extend(bytes(process.readAllStandardOutput()))
        if code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
            QMessageBox.critical(dialog if dialog.isVisible() else None,
                                 "Model switch failed",
                                 output.decode(errors="replace")[-6000:] or process.errorString())
        app.quit()

    def run_autocheck(model_id):
        """`local-model freevram check <id> --json`, or None on any failure.

        Never blocks switching on the check: timeout, non-zero exit and
        unparseable output all mean "fall through to the old behavior".
        """
        chk = QProcess(app)
        chk.start(str(home / ".local/bin/local-model"),
                  ["freevram", "check", model_id, "--json"])
        if not chk.waitForFinished(5000):
            chk.kill()
            chk.waitForFinished(1000)
            return None
        if chk.exitCode() != 0:
            return None
        try:
            return json.loads(bytes(chk.readAllStandardOutput())
                              .decode(errors="replace").strip())
        except ValueError:
            return None

    def ask_free_and_load(explanation):
        """Recommendation-first three-button dialog (WI-3).

        Returns "free" (switch with --free-vram), "plain" (switch without it;
        the controller may refuse with its printed self-service hint) or
        "cancel" (nothing happens).
        """
        box = QMessageBox(dialog if dialog.isVisible() else None)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("VRAM check")
        box.setText(explanation)
        free_button = box.addButton("Free & load (recommended)",
                                    QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Load without freeing",
                      QMessageBox.ButtonRole.ActionRole)
        cancel_button = box.addButton("Cancel",
                                      QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(free_button)
        box.exec()
        if box.clickedButton() is cancel_button:
            return "cancel"
        if box.clickedButton() is free_button:
            return "free"
        return "plain"

    def start(model_id):
        if process.state() != QProcess.ProcessState.NotRunning:
            return
        if model_id not in models or not models[model_id].get("enabled"):
            QMessageBox.warning(dialog, "Local Models", "That model is unknown or disabled.")
            if direct:
                app.quit()
            return
        flags = []
        # Re-read observed controller state now, not when the menu was opened.
        check = QProcess()
        check.start(str(home / ".local/bin/local-model"), ["list"])
        if not check.waitForFinished(5000) or check.exitCode() != 0:
            check.kill()
            QMessageBox.critical(dialog, "Local Models", "Cannot check current model safely.")
            if direct:
                app.quit()
            return
        active = running_ids(
            bytes(check.readAllStandardOutput()).decode(errors="replace"))
        if "qwen-flash-next" in active and model_id != "qwen-flash-next":
            answer = QMessageBox.question(
                dialog if dialog.isVisible() else None, "Strata chat check",
                "Strata idle state is not verified by the switcher.\n"
                "Have all Strata chats finished or been cancelled?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                if direct:
                    app.quit()
                return
            flags.append("--allow-unknown-drain")
        # Pre-switch VRAM prompt (WI-3): decide from the same math the
        # controller's fit gate uses. A failed/absent check degrades to
        # "proceed" and today's behavior.
        check = run_autocheck(model_id)
        decision, explanation = decide_autocheck(check)
        relief = False
        if decision == "block":
            if not ask_make_room(explanation, make_room_offer(check),
                                 dialog if dialog.isVisible() else None):
                if direct:
                    app.quit()
                return
            relief = True
        if decision in ("prompt-choice", "prompt-free"):
            answer = ask_free_and_load(explanation)
            if answer == "cancel":
                if direct:
                    app.quit()
                return
            if answer == "free":
                flags.append("--free-vram")
        listing.setEnabled(False)
        buttons.setEnabled(False)
        status.setText(f"Switching to {models[model_id].get('label', model_id)}…")
        arguments = (make_room_arguments(model_id, flags) if relief
                     else ["switch", model_id, "--yes", *flags])
        process.start(str(home / ".local/bin/local-model"), arguments)

    def selected():
        item = listing.currentItem()
        if item and item.flags() & Qt.ItemFlag.ItemIsEnabled:
            start(item.data(Qt.ItemDataRole.UserRole))

    process.finished.connect(finished)
    process.readyReadStandardOutput.connect(
        lambda: output.extend(bytes(process.readAllStandardOutput())))
    process.errorOccurred.connect(
        lambda error: (QMessageBox.critical(None, "Model switch failed",
                                          process.errorString()), app.quit())
        if error == QProcess.ProcessError.FailedToStart else None)
    listing.itemDoubleClicked.connect(lambda item: selected())
    buttons.accepted.connect(selected)
    buttons.rejected.connect(dialog.reject)
    dialog.rejected.connect(
        lambda: app.quit()
        if process.state() == QProcess.ProcessState.NotRunning else dialog.hide())
    app.setQuitOnLastWindowClosed(False)
    if direct:
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, lambda: start(sys.argv[2]))
    else:
        dialog.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
