#!/usr/bin/python3
"""Model picker and direct tray actions; all lifecycle decisions stay in local-model."""
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from datetime import datetime

from PyQt6.QtCore import QLockFile, QProcess, Qt, QTimer
from PyQt6.QtGui import QColor, QIcon
from PyQt6.QtWidgets import (
    QApplication, QDialog, QLabel, QLineEdit, QComboBox, QPushButton,
    QTableWidget, QTableWidgetItem, QHBoxLayout, QHeaderView, QAbstractItemView,
    QMessageBox, QVBoxLayout, QMenu, QProgressBar,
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
        shortfall = max(0, int(check.get("shortfall") or 0))
        tolerance = max(0, int(check.get("tolerance") or 0))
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
    if shortfall <= tolerance:
        # Estimate noise: never park desktop apps for a gap the switch
        # tolerance already accepts; cmd_switch tries the load and rolls back.
        return "proceed", ""
    free_rows = [row for row in rows if row.get("guard") is None]
    freeable = sum(int(row.get("mib") or 0) for row in free_rows)
    unmeasured = any(
        int(row.get("mib") or 0) <= 0 and row.get("measured") is not True
        for row in free_rows)
    if freeable < shortfall and not unmeasured:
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
    names = ", ".join(
        f"{row.get('name')} ({row.get('mib')} MiB)"
        if int(row.get("mib") or 0) > 0 else str(row.get("name"))
        for row in free_rows if row.get("name")) \
        or "the desktop VRAM holders"
    explanation = (
        f"{model} needs {shortfall} MiB more than will be free. Freeing "
        f"{names} covers it; they close now and reopen automatically after the load.")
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


class Metric(QTableWidgetItem):
    def __init__(self, value, *, estimate=False, tokens=False):
        self.value = value if isinstance(value, (float, int)) and value > 0 else None
        text = "—"
        if self.value is not None:
            text = f"{value:,}" if tokens else f"{value:,.1f}"
            if estimate:
                text = "≈ " + text
        super().__init__(text)
        self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other):
        return (self.value or -1) < (other.value or -1)


class Count(QTableWidgetItem):
    """Integer cell (parallel slots) that sorts numerically, — when unknown."""
    def __init__(self, value):
        self.value = value if isinstance(value, int) and value > 0 else None
        super().__init__("—" if self.value is None else str(self.value))
        self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other):
        return (self.value or -1) < (other.value or -1)


def declared_slots(entry):
    """Parallel requests a model serves by configuration, None when silent.

    Priority: explicit registry `slots`, the llama-server `--parallel N`
    argument, then the llama.cpp default of 1. Other engines declare nothing;
    the live /slots count (capacity snapshot) fills the cell while running.
    """
    slots = entry.get("slots")
    if isinstance(slots, int) and slots > 0:
        return slots
    args = entry.get("args") or []
    for i, arg in enumerate(args):
        if arg == "--parallel" and i + 1 < len(args):
            try:
                return max(1, int(args[i + 1]))
            except ValueError:
                return None
    if entry.get("engine") == "llama.cpp":
        return 1
    return None


def parse_timestamp(value):
    """Seconds since epoch for a stored ISO string or numeric timestamp."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return None
    return None


def last_used_from_log(path):
    """Backfill last-used times from successful engine switcher actions."""
    used = {}
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return used
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("ok") is not True:
            continue
        stamp = event.get("time")
        when = parse_timestamp(stamp)
        if when is None:
            continue
        action = event.get("action")
        ids = []
        if action in {"start", "switch", "add", "team_load", "replace", "run-alone"}:
            mid = event.get("model")
            if isinstance(mid, str) and mid:
                ids = [mid]
        elif action == "team_up" and isinstance(event.get("members"), list):
            ids = [m for m in event["members"] if isinstance(m, str) and m]
        for mid in ids:
            old = parse_timestamp(used.get(mid))
            if old is None or when > old:
                used[mid] = stamp if isinstance(stamp, str) else when
    return used


def load_last_used(state_dir):
    """Per-model last-used timestamps, falling back to the action log."""
    state_dir = Path(state_dir)
    path = state_dir / "last-used.json"
    used = {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        for mid, stamp in data.items():
            if isinstance(mid, str) and parse_timestamp(stamp) is not None:
                used[mid] = stamp
    else:
        used = last_used_from_log(state_dir / "switch.log")
    try:
        active = json.loads((state_dir / "active.json").read_text())
    except (OSError, ValueError):
        active = None
    if isinstance(active, dict):
        mid, stamp = active.get("id"), active.get("ts")
        when = parse_timestamp(stamp)
        if isinstance(mid, str) and mid and when is not None:
            old = parse_timestamp(used.get(mid))
            if old is None or when > old:
                used[mid] = stamp
    return used


def order_entries_by_last_used(entries, last_used):
    """Most recently used first; never-used models follow alphabetically."""
    used = last_used if isinstance(last_used, dict) else {}

    def key(entry):
        mid = entry.get("id") if isinstance(entry, dict) else None
        when = parse_timestamp(used.get(mid)) if mid else None
        label = (entry.get("label") or mid or "") if isinstance(entry, dict) else ""
        return (when is None, -(when or 0.0), label.casefold(), str(mid or ""))

    return sorted(entries, key=key)


def format_last_used(value):
    when = parse_timestamp(value)
    if when is None:
        return "Never"
    try:
        return datetime.fromtimestamp(when).strftime("%Y-%m-%d %H:%M")
    except (OverflowError, OSError, ValueError):
        return "Unknown"


def context_preset_items(choices, model_id):
    """(label, tokens) rows for the next-load context dropdown.

    The first entry is the row default (no --context flag needed) and is
    labelled as such; an empty/missing option list still gives one disabled
    placeholder so the control is understandable."""
    sizes = choices.get(model_id, []) if isinstance(choices, dict) and model_id else []
    items = []
    for index, size in enumerate(sizes):
        if not isinstance(size, int) or size <= 0:
            continue
        text = f"{size // 1024}K" if size % 1024 == 0 else f"{size:,}"
        items.append((text + (" · default" if not index else ""), size))
    return items or [("Engine default", None)]


def ensure_tray(home, runtime):
    """Restore the tray icon when the desktop picker is launched without it."""
    home = Path(home)
    tray = home / ".local/bin/local-model-tray"
    if not tray.is_file():
        return False
    lock = QLockFile(str(Path(runtime) / "local-model-tray.lock"))
    if not lock.tryLock(0):
        return False
    lock.unlock()
    return QProcess.startDetached(str(tray), [])


def memory_cell(entry, key, current=None):
    mib = current if current is not None else entry.get(key)
    cell = Metric(mib / 1024 if isinstance(mib, (int, float)) else None,
                  estimate=current is None)
    cell.setToolTip("Live service memory, including file cache" if current is not None
                    else "Registry estimate, not live usage" if cell.value else "Not measured")
    return cell


def main():
    import local_model_context as context
    app = QApplication(sys.argv)
    app.setDesktopFileName("local-inference-switch")
    app.setWindowIcon(QIcon(str(Path.home() / ".local/share/icons/hicolor/scalable/apps/engine-switcher.svg")))
    home = Path.home()
    direct = len(sys.argv) == 3 and sys.argv[1] == "--select"
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    os.environ.setdefault("XDG_RUNTIME_DIR", runtime)
    os.environ.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={runtime}/bus")
    try:
        entries = json.loads((home / ".config/local-models/models.json").read_text())["models"]
        models = {entry["id"]: entry for entry in entries}
    except (OSError, ValueError, KeyError) as exc:
        QMessageBox.critical(None, "Local Models", f"Cannot read model list: {exc}")
        return 1
    last_used = load_last_used(home / ".local/state/local-model")
    if not direct:
        try:
            ensure_tray(home, runtime)
        except Exception:
            pass
    # Resolve the selected engine profile exactly as the tray does.
    try:
        loader = importlib.machinery.SourceFileLoader(
            "local_model_tray_helpers", str(home / ".local/bin/local-model-tray"))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        helpers = importlib.util.module_from_spec(spec)
        loader.exec_module(helpers)
    except Exception:
        helpers = None
    # Passive speed watcher: observed-under-load tok/s from the tray probe's
    # sidecar. Absent module degrades to the registry benchmark everywhere.
    try:
        loader = importlib.machinery.SourceFileLoader(
            "local_model_speeds", str(home / ".local/bin/local_model_speeds.py"))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        speeds = importlib.util.module_from_spec(spec)
        loader.exec_module(speeds)
    except Exception:
        speeds = None
    app.setStyleSheet(getattr(helpers, "MIDNIGHT", ""))
    dialog = QDialog()
    dialog.setWindowTitle("Engine Switcher · Models")
    dialog.resize(1200, 760)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(26, 22, 26, 22)
    layout.setSpacing(18)
    nav = QHBoxLayout()
    layout.addLayout(nav)
    icon = QLabel()
    icon.setPixmap(app.windowIcon().pixmap(38, 38))
    nav.addWidget(icon)
    brand = QLabel("Engine Switcher   /   Models")
    brand.setObjectName("brand")
    nav.addWidget(brand)
    nav.addStretch()
    close_comfy = QPushButton("Close ComfyUI…")
    close_comfy.setToolTip("Release the server's remaining memory before changing CPU/GPU mode")
    nav.addWidget(close_comfy)
    teams = QPushButton("Teams…")
    teams.clicked.connect(lambda: QProcess.startDetached(
        "/usr/bin/python3", [str(home / ".local/bin/local-model-teams")]))
    nav.addWidget(teams)
    queue = QPushButton("Queue")
    tickets = QMenu(queue)
    queue.setMenu(tickets)
    nav.addWidget(queue)
    controls = QHBoxLayout()
    controls.setSpacing(24)
    layout.addLayout(controls)
    meters = {}
    for key, title in (("ram", "RAM"), ("gpu", "VRAM")):
        column = QVBoxLayout()
        label = QLabel(title + " available   —")
        bar = QProgressBar()
        bar.setObjectName(key)
        bar.setAccessibleName(title + " available")
        bar.setTextVisible(False)
        bar.setValue(0)
        column.addWidget(label)
        column.addWidget(bar)
        controls.addLayout(column, 1)
        meters[key] = (title, label, bar)
    search = QLineEdit()
    search.setPlaceholderText("Search models…")
    search.setAccessibleName("Search models")
    search.setClearButtonEnabled(True)
    controls.addWidget(search, 1)
    engines = QComboBox()
    engines.setAccessibleName("Filter by engine")
    engines.addItem("All engines")
    controls.addWidget(engines)
    listing = QTableWidget(0, 8)
    listing.setAccessibleName("Models")
    listing.setHorizontalHeaderLabels(["Model", "Engine", "Context", "tok/s", "RAM GiB", "VRAM GiB", "Slots", "State"])
    listing.horizontalHeaderItem(2).setToolTip("Default context in tokens. Select a row to change the next load.")
    listing.horizontalHeaderItem(6).setToolTip("Parallel requests (agents) the model serves. Live count while running, configured value otherwise")
    listing.verticalHeader().hide()
    listing.verticalHeader().setDefaultSectionSize(54)
    listing.setShowGrid(False)
    listing.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    listing.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    listing.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    header = listing.horizontalHeader()
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    for n, width in enumerate([148, 129, 106, 122, 130, 92, 126], 1):
        listing.setColumnWidth(n, width)
    layout.addWidget(listing, 1)
    planner = QHBoxLayout()
    planner.addWidget(QLabel("Next load · context"))
    presets = QComboBox()
    presets.setAccessibleName("Next load context")
    presets.setToolTip("One switch only. Smaller contexts can reduce cache use. The original memory budget stays in force.")
    planner.addWidget(presets)
    forecast = QLabel()
    forecast.setWordWrap(True)
    forecast.setTextFormat(Qt.TextFormat.PlainText)
    planner.addWidget(forecast, 1)
    layout.addLayout(planner)
    planned_id = None
    available_ram = None
    choices = {}
    table_updating = False
    hint = QLabel("Slots = parallel agents    ·    Context in tokens    ·    Speed: rolling decode or ≈ benchmark    ·    Max: best completed reply (64+ tokens)    ·    — Unknown")
    hint.setObjectName("hint")
    layout.addWidget(hint)
    footer = QHBoxLayout()
    layout.addLayout(footer)
    status = QLabel()
    status.setTextFormat(Qt.TextFormat.PlainText)
    status.setWordWrap(True)
    footer.addWidget(status, 1)
    details = QPushButton("Details")
    unload = QPushButton("Unload all…")
    unload.setToolTip("Stop registered models, including external instances, and release idle visual model memory")
    footer.addWidget(unload)
    buttons = QPushButton("Switch model")
    buttons.setObjectName("primary")
    footer.addWidget(details)
    footer.addWidget(buttons)
    for button in dialog.findChildren(QPushButton):
        button.setAutoDefault(False)
    running = set()
    favorites = helpers.load_favorites() if helpers else []
    for entry in order_entries_by_last_used(entries, last_used):
        row = listing.rowCount()
        listing.insertRow(row)
        mid = entry["id"]
        try:
            choices[mid] = context.options(entry)
        except (OSError, KeyError, TypeError, ValueError, IndexError):
            choices[mid] = []
        label = re.sub(r"\s*\(Basalt default, Strata fallback\)", "", entry.get("label") or mid)
        name = QTableWidgetItem(("★  " if mid in favorites else "") + label)
        font = name.font()
        font.setBold(True)
        name.setFont(font)
        name.setData(Qt.ItemDataRole.UserRole, mid)
        name.setToolTip(label + "\n" + mid + "\nLast used: " +
                        format_last_used(last_used.get(mid)))
        engine = helpers.choose_engine_label(entry) if helpers else entry.get("engine")
        engine = (helpers.ENGINE_NAMES.get(engine, engine) if helpers else engine) or "—"
        if engines.findText(engine) < 0:
            engines.addItem(engine)
        ctx = choices[mid][0] if choices[mid] else (helpers.model_context(entry) if helpers else None) or entry.get("context")
        if speeds:
            tok_s, tok_estimate, tok_tip = speeds.display(entry, {}, False)
        else:
            tok_s, tok_estimate, tok_tip = entry.get("measured_tok_s"), True, None
        slots_cell = Count(declared_slots(entry))
        slots_cell.setToolTip(
            "Configured parallel requests" if slots_cell.value
            else "Engine declares no slots; start the model to read the live count")
        cells = [name, QTableWidgetItem(engine), Metric(ctx, tokens=True),
                 Metric(tok_s, estimate=tok_estimate),
                 memory_cell(entry, "ram_mib"), memory_cell(entry, "vram_mib"),
                 slots_cell,
                 QTableWidgetItem("Checking…" if entry.get("enabled") else "Disabled")]
        for col, cell in enumerate(cells):
            listing.setItem(row, col, cell)
        if tok_tip:
            listing.item(row, 3).setToolTip(tok_tip)
    listing.horizontalHeaderItem(0).setToolTip(
        "Most recently used models first; click a header to sort")
    header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
    listing.setSortingEnabled(True)

    def row_id(row):
        return listing.item(row, 0).data(Qt.ItemDataRole.UserRole)

    def current():
        row = listing.currentRow()
        return row_id(row) if row >= 0 and not listing.isRowHidden(row) else None

    def update_preview():
        if not planned_id:
            forecast.setText("Select a model to compare context sizes and memory.")
        elif planned_id in running:
            if presets.currentIndex() > 0:
                forecast.setText(f"Running · unload, then Switch to reload at {presets.currentText()}.")
            else:
                forecast.setText("Running · context applies on the next load after unload.")
        else:
            try:
                forecast.setText(context.preview(models[planned_id], presets.currentData(), available_ram))
            except (OSError, KeyError, TypeError, ValueError, AttributeError):
                forecast.setText("Context preview unavailable")

    presets.currentIndexChanged.connect(update_preview)

    def selection():
        nonlocal planned_id
        if table_updating:
            return
        mid = current()
        if mid != planned_id:
            planned_id = mid
            presets.blockSignals(True)
            presets.clear()
            for text, size in context_preset_items(choices, mid):
                presets.addItem(text, size)
            presets.blockSignals(False)
        # Context is chosen for the next load; allow choosing while running
        # so the owner can pick a size, unload, then Switch at that size.
        presets.setEnabled(bool(mid and models[mid].get("enabled")
                                and presets.count() > 1 and listing.isEnabled()))
        details.setEnabled(bool(mid))
        buttons.setEnabled(bool(mid and models[mid].get("enabled") and
                                process.state() == QProcess.ProcessState.NotRunning))
        buttons.setText("Unload" if mid in running else "Switch model")
        status.setText("Select a model" if not mid else
                       "Disabled · check model files in Details" if not models[mid].get("enabled") else
                       "Running · unload this model only" if mid in running else
                       "Switching replaces the currently loaded models." if running else
                       "Switching replaces any loaded models.")
        update_preview()

    def begin_table_update():
        nonlocal table_updating
        if table_updating:
            return None
        selected = current()
        col = header.sortIndicatorSection()
        order = header.sortIndicatorOrder()
        sorting = listing.isSortingEnabled()
        table_updating = True
        if sorting:
            listing.setSortingEnabled(False)
        return selected, col, order, sorting

    def restore_selection(selected):
        if not selected:
            return
        for row in range(listing.rowCount()):
            if row_id(row) == selected:
                listing.setCurrentCell(row, max(0, listing.currentColumn()))
                return

    def end_table_update(token):
        nonlocal table_updating
        if token is None:
            return
        selected, col, order, sorting = token
        try:
            if sorting:
                listing.setSortingEnabled(True)
                if col >= 0:
                    listing.sortItems(col, order)
            restore_selection(selected)
        finally:
            table_updating = False
            selection()

    def filter_rows():
        query = search.text().casefold().strip()
        for row in range(listing.rowCount()):
            engine = listing.item(row, 1).text()
            text = f"{row_id(row)} {listing.item(row, 0).text()} {engine}"
            listing.setRowHidden(row, query not in text.casefold() or
                                 bool(engines.currentIndex() and engines.currentText() != engine))
        if not current():
            listing.setCurrentCell(-1, -1)
        selection()

    def show_details():
        mid = current()
        if mid:
            entry = models[mid]
            box = QMessageBox(dialog)
            box.setWindowTitle("Model details")
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setText(mid + "\n\n" + str(entry.get("notes") or "") +
                        "\n" + str(entry.get("gguf") or ""))
            box.exec()

    def refresh_queue():
        tickets.clear()
        pending = helpers.read_queue()[1] if helpers else []
        queue.setText(f"Queue  {len(pending)}")
        for ticket in pending:
            action = tickets.addAction(f"{ticket.get('model')} · {ticket.get('status')}")
            action.setEnabled(False)
        if not pending:
            tickets.addAction("No pending loads").setEnabled(False)

    capacity = QProcess(dialog)
    usage = QProcess(dialog)
    controller = str(home / ".local/bin/local-model")

    def refresh():
        if any(p.state() != QProcess.ProcessState.NotRunning for p in (capacity, usage, process)):
            return
        capacity.start(controller, ["capacity", "--json"])

    def show_memory():
        output = bytes(usage.readAllStandardOutput()).decode(errors="replace") if usage.isOpen() else ""
        observed = {}
        for block in output.split("\n\n"):
            fields = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
            value = fields.get("MemoryCurrent", "")
            if value.isdigit() and 0 < int(value) < 2**63:
                observed[fields.get("Id")] = int(value) / 2**20
        token = begin_table_update()
        try:
            for row in range(listing.rowCount()):
                entry = models[row_id(row)]
                current_mib = observed.get(entry.get("unit")) if entry["id"] in running else None
                listing.setItem(row, 4, memory_cell(entry, "ram_mib", current_mib))
        finally:
            end_table_update(token)

    def show_capacity():
        nonlocal available_ram
        try:
            snap = json.loads(bytes(capacity.readAllStandardOutput()))
        except ValueError:
            snap = {}
        free_ram = snap.get("effective_available_mib")
        reserve = (snap.get("reserve") or {}).get("ram_mib")
        available_ram = free_ram - reserve if free_ram is not None and reserve is not None else None
        for key, (title, label, bar) in meters.items():
            info = snap.get(key) or {}
            free = info.get("available_mib" if key == "ram" else "free_mib")
            total = info.get("total_mib")
            if total and free is not None:
                label.setText(f"{title} available   {free/1024:.1f} / {total/1024:.1f} GiB")
                bar.setValue(round(free * 100 / total))
            else:
                label.setText(title + " unavailable")
                bar.setValue(0)
        running.clear()
        running.update(r["id"] for r in snap.get("residents", []) if r.get("id") in models)
        # Live /slots counts for residents: the engine's own answer on how
        # many requests it serves at once (llama.cpp, Strata). Absent or
        # unsupported leaves the configured cell untouched.
        live_slots = {r["id"]: r.get("live_slots")
                      for r in snap.get("residents", []) if r.get("id") in models}
        units = []
        # Observed-under-load tok/s from the watcher's sidecar (read fresh
        # each refresh; a missing file or module keeps the benchmark cell).
        doc = speeds.load() if speeds else {"models": {}}
        peaks = speeds.load(speeds.peak_path())["models"] if speeds and hasattr(speeds, "peak_path") else {}
        token = begin_table_update()
        try:
            for row in range(listing.rowCount()):
                mid = row_id(row)
                entry = models[mid]
                state = "Idle" if "residents" in snap else "Unknown"
                if mid in running:
                    state = "Running"
                    if entry.get("unit"):
                        units.append(entry["unit"])
                elif not entry.get("enabled"):
                    state = "Disabled"
                live = live_slots.get(mid) if mid in running else None
                live = live if isinstance(live, int) and live > 0 else None
                slots_cell = Count(live if live is not None else declared_slots(entry))
                slots_cell.setToolTip(
                    f"Live: the engine serves {live} parallel request(s)" if live is not None
                    else "Configured parallel requests" if slots_cell.value
                    else "Engine declares no slots; start the model to read the live count")
                listing.setItem(row, 6, slots_cell)
                cell = listing.item(row, 7)
                cell.setText(state)
                cell.setForeground(QColor("#8dffe1" if state == "Running" else "#b0bfdc"))
                if speeds:
                    tok_s, tok_estimate, tok_tip = speeds.display(entry, doc, mid in running)
                    tok_cell = Metric(tok_s, estimate=tok_estimate)
                    peak = peaks.get(mid)
                    if isinstance(peak, dict) and isinstance(peak.get("tps"), (float, int)):
                        tok_cell.setText(f'{tok_cell.text()}\nMax {peak["tps"]:.1f}')
                        tok_tip += (f'\nPeak decode: {peak["tps"]:.1f} tok/s · '
                                    f'{peak.get("tokens")} tokens · {peak.get("engine")}')
                    tok_cell.setToolTip(tok_tip)
                    listing.setItem(row, 3, tok_cell)
        finally:
            end_table_update(token)
        if units:
            usage.start("systemctl", ["--user", "show", "-p", "Id,MemoryCurrent", "--", *units])
        else:
            show_memory()

    usage.finished.connect(show_memory)
    capacity.finished.connect(show_capacity)
    timer = QTimer(dialog)
    timer.timeout.connect(refresh)
    details.clicked.connect(show_details)
    tickets.aboutToShow.connect(refresh_queue)
    search.textChanged.connect(filter_rows)
    engines.currentIndexChanged.connect(filter_rows)
    listing.currentCellChanged.connect(selection)
    process = QProcess(app)
    process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
    output = bytearray()

    def finished(code, exit_status):
        output.extend(bytes(process.readAllStandardOutput()))
        if process.arguments()[:2] == ["stop", "comfy"] and process.program().endswith("visual-ai-control"):
            result = output.decode(errors="replace")
            output.clear()
            try:
                data = json.loads(result)
                if code or not data.get("ok"):
                    raise ValueError(data.get("error", result))
                if "--prepare" in process.arguments():
                    view = data["engines"]["comfy"]
                    if not view["ready"] or view["unknown"] or view["busy"] or view["jobs"] or view["leases"]:
                        raise ValueError("ComfyUI has jobs, sessions or uncertain status. Left running.")
                    if QMessageBox.question(dialog,"Close ComfyUI",
                            "Close this idle ComfyUI server and release its memory? "
                            "This forces it to quit. Any work started during confirmation could be lost.",
                            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
                        process.start(process.program(), ["stop","comfy","--confirm",data["token"],"--json"])
                        return
                else:
                    QMessageBox.information(dialog,"ComfyUI","Server closed. The next render can start in a different mode.")
            except (KeyError,ValueError,TypeError) as exc:
                QMessageBox.warning(dialog,"ComfyUI not closed",str(exc))
            listing.setEnabled(True)
            selection()
            refresh()
            if not dialog.isVisible():
                app.quit()
            return
        if process.arguments()[:1] == ["stop-all"]:
            ok = code == 0 and exit_status == QProcess.ExitStatus.NormalExit
            notify = QMessageBox.information if ok else QMessageBox.warning
            notify(dialog, "Unload complete" if ok else "Some memory could not be released",
                   output.decode(errors="replace")[-4000:] or process.errorString())
            output.clear()
            listing.setEnabled(True)
            selection()
            refresh()
            if not dialog.isVisible():
                app.quit()
            return
        if process.arguments()[:1] == ["stop"] and dialog.isVisible():
            # Keep the window open after unloading the selected resident so
            # the owner can pick a next-load context and press Switch again
            # without losing the dropdown choice.
            if code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
                QMessageBox.critical(dialog, "Unload failed",
                                     output.decode(errors="replace")[-6000:]
                                     or process.errorString())
            output.clear()
            listing.setEnabled(True)
            selection()
            refresh()
            return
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

    def start(model_id):
        if process.state() != QProcess.ProcessState.NotRunning:
            return
        if model_id not in models or not models[model_id].get("enabled"):
            QMessageBox.warning(dialog, "Local Models", "That model is unknown or disabled.")
            if direct:
                app.quit()
            return
        flags = []
        chosen = presets.currentData() if not direct and planned_id == model_id and presets.currentIndex() > 0 else None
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
            # Owner decision 2026-12-14: one click makes room automatically;
            # approved apps close now and reopen after the model is up.
            flags.append("--free-vram")
        listing.setEnabled(False)
        buttons.setEnabled(False)
        status.setText(f"Switching to {models[model_id].get('label', model_id)}…")
        arguments = (make_room_arguments(model_id, flags) if relief
                     else ["switch", model_id, "--yes", *flags])
        if chosen:
            arguments.append(f"--context={chosen}")
        presets.setEnabled(False)
        process.start(str(home / ".local/bin/local-model"), arguments)

    def selected():
        mid = current()
        if not mid or not buttons.isEnabled():
            return
        if mid in running:
            if QMessageBox.question(dialog, "Unload model", f"Unload {mid}?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
                listing.setEnabled(False)
                buttons.setEnabled(False)
                status.setText("Unloading…")
                process.start(controller, ["stop", mid, "--yes"])
        else:
            start(mid)

    def unload_all():
        if process.state() != QProcess.ProcessState.NotRunning:
            return
        if QMessageBox.question(dialog, "Unload all models",
                "Stop registered local models, including verified external servers, "
                "and release idle ComfyUI and Maestro weights? Finish other chats first. "
                "Visual servers stay open. Busy visual jobs and unrelated apps are left alone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        listing.setEnabled(False)
        buttons.setEnabled(False)
        status.setText("Releasing model memory…")
        process.start(controller, ["stop-all", "--yes"])

    unload.clicked.connect(unload_all)
    def close_visual():
        if process.state() == QProcess.ProcessState.NotRunning:
            listing.setEnabled(False)
            buttons.setEnabled(False)
            status.setText("Checking ComfyUI jobs…")
            process.start(str(home / ".local/bin/visual-ai-control"), ["stop","comfy","--prepare","--json"])
    close_comfy.clicked.connect(close_visual)
    process.stateChanged.connect(lambda state: close_comfy.setEnabled(state == QProcess.ProcessState.NotRunning))
    process.stateChanged.connect(lambda state: unload.setEnabled(state == QProcess.ProcessState.NotRunning))
    process.finished.connect(finished)
    process.readyReadStandardOutput.connect(
        lambda: output.extend(bytes(process.readAllStandardOutput())))
    process.errorOccurred.connect(
        lambda error: (QMessageBox.critical(None, "Model switch failed",
                                          process.errorString()), app.quit())
        if error == QProcess.ProcessError.FailedToStart else None)
    listing.cellDoubleClicked.connect(lambda row, col: selected())
    buttons.clicked.connect(selected)
    dialog.rejected.connect(
        lambda: app.quit()
        if process.state() == QProcess.ProcessState.NotRunning else dialog.hide())
    app.setQuitOnLastWindowClosed(False)
    if direct:
        QTimer.singleShot(0, lambda: start(sys.argv[2]))
    else:
        selection()
        refresh_queue()
        search.setFocus()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        refresh()
        timer.start(12000)
    result = app.exec()
    for probe in (usage, capacity):
        if probe.state() != QProcess.ProcessState.NotRunning:
            probe.kill()
            probe.waitForFinished(1000)
    return result


if __name__ == "__main__":
    sys.exit(main())
