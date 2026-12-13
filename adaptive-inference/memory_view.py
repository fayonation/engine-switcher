#!/usr/bin/python3
"""On-demand Qt view; the controller owns observations and policy.

The model library tab is indexed only when opened, by a bounded background
worker, so a large model tree never blocks the UI or floods the dialog.
"""
import json
import os
from pathlib import Path
import sys

from PyQt6.QtCore import QProcess, Qt, QTime, QTimer
from PyQt6.QtWidgets import (QApplication, QDialog, QGridLayout, QHBoxLayout,
                             QHeaderView, QLabel, QProgressBar, QPushButton,
                             QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
                             QWidget)

DISCOVERY = Path(__file__).resolve().parent / "discovery.py"
try:                      # same directory; stdlib-only module
    from discovery import command_path as _command_path
except ImportError:       # keep the dialog usable if discovery is absent
    _command_path = None

LIBRARY_ROWS_SHOWN = 200
LIBRARY_MAX_BYTES = 2_000_000
LIBRARY_TIMEOUT_MS = 30_000
LIBRARY_COLUMNS = ["Model", "State", "Size", "Location"]


def local_model_command():
    """Portable controller path: env override, ~/.local/bin, system, PATH."""
    if _command_path is not None:
        found = _command_path("local-model", "LOCAL_MODEL_BIN")
        if found is not None:
            return str(found)
    override = os.environ.get("LOCAL_MODEL_BIN")
    if override:
        return str(Path(override).expanduser())
    for candidate in (Path.home() / ".local/bin/local-model",
                      Path("/usr/local/bin/local-model"),
                      Path("/usr/bin/local-model")):
        if candidate.is_file():
            return str(candidate)
    return "local-model"


def format_size(mib):
    """Bounded size text for the library rows."""
    try:
        value = float(mib)
    except (TypeError, ValueError):
        return "—"
    if value >= 1024:
        return f"{value / 1024:.1f} GiB"
    return f"{value:,.1f} MiB"


def library_summary(payload):
    """One bounded line: totals, installed vs resident, roots and misses."""
    if not isinstance(payload, dict):
        return "Model library not loaded."
    counts = payload.get("counts") or {}
    parts = [f"{payload.get('total', 0):,} models",
             f"{payload.get('installed', 0):,} installed",
             f"{payload.get('resident', 0):,} resident"]
    for state in ("active", "loading", "referenced", "cached", "unknown"):
        if counts.get(state):
            parts.append(f"{counts[state]:,} {state}")
    shown = len(payload.get("models") or [])
    if payload.get("truncated") and shown:
        parts.append(f"capped at {shown:,} rows")
    existed = [row.get("path") for row in payload.get("roots") or []
               if row.get("exists")]
    if existed:
        parts.append("root" + ("s " if len(existed) > 1 else " ")
                     + ", ".join(str(path) for path in existed[:2])
                     + (f" (+{len(existed) - 2} more)" if len(existed) > 2 else ""))
    text = " · ".join(parts)
    missing = [str(path) for path in payload.get("missing_roots") or []]
    if missing:
        text += ("\nMissing root" + ("s: " if len(missing) > 1 else ": ")
                 + ", ".join(missing[:3])
                 + (f" (+{len(missing) - 3} more)" if len(missing) > 3 else ""))
        text += " — check the mount or set ES_MODEL_ROOTS."
    return text


def library_visible_rows(payload, limit=LIBRARY_ROWS_SHOWN):
    """(rows, omitted) — never renders an unbounded library."""
    rows = list((payload or {}).get("models") or [])
    limit = max(0, int(limit))
    shown = rows[:limit]
    omitted = max(0, int((payload or {}).get("total", len(rows))) - len(shown))
    return shown, omitted


def minor_clients_text(payload, limit=6):
    """Small unknown GPU clients, bounded, for the details line."""
    if not isinstance(payload, dict):
        return ""
    minor = list(payload.get("minor_clients") or [])
    total = int(payload.get("minor_total", len(minor)))
    if not total:
        return ""
    threshold = payload.get("minor_threshold_mib", 256)
    names = []
    for row in minor[:limit]:
        label = row.get("argv0") or row.get("engine") or f"pid {row.get('pid')}"
        names.append(f"{label} {format_size(row.get('mib') or 0)}")
    more = total - len(names)
    text = f"Other GPU clients below {threshold} MiB: {total:,}"
    if names:
        text += " — " + ", ".join(names) + (f" (+{more} more)" if more > 0 else "")
    return text


def render_library(table, payload, limit=LIBRARY_ROWS_SHOWN):
    """Fill the library table from a bounded payload; returns rendered count."""
    table.clear()
    rows, omitted = library_visible_rows(payload, limit)
    for row in rows:
        root = row.get("root") or ""
        relative = row.get("relative") or row.get("name") or ""
        location = str(Path(relative).parent) if "/" in relative else ""
        if root and location in ("", "."):
            location = str(Path(root).name) or root
        item = QTreeWidgetItem(table, [
            str(row.get("name") or ""), str(row.get("state") or "unknown"),
            format_size(row.get("size_mib")), location])
        item.setToolTip(0, relative)
        item.setToolTip(1, "Residency is live process evidence, not history")
        item.setToolTip(2, f'{row.get("shards") or 1} file(s)')
        item.setToolTip(3, root or relative)
        for column in (1, 2):
            item.setTextAlignment(column, Qt.AlignmentFlag.AlignRight
                                  | Qt.AlignmentFlag.AlignVCenter)
    if not rows:
        QTreeWidgetItem(table, ["No models found in configured roots", "", "", ""])
    elif omitted:
        QTreeWidgetItem(table, [f"… {omitted:,} more not shown", "", "", "Narrow ES_MODEL_ROOTS"])
    return len(rows)


class MemoryView(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Local Models · Memory")
        self.resize(680, 470)
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        layout.addLayout(grid)
        self.bars = {}
        for i, name in enumerate(("VRAM", "RAM")):
            grid.addWidget(QLabel(name), i, 0)
            bar = QProgressBar()
            bar.setTextVisible(False)
            grid.addWidget(bar, i, 1)
            value = QLabel()
            grid.addWidget(value, i, 2)
            self.bars[name] = bar, value
        self.details = QLabel()
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        self.tabs = tabs
        self.tables = []
        for title, columns in (("GPU processes", ["Process", "PID", "Type", "VRAM"]),
                               ("My apps && services", ["Name", "Processes", "Private RAM", "RAM share"])):
            table = QTreeWidget()
            table.setRootIsDecorated(False)
            table.setAlternatingRowColors(True)
            table.setHeaderLabels(columns)
            table.header().setStretchLastSection(False)
            table.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            table.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            tabs.addTab(table, title)
            self.tables.append(table)
        # Model library: scanned on demand by a bounded background worker, so
        # opening the dialog never walks a large model tree on the UI thread.
        self.library_page = QWidget()
        page = QVBoxLayout(self.library_page)
        self.library_note = QLabel("Model library not loaded yet. "
                                   "It is indexed on demand from the configured roots.")
        self.library_note.setWordWrap(True)
        page.addWidget(self.library_note)
        self.library_table = QTreeWidget()
        self.library_table.setRootIsDecorated(False)
        self.library_table.setAlternatingRowColors(True)
        self.library_table.setHeaderLabels(LIBRARY_COLUMNS)
        self.library_table.header().setStretchLastSection(True)
        for column in (1, 2):
            self.library_table.header().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents)
        self.library_table.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        page.addWidget(self.library_table, 1)
        tabs.addTab(self.library_page, "Model library")
        tabs.currentChanged.connect(self.maybe_load_library)
        note = QLabel("RAM share counts shared pages proportionally. Private RAM is not a guarantee "
                      "of space freed. GPU totals include memory outside the listed processes.")
        note.setWordWrap(True)
        layout.addWidget(note)
        footer = QHBoxLayout()
        layout.addLayout(footer)
        self.status = QLabel()
        footer.addWidget(self.status, 1)
        self.refresh = QPushButton("Refresh")
        self.refresh.clicked.connect(self.sample)
        footer.addWidget(self.refresh)
        self.worker = QProcess(self)
        self.worker.finished.connect(self.finished_sample)
        self.worker.errorOccurred.connect(self.failed)
        self.deadline = QTimer(self)
        self.deadline.setSingleShot(True)
        self.deadline.timeout.connect(self.worker.kill)
        # Shared ES2 sample identity, from the same discovery sampler the tray
        # probe and the model widget use; separate process keeps the UI live.
        self.sample_id = None
        self.updated_at = None
        self.identity = QProcess(self)
        self.identity.finished.connect(self.finished_identity)
        self.identity_deadline = QTimer(self)
        self.identity_deadline.setSingleShot(True)
        self.identity_deadline.timeout.connect(self.identity.kill)
        # Library: on-demand worker, bounded read, soft timeout.
        self.library_payload = None
        self.library_loaded = False
        self.summary_text = ""
        self.library_worker = QProcess(self)
        self.library_worker.finished.connect(self.finished_library)
        self.library_worker.errorOccurred.connect(self.failed_library)
        self.library_deadline = QTimer(self)
        self.library_deadline.setSingleShot(True)
        self.library_deadline.timeout.connect(self.library_worker.kill)
        self.sample()

    def sample(self):
        self.refresh.setEnabled(False)
        self.status.setText("Reading memory…")
        self.deadline.start(15000)
        self.worker.start(local_model_command(), ["memory", "--json"])
        if DISCOVERY.is_file() and self.identity.state() == QProcess.ProcessState.NotRunning:
            self.identity_deadline.start(8000)
            self.identity.start(sys.executable, [str(DISCOVERY), "--sample-id"])
        if self.library_loaded:
            self.load_library()

    def maybe_load_library(self, index):
        """Load the library only when its tab is opened (on-demand scan)."""
        if self.tabs.widget(index) is self.library_page and not self.library_loaded:
            self.load_library()

    def load_library(self):
        if not DISCOVERY.is_file():
            self.library_note.setText("Discovery module unavailable; "
                                      "cannot index model roots.")
            return
        if self.library_worker.state() != QProcess.ProcessState.NotRunning:
            return
        self.library_note.setText("Indexing configured roots…")
        self.library_deadline.start(LIBRARY_TIMEOUT_MS)
        self.library_worker.start(sys.executable, [str(DISCOVERY), "--library"])

    def failed_library(self, *_):
        self.library_deadline.stop()
        self.library_note.setText("Library scan failed · previous rows may be stale")

    def finished_library(self, code, _status):
        self.library_deadline.stop()
        raw = bytes(self.library_worker.readAllStandardOutput())
        # Bounded read: a huge library can never be parsed into the UI thread.
        if len(raw) > LIBRARY_MAX_BYTES:
            self.library_note.setText("Library output too large "
                                      f"({len(raw) // 1024:,} KiB) — narrow ES_MODEL_ROOTS.")
            return
        if code:
            return self.failed_library()
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("library payload is not an object")
        except (ValueError, TypeError):
            return self.failed_library()
        self.library_payload = payload
        self.library_loaded = True
        self.update_library()
        self.update_details()

    def update_library(self):
        payload = self.library_payload
        if not isinstance(payload, dict):
            return
        self.library_note.setText(library_summary(payload))
        render_library(self.library_table, payload)

    def update_details(self):
        text = self.summary_text or ""
        payload = self.library_payload
        if isinstance(payload, dict):
            unknown = int(payload.get("unknown_total") or 0)
            if unknown:
                threshold = payload.get("minor_threshold_mib", 256)
                text += (f"\n{unknown:,} unknown GPU client(s) ≥{threshold} MiB, "
                         "process-only (read-only).")
            minor = minor_clients_text(payload)
            if minor:
                text += "\n" + minor
        self.details.setText(text.strip())

    def finished_identity(self, code, _status):
        self.identity_deadline.stop()
        raw = bytes(self.identity.readAllStandardOutput()).strip()
        if not code and raw:
            try:
                self.sample_id = json.loads(raw).get("sample_id") or self.sample_id
            except (ValueError, AttributeError):
                pass
        self.update_status()

    def update_status(self, updated=False):
        if updated:
            self.updated_at = QTime.currentTime().toString("HH:mm:ss")
        if self.updated_at:
            text = "Updated " + self.updated_at
            if self.sample_id:
                text += f" · sample {self.sample_id}"
            self.status.setText(text)

    def failed(self, *_):
        self.deadline.stop()
        self.refresh.setEnabled(True)
        self.status.setText("Refresh failed · previous readings may be stale")

    def finished_sample(self, code, _status):
        self.deadline.stop()
        raw = bytes(self.worker.readAllStandardOutput())
        if code:
            return self.failed()
        try:
            data = json.loads(raw)
            # A controller that already carries the shared identity wins.
            self.sample_id = data.get("sample_id") or self.sample_id
            for name, key, field in (("VRAM", "gpu", "free_mib"), ("RAM", "ram", "available_mib")):
                bar, label = self.bars[name]
                info = data[key]
                bar.setEnabled(bool(info))
                if info:
                    total, free = info["total_mib"], info[field]
                    bar.setRange(0, total)
                    bar.setValue(total - free)
                    label.setText(f"{free:,} of {total:,} MiB available")
                else:
                    bar.reset()
                    label.setText("Unavailable")
            self.summary_text = data["summary"]
            for table, key in zip(self.tables, ("gpu_processes", "owners")):
                table.clear()
                rows = data[key]
                if not rows:
                    QTreeWidgetItem(table, ["Unavailable" if rows is None else "No visible processes"])
                for row in rows or []:
                    columns = ([row["name"], str(row["pid"]), row["type"], f'{row["mib"]:,} MiB']
                               if key == "gpu_processes" else
                               [row["name"], str(row["count"]), f'{row["private_mib"]:,} MiB',
                                f'{row["pss_mib"]:,} MiB'])
                    item = QTreeWidgetItem(table, columns)
                    item.setToolTip(0, row["name"])
                    for col in range(1, 4):
                        item.setTextAlignment(col, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        except (KeyError, TypeError, ValueError):
            return self.failed()
        self.refresh.setEnabled(True)
        self.update_status(updated=True)
        self.update_details()

    def done(self, result):
        for process in (self.worker, self.identity, self.library_worker):
            if process.state() != QProcess.ProcessState.NotRunning:
                process.kill()
                process.waitForFinished(500)
        super().done(result)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    view = MemoryView()
    view.show()
    sys.exit(app.exec())
