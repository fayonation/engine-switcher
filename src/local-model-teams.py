#!/usr/bin/python3
"""Teams window: one row per team, its models underneath, one-click load.

The tray used to show every team as its own submenu. This window is the
single Teams entry: a co-resident team loads brain + worker pool in one
batch (`local-model team up`), a phase team loads its brain or pool as a
single phase. Member rows load or stop one model without hiding the team.
"""
import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path

from PyQt6.QtCore import QLockFile, QProcess, QStandardPaths, Qt, QTimer
from PyQt6.QtGui import QFont, QIcon
from PyQt6.QtWidgets import (
    QApplication, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

# How often the gate strip and the cards are re-read. Both are refreshed by
# the same timer (and after every action) so the window never shows a stale
# gate next to fresh cards.
REFRESH_INTERVAL_MS = 15000

HOME = Path.home()
TEAMS = HOME / ".config/local-models/teams.json"
REGISTRY = HOME / ".config/local-models/models.json"
LOCAL_MODEL = str(HOME / ".local/bin/local-model")
PREFERRED_ORDER = [
    "development-coresident", "development-fast-coresident",
    "development", "development-fast",
    "independent-engineering", "high-speed-execution",
    "v41-flash-team",
]


def load_json(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError, UnicodeError):
        return None
    return data if isinstance(data, dict) else None


def team_status(members, loaded_ids, mode="phase"):
    """(state word, loaded count, total) for a team card.

    A co-resident team is anchored on its brain: a shared worker pool that is
    resident because ANOTHER team loaded it does not make this team "partial".
    Without that rule both co-resident cards would claim the same pool and the
    wrong card's Stop button could take the other team down.
    """
    total = len(members)
    loaded = sum(1 for m in members if m["model"] in loaded_ids)
    if mode == "co-resident":
        brain = next((m for m in members if m.get("role") == "brain"),
                     members[0] if members else None)
        if not brain or brain["model"] not in loaded_ids:
            return "stopped", 0, total
    if total and loaded == total:
        return "loaded", loaded, total
    if loaded:
        return "partial", loaded, total
    return "stopped", loaded, total


def team_rows(document, registry_rows, loaded_ids, ports=None):
    """Pure card data for the window: teams and their member rows.

    `registry_rows` is the tray's normalised model list (id, label, vram_mib,
    engine, enabled). Unknown models are still shown, marked unregistered,
    so a broken teams.json is visible instead of silently dropped.
    """
    ports = ports or {}
    models = {row["id"]: row for row in registry_rows}
    teams = (document or {}).get("teams") or {}
    pools = (document or {}).get("pools") or {}
    order = [tid for tid in PREFERRED_ORDER if tid in teams]
    order += [tid for tid in teams if tid not in order]
    rows = []
    for team_id in order:
        team = teams.get(team_id)
        if not isinstance(team, dict):
            continue
        mode = "co-resident" if team.get("mode") == "co-resident" else "phase"
        if isinstance(team.get("members"), list) and team["members"]:
            members = [m for m in team["members"] if isinstance(m, dict)
                       and isinstance(m.get("model"), str)]
        else:
            pool_id = team.get("pool")
            pool_model = (pools.get(pool_id) or {}).get("model")
            members = [{"role": "brain", "model": team.get("brain")}]
            if pool_model:
                members.append({"role": "pool", "model": pool_model})
        member_rows = []
        for member in members:
            model_id = member["model"]
            model = models.get(model_id) or {}
            pool = pools.get(team.get("pool")) or {}
            slots = member.get("slots")
            if slots is None and member.get("role") == "pool":
                slots = pool.get("slots_configured")
            member_rows.append({
                "role": member.get("role") or "member",
                "model": model_id,
                "label": model.get("label") or model_id,
                "vram_mib": model.get("vram_mib"),
                "engine": model.get("engine") or "unknown",
                "enabled": model.get("enabled", True),
                "registered": model_id in models,
                "loaded": model_id in loaded_ids,
                "slots": slots,
                "port": ports.get(model_id) or model.get("port"),
            })
        status, loaded, total = team_status(member_rows, loaded_ids, mode)
        rows.append({
            "id": team_id,
            "name": team.get("name") or team_id.replace("-", " ").title(),
            "note": team.get("note") or team.get("provisional_reason") or "",
            "mode": mode,
            "state": team.get("state", "ready"),
            "status": status,
            "loaded": loaded,
            "total": total,
            "members": member_rows,
        })
    # A shared worker pool is loaded once. An inactive co-resident team must
    # not offer a Stop button that would take the active team's pool down.
    active = [row for row in rows
              if row["mode"] == "co-resident" and row["status"] != "stopped"]
    for row in rows:
        if row["mode"] != "co-resident" or row["status"] != "stopped":
            continue
        others = [other for other in active if other["id"] != row["id"]]
        if not others:
            continue
        for member in row["members"]:
            if member["role"] == "pool" and member["loaded"]:
                member["shared_with"] = others[0]["name"]
    return rows


def load_team_args(team_row):
    if team_row["mode"] == "co-resident":
        return ["team", "up", team_row["id"], "--yes"]
    return ["team", "load", team_row["id"], "--phase", "brain", "--yes"]


def load_member_args(team_row, member):
    # A co-resident member must join the resident set, never replace it.
    if team_row["mode"] == "co-resident":
        return ["add", member["model"], "--yes"]
    return ["switch", member["model"], "--yes"]


def stop_member_args(member):
    return ["stop", member["model"], "--yes"]


def stop_team_args(team_row):
    return ["team", "down", team_row["id"], "--yes"]


def _fmt_vram(value):
    if isinstance(value, (int, float)) and value > 0:
        return f"{value / 1024:.1f} GiB"
    return "?"


def parse_json_output(text):
    """JSON object from CLI output, pretty-printed or one line; {} if absent."""
    raw = (text or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except (ValueError, TypeError):
        pass
    lines = raw.splitlines()
    for line in reversed(lines):
        try:
            data = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict):
            return data
    return {}


def admission_fields(data):
    """Normalised gate fields from admission status JSON; never raises."""
    data = data if isinstance(data, dict) else {}

    def number(*names):
        for name in names:
            value = data.get(name)
            if type(value) is int and value >= 0:
                return value
            if isinstance(value, str) and value.isdigit():
                return int(value)
        return 0

    reason = data.get("reason")
    paused = data.get("paused") is True or (
        isinstance(reason, str) and "paus" in reason.lower())
    disabled = data.get("disabled") is True or (
        isinstance(reason, str) and "disabl" in reason.lower())
    return {
        "active": number("active_slots", "active"),
        "max": number("effective_max_slots", "max_slots", "max"),
        "queued": number("queue", "queued"),
        "paused": paused,
        "disabled": disabled,
        "reachable": data.get("reachable") is True,
        "floor_cap": number("floor_cap"),
        "violations": number("floor_violations"),
        "reason": reason if isinstance(reason, str) else "",
    }


def gate_text(fields):
    """One-line gate summary for the strip."""
    fields = admission_fields(fields)
    if fields["disabled"]:
        state = "disabled"
    elif fields["paused"]:
        state = "paused"
    elif fields["reachable"]:
        state = "running"
    else:
        state = "unreachable"
    text = (f"Gate: {fields['active']}/{fields['max']} active · "
            f"{fields['queued']} queued · {state} · "
            f"floor cap {fields['floor_cap']} · "
            f"violations {fields['violations']}")
    if fields["reason"]:
        text += f" — {fields['reason']}"
    return text


def reservation_rows(data):
    """Display rows from `reserve list --json`; malformed items are skipped."""
    data = data if isinstance(data, dict) else {}
    items = data.get("reservations")
    if not isinstance(items, list):
        return []
    rows = []
    for item in items:
        if not isinstance(item, dict):
            continue
        rows.append({
            "id": str(item.get("id") or "?"),
            "owner": str(item.get("owner") or "?"),
            "vram_mib": item.get("vram_mib"),
            "ram_mib": item.get("ram_mib"),
            "until": str(item.get("until") or "?"),
            "reason": str(item.get("reason") or ""),
        })
    return rows


def reservation_text(rows):
    if not rows:
        return "Reservations: none"
    parts = []
    for row in rows:
        vram = f"{row['vram_mib']} MiB VRAM" if isinstance(
            row["vram_mib"], (int, float)) else "VRAM ?"
        ram = f"{row['ram_mib']} MiB RAM" if isinstance(
            row["ram_mib"], (int, float)) else "RAM ?"
        part = (f"{row['id']} ({row['owner']}) — {vram}, {ram} "
                f"until {row['until']}")
        if row["reason"]:
            part += f" — {row['reason']}"
        parts.append(part)
    return "Reservations: " + " · ".join(parts)


def preflight_fields(data):
    """Read-only summary fields from `team preflight <id> --json`."""
    data = data if isinstance(data, dict) else {}
    summary = {}
    for key in ("team", "shape"):
        summary[key] = str(data.get(key) or "")
    for key in ("unload", "load", "blockers", "warnings"):
        value = data.get(key)
        summary[key] = [str(item) for item in value
                        if isinstance(value, list) and item is not None]
    for key in ("vram_estimate_mib", "ram_estimate_mib", "time_estimate_s"):
        value = data.get(key)
        summary[key] = value if isinstance(value, (int, float)) else None
    impact = data.get("queue_impact")
    summary["queue_impact"] = impact if isinstance(impact, (dict, list, str)) else None
    return summary


class PreflightDialog(QDialog):
    """Read-only view of a co-resident team's preflight plan."""

    def __init__(self, team_name, fields, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Preflight — {team_name}")
        self.resize(440, 360)
        layout = QVBoxLayout(self)
        heading = QLabel(f"Preflight: {team_name}")
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        layout.addWidget(heading)

        def line(label, value):
            widget = QLabel(f"{label}: {value}")
            widget.setWordWrap(True)
            layout.addWidget(widget)
            return widget

        if fields.get("shape"):
            line("Shape", fields["shape"])
        line("Unload", ", ".join(fields["unload"]) or "none")
        line("Load", ", ".join(fields["load"]) or "none")
        line("VRAM estimate", f"{fields['vram_estimate_mib']} MiB"
             if fields["vram_estimate_mib"] is not None else "?")
        line("RAM estimate", f"{fields['ram_estimate_mib']} MiB"
             if fields["ram_estimate_mib"] is not None else "?")
        line("Time estimate", f"{fields['time_estimate_s']} s"
             if fields["time_estimate_s"] is not None else "?")
        line("Queue impact", json.dumps(fields["queue_impact"], sort_keys=True)
             if isinstance(fields["queue_impact"], (dict, list)) else
             (fields["queue_impact"] or "none"))
        blockers = line("Blockers", ", ".join(fields["blockers"]) or "none")
        blockers.setStyleSheet(
            "color: #ff879e;" if fields["blockers"] else "color: #b0bfdc;")
        warnings = line("Warnings", ", ".join(fields["warnings"]) or "none")
        warnings.setStyleSheet(
            "color: #ffd38d;" if fields["warnings"] else "color: #b0bfdc;")
        layout.addStretch(1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        close = QPushButton("Close")
        close.setObjectName("closePreflightButton")
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)


class TeamCard(QFrame):
    def __init__(self, team, controller):
        super().__init__()
        self.team = team
        self.controller = controller
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setObjectName("teamCard")
        self.setStyleSheet(
            "QFrame#teamCard { border: 1px solid #293965; border-radius: 8px; "
            "margin: 2px; padding: 4px; }")
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        title = QLabel(team["name"])
        font = title.font()
        font.setBold(True)
        font.setPointSize(font.pointSize() + 1)
        title.setFont(font)
        header.addWidget(title)
        badge = QLabel(team["mode"])
        badge.setStyleSheet("color: #b0bfdc;")
        header.addWidget(badge)
        state = QLabel(f"{team['status']} ({team['loaded']}/{team['total']})")
        state.setStyleSheet(
            "color: #8dffe1;" if team["status"] == "loaded" else
            "color: #ffd38d;" if team["status"] == "partial" else
            "color: #b0bfdc;")
        header.addWidget(state)
        if team["state"] in ("pending", "provisional"):
            tag = QLabel(team["state"])
            tag.setStyleSheet("color: #ffd38d;")
            header.addWidget(tag)
        header.addStretch(1)
        if team["mode"] == "co-resident":
            preflight = QPushButton("Preflight")
            preflight.setObjectName("preflightButton")
            preflight.setToolTip(
                "Show what a gate-aware load would unload and load, with "
                "estimates and any blockers (read-only).")
            preflight.clicked.connect(lambda: controller.preflight_team(team))
            header.addWidget(preflight)
        if team["status"] != "stopped":
            stop = QPushButton("Stop team")
            stop.setToolTip("Stop this team's resident members.")
            stop.clicked.connect(lambda: controller.stop_team(team))
            header.addWidget(stop)
        load_label = "Load team" if team["mode"] == "co-resident" else "Load brain"
        load = QPushButton(load_label)
        load.setDefault(team["mode"] == "co-resident")
        load.setToolTip(
            "Load every team member in one batch and keep them resident."
            if team["mode"] == "co-resident" else
            "Load the phase team's brain. The pool is a separate phase.")
        load.clicked.connect(lambda: controller.load_team(team))
        header.addWidget(load)
        layout.addLayout(header)
        if team.get("note"):
            note = QLabel(team["note"])
            note.setWordWrap(True)
            note.setStyleSheet("color: #b0bfdc;")
            layout.addWidget(note)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        for row_index, member in enumerate(team["members"]):
            role = QLabel(member["role"])
            role.setStyleSheet("font-weight: 600;")
            grid.addWidget(role, row_index, 0)
            label = member["label"]
            if member.get("slots"):
                label += f" · {member['slots']} slots"
            name = QLabel(("● " if member["loaded"] else "○ ") + label)
            name.setToolTip(
                f"{member['model']}\n{member['engine']} · {_fmt_vram(member['vram_mib'])}"
                + (f"\nnot registered" if not member["registered"] else ""))
            grid.addWidget(name, row_index, 1)
            meta = QLabel(f"{member['engine']} · {_fmt_vram(member['vram_mib'])}")
            meta.setStyleSheet("color: #b0bfdc;")
            grid.addWidget(meta, row_index, 2)
            if not member["registered"] or not member["enabled"]:
                state = QLabel("unavailable")
                state.setStyleSheet("color: #ff879e;")
                grid.addWidget(state, row_index, 3)
                continue
            if member.get("shared_with"):
                shared = QLabel(f"In use by {member['shared_with']}")
                shared.setStyleSheet("color: #b0bfdc;")
                shared.setToolTip(
                    "This worker pool is loaded by another co-resident team; "
                    "stop that team first.")
                grid.addWidget(shared, row_index, 3)
            elif member["loaded"]:
                button = QPushButton("Stop")
                button.clicked.connect(
                    lambda checked=False, t=team, m=member:
                    controller.stop_member(t, m))
            else:
                button = QPushButton("Load")
                button.clicked.connect(
                    lambda checked=False, t=team, m=member:
                    controller.load_member(t, m))
            grid.addWidget(button, row_index, 3)
        layout.addLayout(grid)


class TeamsWindow(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Engine Switcher · Teams")
        self.resize(980, 720)
        self.document = load_json(TEAMS) or {}
        self.registry = load_json(REGISTRY) or {}
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.busy = False
        self.output = bytearray()
        self._on_success = None
        self._quiet = False
        self.gate = admission_fields(None)
        self.reservations = []
        outer = QVBoxLayout(self)
        intro = QLabel(
            "A co-resident team loads its brain and worker pool together and keeps "
            "them resident. A phase team loads one phase at a time because its "
            "members do not fit on the card together.")
        intro.setWordWrap(True)
        outer.addWidget(intro)
        gate_frame = QFrame()
        gate_frame.setObjectName("gateStrip")
        gate_frame.setFrameShape(QFrame.Shape.StyledPanel)
        gate_layout = QVBoxLayout(gate_frame)
        self.gate_label = QLabel(gate_text(self.gate))
        self.gate_label.setObjectName("gateLabel")
        self.gate_label.setWordWrap(True)
        gate_layout.addWidget(self.gate_label)
        self.reservation_label = QLabel(reservation_text([]))
        self.reservation_label.setObjectName("reservationLabel")
        self.reservation_label.setWordWrap(True)
        gate_layout.addWidget(self.reservation_label)
        outer.addWidget(gate_frame)
        controls = QHBoxLayout()
        self.pause_button = QPushButton("Pause gate")
        self.pause_button.setObjectName("pauseGateButton")
        self.pause_button.setToolTip("Pause admission so no new loads start.")
        self.pause_button.clicked.connect(self.pause_gate)
        self.resume_button = QPushButton("Resume gate")
        self.resume_button.setObjectName("resumeGateButton")
        self.resume_button.setToolTip("Resume admission after a pause.")
        self.resume_button.clicked.connect(self.resume_gate)
        self.disable_button = QPushButton("Safe disable")
        self.disable_button.setObjectName("safeDisableButton")
        self.disable_button.setToolTip(
            "Disable local models safely: stop residents, clear reservations "
            "and pause the gate after confirmation.")
        self.disable_button.clicked.connect(self.safe_disable)
        controls.addWidget(self.pause_button)
        controls.addWidget(self.resume_button)
        controls.addWidget(self.disable_button)
        controls.addStretch(1)
        outer.addLayout(controls)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        outer.addWidget(self.scroll, 1)
        self.status = QLabel("Ready.")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.render_gate()
        self.refresh()
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(REFRESH_INTERVAL_MS)
        self.refresh_timer.timeout.connect(self.refresh_all)
        self.refresh_timer.start()
        self.fetch_gate()

    def registry_rows(self):
        try:
            loader = importlib.machinery.SourceFileLoader(
                "local_model_tray_helpers", str(HOME / ".local/bin/local-model-tray"))
            spec = importlib.util.spec_from_loader(loader.name, loader)
            helpers = importlib.util.module_from_spec(spec)
            loader.exec_module(helpers)
            if hasattr(helpers, "MIDNIGHT") and not self.styleSheet():
                self.setStyleSheet(helpers.MIDNIGHT)
            rows = helpers.registry_models(self.registry)
            units = helpers.read_unit_states([r.get("unit") for r in rows])
            state = helpers.probe_state(rows, units)
            loaded = helpers.loaded_model_ids(rows, units, state)
            ports = helpers.read_secondary_ports()
            return rows, loaded, ports
        except Exception:
            rows = []
            for entry in self.registry.get("models") or []:
                if isinstance(entry, dict) and entry.get("id"):
                    rows.append({"id": entry["id"], "label": entry.get("label")
                                 or entry["id"], "vram_mib": entry.get("vram_mib"),
                                 "engine": entry.get("engine"), "enabled":
                                 entry.get("enabled") is True,
                                 "unit": entry.get("unit")})
            return rows, set(), {}

    def refresh(self):
        rows, loaded, ports = self.registry_rows()
        cards = team_rows(self.document, rows, loaded, ports)
        container = QWidget()
        layout = QVBoxLayout(container)
        co = [c for c in cards if c["mode"] == "co-resident"]
        phase = [c for c in cards if c["mode"] != "co-resident"]
        if co:
            heading = QLabel("Co-resident teams")
            heading_font = heading.font()
            heading_font.setBold(True)
            heading.setFont(heading_font)
            layout.addWidget(heading)
            for card in co:
                layout.addWidget(TeamCard(card, self))
        if phase:
            heading = QLabel("Phase teams")
            heading_font = heading.font()
            heading_font.setBold(True)
            heading.setFont(heading_font)
            layout.addWidget(heading)
            for card in phase:
                layout.addWidget(TeamCard(card, self))
        if not cards:
            layout.addWidget(QLabel("No teams found in teams.json."))
        layout.addStretch(1)
        self.scroll.setWidget(container)

    def run(self, args, description, on_success=None, quiet=False):
        """Start one CLI command through the shared busy/close guard.

        `quiet` reads (gate status, reservations) still use this mechanism but
        do not grey out the window every refresh tick; they do set the same
        status line and use the same error dialog as every other action.
        """
        if self.busy:
            return
        self.busy = True
        self.output.clear()
        self._on_success = on_success
        self._quiet = quiet
        self.status.setText(description + " …")
        self.status.setStyleSheet("color: #ffd38d;")
        if not quiet:
            self.setEnabled(False)
        self.process.start("/usr/bin/python3", [LOCAL_MODEL, *args])

    def render_gate(self):
        self.gate_label.setText(gate_text(self.gate))
        style = ("color: #ff879e;" if self.gate["disabled"] or
                 self.gate["violations"] else
                 "color: #ffd38d;" if self.gate["paused"] else
                 "color: #8dffe1;")
        self.gate_label.setStyleSheet(style)
        self.reservation_label.setText(reservation_text(self.reservations))
        # Safe disable is meaningless while the gate is already paused.
        self.disable_button.setEnabled(not (self.gate["paused"] or
                                           self.gate["disabled"]))

    def refresh_all(self):
        """One timer tick: cards and gate strip together."""
        if self.busy:
            return
        self.refresh()
        self.fetch_gate()

    def fetch_gate(self):
        self.run(["admission", "status", "--json"], "Reading gate status",
                 on_success=self.gate_status_done, quiet=True)

    def gate_status_done(self, text):
        self.gate = admission_fields(parse_json_output(text))
        self.render_gate()
        self.run(["reserve", "list", "--json"], "Reading reservations",
                 on_success=self.reservations_done, quiet=True)

    def reservations_done(self, text):
        self.reservations = reservation_rows(parse_json_output(text))
        self.render_gate()

    def pause_gate(self):
        self.run(["admission", "pause", "--reason",
                  "Paused from the Teams window", "--yes"], "Pausing gate")

    def resume_gate(self):
        self.run(["admission", "resume", "--yes"], "Resuming gate")

    def safe_disable(self):
        answer = QMessageBox.question(
            self, "Safe disable",
            "Safely disable local models?\n\n"
            "The CLI will stop loaded models, clear reservations and pause "
            "the admission gate. Queued loads are dropped and new loads are "
            "refused until the gate is resumed.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self.run(["disable", "--safe", "--yes"], "Safely disabling models")

    def preflight_team(self, team):
        self.run(["team", "preflight", team["id"], "--json"],
                 f"Preflight {team['name']}", on_success=self.show_preflight)

    def show_preflight(self, text):
        data = parse_json_output(text)
        if not data:
            QMessageBox.information(
                self, "Preflight unavailable",
                "The CLI did not return a preflight plan. See the status line.")
            return
        dialog = PreflightDialog(
            data.get("team") or "team", preflight_fields(data), self)
        dialog.exec()

    def load_team(self, team):
        self.run(load_team_args(team), f"Loading {team['name']}")

    def stop_team(self, team):
        self.run(stop_team_args(team), f"Stopping {team['name']}")

    def load_member(self, team, member):
        self.run(load_member_args(team, member), f"Loading {member['model']}")

    def stop_member(self, team, member):
        self.run(stop_member_args(member), f"Stopping {member['model']}")

    def finished(self, code, exit_status):
        text = bytes(self.process.readAllStandardOutput()).decode(
            "utf-8", "replace").strip()
        self.busy = False
        if not self._quiet:
            self.setEnabled(True)
        callback = self._on_success
        self._on_success = None
        quiet = self._quiet
        self._quiet = False
        if code == 0 and exit_status == QProcess.ExitStatus.NormalExit:
            self.status.setText(text.splitlines()[-1] if text else "Done.")
            self.status.setStyleSheet("color: #8dffe1;")
            if callback is not None:
                callback(text)
        else:
            self.status.setText("Failed. See the error dialog.")
            self.status.setStyleSheet("color: #ff879e;")
            QMessageBox.critical(self, "Team action failed",
                                 text[-6000:] or f"exit {code}")
        if not quiet:
            self.refresh()
        self.render_gate()

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.busy = False
            self._on_success = None
            self._quiet = False
            self.setEnabled(True)
            QMessageBox.critical(self, "Team action failed",
                                 self.process.errorString())

    def closeEvent(self, event):
        if self.busy:
            QMessageBox.information(
                self, "Team action running",
                "Wait for the current load, stop, preflight or gate action "
                "to finish before closing.")
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(Path.home() / ".local/share/icons/hicolor/scalable/apps/engine-switcher.svg")))
    app.setApplicationName("Local Models Teams")
    runtime = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.RuntimeLocation)
    lock = QLockFile(str(Path(runtime) / "local-model-teams.lock"))
    if not lock.tryLock(0):
        return 0
    window = TeamsWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
