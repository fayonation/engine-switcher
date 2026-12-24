# Engine Switcher

Open-source model and memory switcher for a Linux workstation running KDE
Plasma, systemd user services, NVIDIA CUDA, llama.cpp and a local Bifrost
gateway. The controller manages model placement, deferred loads and
reclaimable memory. The tray and desktop picker use that same controller.

License: MIT (see [LICENSE](LICENSE)). This repository does not include
models, engine binaries, credentials, the gateway, or a working gateway
configuration. Do not copy a workstation home directory into this repository.

## Midnight desktop

Click the tray icon or choose **Models…** to search and sort the model table.
The table opens with the most recently used models on top; click a header to
sort by another column. Select a row to inspect details, switch, or unload a
running model. Switching replaces residents; use **Settings… → Tools → Model
actions** to add alongside. Settings also groups deferred loads, favorites,
memory controls and diagnostics. Quitting the tray leaves models running;
opening the desktop picker restores the tray icon if it was quit.

Context is in tokens. `≈` marks estimates (registry memory or prior generation
speed); `—` means unknown. A running service's live RAM is systemd
`MemoryCurrent`, including charged file cache, not a prediction of reclaimable
memory. VRAM per row is an estimate. The top meters show system availability
before reserves; the controller checks fit when switching.

## Prerequisites

Use an ordinary user account with a graphical session and a working
`systemctl --user`. On Debian-family distributions the Python dependencies
include `python3`, `python3-pyqt6`, `python3-requests` and `python3-urllib3`.
Check `nvidia-smi` and the CUDA runtime for your chosen engine. The template
targets GPU 0. Keep hardware overrides in a private systemd user drop-in.
Graphify code-graph navigation is an optional developer tool; see [AGENTS.md](AGENTS.md).

## Install for one user

From the checkout, inspect a dry run before installing:

```sh
python3 install.py install --dry-run --no-systemctl
python3 install.py install --no-systemctl
python3 install.py doctor
```

The installer places commands in `~/.local/bin`, the runtime under
`~/.agents/scripts/adaptive-inference`, and user services under
`~/.config/systemd/user`. It installs the switcher in the application menu
and on the desktop, plus a tray autostart entry. Use `--no-desktop-shortcut`
to omit the desktop copy. Make sure `~/.local/bin` is on your PATH.
The installer provisions a private control token; it is not the engine
or gateway key. Doctor may warn about a missing registry until setup is complete.

For an existing unmanaged installation, review `python3 install.py install
--dry-run --adopt --no-systemctl` first. Compare local units, drop-ins and
engine paths, and back up your configuration. Only then repeat without
`--dry-run`. Adoption replaces the listed files and records rollback copies.
Avoid changing files during a load or render. To update a managed installation,
repeat the normal install steps. Restart affected services when idle.

## Prepare a model without starting it

Use a trusted local server executable and a GGUF file. Provision a private
backend key file **outside the checkout**, readable only by your user.
Give Bifrost the corresponding provider credential, not an application key.
Run a preview first:

```sh
python3 bootstrap.py "$HOME/ai-workspace/Models/example.gguf" --id example \
  --server "$HOME/bin/llama-server" \
  --key-file "$HOME/.config/local-models/backend.key"
```

The preview prints local paths; don't post its output. Repeat with `--write`
to create `~/.config/local-models/models.json` with mode 0600. It refuses to
overwrite an existing registry. For an existing installation, compare and
merge privately instead. The importer checks the file signature, not model
integrity or memory requirements. The new entry starts disabled. Review
context, placement, RAM and VRAM requirements before enabling it. Treat
registries as executable configuration: never import untrusted launch arguments.

## Gateway boundary

Bind all endpoints to loopback. Configure the `local-llama` provider on the
private Bifrost upstream (18079) with the backend key, authentication required,
and an allowlist matching the served model ID. Use distinct restricted app
keys. Applications connect through admission on port 18081. Port 18091 is
for admission control. Keep its token in `~/.local/state/adaptive/admit.token`
under a private directory. Do not expose these services to the network.
Loopback alone does not isolate other processes on the same host.

## After installation

```sh
local-model list
local-model status
local-model queue list
model-vitals --compact
```

Verify the intended registry, memory readings and gateway before starting
work. The desktop picker opens the model list; the tray is a separate
background process. Do not enable both a second tray service and desktop
autostart. Boot restore and the deferred-load timer can start models:
enable them only after a successful manual load and authenticated chat.
Use `journalctl --user -b -u local-model-boot.service` for boot diagnostics;
redact identifiers and paths before sharing logs.

### Operating the switcher

```sh
local-model switch TARGET --dry-run
local-model add TARGET --yes
local-model replace TARGET --from RESIDENT --yes
local-model run-alone TARGET --yes
local-model switch TARGET --queue --yes
local-model queue clear TICKET --yes
```

Substitute registry IDs. **Add** keeps residents; **Replace** selects the
one to remove; **Run alone** removes other registered models. Queue clearing
does not interrupt a transition already in progress. A crashed worker's
unverified result must be checked before submitting another request.

### Rollback and uninstall

```sh
python3 install.py rollback --dry-run
python3 install.py rollback
```

Rollback targets the most recent installer transaction. For removal instead,
finish outstanding jobs, quit the tray, stop the services you enabled and
review `python3 install.py uninstall --dry-run`. Run `python3 install.py
uninstall` to remove managed files. Model files, registry, runtime data and
the control token are retained. Review user-unit enablement separately.

## Optional integration patches

See [patches/README.md](patches/README.md) for the coordinated voice-console
idle API and the optional media recovery/render-gate patches. They are not
installed by `install.py` and target other checkouts.
