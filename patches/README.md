# Optional integration patches

These patches are not installed by `install.py`. They document and preserve the
coordinated changes used by the RAM-relief and media-recovery work. Review each
one before applying; they target checkouts outside this repository.

| Patch | Target | What it adds | Status |
|---|---|---|---|
| `loki-idle-api.patch` | `opencode-voice-console` | `GET /api/idle`, atomic `/api/idle/claim` and release, browser presence heartbeats. Required before the Loki handoff can report `eligible`. | Applied to the upstream checkout and pushed as `7432f77`. |
| `voice-console-media-recovery.patch` | `opencode-voice-console` | Durable per-turn media lease, prompt-free journaling, crash reconciliation, scoped cancel. | Prepared, not applied. |
| `media-recovery.patch` | `~/.agents/scripts/media` | Media-side lease journal and timeout/cancel handling used by the voice-console patch. | Prepared, not applied. Pair with the voice-console patch. |
| `render-gate.patch` | `~/.agents/scripts/media` | Takes the shared `gpu_gate` around `ai-film`, `render.py` and `ugc_multishot.py`. Gate only; independent of the journal patch. | Prepared, not applied. Do not combine with `media-recovery.patch` hunks in the same files; the journal patch's gate calls supersede these. |

Apply an optional patch only in its target checkout, for example:

```sh
cd path/to/target
git apply --check /path/to/patches/render-gate.patch
git apply /path/to/patches/render-gate.patch
```

The media patches were prepared against the 2026-12-13 checkout and may need a
rebase after upstream changes. They contain no credentials or machine paths.
The engine switcher works without them; the Loki handoff needs the idle API,
and fails closed without it.
