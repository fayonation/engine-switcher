# Development

Use the project-local CodeGraph CLI for symbol lookup before reading large files.
Run `npm ci` and `CODEGRAPH_TELEMETRY=0 npx --no-install codegraph init --local-only -y`
once, then `CODEGRAPH_TELEMETRY=0 npx --no-install codegraph query NAME`.
Keep the index local. Node is a development dependency only.

Work in this checkout. Never read credentials into logs, commit runtime state,
or run lifecycle tests against a real home directory. Exercise changes under
an isolated HOME with temporary state, mocked services and offscreen Qt.
