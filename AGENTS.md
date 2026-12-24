# Development

## Navigate with graphify first

`graphify-out/graph.json` is the code graph (rebuild with `graphify update .`).
Before reading source:

```sh
graphify def NAME
graphify callers NAME
graphify outline FILE
graphify query "how does admission pick a slot"
```

Read only the lines those point to. Keep the graph local; `graphify-out/` is
gitignored.

Work in this checkout. Never read credentials into logs, commit runtime state,
or run lifecycle tests against a real home directory. Exercise changes under
an isolated HOME with temporary state, mocked services and offscreen Qt.
