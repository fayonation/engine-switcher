"""local-admit — admission sidecar for the local inference stack.

The package is deliberately import-safe: importing it never reads the
registry, starts a process, opens a socket or reads the clock.  The live
service lives in :mod:`admit.server` / :mod:`admit.cli`; the policy and lease
state machine in :mod:`admit.policy` / :mod:`admit.controller` are pure and
testable with a fake clock.
"""

__version__ = "0.1.0"
VERSION = __version__
