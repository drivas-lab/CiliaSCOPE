"""Verb modules dispatched by ``ciliascope.cli._dispatcher``.

Each verb module exposes a ``run(argv: list[str]) -> int`` callable.
The dispatcher imports each module lazily on first dispatch so a
cheap verb (``capabilities``, ``errors list``) does not pay the
import cost of an expensive one (``infer``, ``measure run``).
"""
