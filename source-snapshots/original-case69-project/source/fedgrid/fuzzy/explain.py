"""Module entrypoint for post-hoc fuzzy explanations.

The root script historically used ``--rollout_csv``. The refactored package
also accepts ``--agent_csv`` to make the required per-agent input explicit.
"""

from __future__ import annotations

import sys

from fuzzy_explainer import *  # noqa: F401,F403
from fuzzy_explainer import main as _root_main


def _normalize_args(argv: list[str]) -> list[str]:
    normalized = list(argv)
    for idx, value in enumerate(normalized):
        if value == "--agent_csv":
            normalized[idx] = "--rollout_csv"
    return normalized


def main() -> None:
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0], *_normalize_args(old_argv[1:])]
        _root_main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
