"""Module execution entry point for python -m flue_cure_align."""

from __future__ import annotations

import sys
from typing import List, Optional

from flue_cure_align.cli import main


def run_module_cli(argv: Optional[List[str]] = None) -> int:
    """Invoke the flue_cure_align CLI and return its numeric status code."""
    return main(argv)


def entrypoint() -> None:
    """Exit the interpreter with the status code returned by the CLI."""
    raise SystemExit(run_module_cli())


if __name__ == "__main__":
    entrypoint()
