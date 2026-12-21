#!/usr/bin/env python3
"""CLI entrypoint to reproduce all QH Align simulation tables (Main Paper & Supplement)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.tables import cli_main

if __name__ == "__main__":
    cli_main()
