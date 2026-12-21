#!/usr/bin/env python3
"""CLI entrypoint to generate QH Align simulation figures (Main Fig. 3 and Fig. 6)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.figures import cli_main

if __name__ == "__main__":
    cli_main()
