#!/usr/bin/env python
"""Render offline visualizations from a recorded world."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reality_view.export.scene_renderer import main

if __name__ == "__main__":
    raise SystemExit(main())
