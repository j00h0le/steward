"""Vercel entrypoint for the Steward API (see vercel.json).

Vercel installs the dependencies but does not install this repo's own packages,
so put them on the import path and point τ-bench at its bundled data first.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for path in (ROOT / "src", ROOT / "vendor" / "tau2-bench" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
os.environ.setdefault("TAU2_DATA_DIR", str(ROOT / "vendor" / "tau2-bench" / "data"))

from steward.api.app import app  # noqa: E402

__all__ = ["app"]
