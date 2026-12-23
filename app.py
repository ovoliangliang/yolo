"""GVision 2.0 desktop entrypoint.

Usage:
    python app.py
    python app.py --self-test
    python app.py --image path\to\image.jpg --mode auto

The application code lives under gvision/ui/; command-line data/training tools live
under tools/; trained assets live under models/, runs/, reports/ and data/datasets/.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gvision.ui.desktop_app import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
