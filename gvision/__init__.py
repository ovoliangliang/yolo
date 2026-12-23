"""GVision 2.0 — reusable industrial vision and research tools.

Core algorithms live at package top level (pipeline/preprocess/quality/geometry/
matching/visualize/router). Workflow services live under ``gvision.services``:
SQLite records/review, YOLO dataset EDA and Bad Case export. The native Tkinter
desktop workbench lives under ``gvision.ui.desktop_app`` and is launched by
``app.py`` at the project root.
"""

__version__ = "2.0.0"

__all__ = ["__version__"]
