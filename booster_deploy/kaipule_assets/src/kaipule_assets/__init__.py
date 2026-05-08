"""kaipule_assets package."""

import pathlib

KAIPULE_ASSETS_DIR = str(pathlib.Path(__path__[0]).parents[1].resolve())

from . import motions

__all__ = ["KAIPULE_ASSETS_DIR", "motions"]
