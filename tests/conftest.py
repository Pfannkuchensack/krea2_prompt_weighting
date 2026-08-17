"""Make the pack importable as a package for the tests.

InvokeAI loads the pack by file path at runtime, so it is not on `sys.path` here. Adding the parent
directory lets the tests import it under its directory name, exactly as InvokeAI names it.
"""

import sys
from pathlib import Path

_PACK_DIR = Path(__file__).resolve().parent.parent
if str(_PACK_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_PACK_DIR.parent))

PACK_NAME = _PACK_DIR.name
