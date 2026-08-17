"""Krea-2 per-token prompt weighting (GPL-3.0).

This pack **overrides** four core Krea-2 nodes by registering under their type ids. That is deliberate:
the linear/canvas graph builders emit those ids directly, so a node under a new id would only be usable
from the workflow editor. InvokeAI logs `Overriding core node "..."` for each on startup.

Loading note: InvokeAI imports this file with `spec_from_file_location(pack_name, __init__.py)`. Because
the file is named `__init__.py`, the spec gets `submodule_search_locations`, so the pack is a real
package and relative imports work. (Verified on this install; a sibling pack here plays it safer and
loads modules by explicit path.)
"""

from .conditioning import register_safe_globals

# Must run before any node saves or loads a weighted conditioning.
register_safe_globals()

from . import nodes  # noqa: E402,F401 -- import last; registering the nodes replaces the core ones
