"""Root package shim forwarding `import synth` and `python -m synth` to `src/synth/`."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

_REAL_PKG_DIR = os.path.join(_SRC_DIR, "synth")
__path__ = [_REAL_PKG_DIR]

_real_init = os.path.join(_REAL_PKG_DIR, "__init__.py")
with open(_real_init, "r", encoding="utf-8") as _f:
    exec(compile(_f.read(), _real_init, "exec"), globals())
