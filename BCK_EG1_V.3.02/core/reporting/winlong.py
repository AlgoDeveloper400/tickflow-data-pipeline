"""Windows long-path safety for every chart/CSV this engine's Python reporting
scripts write.

Deeply nested output paths (rolling-validation combined/out-of-sample charts
especially, now with {strategy_name} folder nesting on top -- see
core/config/config_loader.py) cross Windows' classic 260-character MAX_PATH
limit as soon as the strategy name or any other path segment grows even a
little. matplotlib's savefig() and pandas' to_csv() both eventually reach a
plain builtins.open(path, "w+b")/CreateFileW call that rejects any path over
that limit with a bare "FileNotFoundError: [Errno 2] No such file or
directory" -- an outright confusing error for something that's really a path
length problem in a directory that does exist.

This has already broken chart output twice for two different exact reasons
(shutil.move's CopyFile2 call in core/reporting/combined_outputs.py first,
then matplotlib's savefig() itself once a longer strategy name pushed the
same class of path a little further over the limit) -- see
project_output_structure_parity.md / feedback_windows_max_path_output_nesting.md
in memory. Patching every individual call site by hand is exactly how the
second breakage happened: this module exists so nobody has to remember to do
that again, for any future strategy name or output-path change.

Usage: import this module once, near the top of any script that is itself
invoked as a process entry point (not a library module other scripts import)
-- e.g. `import core.reporting.winlong` before any chart/CSV gets written.
Importing it is enough; it patches matplotlib.figure.Figure.savefig and
pandas.DataFrame.to_csv at import time so every call anywhere in that
process, including through library modules that don't import this file
themselves, is covered.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PATCHED = False


def winlong(path) -> str:
    """The '\\\\?\\' extended-length prefix so Win32 file APIs accept paths
    over the classic 260-char MAX_PATH. No-op on non-Windows, and on an
    already-prefixed or UNC ('\\\\server\\share\\...') path."""
    if sys.platform != "win32":
        return str(path)
    resolved = str(Path(path).resolve())
    if resolved.startswith("\\\\"):
        return resolved
    return "\\\\?\\" + resolved


def patch_long_paths() -> None:
    """Idempotent -- safe to import this module from more than one entry
    point in the same process."""
    global _PATCHED
    if _PATCHED or sys.platform != "win32":
        _PATCHED = True
        return

    import matplotlib.figure
    import pandas as pd

    _orig_savefig = matplotlib.figure.Figure.savefig

    def _savefig(self, fname, *args, **kwargs):
        # Only str/Path filenames go to disk -- a file-like object (BytesIO,
        # etc.) has no path to fix and must pass through untouched.
        if isinstance(fname, (str, Path)):
            fname = winlong(fname)
        return _orig_savefig(self, fname, *args, **kwargs)

    matplotlib.figure.Figure.savefig = _savefig

    _orig_to_csv = pd.DataFrame.to_csv

    def _to_csv(self, path_or_buf=None, *args, **kwargs):
        if isinstance(path_or_buf, (str, Path)):
            path_or_buf = winlong(path_or_buf)
        return _orig_to_csv(self, path_or_buf, *args, **kwargs)

    pd.DataFrame.to_csv = _to_csv

    _PATCHED = True


patch_long_paths()
