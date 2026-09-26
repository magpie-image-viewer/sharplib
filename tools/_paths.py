# SPDX-License-Identifier: GPL-3.0-or-later
"""Locations of the r52 checkout and of the local data the research tools read and write.

Nothing here is a machine-specific path: every location comes from an environment variable, and only the
r52 checkout and the scratch directory have defaults.

    R52_REPO      the r52 checkout (default: the sibling directory ../r52 next to this r52-sharplib checkout)
    R52_RAWS      root of the CR3 raws (park1/100EOSR5/..., read only)
    R52_DATA      bulk work data: sharplib_work/, testsel/, testsel_work/, subject_cpu/, ...
    R52_BATCHES   root of newer CR3 batches (read only)
    R52_SCRATCH   scratch directory for temporary files (default: the system temporary directory)

A tool that needs a variable which is unset stops with a message naming it. Options that already exist
on a tool's command line (--repo, --frames, ...) keep working; their defaults are built from these
variables.
"""
import os
import tempfile

SHARPLIB_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

_HELP = {
    'R52_RAWS': 'the root directory of the CR3 raws (the one holding park1/100EOSR5/...)',
    'R52_DATA': 'the bulk work-data directory (the one holding sharplib_work/, testsel_work/, subject_cpu/, ...)',
    'R52_BATCHES': 'the root directory of the newer CR3 batches',
}


def _env(var):
    v = os.environ.get(var, '')
    if not v:
        raise SystemExit(f'{var} is not set: point it at {_HELP[var]}, e.g. export {var}=/path/to/dir')
    return v


def _join(root, parts):
    return os.path.join(root, *parts) if parts else root


def raws(*parts):
    """A path under R52_RAWS (the CR3 root)."""
    return _join(_env('R52_RAWS'), parts)


def data(*parts):
    """A path under R52_DATA (the bulk work data)."""
    return _join(_env('R52_DATA'), parts)


def batches(*parts):
    """A path under R52_BATCHES (the newer CR3 batches)."""
    return _join(_env('R52_BATCHES'), parts)


def scratch(*parts):
    """A path under R52_SCRATCH, or under the system temporary directory when it is unset."""
    return _join(os.environ.get('R52_SCRATCH') or tempfile.gettempdir(), parts)


def repo_default():
    """The r52 checkout: R52_REPO, else the sibling directory ../r52 (not checked, for option defaults)."""
    return os.environ.get('R52_REPO') or os.path.join(os.path.dirname(SHARPLIB_ROOT), 'r52')


def repo(path=None):
    """The r52 checkout, checked to exist: `path` (a --repo option) if given, else repo_default()."""
    p = path or repo_default()
    if not os.path.isdir(p):
        raise SystemExit(f'r52 checkout not found at {p}: set R52_REPO (or pass --repo) to the r52 checkout, '
                         'or clone it next to r52-sharplib as ../r52')
    return p
