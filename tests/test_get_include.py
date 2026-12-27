"""What another project needs to cimport the installed package's pxd files."""
import pathlib
import re

import pytest

pcl = pytest.importorskip("pcl")


def _includes(path, pattern):
    return set(re.findall(pattern, path.read_text(encoding="utf-8")))


def test_every_header_the_shipped_pxd_name_is_installed():
    root = pathlib.Path(pcl.get_include())
    named = set()
    for pxd in (root / "pcl").rglob("*.pxd"):
        named |= _includes(pxd, r'cdef extern from "(pcl/compat/[^"]+)"')
    assert named, "no shipped pxd names a compat header"
    # The shims include each other as well.
    todo = sorted(named)
    while todo:
        header = root / todo.pop()
        assert header.is_file(), header
        for name in _includes(header, r'#include [<"](pcl/compat/[^">]+)'):
            if name not in named:
                named.add(name)
                todo.append(name)
