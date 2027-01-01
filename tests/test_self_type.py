"""A method called through its class checks what it is given as `self`."""
import importlib
import inspect
import pkgutil
import types

import pytest

pcl = pytest.importorskip("pcl")
if not hasattr(pcl, "PointCloud"):
    pytest.skip("extension not built", allow_module_level=True)


def _methods():
    for info in pkgutil.iter_modules(pcl.__path__):
        if info.ispkg or not info.name.startswith("_"):
            continue
        try:
            module = importlib.import_module("pcl." + info.name)
        except ImportError:  # an optional module
            continue
        for cls in vars(module).values():
            if not (isinstance(cls, type) and cls.__module__ == module.__name__):
                continue
            for name, method in vars(cls).items():
                if (callable(method) and not name.startswith("__") and
                        not isinstance(method, (staticmethod, classmethod))):
                    yield cls, name, method


def test_every_method_checks_self():
    # Looked at rather than called: a method that does not check crashes.
    methods = list(_methods())
    assert len(methods) > 1000
    unchecked = ["%s.%s" % (cls.__name__, name) for cls, name, method in methods
                 if not isinstance(method, types.MethodDescriptorType)]
    assert unchecked == []


def test_wrong_self_is_a_type_error():
    xyzi = pcl.PointCloud_PointXYZI()
    for wrong in (None, 3, xyzi):
        with pytest.raises(TypeError, match="to_array"):
            pcl.PointCloud.to_array(wrong)


def test_signatures_stay_visible():
    assert list(inspect.signature(pcl.PointCloud.transform).parameters) == [
        "self", "matrix"]
    assert inspect.signature(pcl.load).parameters["format"].default is None
