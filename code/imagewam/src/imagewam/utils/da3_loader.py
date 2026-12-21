"""Load Depth Anything 3 inside envs/torch_cu130 without installing anything.

`depth_anything_3.api` imports its export / pose-alignment helpers at module level, and
those pull in packages the training env does not have (pycolmap for COLMAP export, evo for
trajectory alignment, ...). Monocular depth inference never calls them, so for a WHITELIST
of such top-level packages we install an import hook that hands back placeholder modules:
`from evo.core.trajectory import PosePath3D` succeeds, and only CALLING the placeholder
raises. Anything not on the whitelist imports normally (a real missing dependency of the
inference path still fails loudly). The env itself is not touched (envs/torch_cu130 is
shared by live jobs).
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import types

DA3_SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                       "third_party", "depth-anything-3", "src"))
EXPORT_ONLY = {"pycolmap", "evo", "gsplat", "e3nn", "trimesh", "open3d", "moviepy", "plyfile"}


class _Placeholder:
    def __init__(self, name):
        self._name = name

    def __call__(self, *a, **k):
        raise RuntimeError("%s is a stub (export-only dependency of DA3, not installed)" % self._name)

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Placeholder("%s.%s" % (self._name, attr))

    def __mro_entries__(self, bases):            # `class X(stub.Base)` still defines a class
        return (object,)


class _StubModule(types.ModuleType):
    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Placeholder("%s.%s" % (self.__name__, attr))


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top not in EXPORT_ONLY:
            return None
        if importlib.machinery.PathFinder.find_spec(top) is not None and fullname == top:
            return None                           # genuinely installed: use the real one
        return importlib.util.spec_from_loader(fullname, self, is_package=True)

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__file__ = "<stub %s>" % spec.name
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


def import_da3():
    if DA3_SRC not in sys.path:
        sys.path.insert(0, DA3_SRC)
    if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
        sys.meta_path.append(_StubFinder())       # appended: real packages always win
    from depth_anything_3.api import DepthAnything3
    return DepthAnything3
