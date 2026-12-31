#!/usr/bin/env python3
"""Compile a use of every pxd declaration against an installed PCL.

Usage:
    python pxdgen/check_pcl.py                 # the PCL it finds
    python pxdgen/check_pcl.py --include DIR   # another one (repeatable)
    python pxdgen/check_pcl.py --only filters  # one pxd subpackage

The mirror headers claim that a name exists on a type; cython believes it,
and only a wrapper that calls it makes the C++ compiler look. This calls
them all: one C++ function per method, constructor, field, function and
enumerator, syntax-checked only (nothing is linked or run). Templates are
instantiated with the types the wrappers use.

Exit status 1 if a declaration does not fit PCL, 2 if nothing was checked.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

from generate import load_all

from cppast2autopxd import ir
from cppast2autopxd.generator import generate_job

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")

# For a template no wrapper instantiates by name.
DEFAULTS = {
    "PointNT": "Normal", "NormalT": "Normal", "PointLT": "Label",
    "PointLabelT": "Label", "GradientT": "IntensityGradient",
    "PointOutT": "Normal",
}
# Where that is not good enough: the class needs these members.
INSTANTIATIONS = {
    "BOARDLocalReferenceFrameEstimation":
        ["PointXYZ", "Normal", "ReferenceFrame"],
    "FLARELocalReferenceFrameEstimation":
        ["PointXYZ", "Normal", "ReferenceFrame"],
    "SHOTLocalReferenceFrameEstimation": ["PointXYZ", "ReferenceFrame"],
    "SHOTLocalReferenceFrameEstimationOMP": ["PointXYZ", "ReferenceFrame"],
    "HarrisKeypoint2D": ["PointXYZI", "PointXYZI"],
    "IterativeClosestPointWithNormals": ["PointNormal", "PointNormal"],
}
# Headers that PCL's own forget (see .claude/rules/pipeline.md).
PRELUDE = """\
#include <cstdio>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>
#include <pcl/point_types.h>
#include <pcl/common/io.h>
#include <pcl/common/point_tests.h>
#include <pcl/search/kdtree.h>
#include <pcl/compat/feature_types.h>
"""
HELPERS = """\
template <class T> T& any();
template <class T> void same(T*);
"""


def include_dirs():
    """PCL's include directory and those it needs, or [] without a PCL."""
    prefixes = [os.environ.get(v) for v in ("PCL_ROOT", "CONDA_PREFIX")]
    prefixes += ["/usr", "/usr/local", "/opt/homebrew"]
    for prefix in filter(None, prefixes):
        found = sorted(glob.glob(os.path.join(prefix, "include", "pcl-*")))
        if found:
            include = os.path.join(prefix, "include")
            needed = ["eigen3", "ni", "openni2", "libusb-1.0", "vtk*"]
            return [found[-1], *(d for n in needed for d in sorted(
                glob.glob(os.path.join(include, n)))), include]
    return []


def _split(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch in "[(") - (ch in "])")
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return parts + ([cur.strip()] if cur.strip() else [])


class Wrappers:
    """The template arguments the hand-written wrappers use."""

    def __init__(self):
        files = glob.glob(os.path.join(SRC, "pcl", "*.p[yx][xd]"))
        self.text = ""
        for name in sorted(files):
            with open(name, encoding="utf-8") as fh:
                self.text += fh.read()

    def arguments(self, cls):
        if cls.name in INSTANTIATIONS:
            return INSTANTIATIONS[cls.name]
        params = [p.split("=")[0] for p in cls.template_params]
        # `cimport VoxelGrid as cVoxelGrid`
        for m in re.finditer(rf"\bc?{cls.name}\[([\w, \n]+)\]", self.text):
            args = _split(m.group(1))
            # not another template parameter or a fused type
            if len(args) == len(params) and all(
                    a[0].isupper() and not re.search(r"(T|Source|Target)$", a)
                    for a in args):
                return args
        return [DEFAULTS.get(p, "PointXYZ") for p in params]


def _namespaces(module, names):
    """{name: qualified C++ name} for names cimported from a committed pxd."""
    path = os.path.join(SRC, *module.split(".")) + ".pxd"
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    found, namespace = {}, ""
    for line in text.splitlines():
        m = re.match(r'cdef extern from "[^"]*"(?: namespace "([^"]*)")?', line)
        if m:
            namespace = m.group(1) or ""
        m = re.match(r"    (?:cdef|ctypedef) .*?(\w+)(?:\[.*\]|\(.*\))?:?$", line)
        if m and m.group(1) in names:
            found[m.group(1)] = f"{namespace}::{m.group(1)}"
    return found


class Unit:
    """The C++ for one header job."""

    def __init__(self, job, module, cimports, wrappers):
        self.job, self.module, self.wrappers = job, module, wrappers
        self.std = set()
        for m in re.finditer(r"from libcpp\S* cimport (\w+)", cimports):
            if m.group(1) != "bool":
                self.std.add(m.group(1))
        self.imported = {}
        for m in re.finditer(r"from (pcl\.pxd\S*) cimport (.+)", cimports):
            self.imported.update(_namespaces(m.group(1), _split(m.group(2))))
        self.items = []  # (what, code)
        self.skipped = []

    # -- types
    def cpp(self, text, scope):
        """A Cython type expression as C++."""
        text = text.replace("[", "<").replace("]", ">").replace(".", "::")

        def word(m):
            w = m.group(0)
            if text[:m.start()].endswith("::"):
                return w
            return scope.get(w) or self.imported.get(w) or (
                f"std::{w}" if w in self.std else w)

        return re.sub(r"[A-Za-z_]\w*", word, text)

    def argument(self, p, scope):
        if p.raw:
            return "nullptr"
        t = self.cpp(p.type, scope).rstrip("& ")
        if p.array_dims:
            t += "*" if len(p.array_dims) == 1 else (
                "(*)" + "".join(f"[{d}]" for d in p.array_dims[1:]))
        return f"any<{t}>()"

    def calls(self, params, scope):
        """Argument lists: complete, and without the defaulted ones."""
        params = [p for p in params if p.type != "..."]
        args = [self.argument(p, scope) for p in params]
        required = sum(not p.has_default for p in params)
        return [", ".join(args[:n]) for n in range(required, len(args) + 1)]

    # -- declarations
    def add(self, what, code):
        self.items.append((what, code))

    def invoke(self, what, callee, fn, scope):
        ret = self.cpp(fn.return_type, scope)
        for args in self.calls(fn.params, scope):
            call = f"{callee}({args})"
            self.add(what, f"{call};" if ret == "void" else f"{ret} r = {call};")

    def enum(self, e, qualifier):
        prefix = qualifier + (f"{e.name}::" if e.is_scoped else "")
        for item in e.items:
            # libclang reads 0 for an enumerator inside a class template
            value = "" if item.value is None or "<" in qualifier else (
                f" static_assert((long long)({prefix}{item.name}) == "
                f"(long long)({item.value}), \"another value\");")
            self.add(f"{prefix}{item.name}",
                     f"(void)(long long)({prefix}{item.name});{value}")

    def cls(self, c, qualifier, scope):
        name = f"{qualifier}{c.name}"
        scope = dict(scope)
        if c.template_params:
            args = self.wrappers.arguments(c)
            names = [p.split("=")[0] for p in c.template_params]
            scope.update(zip(names, (
                "pclcompat::" + a if a.startswith("Histogram")
                else self.cpp(a, {}) for a in args)))
            name += "<" + ", ".join(scope[n] for n in names) + ">"
        for member in [*c.typedefs, *c.enums, *c.nested_classes]:
            if member.name:
                scope[member.name] = f"{name}::{member.name}"
        for t in c.typedefs:
            self.add(f"{name}::{t.name}", f"same<{name}::{t.name}>(nullptr);")
        for e in c.enums:
            self.enum(e, f"{name}::")
        for n in c.nested_classes:
            if n.name:
                self.cls(n, f"{name}::", scope)
        for k in c.constructors:
            for args in self.calls(k.params, scope):
                self.add(f"{name}({args})", f"new {name}({args});")
        obj = f"any<{name}>()"
        for f in c.fields:
            if f.raw:
                self.skipped.append(f"{name}::{f.name}")
                continue
            dims = "".join(f"[{d}]" for d in f.array_dims)
            t = self.cpp(f.type, scope)
            if t.startswith("std::vector<"):
                # Elements are what a wrapper reads and writes; the
                # allocator (PointCloud::points) and the integer type
                # (Vertices::vertices before 1.12) differ.
                self.add(f"{name}::{f.name}",
                         f"auto& v = {obj}.{f.name}; "
                         f"{t} r(v.begin(), v.end()); "
                         f"v.assign(r.begin(), r.end());")
                continue
            declarator = f"(*p){dims}" if dims else "*p"
            self.add(f"{name}::{f.name}", f"{t} {declarator} = &{obj}.{f.name};")
        for m in c.methods:
            if m.template_params or m.name.startswith("operator "):
                self.skipped.append(f"{name}::{m.name}")
                continue
            self.invoke(f"{name}::{m.name}", f"{obj}.{m.name}", m, scope)

    def build(self):
        for block in self.module.blocks:
            ns = f"{block.namespace}::" if block.namespace else "::"
            for e in block.entities:
                if isinstance(e, ir.Class):
                    self.cls(e, ns, {})
                elif isinstance(e, ir.Enum):
                    self.enum(e, ns)
                elif isinstance(e, ir.Function) and not e.template_params:
                    self.invoke(ns + e.name, ns + e.name, e, {})
                elif isinstance(e, ir.Variable):
                    self.add(ns + e.name, f"(void)&{ns}{e.name};")
                elif isinstance(e, ir.Typedef):
                    self.add(ns + e.name, f"same<{ns}{e.name}>(nullptr);")
                elif isinstance(e, ir.Function):
                    self.skipped.append(ns + e.name)
        return self


def check(units, includes, compiler):
    """Compile *units* as one file: [(pxd, declaration, message)]."""
    headers = dict.fromkeys(u.module.extern_from for u in units)
    code = PRELUDE + "".join(f"#include <{h}>\n" for h in headers) + HELPERS
    lines = code.splitlines()
    owner = {}
    for i, u in enumerate(units):
        using = dict.fromkeys(
            ["pcl"] + [b.namespace for b in u.module.blocks if b.namespace])
        lines.append(f"namespace check_{i} {{")
        lines += [f"using namespace {ns};" for ns in using]
        for j, (what, body) in enumerate(u.items):
            lines.append(f"void t{j}() {{ {body} }}")
            owner[len(lines)] = (u, what)
        lines.append("}")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "check_pcl.cpp")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        limit = "-ferror-limit=0" if "clang" in _version(compiler) else (
            "-fmax-errors=0")
        proc = subprocess.run(
            [compiler, "-std=c++17", "-fsyntax-only", "-w", limit,
             *[a for d in [SRC, *includes] for a in ("-I", d)], path],
            capture_output=True, text=True, errors="replace",
            env={**os.environ, "LC_ALL": "C"})
    problems, context, waiting = {}, None, None
    for line in proc.stderr.splitlines():
        m = re.match(r"(.*?):(\d+):(?:\d+:)?\s*(.*)", line)
        if not m:
            continue
        here = owner.get(int(m.group(2))) if m.group(1) == path else None
        text = m.group(3)
        if re.match(r"(fatal )?error:", text):
            where = here or context
            if where:
                problems.setdefault(where, text)
                waiting = None
            else:
                waiting = text
                problems[(None, line)] = text
                last = (None, line)
            context = None
        elif here and "required from here" in text:       # gcc, before
            context = here
        elif here and waiting and "requested here" in text:   # clang, after
            problems.pop(last, None)
            problems.setdefault(here, waiting)
            waiting = None
    if proc.returncode and not problems:
        problems[(None, compiler)] = proc.stderr[-2000:]
    return [(os.path.relpath(u.job.output, SRC) if u else "?", what, text)
            for (u, what), text in problems.items()]


def _version(compiler):
    return subprocess.run([compiler, "--version"], capture_output=True,
                          text=True).stdout.lower()


def _check_group(group, includes, compiler):
    """Generate and compile one pxd subpackage (in a worker process)."""
    cfg, wrappers = load_all(), Wrappers()
    units, missing = [], []
    for job in cfg.headers:
        if _group(job) != group:
            continue
        # A header this PCL lacks (built without VTK, or an older version)
        if job.extern_from and not any(
                os.path.exists(os.path.join(d, job.extern_from))
                for d in [SRC, *includes]):
            missing.append(job.extern_from)
            continue
        result = generate_job(cfg, job)
        units.append(Unit(job, result.module, result.text, wrappers).build())
    units = [u for u in units if u.items]
    return (sum(len(u.items) for u in units),
            check(units, includes, compiler) if units else [],
            [s for u in units for s in u.skipped], missing)


def _group(job):
    rel = os.path.relpath(job.output, os.path.join(SRC, "pcl", "pxd"))
    return os.path.dirname(rel) or "."


def run(includes, only=(), compiler=None):
    """(declarations checked, problems, names left out, headers missing)."""
    compiler = compiler or shutil.which("g++") or shutil.which("clang++")
    groups = [_group(job) for job in load_all().headers]
    # the largest first, so that it does not end up alone at the end
    groups = [g for g in sorted(set(groups), key=groups.count, reverse=True)
              if not only or g in only]
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(_check_group, groups, [includes] * len(groups),
                              [compiler] * len(groups)))
    return (sum(p[0] for p in parts),
            *(sorted(x for p in parts for x in p[i]) for i in (1, 2, 3)))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include", action="append", default=[], metavar="DIR")
    ap.add_argument("--only", action="append", default=[], metavar="GROUP")
    ap.add_argument("--compiler")
    args = ap.parse_args(argv)
    includes = args.include or include_dirs()
    if not includes:
        print("error: no PCL found; set PCL_ROOT or pass --include",
              file=sys.stderr)
        return 2
    count, problems, skipped, missing = run(includes, args.only, args.compiler)
    for header in missing:
        print(f"not in this PCL: {header}")
    for pxd, what, text in problems:
        print(f"{pxd}: {what}\n    {text}")
    print(f"{count} uses checked, {len(problems)} do not fit, "
          f"{len(skipped)} templates and function pointers left out")
    return 1 if problems else 0 if count else 2


if __name__ == "__main__":
    sys.exit(main())
