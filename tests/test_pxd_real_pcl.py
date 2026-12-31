"""Every generated declaration against the installed PCL (pxdgen/check_pcl.py).

Needs cppast2autopxd, a C++ compiler and PCL's headers, but not the built
extension. Skipped where one of them is missing; CI's pxd-real-pcl job has
them all, for the oldest supported PCL and the newer ones.
"""

import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pxdgen"))

pytest.importorskip("cppast2autopxd", reason="cppast2autopxd not installed")
check_pcl = pytest.importorskip("check_pcl")

COMPILER = shutil.which("g++") or shutil.which("clang++")
INCLUDES = check_pcl.include_dirs()
pytestmark = [
    pytest.mark.skipif(COMPILER is None, reason="no C++ compiler"),
    pytest.mark.skipif(not INCLUDES, reason="no PCL headers"),
]


def test_every_declaration_fits_pcl():
    count, problems, _, _ = check_pcl.run(INCLUDES, compiler=COMPILER)
    assert count > 2000
    assert not problems, "\n".join(": ".join(p) for p in problems)


def test_the_check_sees_a_wrong_declaration(tmp_path):
    """A field, a method, an argument and a constant PCL does not have."""
    from cppast2autopxd.config import GeneratorConfig, HeaderJob
    from cppast2autopxd.generator import generate_job

    header = tmp_path / "vertices.h"
    header.write_text("""
namespace pcl {
template <typename PointT> class PassThrough {
public:
    PassThrough();
    void setFilterLimits(float low, float high);
    void setFilterLimits(float only);
    int noSuchMethod();
};
struct PointXYZ { float x; int y; float w; };
enum NormType { L1, L2 = 7 };
}
""")
    job = HeaderJob(path=str(header), extern_from="pcl/filters/passthrough.h",
                    output=str(tmp_path / "x.pxd"), namespaces=["pcl"])
    result = generate_job(GeneratorConfig(headers=[job]), job)
    unit = check_pcl.Unit(job, result.module, result.text,
                          check_pcl.Wrappers()).build()
    problems = check_pcl.check([unit], INCLUDES, COMPILER)
    wrong = sorted(what.split("::", 1)[1] for _, what, _ in problems)
    assert wrong == ["L2", "PassThrough<PointXYZ>::noSuchMethod",
                     "PassThrough<PointXYZ>::setFilterLimits",
                     "PointXYZ::w", "PointXYZ::y"]
