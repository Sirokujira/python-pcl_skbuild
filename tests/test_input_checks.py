"""Runtime tests for input PCL does not check itself: NaN points, empty
clouds and inputs that were never set must raise, not end the process.

Without the checks most of these abort or segfault, so a regression shows
as the test run dying, not as a failed assertion.

Skipped when the package is not built (requires PCL at build time):
pip install . && pytest tests/
"""

import numpy as np
import pytest

pcl = pytest.importorskip(
    "pcl", reason="pcl package not built (requires PCL; pip install .)"
)

BAD_ROW = 7


@pytest.fixture(scope="module")
def points():
    return np.random.RandomState(0).rand(300, 3).astype(np.float32)


@pytest.fixture(scope="module")
def full(points):
    return pcl.PointCloud(points)


@pytest.fixture(scope="module")
def holed(points):
    """The same points, one of them NaN."""
    values = points.copy()
    values[BAD_ROW] = np.nan
    return pcl.PointCloud(values)


@pytest.fixture(scope="module")
def all_nan(points):
    return pcl.PointCloud(np.full_like(points, np.nan))


def _normals(n):
    values = np.zeros((n, 4), np.float32)
    values[:, 2] = 1.0
    cloud = pcl.PointCloud_Normal()
    cloud.from_array(values)
    return cloud


def _oriented(cloud):
    out = pcl.PointCloud_PointNormal()
    out.from_xyz_and_normals(cloud, _normals(cloud.size))
    return out


def _coloured(cloud):
    """The points as XYZRGBA, colours varying (GICP6D matches on both)."""
    xyz = cloud.to_array()
    rgba = np.random.RandomState(2).randint(0, 255, (len(xyz), 4))
    out = pcl.PointCloud_PointXYZRGBA()
    out.from_rgba_array(xyz, rgba.astype(np.uint8))
    return out


# --- is_dense ---------------------------------------------------------------


def test_is_dense_follows_the_points(points):
    cloud = pcl.PointCloud(points)
    assert cloud.is_dense
    values = points.copy()
    values[3, 1] = np.inf
    cloud.from_array(values)
    assert not cloud.is_dense
    cloud.from_array(points)
    assert cloud.is_dense
    cloud.from_list([[0.0, float("nan"), 0.0]])
    assert not cloud.is_dense


@pytest.mark.parametrize("name, width", [
    ("PointCloud_PointXYZI", 4),
    ("PointCloud_PointXYZRGB", 4),
    ("PointCloud_PointXYZRGBA", 4),
    ("PointCloud_PointNormal", 7),
    ("PointCloud_PointWithViewpoint", 6),
])
def test_typed_clouds_drop_their_nan_points(name, width):
    values = np.ones((10, width), np.float32)
    values[:, 0] = np.arange(10)
    cloud = getattr(pcl, name)()
    cloud.from_array(values)
    assert cloud.is_dense
    values[4, 0] = np.nan
    cloud.from_array(values)
    assert not cloud.is_dense
    clean, kept = cloud.remove_nan()
    assert list(kept) == [0, 1, 2, 3, 5, 6, 7, 8, 9]
    assert clean.is_dense
    np.testing.assert_array_equal(clean.to_array()[:, 0], kept)


# --- search -----------------------------------------------------------------


@pytest.mark.parametrize("name", ["KdTreeFLANN", "FlannSearch"])
def test_search_needs_a_finite_point(name, all_nan):
    tree = getattr(pcl, name)()
    for cloud in (pcl.PointCloud(), all_nan):
        with pytest.raises(ValueError, match="finite"):
            tree.set_InputCloud(cloud)


def test_kdtree_without_input_raises(full):
    with pytest.raises(RuntimeError, match="set_InputCloud"):
        pcl.KdTreeFLANN().nearest_k_search_for_cloud(full, 1)


@pytest.mark.parametrize("name", ["KdTreeFLANN", "FlannSearch",
                                  "BruteForceSearch"])
def test_search_refuses_a_nan_query(name, full, holed):
    tree = getattr(pcl, name)()
    tree.set_InputCloud(full)
    with pytest.raises(ValueError, match="1 of 300"):
        tree.nearest_k_search_for_cloud(holed, 2)
    with pytest.raises(ValueError, match="1 of 300"):
        tree.radius_search_for_cloud(holed, 0.1, 5)


def test_kdtree_skips_nan_points_in_its_own_cloud(points, holed):
    tree = pcl.KdTreeFLANN()
    tree.set_InputCloud(holed)
    ind, _ = tree.nearest_k_search_for_cloud(pcl.PointCloud(points), 1)
    assert BAD_ROW not in ind
    assert (ind[:BAD_ROW, 0] == np.arange(BAD_ROW)).all()


def test_octree_voxel_search_outside_the_tree(full, all_nan):
    tree = pcl.OctreePointCloudSearch(0.1)
    with pytest.raises(RuntimeError):
        tree.add_points_from_input_cloud()
    tree.set_InputCloud(full)
    tree.add_points_from_input_cloud()
    assert tree.voxel_search(pcl.PointCloud([[50.0, 50.0, 50.0]]), 0) == []
    assert tree.voxel_search(pcl.PointCloud([[-50.0, 0.0, 0.0]]), 0) == []


# --- segmentation, surface, features ----------------------------------------


def test_clustering_refuses_nan_points(full, holed):
    ec = holed.make_EuclideanClusterExtraction()
    ec.set_ClusterTolerance(0.1)
    with pytest.raises(ValueError, match="remove_nan"):
        ec.Extract()
    clean, _ = holed.remove_nan()
    ec = clean.make_EuclideanClusterExtraction()
    ec.set_ClusterTolerance(0.2)
    ec.set_MinClusterSize(1)
    assert sum(len(c) for c in ec.Extract()) == 299


def test_concave_hull_refuses_nan_points(holed):
    hull = holed.make_ConcaveHull()
    hull.set_Alpha(0.5)
    with pytest.raises(ValueError, match="1 of 300"):
        hull.reconstruct()


def test_triangulation_refuses_nan_points(holed):
    mesher = pcl.GreedyProjectionTriangulation()
    mesher.set_InputCloud(holed, _normals(300))
    with pytest.raises(ValueError, match="1 of 300"):
        mesher.reconstruct()


def test_esf_refuses_collinear_points():
    line = np.zeros((50, 3), np.float32)
    line[:, 0] = np.arange(50)
    # PCL draws triples until one is not collinear: forever, here.
    with pytest.raises(ValueError, match="one line"):
        pcl.PointCloud(line).make_ESFEstimation().compute()


# --- filters ----------------------------------------------------------------


def test_model_outlier_removal_checks_its_setup(full):
    f = pcl.ModelOutlierRemoval(full)
    f.set_Threshold(0.1)
    with pytest.raises(RuntimeError, match="set_ModelType"):
        f.filter()
    with pytest.raises(ValueError, match="no model"):
        f.set_ModelType(pcl.SACMODEL_STICK)
    f.set_ModelType(pcl.SACMODEL_PLANE)
    f.set_ModelCoefficients([0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="4 coefficients"):
        f.filter()
    f.set_ModelCoefficients([0.0, 0.0, 1.0, 0.0])
    assert (f.filter().to_array()[:, 2] <= 0.1).all()
    f.set_ModelType(pcl.SACMODEL_NORMAL_PLANE)
    with pytest.raises(RuntimeError, match="normals"):
        f.filter()
    f.set_InputNormals(_normals(3))
    with pytest.raises(ValueError, match="3 normals"):
        f.filter()


# --- registration -----------------------------------------------------------


@pytest.mark.parametrize("name", ["IterativeClosestPoint",
                                  "IterativeClosestPointNonLinear",
                                  "GeneralizedIterativeClosestPoint",
                                  "GeneralizedIterativeClosestPoint6D"])
def test_registration_refuses_bad_clouds(name, full, holed, all_nan):
    if name.endswith("6D"):
        full, holed, all_nan = map(_coloured, (full, holed, all_nan))
    reg = getattr(pcl, name)()
    run = getattr(reg, "gicp" if "Generalized" in name else
                  "icp_nl" if name.endswith("NonLinear") else "icp")
    with pytest.raises(ValueError, match="1 of 300"):
        run(holed, full)
    with pytest.raises(ValueError):
        run(full, all_nan)
    assert run(full, full)[0]


def test_icp_with_normals_refuses_a_lone_plane():
    """Two scans of one floor: the 6 x 6 system has no inverse, and PCL
    went on with a NaN pose into a failed assertion."""
    axis = np.linspace(0, 1, 20)
    floor = np.stack(np.meshgrid(axis, axis, [0.0]), -1).reshape(-1, 3)
    floor = floor.astype(np.float32)
    icp = pcl.IterativeClosestPointWithNormals()
    source = _oriented(pcl.PointCloud(floor))
    target = _oriented(pcl.PointCloud(floor + np.float32([0, 0, 0.05])))
    with pytest.raises(RuntimeError, match="six degrees of freedom"):
        icp.icp(source, target)


def test_correspondences_skip_nan_targets(full, holed):
    pairs, _ = pcl.estimate_correspondences(full, holed)
    assert BAD_ROW not in pairs[:, 1]
    with pytest.raises(ValueError, match="source"):
        pcl.estimate_correspondences(holed, full)


def test_kfpcs_requires_delta(full):
    with pytest.raises(RuntimeError, match="set_Delta"):
        pcl.KFPCSInitialAlignment().align(full, full)


def test_pairs_outside_the_clouds_are_refused(full):
    distances = np.zeros(3, np.float32)
    for bad in (300, -1):
        pairs = np.array([[0, 0], [1, 1], [2, bad]])
        with pytest.raises(IndexError, match="outside the clouds"):
            pcl.estimate_transformation(full, full, pairs)
        with pytest.raises(IndexError, match="outside the clouds"):
            pcl.reject_var_trimmed(full, full, pairs, distances)


def test_var_trimmed_keeps_the_closest_pairs(points):
    """PCL's class kept the FIRST pairs of the list, all 60 bad ones."""
    moved = points + np.random.RandomState(1).normal(
        0, 0.002, points.shape).astype(np.float32)
    moved[:60] += 0.5
    pairs = np.column_stack([np.arange(300)] * 2)
    d = np.sum((points - moved) ** 2, axis=1).astype(np.float32)
    kept, _, trimmed, factor = pcl.reject_var_trimmed(
        pcl.PointCloud(points), pcl.PointCloud(moved), pairs, d)
    assert kept[:, 0].min() >= 60
    assert 200 <= len(kept) <= 240
    assert len(kept) == round(factor * 300)
    assert trimmed == pytest.approx(d[kept[:, 0]].max(), rel=1e-4)
    # Exact pairs: every score is 0 for the good ones, and all are kept.
    moved = points.copy()
    moved[:60] += 0.5
    kept, *_ = pcl.reject_var_trimmed(
        pcl.PointCloud(points), pcl.PointCloud(moved), pairs, d)
    np.testing.assert_array_equal(kept[:, 0], np.arange(60, 300))
    empty = np.zeros((0, 2), np.int32), np.zeros(0, np.float32)
    kept, *_ = pcl.reject_var_trimmed(
        pcl.PointCloud(points), pcl.PointCloud(moved), *empty)
    assert len(kept) == 0


# --- recognition, tracking, meshes, the rest --------------------------------


def test_shape_model_refuses_too_little_to_learn_from(points):
    ism = pcl.ImplicitShapeModelEstimation()
    ism.add_TrainingCloud(pcl.PointCloud(points[:3]), _normals(3), 0)
    with pytest.raises(RuntimeError, match="two descriptors"):
        ism.train()


def test_tracker_refuses_a_nan_reference(holed):
    tracker = pcl.ParticleFilterTracker()
    with pytest.raises(ValueError, match="1 of 300"):
        tracker.set_ReferenceCloud(holed)
    with pytest.raises(RuntimeError):
        tracker.get_AlignedReference()


def test_hypotheses_need_a_finite_scene(all_nan):
    with pytest.raises(ValueError, match="finite"):
        pcl.GreedyVerification().set_SceneCloud(all_nan)


def test_hog_refuses_a_nan_image():
    image = np.zeros((32, 32, 3), np.float32)
    image[4, 4] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        pcl.hog(image)


@pytest.mark.skipif(not hasattr(pcl, "MeshSmoothingLaplacianVTK"),
                    reason="PCL without VTK")
def test_vtk_meshes_refuse_a_repeated_vertex(full):
    with pytest.raises(ValueError, match="twice"):
        pcl.MeshSmoothingLaplacianVTK().process(full, [(0, 1, 1)])


@pytest.mark.skipif(not hasattr(pcl, "OutofcoreOctree"),
                    reason="PCL without outofcore")
def test_outofcore_needs_create_or_open():
    with pytest.raises(RuntimeError, match="create"):
        pcl.OutofcoreOctree().depth
