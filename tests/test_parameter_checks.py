"""Runtime tests for parameters PCL does not check itself: a value it
cannot work with must raise, not end the process or loop for ever.

Without the checks most of these abort, segfault or never return, so a
regression shows as the test run dying, not as a failed assertion.

Skipped when the package is not built (requires PCL at build time):
pip install . && pytest tests/
"""

import numpy as np
import pytest

pcl = pytest.importorskip(
    "pcl", reason="pcl package not built (requires PCL; pip install .)"
)

NAN, INF = float("nan"), float("inf")


@pytest.fixture(scope="module")
def cloud():
    return pcl.PointCloud(
        np.random.RandomState(0).rand(300, 3).astype(np.float32))


def _organized(grid):
    cloud = pcl.PointCloud()
    cloud.from_organized_array(grid.astype(np.float32))
    return cloud


@pytest.fixture(scope="module")
def image():
    """A 48 x 64 organized cloud of a gentle bump."""
    v, u = np.mgrid[0:48, 0:64].astype(np.float32)
    z = 2.0 + 0.1 * np.sin(u / 9) * np.cos(v / 7)
    grid = np.stack([(u - 32) * z / 60, (v - 24) * z / 60, z], axis=-1)
    return _organized(grid)


# --- NaN and infinity ------------------------------------------------------


@pytest.mark.parametrize("bad", [NAN, INF, 0.0, -1.0])
@pytest.mark.parametrize("make, setter", [
    (lambda: pcl.NormalDistributionsTransform(), "set_Resolution"),
    (lambda: pcl.FPCSInitialAlignment(), "set_Delta"),
    (lambda: pcl.KFPCSInitialAlignment(), "set_Delta"),
    (lambda: pcl.FastBilateralFilter(), "set_sigma_s"),
    (lambda: pcl.FastBilateralFilter(), "set_sigma_r"),
    (lambda: pcl.FastBilateralFilterOMP(), "set_sigma_s"),
    (lambda: pcl.FastBilateralFilterOMP(), "set_sigma_r"),
    (lambda: pcl.ShapeContext3DEstimation(), "set_RadiusSearch"),
    (lambda: pcl.ShapeContext3DEstimation(), "set_MinimalRadius"),
    (lambda: pcl.UniqueShapeContext(), "set_LocalRadius"),
    (lambda: pcl.NormalBasedSignatureEstimation(), "set_Scale"),
    (lambda: pcl.GFPFHEstimation(), "set_OctreeLeafSize"),
    (lambda: pcl.UnaryClassifier(), "set_FPFHRadiusSearch"),
    (lambda: pcl.GridProjection(), "set_Resolution"),
])
def test_sizes_must_be_positive_and_finite(make, setter, bad):
    with pytest.raises(ValueError):
        getattr(make(), setter)(bad)


@pytest.mark.parametrize("make, setter", [
    (lambda: pcl.PointCloud(np.zeros((9, 3), "f")).make_voxel_grid_filter(),
     "set_leaf_size"),
    (lambda: pcl.FlannSearch(pcl.PointCloud(np.ones((9, 3), "f"))),
     "set_Epsilon"),
])
def test_nan_does_not_pass_for_a_positive_number(make, setter):
    function = getattr(make(), setter)
    with pytest.raises(ValueError):
        function(*([NAN] * (3 if setter == "set_leaf_size" else 1)))


def test_constructors_refuse_infinite_sizes(cloud):
    for make in (pcl.OctreePointCloudSearch,
                 pcl.OctreePointCloudChangeDetector,
                 pcl.OctreePointCloudVoxelCentroid,
                 pcl.OctreePointCloudDensity,
                 pcl.OctreePointCloudOccupancy,
                 pcl.OctreePointCloudAdjacency,
                 pcl.VoxelGridOcclusionEstimation):
        for bad in (NAN, INF, 0.0):
            with pytest.raises(ValueError):
                make(bad)
    with pytest.raises(ValueError, match="point_resolution"):
        pcl.OctreePointCloudCompression(point_resolution=INF)


# --- cells too small for the points ----------------------------------------


@pytest.mark.parametrize("name", [
    "OctreePointCloudSearch", "OctreePointCloudChangeDetector",
    "OctreePointCloudVoxelCentroid", "OctreePointCloudDensity",
    "OctreePointCloudOccupancy", "OctreePointCloudPointVector",
    "OctreePointCloudSinglePoint", "OctreePointCloudAdjacency"])
def test_octree_voxels_must_not_be_lost_in_the_cloud(name, cloud):
    """PCL doubles the tree until the points are inside: never, here."""
    tree = getattr(pcl, name)(1e-30)
    with pytest.raises(ValueError, match="too small"):
        tree.set_InputCloud(cloud)
        tree.add_points_from_input_cloud()


def test_octree_far_from_the_origin():
    """1e9 away from the origin a 1e-6 voxel is below the coordinate's
    last digit, and close together does not help."""
    far = pcl.PointCloud(np.full((3, 3), 1e9, np.float32))
    tree = pcl.OctreePointCloudSearch(1e-9)
    with pytest.raises(ValueError, match="too small"):
        tree.set_InputCloud(far)
        tree.add_points_from_input_cloud()


def test_octree_occupied_voxels_and_boxes(cloud):
    tree = pcl.OctreePointCloudOccupancy(1e-6)
    tree.set_occupied_voxel_at_point((0, 0, 0))
    with pytest.raises(ValueError, match="too small"):
        tree.set_occupied_voxel_at_point((1e6, 0, 0))
    with pytest.raises(ValueError, match="too small"):
        pcl.OctreePointCloudOccupancy(
            1e-30).set_occupied_voxels_at_points_from_cloud(cloud)
    with pytest.raises(ValueError):
        pcl.OctreePointCloudDensity(1e-3).define_bounding_box(
            (0, 0, 0), (1e9, 1, 1))


def test_other_grids_must_not_be_too_fine(cloud, image):
    with pytest.raises(ValueError, match="too small"):
        pcl.VoxelGridOcclusionEstimation(1e-6).occluded_voxels(cloud)
    with pytest.raises(ValueError, match="too small"):
        pcl.apply_morphological_operator(cloud, 1e-20, pcl.MORPH_OPEN)
    bilateral = pcl.FastBilateralFilter(image)
    bilateral.set_sigma_r(1e-30)
    with pytest.raises(ValueError, match="too small"):
        bilateral.filter()
    gfpfh = pcl.GFPFHEstimation()
    gfpfh.set_InputCloud(cloud, np.ones(cloud.size, np.int64))
    gfpfh.set_OctreeLeafSize(1e-20)
    with pytest.raises(ValueError, match="too small"):
        gfpfh.compute()
    codec = pcl.OctreePointCloudCompression(
        pcl.MANUAL_CONFIGURATION, octree_resolution=1e-30)
    with pytest.raises(ValueError, match="too small"):
        codec.encode(cloud)


# --- feature searches ------------------------------------------------------


def test_features_need_exactly_one_search(cloud):
    """PCL logs both cases and returns no rows."""
    estimator = pcl.NormalEstimation(cloud)
    with pytest.raises(RuntimeError, match="no neighbourhood"):
        estimator.compute()
    estimator.set_KSearch(10)
    assert estimator.compute().shape == (cloud.size, 4)
    estimator.set_RadiusSearch(0.2)
    with pytest.raises(RuntimeError, match="both"):
        estimator.compute()
    estimator.set_KSearch(0)
    assert estimator.compute().shape == (cloud.size, 4)


def test_sac_normals_must_match_the_cloud(cloud):
    normals = pcl.PointCloud_Normal()
    normals.from_array(np.zeros((5, 4), np.float32))
    model = pcl.SampleConsensusModelCylinder(cloud)
    with pytest.raises(ValueError, match="one normal per point"):
        model.set_InputNormals(normals)


# --- stereo ----------------------------------------------------------------


def _stereo_pair(shift=0, width=96, height=40):
    rng = np.random.RandomState(3)
    texture = rng.randint(0, 256, (height, width + 32)).astype(np.uint8)
    return texture[:, :width].copy(), texture[:, shift:shift + width].copy()


@pytest.mark.parametrize("name", ["BlockBasedStereoMatching",
                                  "AdaptiveCostSOStereoMatching"])
@pytest.mark.parametrize("shift", [0, 1, 4, 8, 9])
def test_ratio_and_peak_filter_at_either_end_of_the_range(name, shift):
    """PCL's ratio filter searches a range that ends before it starts
    when the best disparity is the first or one of the last two."""
    left, right = _stereo_pair(shift)
    matcher = getattr(pcl, name)(max_disparity=10, radius=3)
    matcher.set_RatioFilter(20)
    matcher.set_PeakFilter(5)
    matcher.compute(left, right)
    disparity = matcher.get_DisparityMap()[6:-6, 24:-8]
    # disparity 0 and "no match" are the same value in PCL's map
    valid = disparity[np.isfinite(disparity)]
    if shift:
        assert valid.size > 0.9 * disparity.size
    assert np.abs(valid - shift).max(initial=0) <= 0.5


def test_stereo_arguments(cloud):
    left, right = _stereo_pair()
    block = pcl.BlockBasedStereoMatching(max_disparity=80, radius=9)
    with pytest.raises(ValueError, match="at least"):
        block.compute(left, right)
    with pytest.raises(ValueError, match="at least"):
        pcl.BlockBasedStereoMatching(max_disparity=8, radius=30).compute(
            left, right)
    with pytest.raises(ValueError, match="x_offset"):
        block.set_XOffset(-1)
    with pytest.raises(ValueError, match="max_disparity"):
        pcl.AdaptiveCostSOStereoMatching(max_disparity=1)
    with pytest.raises(ValueError, match="gamma"):
        pcl.AdaptiveCostSOStereoMatching(max_disparity=8).set_GammaC(0)


# --- windows and tables ----------------------------------------------------


def test_windows_must_fit_the_image(image):
    normals = pcl.IntegralImageNormalEstimation(image)
    normals.set_NormalSmoothingSize(100)
    with pytest.raises(ValueError, match="shorter side"):
        normals.compute()
    normals.set_NormalSmoothingSize(10)
    assert normals.compute().shape == (48 * 64, 4)
    with pytest.raises(ValueError):
        normals.set_NormalSmoothingSize(NAN)
    # a half-window below one pixel never advances
    with pytest.raises(ValueError):
        pcl.LinearLeastSquaresNormalEstimation(
            image).set_NormalSmoothingSize(0.5)

    klt = pcl.PyramidalKLTTracker(window_width=51, window_height=51)
    coloured = _coloured()
    with pytest.raises(ValueError, match="does not fit"):
        klt.set_InputCloud(coloured)
    upsampling = pcl.BilateralUpsampling(coloured)
    upsampling.set_WindowSize(48)
    with pytest.raises(ValueError, match="window"):
        upsampling.process()


@pytest.mark.parametrize("make, setter, bad", [
    (lambda: pcl.NormalSpaceSampling(), "set_Bins", (0, 1, 1)),
    (lambda: pcl.NormalSpaceSampling(), "set_Bins", (4096, 4096, 4096)),
    (lambda: pcl.GreedyProjectionTriangulation(),
     "set_MaximumNearestNeighbors", (0,)),
    (lambda: pcl.Poisson(), "set_Depth", (0,)),
    (lambda: pcl.Poisson(), "set_Depth", (100,)),
    (lambda: pcl.GridProjection(), "set_PaddingSize", (5,)),
    (lambda: pcl.GridProjection(), "set_Resolution", (1e-6,)),
    (lambda: pcl.MarchingCubesHoppe(), "set_PercentageExtendGrid", (NAN,)),
    (lambda: pcl.MarchingCubesRBF(), "set_PercentageExtendGrid", (-1,)),
    (lambda: pcl.AgastKeypoint2D(), "set_MaxDataValue", (0.5,)),
    (lambda: pcl.AgastKeypoint2D(), "set_Threshold", (NAN,)),
    (lambda: pcl.FPCSInitialAlignment(), "set_NumberOfSamples", (3,)),
    (lambda: pcl.KFPCSInitialAlignment(), "set_NumberOfSamples", (3,)),
    (lambda: pcl.SpinImageEstimation(), "set_SupportAngle", (NAN,)),
])
def test_values_past_the_end_of_a_table(make, setter, bad):
    with pytest.raises(ValueError):
        getattr(make(), setter)(*bad)


def _coloured(height=48, width=64):
    cloud = pcl.PointCloud_PointXYZRGBA()
    cloud.from_organized_rgba_array(
        np.zeros((height, width, 3), np.float32),
        np.zeros((height, width, 4), np.uint8))
    return cloud


def test_agast_threshold_above_the_largest_value():
    """PCL's score search never ends when there is nothing between."""
    detector = pcl.AgastKeypoint2D(_coloured())
    detector.set_Threshold(300)
    detector.set_MaxDataValue(255)
    with pytest.raises(ValueError, match="threshold"):
        detector.compute()


@pytest.mark.skipif(not pcl.have_png(), reason="this PCL writes no PNG")
def test_image_grabber_focal_length(tmp_path):
    """PCL divides by it, and hands back infinite points."""
    pcl.save_png(tmp_path / "frame_0_depth.png",
                 np.full((8, 10), 800, np.uint16))
    frames = pcl.ImageGrabber(tmp_path)
    for bad in (0.0, -1.0, NAN):
        with pytest.raises(ValueError, match="fx"):
            frames.set_CameraIntrinsics(bad, 40.0, 5.0, 4.0)


# --- registration and verification -----------------------------------------


def _moved(n=600, noise=0.0):
    rng = np.random.RandomState(1)
    a = rng.rand(n, 3)
    a[:, 2] = 0.2 * np.sin(5 * a[:, 0]) * np.cos(4 * a[:, 1])
    turn = np.array([[0.96, -0.28, 0], [0.28, 0.96, 0], [0, 0, 1]])
    return (pcl.PointCloud(a.astype(np.float32)),
            pcl.PointCloud((a @ turn.T + [0.1, 0.05, 0]
                            + noise * rng.randn(n, 3)).astype(np.float32)))


@pytest.mark.parametrize("name", ["FPCSInitialAlignment",
                                  "KFPCSInitialAlignment"])
def test_fpcs_delta_too_large_for_the_cloud(name):
    """The matches it stores run out of memory inside an OpenMP loop."""
    source, target = _moved()
    align = getattr(pcl, name)()
    align.set_Delta(0.3)
    with pytest.raises(ValueError, match="too large"):
        align.align(source, target)


def test_fpcs_normalises_delta_on_every_align():
    """PCL multiplies its delta by the point spacing AGAIN on each
    align(), so from the second one on it is far below the noise and
    nothing matches.

    FPCS is seeded with the time and stops at the first match whose score
    is below its threshold, 1 - overlap by default: about one align() in a
    hundred ends at 0.02 to 0.08 instead of 0. Measured over time seeds:
    below 0.1 on 1,188 of 1,188, and on 0 of 17,766 with PCL's delta
    (0.27 at best)."""
    source, target = _moved(150, noise=0.002)
    align = pcl.FPCSInitialAlignment()
    align.set_NumberOfThreads(1)
    align.set_ApproxOverlap(0.9)
    align.set_Delta(1.0, True)
    for _ in range(3):
        converged, _, _, fitness = align.align(source, target)
        assert converged and fitness < 1 - 0.9


def test_verification_without_any_normal():
    """radius_normals below the voxel size leaves no normal at all."""
    rng = np.random.RandomState(2)
    points = pcl.PointCloud((rng.rand(2000, 3) * 0.3).astype(np.float32))
    verifier = pcl.GlobalHypothesesVerification()
    verifier.set_RadiusNormals(1e-4)
    with pytest.raises(RuntimeError, match="radius_normals"):
        verifier.set_SceneCloud(points)
        verifier.add_Models([points])
        verifier.verify()
