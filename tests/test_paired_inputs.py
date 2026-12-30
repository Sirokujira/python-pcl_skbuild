"""Runtime tests for inputs that have to fit each other: normals and
points, indices and the cloud they point into, polygons and their
vertices -- also when a cloud is refilled after it was handed over, since
wrappers share it with PCL rather than copy it.

PCL read past the end of the shorter input, or returned nothing, or
paired points with other points' normals. Without the checks a good part
of these end the process, so a regression shows as the test run dying.

Skipped when the package is not built (requires PCL at build time):
pip install . && pytest tests/
"""

import numpy as np
import pytest

pcl = pytest.importorskip(
    "pcl", reason="pcl package not built (requires PCL; pip install .)"
)

N = 300


def _points(n=N):
    return np.random.RandomState(0).rand(n, 3).astype(np.float32)


def _normals(n=N):
    values = np.zeros((n, 4), np.float32)
    values[:, 2] = 1.0
    cloud = pcl.PointCloud_Normal()
    cloud.from_array(values)
    return cloud


def _coloured(n=N):
    rgb = np.random.RandomState(1).randint(0, 255, (n, 3)).astype(np.uint8)
    cloud = pcl.PointCloud_PointXYZRGB()
    cloud.from_rgb_array(_points(n), rgb)
    return cloud


def _coloured_rgba(n=N):
    rgba = np.random.RandomState(1).randint(0, 255, (n, 4)).astype(np.uint8)
    cloud = pcl.PointCloud_PointXYZRGBA()
    cloud.from_rgba_array(_points(n), rgba)
    return cloud


H, W = 24, 32


def _grid():
    v, u = np.mgrid[:H, :W].astype(np.float32)
    z = 2.0 + 0.5 * (u > W // 2)
    return np.dstack([(u - W / 2) * z / 50, (v - H / 2) * z / 50, z]).astype(np.float32)


def _organized():
    cloud = pcl.PointCloud()
    cloud.from_organized_array(_grid())
    return cloud


def _image():
    rgba = np.full((H, W, 4), 255, np.uint8)
    rgba[..., :3] = 20
    rgba[8:16, 10:20, :3] = 220
    cloud = pcl.PointCloud_PointXYZRGBA()
    cloud.from_organized_rgba_array(_grid(), rgba)
    return cloud


# --- normals and points --------------------------------------------------------

XYZ_FEATURES = [
    "BoundaryEstimation", "PFHEstimation", "PrincipalCurvaturesEstimation",
    "RSDEstimation", "SpinImageEstimation", "FPFHEstimation",
    "FPFHEstimationOMP", "SHOTEstimation", "SHOTEstimationOMP",
    "PPFEstimation", "BOARDLocalReferenceFrameEstimation",
    "ShapeContext3DEstimation",
]
RGB_FEATURES = ["PFHRGBEstimation", "SHOTColorEstimation",
                "SHOTColorEstimationOMP", "PPFRGBEstimation",
                "CPPFEstimation"]


def _feature(name, cloud):
    feature = getattr(pcl, name)()
    feature.set_InputCloud(cloud)
    if hasattr(feature, "set_RadiusSearch"):
        feature.set_RadiusSearch(0.2)
    return feature


@pytest.mark.parametrize("name", XYZ_FEATURES + RGB_FEATURES)
@pytest.mark.parametrize("count", [0, N - 1, 2 * N])
def test_features_refuse_normals_of_another_count(name, count):
    cloud = _coloured_rgba() if name in RGB_FEATURES else pcl.PointCloud(_points())
    with pytest.raises((ValueError, RuntimeError)):
        feature = _feature(name, cloud)
        feature.set_InputNormals(_normals(count))
        feature.compute()


@pytest.mark.parametrize("count", [0, N - 1, 2 * N])
def test_vfh_refuses_normals_of_another_count(count):
    vfh = pcl.VFHEstimation()
    vfh.set_InputCloud(pcl.PointCloud(_points()))
    vfh.set_InputNormals(_normals(count))
    with pytest.raises(ValueError, match="one normal per point"):
        vfh.compute()


@pytest.mark.parametrize("name", ["ShadowPoints", "NormalSpaceSampling"])
@pytest.mark.parametrize("count", [0, 1, N - 1, 2 * N])
def test_filters_refuse_normals_of_another_count(name, count):
    sampler = getattr(pcl, name)()
    sampler.set_InputCloud(pcl.PointCloud(_points()))
    if name == "NormalSpaceSampling":
        sampler.set_Sample(10)
        sampler.set_Bins(2, 2, 2)
    sampler.set_Normals(_normals(count))
    with pytest.raises(ValueError, match="one normal per point"):
        sampler.filter()


@pytest.mark.parametrize("count", [0, N - 1, 2 * N])
def test_region_growing_refuses_normals_of_another_count(count):
    growing = pcl.RegionGrowing()
    growing.set_InputCloud(pcl.PointCloud(_points()))
    growing.set_InputNormals(_normals(count))
    with pytest.raises(ValueError, match="one normal per point"):
        growing.extract()
    with pytest.raises(ValueError, match="one normal per point"):
        growing.get_SegmentFromPoint(3)


@pytest.mark.parametrize("name", ["ISSKeypoint3D", "SUSANKeypoint"])
def test_keypoints_refuse_normals_of_another_count(name):
    xyz = name == "ISSKeypoint3D"
    detector = getattr(pcl, name)(
        pcl.PointCloud(_points()) if xyz else _coloured())
    detector.set_Normals(_normals(N - 1))
    with pytest.raises(ValueError, match="one normal per point"):
        detector.compute()


@pytest.mark.parametrize("name", ["OrganizedEdgeFromNormals",
                                  "OrganizedMultiPlaneSegmentation"])
@pytest.mark.parametrize("count", [0, 1, H * W - 1, 2 * H * W])
def test_organized_algorithms_refuse_normals_of_another_count(name, count):
    algorithm = getattr(pcl, name)()
    algorithm.set_InputCloud(_organized())
    algorithm.set_InputNormals(_normals(count))
    with pytest.raises(ValueError, match="one normal per point"):
        getattr(algorithm, "compute" if "Edge" in name else "segment")()


# --- clouds refilled after they were handed over ---------------------------------

def test_a_cloud_refilled_after_set_is_checked_again():
    cloud, normals = pcl.PointCloud(_points()), _normals()
    feature = _feature("PFHEstimation", cloud)
    feature.set_InputNormals(normals)
    assert len(feature.compute()) == N
    cloud.from_array(_points(N // 2))
    with pytest.raises(ValueError, match="one normal per point"):
        feature.compute()
    normals.from_array(_normals(N // 2).to_array())
    assert len(feature.compute()) == N // 2


def test_fpfh_follows_a_refilled_cloud():
    cloud, normals = pcl.PointCloud(_points()), _normals()
    fpfh = _feature("FPFHEstimation", cloud)
    fpfh.set_InputNormals(normals)
    assert fpfh.compute().shape == (N, 33)
    cloud.from_array(_points(100))
    normals.from_array(_normals(100).to_array())
    fpfh.set_InputCloud(cloud)
    fpfh.set_InputNormals(normals)
    assert fpfh.compute().shape == (100, 33)


@pytest.mark.parametrize("name", [
    "HarrisKeypoint2D", "TrajkovicKeypoint2D", "AgastKeypoint2D",
    "BriskKeypoint2D"])
def test_image_detectors_refuse_an_image_that_is_gone(name):
    image = _image()
    detector = getattr(pcl, name)(image)
    detector.compute()
    image.resize(H * W // 2)
    with pytest.raises(ValueError, match="organized"):
        detector.compute()


def test_trajkovic_3d_reads_flat_normals_as_the_image():
    """PCL indexes the normals by (column, row); as a plain (n, 4) array
    they are one row, and it read past the end."""
    cloud = _organized()
    flat = pcl.PointCloud_Normal()
    values = _normals(H * W).to_array()
    values[::2, :3] = (0.6, 0.0, 0.8)
    flat.from_array(values)
    detector = pcl.TrajkovicKeypoint3D()
    detector.set_InputCloud(cloud)
    detector.set_Normals(flat)
    for method in (pcl.FOUR_CORNERS, pcl.EIGHT_CORNERS):
        detector.set_Method(method)
        assert detector.compute().shape[1] == 4


def test_organized_edges_read_flat_normals_as_the_image():
    """The Canny images took their size from the normals: one row."""
    step = np.zeros((H, W, 4), np.float32)
    step[..., 2] = 1
    step[:, W // 2:] = (0.8, 0.0, 0.6, 0.0)
    normals = pcl.PointCloud_Normal()
    normals.from_array(step.reshape(-1, 4))
    edges = pcl.OrganizedEdgeFromNormals()
    edges.set_InputCloud(_organized())
    edges.set_InputNormals(normals)
    edges.set_EdgeType(pcl.EDGELABEL_HIGH_CURVATURE)
    labels, _ = edges.compute()
    columns = np.nonzero(labels[2:-2])[1]
    assert labels.shape == (H, W) and len(columns) >= H - 4
    assert np.abs(columns - W // 2).max() <= 1


def test_bilateral_filter_leaves_nan_points_alone():
    values = np.random.RandomState(0).rand(N, 4).astype(np.float32)
    values[7, :3] = np.nan
    clouds = [pcl.PointCloud_PointXYZI(), pcl.PointCloud_PointXYZI()]
    clouds[0].from_array(values)
    clouds[1].from_array(np.delete(values, 7, 0))
    out = []
    for cloud in clouds:
        bilateral = pcl.BilateralFilter(cloud)
        bilateral.set_HalfSize(0.1)
        bilateral.set_StdDev(0.1)
        out.append(bilateral.filter().to_array())
    assert np.isnan(out[0][7, :3]).all() and out[0][7, 3] == values[7, 3]
    np.testing.assert_allclose(np.delete(out[0], 7, 0), out[1], atol=1e-6)


def test_connected_components_refuse_an_image_that_is_gone():
    cloud = _organized()
    segmentation = pcl.OrganizedConnectedComponentSegmentation(
        pcl.EuclideanClusterComparator(0.1))
    segmentation.set_InputCloud(cloud)
    labels, _ = segmentation.segment()
    assert labels.shape == (H, W)
    cloud.clear()
    with pytest.raises(ValueError):
        segmentation.segment()


def test_sample_consensus_refuses_a_resized_cloud():
    cloud = pcl.PointCloud(_points())
    model = pcl.SampleConsensusModelPlane(cloud)
    ransac = pcl.RandomSampleConsensus(model)
    ransac.set_DistanceThreshold(0.1)
    assert ransac.computeModel()
    cloud.resize(10)
    with pytest.raises(ValueError, match="build a new model"):
        ransac.computeModel()


# --- indices ---------------------------------------------------------------------

@pytest.mark.parametrize("bad", [N, 10 ** 6, 2 ** 31 - 1, -1, -2 ** 31])
def test_extract_indices_refuses_an_index_outside_the_cloud(bad):
    extract = pcl.ExtractIndices(pcl.PointCloud(_points()))
    extract.set_indices([0, bad, 2])
    for negative in (False, True):
        extract.set_negative(negative)
        with pytest.raises(IndexError):
            extract.filter()
    extract.set_indices([0, N - 1])
    extract.set_negative(False)
    assert extract.filter().size == 2


def test_extract_indices_checks_a_shrunk_cloud():
    cloud = pcl.PointCloud(_points())
    extract = pcl.ExtractIndices(cloud)
    extract.set_indices([0, N - 1])
    cloud.resize(10)
    with pytest.raises(IndexError):
        extract.filter()


def _box():
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1)
                        for z in (0, 1)], np.float32) * 0.5
    return pcl.PointCloud(corners).make_ConvexHull()\
        .reconstruct_with_polygons()


def test_crop_hull_checks_its_polygons():
    hull, polygons = _box()
    crop = pcl.CropHull(pcl.PointCloud(_points()))
    crop.set_Dim(3)
    crop.set_HullIndices(polygons)
    with pytest.raises(RuntimeError, match="set_HullCloud"):
        crop.filter()
    crop.set_HullCloud(hull)
    inside = crop.filter().to_array()
    assert 0 < len(inside) < N and inside.max() <= 0.5
    with pytest.raises(ValueError, match="at least 3"):
        crop.set_HullIndices([(0, 1)])
    with pytest.raises(IndexError):
        crop.set_HullIndices([(0, 1, -1)])
    crop.set_HullIndices([(0, 1, 2, 3)])
    with pytest.raises(ValueError, match="triangles"):
        crop.filter()
    crop.set_HullIndices([(0, 1, hull.size)])
    with pytest.raises(IndexError):
        crop.filter()
    crop.set_HullIndices(polygons)
    crop.set_HullCloud(pcl.PointCloud())
    with pytest.raises(IndexError):
        crop.filter()


@pytest.mark.parametrize("name", ["GeometricConsistencyGrouping",
                                  "Hough3DGrouping"])
@pytest.mark.parametrize("pair", [(N, 0), (0, N), (-1, 0), (0, 2 ** 31)])
def test_grouping_refuses_a_pair_outside_the_clouds(name, pair):
    cloud = pcl.PointCloud(_points())
    with pytest.raises(IndexError):
        getattr(pcl, name)(cloud, cloud).recognize([(0, 0), (1, 1), pair])


def test_gfpfh_refuses_a_label_above_the_number_of_classes():
    gfpfh = pcl.GFPFHEstimation()
    gfpfh.set_InputCloud(pcl.PointCloud(_points()), np.arange(N) % 5)
    gfpfh.set_OctreeLeafSize(0.2)
    gfpfh.set_NumberOfClasses(3)
    with pytest.raises(ValueError, match="number of classes"):
        gfpfh.compute()
    gfpfh.set_NumberOfClasses(4)
    assert gfpfh.compute().shape == (16,)


# --- NaN where only one of the inputs has it ----------------------------------------

@pytest.mark.parametrize("bad", [0, 7, N - 1])
def test_fpfh_gives_a_nan_point_a_nan_row(bad):
    """PCL searched the kd-tree from the NaN point, which asserts."""
    values = _points()
    values[bad] = np.nan
    fpfh = _feature("FPFHEstimation", pcl.PointCloud(values))
    fpfh.set_InputNormals(_normals())
    rows = fpfh.compute()
    clean = _feature("FPFHEstimation",
                     pcl.PointCloud(np.delete(values, bad, 0)))
    clean.set_InputNormals(_normals(N - 1))
    assert rows.shape == (N, 33) and np.isnan(rows[bad]).all()
    np.testing.assert_allclose(np.delete(rows, bad, 0), clean.compute(),
                               atol=1e-3)


def test_fpfh_of_nothing_but_nan():
    fpfh = _feature("FPFHEstimation", pcl.PointCloud(_points() * np.nan))
    fpfh.set_InputNormals(_normals())
    assert np.isnan(fpfh.compute()).all()


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("bad", [0, 7, N // 2, N - 1])
def test_convex_hull_leaves_nan_points_out(flat, bad):
    """qhull took NaN for a coordinate: no hull, or a segfault."""
    values = _points()
    if flat:
        values[:, 2] = 0
    values[bad] = np.nan
    hull = pcl.ConvexHull(pcl.PointCloud(values)).reconstruct().to_array()
    clean = pcl.ConvexHull(
        pcl.PointCloud(np.delete(values, bad, 0))).reconstruct().to_array()
    assert len(hull) > 3
    assert set(map(tuple, hull)) == set(map(tuple, clean))


def test_organized_neighbor_finds_nothing_for_nan():
    values = _grid()
    search = pcl.OrganizedNeighbor(_organized())
    values[3, 4] = np.nan
    queries = pcl.PointCloud()
    queries.from_organized_array(values)
    bad = 3 * W + 4
    _, near = search.nearest_k_search_for_cloud(queries, 2)
    _, within = search.radius_search_for_cloud(queries, 0.2, max_nn=5)
    assert not near[bad].any() and not within[bad].any()
    assert near[bad + 1, 1] > 0
    index, _ = search.nearest_k_search_for_point(queries, bad, 2)
    assert not index.any()


@pytest.mark.parametrize("name", ["RangeImage"] + (
    [] if __import__("sys").platform == "win32" else ["RangeImageSpherical"]))
def test_range_images_leave_out_points_at_the_sensor(name):
    """(0, 0, 0) is how scanners report no return. RangeImage put it at
    pixel (0, 0); RangeImageSpherical looked up asin(NaN)."""
    values = _points() + [0, 0, 1]
    holed = np.concatenate([np.zeros((5, 3)), values]).astype(np.float32)
    step = np.deg2rad(1.0)
    clean = getattr(pcl, name)(pcl.PointCloud(values.astype(np.float32)), step)
    image = getattr(pcl, name)(pcl.PointCloud(holed), step)
    assert (image.width, image.height) == (clean.width, clean.height)


def test_registration_refuses_nan_descriptors_and_matrices():
    cloud = pcl.PointCloud(_points())
    rows = np.ones((N, 33), np.float32)
    holed = rows.copy()
    holed[5, 0] = np.nan
    for name in ("SampleConsensusPrerejective",
                 "SampleConsensusInitialAlignment"):
        with pytest.raises(ValueError, match="NaN"):
            getattr(pcl, name)().align(cloud, rows, cloud, holed)
    with pytest.raises(ValueError, match="non-finite"):
        pcl.validate_transformation(cloud, cloud, np.full((4, 4), np.nan))


def test_dense_crf_refuses_positions_its_lattice_cannot_hold():
    crf = pcl.DenseCrf(4, 2)
    for bad in (np.nan, 1e30, -2.0 ** 31):
        with pytest.raises(ValueError):
            crf.set_Positions(np.full((4, 3), bad))


# --- images PCL cannot work on ---------------------------------------------------------

@pytest.mark.parametrize("shape", [(1, 8), (8, 1), (2, 8), (8, 2), (3, 3),
                                   (5, 6), (6, 5)])
def test_bayer_images_of_odd_or_tiny_size_are_refused(tmp_path, shape):
    """The demosaicing writes past the end of the image for these."""
    mosaic = np.ones(shape, np.uint8)
    with pytest.raises(ValueError):
        pcl.debayer(mosaic)
    with pytest.raises(ValueError):
        pcl.write_pclzf_bayer8(str(tmp_path / "a.pclzf"), mosaic)


def test_a_bayer_file_of_odd_size_is_refused(tmp_path):
    """Such a file can come from elsewhere: patch the header of a good
    one (width and height follow the 5-byte magic)."""
    path = tmp_path / "a.pclzf"
    pcl.write_pclzf_bayer8(str(path), np.ones((6, 4), np.uint8))
    data = bytearray(path.read_bytes())
    assert data[:5] == b"PCLZF"
    data[5:13] = np.array([3, 8], "<u4").tobytes()
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="even"):
        pcl.read_pclzf_image(str(path))


def _grab_cut(xyz, rgb, organized):
    cloud = pcl.PointCloud_PointXYZRGBA()
    rgba = np.dstack([rgb, np.full((H, W), 255)]).astype(np.uint8)
    if organized:
        cloud.from_organized_rgba_array(xyz, rgba)
    else:
        cloud.from_rgba_array(xyz.reshape(-1, 3), rgba.reshape(-1, 4))
    cut = pcl.GrabCut()
    cut.set_InputCloud(cloud)
    cut.set_ForegroundRegion([W * v + u for v in range(4, H - 4)
                              for u in range(4, W - 4)])
    return cut.extract()


@pytest.mark.parametrize("organized", [True, False])
def test_grab_cut_needs_something_to_cut_along(organized):
    """PCL's edge weights are NaN on one colour, and its graph asserts."""
    rgb = np.full((H, W, 3), 20)
    with pytest.raises(ValueError, match="same colour"):
        _grab_cut(_grid(), rgb, organized)
    rgb[8:16, 10:20] = 220
    assert len(_grab_cut(_grid(), rgb, organized)) == 80


def test_grab_cut_refuses_coinciding_points():
    rgb = np.random.RandomState(0).randint(0, 255, (H, W, 3))
    xyz = _grid()
    xyz[3, 4] = xyz[3, 5]
    with pytest.raises(ValueError, match="coincide"):
        _grab_cut(xyz, rgb, False)


@pytest.mark.parametrize("shape", [(0, 5, 3), (5, 0, 3)])
def test_an_image_without_pixels_is_refused(shape):
    with pytest.raises(ValueError):
        pcl.PointCloud().from_organized_array(np.zeros(shape, np.float32))
