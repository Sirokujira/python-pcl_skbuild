"""CRHAlignment, TrimmedICP, occlusion filtering, ObjRecRANSAC, the
implicit shape model, LineRGBD and DOTMOD on synthetic scenes whose
answer is known."""

import time

import numpy as np
import pytest

pcl = pytest.importorskip("pcl")
pytest.importorskip("pcl._recognition_extra")


# --- shapes ------------------------------------------------------------------


def _blob_point(th, ph, wobble=0.0):
    r = 0.1 * (1 + 0.3 * np.sin(3 * th) * np.cos(2 * ph) + wobble * np.cos(ph))
    return np.stack([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph),
                     0.7 * r * np.cos(th)], axis=-1)


def _blob(n=50, wobble=0.0):
    """A closed, bumpy surface around the origin with outward normals."""
    th, ph = np.meshgrid(np.pi * np.arange(1, n) / n,
                         np.pi * np.arange(2 * n) / n, indexing="ij")
    th, ph, e = th.ravel(), ph.ravel(), 1e-3
    p = _blob_point(th, ph, wobble)
    dt = _blob_point(th + e, ph, wobble) - _blob_point(th - e, ph, wobble)
    dp = _blob_point(th, ph + e, wobble) - _blob_point(th, ph - e, wobble)
    nrm = np.cross(dt, dp)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm[np.sum(nrm * p, axis=1) < 0] *= -1
    return p.astype(np.float32), nrm.astype(np.float32)


def _cylinder():
    ph = 2 * np.pi * np.arange(40) / 40
    z = np.linspace(-0.15, 0.15, 60)
    ph, z = np.meshgrid(ph, z)
    nrm = np.stack([np.cos(ph), np.sin(ph), 0 * ph], axis=-1).reshape(-1, 3)
    return (np.stack([0.05 * np.cos(ph), 0.05 * np.sin(ph), z], axis=-1)
            .reshape(-1, 3).astype(np.float32), nrm.astype(np.float32))


def _rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _normals(nrm):
    return pcl.PointCloud_Normal(
        np.hstack([nrm, np.zeros((len(nrm), 1))]).astype(np.float32))


def _visible(points, normals, rotation, translation):
    """The object placed at a pose, keeping what faces the origin."""
    p = points @ rotation.T + translation
    n = normals @ rotation.T
    keep = np.sum(n * p, axis=1) < 0
    return p[keep].astype(np.float32), n[keep].astype(np.float32)


# --- CRHAlignment -----------------------------------------------------------------


def _crh(points, normals):
    est = pcl.CRHEstimation(pcl.PointCloud(points))
    est.set_InputNormals(_normals(normals))
    return est.compute()


@pytest.mark.parametrize("roll", [40.0, -60.0, 150.0])
def test_crh_alignment_recovers_the_roll(roll):
    pts, nrm = _blob(60, wobble=0.2)
    rot = _rotation((1, 0.5, 0), 0.4)
    a, an = _visible(pts, nrm, rot, np.array([0.1, -0.05, 1.0]))
    centroid = a.mean(axis=0)
    spin = _rotation(centroid, np.radians(roll))
    b, bn = (a @ spin.T).astype(np.float32), (an @ spin.T).astype(np.float32)
    align = pcl.CRHAlignment()
    candidates = align.align(_crh(b, bn), _crh(a, an), b.mean(axis=0),
                             centroid)
    assert 1 <= len(candidates) <= 5
    # the best one takes the rolled view back onto the original
    best = min(np.abs(b @ m[:3, :3].T + m[:3, 3] - a).mean()
               for m in candidates)
    assert best < 0.005
    with pytest.raises(ValueError):
        align.align(np.zeros(10), np.zeros(90), centroid, centroid)


# --- TrimmedICP -----------------------------------------------------------------------


def test_trimmed_icp_ignores_what_does_not_overlap():
    pts, _ = _blob(40)
    target = pcl.PointCloud(pts)
    motion = np.eye(4, dtype=np.float32)
    motion[:3, :3] = _rotation((0, 0, 1), 0.05)
    motion[:3, 3] = (0.01, -0.005, 0.008)
    # the source: part of the target moved back by the inverse motion, plus
    # a slab of points the target does not have
    inv = np.linalg.inv(motion)
    part = pts[pts[:, 0] > -0.02]
    source = np.vstack([part @ inv[:3, :3].T + inv[:3, 3],
                        np.random.RandomState(1).uniform(0.3, 0.4, (200, 3))])
    icp = pcl.TrimmedICP()
    icp.init(target)
    found = icp.align(pcl.PointCloud(source.astype(np.float32)),
                      int(len(part) * 0.8))
    assert np.allclose(found, motion, atol=2e-3)
    with pytest.raises(ValueError):
        icp.align(pcl.PointCloud(source.astype(np.float32)), len(source))
    with pytest.raises(RuntimeError):
        pcl.TrimmedICP().align(target, 10)


# --- occlusion ---------------------------------------------------------------------------


def _wall(h=30, w=40, f=40.0, z=1.0):
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2 - 0.5, h / 2 - 0.5
    xyz = np.dstack([(u - cx) * z / f, (v - cy) * z / f, np.full((h, w), z)])
    cloud = pcl.PointCloud()
    cloud.from_organized_array(xyz.astype(np.float32))
    return cloud


def test_occlusion_filter_keeps_what_the_wall_does_not_hide():
    wall = _wall()
    front = np.array([[0.0, 0.0, 0.8], [0.1, -0.1, 0.5]], np.float32)
    behind = np.array([[0.05, 0.05, 1.3], [-0.2, 0.1, 2.0]], np.float32)
    outside = np.array([[5.0, 0.0, 1.0]], np.float32)
    cloud = pcl.PointCloud(np.vstack([front, behind, outside]))
    visible = pcl.occlusion_filter(wall, cloud, 40.0, threshold=0.01)
    assert np.allclose(np.sort(visible.to_array(), 0), np.sort(front, 0))
    hidden = pcl.get_occluded_cloud(wall, cloud, 40.0)
    assert np.allclose(np.sort(hidden.to_array(), 0), np.sort(behind, 0))
    # a point just behind the wall passes within the threshold
    near = pcl.PointCloud(np.array([[0.0, 0.0, 1.005]], np.float32))
    assert pcl.occlusion_filter(wall, near, 40.0, threshold=0.01).size == 1
    with pytest.raises(ValueError, match="organized"):
        pcl.occlusion_filter(pcl.PointCloud(front), cloud, 40.0)


# --- ObjRecRANSAC ---------------------------------------------------------------------------


def test_obj_rec_ransac_finds_the_blob():
    """ObjRecRANSAC is randomised: about one run in 40 returns only a
    poorer hypothesis, 1-5 cm off (1000 seeds). PCL seeds it with the
    current second (time(nullptr)), so a second call within the same
    second repeats the first exactly; each retry waits for a new one.
    Three tries in different seconds all missing is ~2e-5."""
    pts, nrm = _blob(80)
    rot = _rotation((0.3, 1.0, 0.2), 0.8)
    where = np.array([0.2, -0.1, 1.0])
    seen, seen_n = _visible(pts, nrm, rot, where)
    gx, gz = np.meshgrid(np.arange(-0.4, 0.8, 0.01), np.arange(0.6, 1.6, 0.01))
    floor = np.stack([gx.ravel(), np.full(gx.size, 0.15), gz.ravel()], 1)
    scene = np.vstack([seen, floor]).astype(np.float32)
    scene_n = np.vstack([seen_n, np.tile([0, -1, 0], (len(floor), 1))])
    target = pts @ rot.T + where
    for attempt in range(3):
        if attempt:
            time.sleep(1.05 - time.time() % 1.0)
        rec = pcl.ObjRecRANSAC(pair_width=0.1, voxel_size=0.015)
        rec.add_Model(pcl.PointCloud(pts), _normals(nrm), "blob")
        found = rec.recognize(pcl.PointCloud(scene), _normals(scene_n))
        assert found, "nothing recognised"
        name, pose, confidence = max(found, key=lambda f: f[2])
        assert name == "blob"
        # the blob is symmetric under a half turn about its x axis, so
        # compare where the model lands rather than the rotation
        placed = pts @ pose[:3, :3].T + pose[:3, 3]
        if (confidence > 0.3 and
                np.allclose(pose[:3, 3], where, atol=0.01) and
                np.abs(np.sort(placed, 0) - np.sort(target, 0)).mean() < 0.005):
            return
    pytest.fail("poor in three different seconds: %s, confidence %.2f"
                % (pose[:3, 3], confidence))


def _blob_scene():
    pts, nrm = _blob(80)
    rot = _rotation((0.3, 1.0, 0.2), 0.8)
    where = np.array([0.2, -0.1, 1.0])
    seen, seen_n = _visible(pts, nrm, rot, where)
    gx, gz = np.meshgrid(np.arange(-0.4, 0.8, 0.01), np.arange(0.6, 1.6, 0.01))
    floor = np.stack([gx.ravel(), np.full(gx.size, 0.15), gz.ravel()], 1)
    scene = np.vstack([seen, floor]).astype(np.float32)
    scene_n = np.vstack([seen_n, np.tile([0, -1, 0], (len(floor), 1))])
    return pts, nrm, scene, scene_n, where


@pytest.mark.parametrize("axis", [0, 1])
def test_obj_rec_ransac_does_not_depend_on_the_order_of_points(axis):
    """PCL loses the size of its depth image and takes the last point's
    pixel for it: nothing beyond that point was ever recognised. Here the
    scene ends at its smallest x (or y)."""
    pts, nrm, scene, scene_n, where = _blob_scene()
    order = np.argsort(-scene[:, axis])
    rec = pcl.ObjRecRANSAC(pair_width=0.1, voxel_size=0.015)
    rec.add_Model(pcl.PointCloud(pts), _normals(nrm), "blob")
    found = rec.recognize(pcl.PointCloud(scene[order]),
                          _normals(scene_n[order]))
    # Only that it is found: PCL's own never finds it in this order, while
    # this one always did (1000 seeds for each axis). The confidence is
    # below 0.5 for about one seed in 60, in any order.
    assert found, "nothing recognised"


def test_obj_rec_ransac_without_scene_normals():
    """No usable normal leaves PCL's octree empty: nothing is found."""
    pts, nrm, scene, scene_n, where = _blob_scene()
    rec = pcl.ObjRecRANSAC(pair_width=0.1, voxel_size=0.015)
    rec.add_Model(pcl.PointCloud(pts), _normals(nrm), "blob")
    assert rec.recognize(pcl.PointCloud(scene),
                         _normals(np.zeros_like(scene_n))) == []


def _heap_in_use():
    """Bytes glibc's malloc has handed out, or None elsewhere."""
    import ctypes
    import gc

    class Info(ctypes.Structure):
        _fields_ = [(n, ctypes.c_size_t) for n in
                    "arena ordblks smblks hblks hblkhd usmblks fsmblks "
                    "uordblks fordblks keepcost".split()]

    try:
        mallinfo2 = ctypes.CDLL(None).mallinfo2
    except (AttributeError, TypeError, OSError):
        return None
    mallinfo2.restype = Info
    gc.collect()
    info = mallinfo2()
    return info.uordblks + info.hblkhd


@pytest.mark.skipif(_heap_in_use() is None, reason="needs glibc 2.33")
def test_recognition_and_classification_give_their_memory_back():
    """PCL lost 270 KB in every ObjRecRANSAC recognition of this scene, and
    30 KB for every 500 points a UnaryClassifier labels."""
    pts, nrm, scene, scene_n, where = _blob_scene()
    rec = pcl.ObjRecRANSAC(pair_width=0.1, voxel_size=0.015)
    rec.add_Model(pcl.PointCloud(pts), _normals(nrm), "blob")
    cloud, normals = pcl.PointCloud(scene), _normals(scene_n)
    classifier = pcl.UnaryClassifier()
    classifier.set_ClusterSize(2)
    classifier.set_NormalRadiusSearch(0.05)
    classifier.set_FPFHRadiusSearch(0.08)
    few = pcl.PointCloud(scene[:500])
    classifier.set_TrainedFeatures([classifier.train(few)])

    for call in (lambda: rec.recognize(cloud, normals),
                 lambda: classifier.segment(few)):
        for _ in range(3):
            call()
        before = _heap_in_use()
        for _ in range(6):
            call()
        assert (_heap_in_use() - before) / 6 < 10000



def test_obj_rec_ransac_arguments():
    pts, nrm = _blob(20)
    rec = pcl.ObjRecRANSAC(0.1, 0.01)
    with pytest.raises(RuntimeError, match="add_Model"):
        rec.recognize(pcl.PointCloud(pts), _normals(nrm))
    with pytest.raises(ValueError, match="normals"):
        rec.add_Model(pcl.PointCloud(pts), _normals(nrm[:5]), "a")
    rec.add_Model(pcl.PointCloud(pts), _normals(nrm), "a")
    with pytest.raises(ValueError, match="already"):
        rec.add_Model(pcl.PointCloud(pts), _normals(nrm), "a")
    with pytest.raises(ValueError):
        pcl.ObjRecRANSAC(0.0, 0.01)


# --- implicit shape model -------------------------------------------------------------------


@pytest.fixture(scope="module")
def ism_scene():
    blob, blob_n = _blob(50)
    cyl, cyl_n = _cylinder()      # its normals include exact (1, 0, 0)
    blob_n = blob_n.copy()
    blob_n[5] = np.nan            # PCL would vote with it
    # one example per class: PCL's 184 clusters sometimes leave a class
    # without a word of its own (no votes at all); 400 never did in 8 runs
    ism = pcl.ImplicitShapeModelEstimation(feature_radius=0.05,
                                           sampling_size=0.02,
                                           number_of_clusters=400)
    ism.add_TrainingCloud(pcl.PointCloud(blob), _normals(blob_n), 0)
    ism.add_TrainingCloud(pcl.PointCloud(cyl), _normals(cyl_n), 1)
    ism.train()
    at_blob, at_cyl = np.array([1.0, 0.5, 2.0]), np.array([-1.0, 0.0, 2.0])
    scene = np.vstack([blob + at_blob, cyl + at_cyl]).astype(np.float32)
    normals = _normals(np.vstack([np.nan_to_num(blob_n), cyl_n]))
    return ism, pcl.PointCloud(scene), normals, at_blob, at_cyl


def test_ism_votes_for_each_class_at_its_object(ism_scene):
    ism, scene, normals, at_blob, at_cyl = ism_scene
    assert ism.number_of_classes == 2 and len(ism.sigmas) == 2
    # sigma is a tenth of each class's diameter
    assert ism.sigmas[0] == pytest.approx(0.2 * 0.13, rel=0.3)
    # k-means starts from random centres, so the peak moves a little
    # between trainings; it stays on its own object, 2 m from the other
    for class_id, centre in ((0, at_blob), (1, at_cyl)):
        peaks = ism.find_Objects(scene, normals, class_id)
        assert peaks.shape[1] == 4 and len(peaks) >= 1
        assert np.all(np.diff(peaks[:, 3]) <= 0)
        assert np.linalg.norm(peaks[0, :3] - centre) < 0.15


def test_ism_model_round_trip(ism_scene, tmp_path):
    ism, scene, normals, _, at_cyl = ism_scene
    path = tmp_path / "model.txt"
    ism.save_Model(path)
    other = pcl.ImplicitShapeModelEstimation(feature_radius=0.05,
                                             sampling_size=0.02,
                                             number_of_clusters=7)
    other.load_Model(path)
    assert other.number_of_classes == 2
    # what loads is what was saved: saving it again writes the same file
    again = tmp_path / "again.txt"
    other.save_Model(again)
    assert again.read_text() == path.read_text()
    # The file is text with six significant digits, so the loaded model
    # votes with rounded weights, and mean shift -- which stops once a
    # step is under sigma / 100, short of a flat mode -- lands near the
    # trained model's peak rather than on it (3 mm, ten such steps, at
    # worst in 40 full-suite runs; sigma is 3 cm). Same object, though.
    loaded = other.find_Objects(scene, normals, 1)[0]
    trained = ism.find_Objects(scene, normals, 1)[0]
    assert np.linalg.norm(loaded[:3] - trained[:3]) < ism.sigmas[1]
    assert loaded[3] == pytest.approx(trained[3], rel=0.05)
    with pytest.raises(IOError):
        other.load_Model(tmp_path / "missing.txt")


def _tiny_model(learned_weight="0.5", word_class="0", tail="1 0"):
    """One class, one visual word, one cluster of 153-value words, in
    the format ISMModel::saveModelToFile writes."""
    centre = " ".join("%g" % (i / 153.0) for i in range(153))
    return ("1 1 1 153 0.25 %s %s 0.02 0.1 0.2 0.3 %s %s "
            % (learned_weight, word_class, centre, tail))


def test_ism_model_with_a_subnormal_weight_loads_whole(tmp_path):
    """Learned weights underflow to subnormal floats routinely (a trained
    model here holds several); PCL's loader reads with `>>`, which libc++
    fails on one, leaving every later value zero (macOS CI)."""
    path = tmp_path / "model.txt"
    path.write_text(_tiny_model(learned_weight="8.421e-39"))
    ism = pcl.ImplicitShapeModelEstimation()
    ism.load_Model(path)
    again = tmp_path / "again.txt"
    ism.save_Model(again)
    saved = again.read_text().split()
    assert float(saved[5]) == pytest.approx(8.421e-39)
    assert saved[-2:] == ["1", "0"]       # the cluster, read after it
    assert float(saved[-3]) == pytest.approx(152 / 153.0, rel=1e-5)


@pytest.mark.parametrize("text", [
    _tiny_model(tail="1"),                # truncated
    _tiny_model(tail="1 0 7"),            # trailing value
    _tiny_model(word_class="3"),          # a class the model does not have
    _tiny_model(tail="1 5"),              # a word the model does not have
    _tiny_model(learned_weight="half"),   # not a number
    _tiny_model().replace(" 153 ", " 33 ", 1),  # not 153-value words
    "",
])
def test_ism_model_that_is_not_one_is_refused(tmp_path, text):
    """PCL's loader returns true whatever it read, zero-filling the rest."""
    path = tmp_path / "model.txt"
    path.write_text(text)
    ism = pcl.ImplicitShapeModelEstimation()
    with pytest.raises(IOError):
        ism.load_Model(path)


def test_ism_arguments(ism_scene):
    ism, scene, normals, _, _ = ism_scene
    fresh = pcl.ImplicitShapeModelEstimation()
    with pytest.raises(RuntimeError, match="add_TrainingCloud"):
        fresh.train()
    with pytest.raises(RuntimeError, match="train"):
        fresh.find_Objects(scene, normals, 0)
    with pytest.raises(ValueError, match="class_id"):
        ism.find_Objects(scene, normals, 2)
    with pytest.raises(ValueError, match="finite"):
        fresh.add_TrainingCloud(
            pcl.PointCloud(np.ones((3, 3), np.float32)),
            _normals(np.full((3, 3), np.nan, np.float32)), 0)


# --- template matching ------------------------------------------------------------------------


W, H, F = 160, 120, 100.0


def _patch_scene(ox, oy):
    """A wall at z = 1.5 and a raised 40 x 40 patch (z = 1.2, top-left
    pixel (ox, oy)) carrying a red cross on green."""
    v, u = np.mgrid[0:H, 0:W]
    inside = (u >= ox) & (u < ox + 40) & (v >= oy) & (v < oy + 40)
    z = np.where(inside, 1.2, 1.5).astype(np.float32)
    xyz = np.dstack([(u - W / 2) * z / F, (v - H / 2) * z / F, z])
    du, dv = u - ox, v - oy
    cross = inside & (((du >= 16) & (du < 24)) | ((dv >= 16) & (dv < 24)))
    rgba = np.full((H, W, 4), 90, np.uint8)
    rgba[..., 3] = 255
    rgba[inside] = (20, 200, 30, 255)
    rgba[cross] = (230, 20, 30, 255)
    cloud = pcl.PointCloud_PointXYZRGBA()
    cloud.from_organized_rgba_array(xyz.astype(np.float32), rgba)
    return cloud, inside


def test_line_rgbd_finds_the_patch():
    frame, mask = _patch_scene(30, 30)
    matcher = pcl.LineRGBD()
    assert matcher.add_Template(frame, mask, object_id=7) == 0
    for ox, oy in ((30, 30), (90, 50), (10, 70)):
        found = matcher.detect(_patch_scene(ox, oy)[0])
        assert found, "no detection at (%d, %d)" % (ox, oy)
        best = max(found, key=lambda d: d["response"])
        assert best["object_id"] == 7 and best["template_id"] == 0
        x, y, w, h = best["region"]
        assert (w, h) == (40, 40)
        assert abs(x - ox) <= 8 and abs(y - oy) <= 8
        # the box comes from the template's own points: one patch wide
        assert 0.4 < best["bounding_box"][3] < 0.5
    assert matcher.detect_semi_scale_invariant(_patch_scene(90, 50)[0])
    with pytest.raises(ValueError, match="no pixel"):
        matcher.add_Template(frame, np.zeros((H, W), bool))
    with pytest.raises(ValueError, match="shape"):
        matcher.add_Template(frame, mask[:10])
    with pytest.raises(RuntimeError, match="add_Template"):
        pcl.LineRGBD().detect(frame)


def test_dotmod_finds_the_patch():
    frame, _ = _patch_scene(32, 32)
    dot = pcl.DOTMOD(40, 40, bin_size=8)
    assert dot.add_Template(frame, 32, 32) == 0
    for ox, oy in ((32, 32), (88, 48), (8, 72)):
        found = dot.detect(_patch_scene(ox, oy)[0], 0.8)
        assert found[0] == (ox, oy, 0, pytest.approx(1.0))
    with pytest.raises(ValueError, match="does not fit"):
        dot.add_Template(frame, W - 40, 0)
    with pytest.raises(ValueError):
        pcl.DOTMOD(4, 40, bin_size=8)


# --- ZBuffering --------------------------------------------------------------


def _wall_and_model(w=64, h=48, f=40.0):
    """A wall at z = 2 filling a w x h image, and 96 model points over it:
    the same pixels at z = 1 (in front) and z = 3 (behind)."""
    v, u = np.mgrid[0:h, 0:w]
    wall = np.column_stack([((u - w / 2 + 0.5) * 2 / f).ravel(),
                            ((v - h / 2 + 0.5) * 2 / f).ravel(),
                            np.full(w * h, 2.0)])
    k = np.arange(96)
    pu, pv = 4 + (k * 7) % (w - 8), 4 + (k * 5) % (h - 8)
    model = np.vstack([np.column_stack([(pu - w / 2 + 0.5) * z / f,
                                        (pv - h / 2 + 0.5) * z / f,
                                        np.full(96, z)]) for z in (1.0, 3.0)])
    return (pcl.PointCloud(wall.astype(np.float32)),
            pcl.PointCloud(model.astype(np.float32)))


@pytest.mark.parametrize("smooth", [False, True])
def test_zbuffering_keeps_what_is_in_front_of_a_wall(smooth):
    """PCL's own keeps 12 of the 96 front points here, and overruns its
    buffer when smoothing (plain C++, ASan)."""
    wall, model = _wall_and_model()
    zb = pcl.ZBuffering(64, 48, focal_length=40.0)
    zb.compute_depth_map(wall, smooth=smooth)
    kept = zb.filter(model, threshold=0.01)
    assert kept.tolist() == list(range(96))
    depth = zb.get_depth_map()
    assert depth.shape == (48, 64)
    assert np.allclose(depth, 2.0)


def test_zbuffering_fits_the_focal_length_and_leaves_empty_pixels_nan():
    wall, model = _wall_and_model()
    pts = wall.to_array()
    half = pcl.PointCloud(pts[pts[:, 0] < 0])      # the left half only
    zb = pcl.ZBuffering(64, 48)
    with pytest.raises(ValueError, match="focal_length"):
        zb.compute_depth_map(half)
    with pytest.raises(RuntimeError):
        zb.filter(model)
    zb.compute_depth_map(wall, compute_focal=True)
    # the widest point lands on the image edge: f = (w/2 - 0.5) / max|x/z|
    assert zb.focal_length == pytest.approx(31.5 / (31.5 / 40.0), rel=1e-5)
    zb = pcl.ZBuffering(64, 48, focal_length=40.0)
    zb.compute_depth_map(half)
    depth = zb.get_depth_map()
    assert np.all(np.isfinite(depth[:, :32])) and np.all(np.isnan(depth[:, 32:]))
    kept = zb.filter(model)
    front = model.to_array()[kept]
    assert np.all(front[:, 2] == 1.0) and np.all(front[:, 0] < 0)


def test_zbuffering_ignores_points_behind_the_camera():
    wall, model = _wall_and_model()
    behind = pcl.PointCloud(-wall.to_array())       # z = -2
    zb = pcl.ZBuffering(64, 48, focal_length=40.0)
    zb.compute_depth_map(behind)
    assert np.all(np.isnan(zb.get_depth_map()))
    assert len(zb.filter(model)) == 0
    with pytest.raises(ValueError):
        pcl.ZBuffering(0, 48)
