# distutils: language = c++
# cython: language_level=3
"""pcl/ml: k-means, the libsvm wrapper (pcl::SVMTrain / SVMClassify),
the fully connected CRF (pcl::DenseCrf) and CRF segmentation on top of
it (pcl::CrfSegmentation's pipeline).

PCL's decision trees, forests and ferns are frameworks to be specialised
with C++ feature handlers and are not wrapped (see the README).
Everything goes through pcl/compat/ml_args.h.
"""

from cython.operator cimport dereference as deref
from libcpp cimport bool as cbool
from libcpp.string cimport string
from libcpp.vector cimport vector

from pcl.pxd.compat.ml_args cimport (
    FullyConnectedCrf, SupportVectorMachine, crfSegment, kmeans as c_kmeans)
from pcl.pxd.point_cloud cimport PointCloud as cPointCloud
from pcl.pxd.point_types cimport Normal, PointXYZRGB

from pcl._pointtypes cimport PointCloud_Normal, PointCloud_PointXYZRGB


cdef _rows(data, str what="data"):
    import numpy as np
    arr = np.ascontiguousarray(data, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("%s must be a non-empty (n, d) array" % what)
    if not np.isfinite(arr).all():
        raise ValueError("%s must be finite" % what)
    return arr


def kmeans(data, unsigned int k):
    """``(centroids, labels)`` from pcl::Kmeans on the rows of `data`.

    PCL starts from a round-robin assignment (row i in cluster i % k) and
    iterates Lloyd steps until no row moves, so the result is
    deterministic and depends on the row order. A cluster that ends up
    empty has a NaN centroid (PCL divides by its zero size)."""
    import numpy as np
    arr = _rows(data)
    if not 1 <= k <= arr.shape[0]:
        raise ValueError("k must be in 1..%d" % arr.shape[0])
    cdef vector[float] flat = arr.ravel().tolist()
    cdef vector[float] centroids
    cdef vector[int] labels
    cdef unsigned int n = arr.shape[0]
    cdef unsigned int d = arr.shape[1]
    with nogil:
        c_kmeans(flat, n, d, k, centroids, labels)
    return (np.asarray(centroids, dtype=np.float32).reshape(k, d),
            np.asarray(labels, dtype=np.int32))


_SVM_TYPES = {"c_svc": 0, "nu_svc": 1, "one_class": 2, "epsilon_svr": 3,
              "nu_svr": 4}
_KERNELS = {"linear": 0, "poly": 1, "rbf": 2, "sigmoid": 3}


cdef class SVM:
    """libsvm through pcl::SVMTrain and pcl::SVMClassify.

        svm = pcl.SVM(kernel="rbf", C=10)
        svm.add_TrainingSamples(features, labels)   # (n, d), (n,)
        svm.train()
        predicted = svm.classify(other_features)

    PCL scales every feature by its largest absolute training value, and
    a `gamma` of 0 becomes 1 / (number of features + 1). With
    `probability`, `classify(..., probability=True)` also returns one
    probability per class (in the order of `labels`). libsvm rejecting
    the parameters is a ValueError here; PCL calls exit(1).
    """

    cdef SupportVectorMachine* me
    cdef int dimension

    def __cinit__(self, str svm_type="c_svc", str kernel="rbf",
                  int degree=3, double gamma=0.0, double coef0=0.0,
                  double nu=0.5, double C=1.0, double eps=1e-3,
                  double p=0.1, bint shrinking=False,
                  bint probability=False):
        if svm_type not in _SVM_TYPES:
            raise ValueError("svm_type must be one of %s"
                             % ", ".join(_SVM_TYPES))
        if kernel not in _KERNELS:
            raise ValueError("kernel must be one of %s" % ", ".join(_KERNELS))
        self.me = new SupportVectorMachine()
        self.me.setParameters(_SVM_TYPES[svm_type], _KERNELS[kernel], degree,
                              gamma, coef0, nu, C, eps, p, shrinking,
                              probability)
        self.dimension = 0

    def __dealloc__(self):
        del self.me
        self.me = NULL

    def add_TrainingSamples(self, features, labels):
        import numpy as np
        arr = _rows(features, "features")
        lab = np.asarray(labels, dtype=np.float64).ravel()
        if lab.shape != (arr.shape[0],) or not np.isfinite(lab).all():
            raise ValueError("one finite label per row")
        if self.dimension and arr.shape[1] != self.dimension:
            raise ValueError("every sample needs %d features" % self.dimension)
        self.dimension = arr.shape[1]
        cdef vector[float] flat = arr.ravel().tolist()
        cdef vector[double] vl = lab.tolist()
        self.me.addSamples(flat, arr.shape[0], arr.shape[1], vl)

    def train(self):
        cdef string error
        with nogil:
            error = self.me.train()
        if error.size():
            raise ValueError(error.decode())

    @property
    def labels(self):
        """The class labels, in the order probabilities are returned."""
        if not self.me.ready():
            return []
        return list(self.me.labels())

    def classify(self, features, bint probability=False):
        import numpy as np
        if not self.me.ready():
            raise RuntimeError("train() or load_Model() is required first")
        arr = _rows(features, "features")
        if self.dimension and arr.shape[1] != self.dimension:
            raise ValueError("every sample needs %d features" % self.dimension)
        cdef vector[float] flat = arr.ravel().tolist()
        cdef vector[double] out
        cdef int width = 0
        cdef unsigned int n = arr.shape[0]
        cdef unsigned int d = arr.shape[1]
        with nogil:
            self.me.classify(flat, n, d, probability, out, width)
        table = np.asarray(out, dtype=np.float64).reshape(n, width)
        if probability:
            if width < 2:
                raise RuntimeError("this model was not trained with "
                                   "probability=True")
            return table[:, 0], table[:, 1:]
        return table[:, 0]

    def save_Model(self, path):
        import os
        if not self.me.save(os.fsencode(os.fspath(path))):
            raise RuntimeError("only a model trained here can be saved")

    def load_Model(self, path):
        import os
        if not os.path.exists(path):
            raise IOError("no such file: %s" % path)
        if not self.me.load(os.fsencode(os.fspath(path))):
            raise IOError("could not read an SVM model from %s" % path)


cdef class DenseCrf:
    """A fully connected CRF solved by mean field (pcl::DenseCrf,
    Kraehenbuehl & Koltun).

        crf = pcl.DenseCrf(n_nodes, n_labels)
        crf.set_Positions(voxel_coordinates)     # (n, 3) int
        crf.set_UnaryEnergy(-np.log(probabilities))   # (n, n_labels)
        crf.add_PairwiseGaussian(3, 3, 3, w=3)
        labels = crf.map_inference(5)

    Positions (and colours, for the bilateral term) are integers -- voxel
    or pixel coordinates; each pairwise term divides them by its own
    standard deviations. Pairwise terms read the positions when added,
    so set those first. PCL prints a line per iteration to std::cout;
    the shim mutes it for the call.
    """

    cdef FullyConnectedCrf* me
    cdef int n
    cdef int m
    cdef bint has_positions
    cdef bint has_colours
    cdef bint has_unary

    def __cinit__(self, int n, int labels):
        if n < 1 or labels < 2:
            raise ValueError("need n >= 1 nodes and >= 2 labels")
        self.me = new FullyConnectedCrf(n, labels)
        self.n = n
        self.m = labels
        self.has_positions = self.has_colours = self.has_unary = False

    def __dealloc__(self):
        del self.me
        self.me = NULL

    cdef vector[int] _triples(self, values, str what) except *:
        import numpy as np
        arr = np.asarray(values)
        if arr.shape != (self.n, 3):
            raise ValueError("%s must be (%d, 3)" % (what, self.n))
        # PCL's lattice keeps its cells in 16-bit integers.
        if not (np.abs(arr) <= 1e6).all():
            raise ValueError("%s must be finite and within +-1e6" % what)
        return np.ascontiguousarray(arr, dtype=np.int32).ravel().tolist()

    def set_Positions(self, xyz):
        self.me.setPositions(self._triples(xyz, "positions"))
        self.has_positions = True

    def set_Colours(self, rgb):
        self.me.setColours(self._triples(rgb, "colours"))
        self.has_colours = True

    def set_UnaryEnergy(self, energy):
        """(n, labels) energies -- the negative log probability of each
        label at each node."""
        import numpy as np
        arr = np.asarray(energy, dtype=np.float32)
        if arr.shape != (self.n, self.m) or not np.isfinite(arr).all():
            raise ValueError("energy must be a finite (%d, %d) array"
                             % (self.n, self.m))
        self.me.setUnaryEnergy(arr.ravel().tolist())
        self.has_unary = True

    def add_PairwiseGaussian(self, float sx, float sy, float sz, float w):
        if not self.has_positions:
            raise RuntimeError("set_Positions() is required first")
        if not (sx > 0 and sy > 0 and sz > 0):
            raise ValueError("standard deviations must be > 0")
        self.me.addPairwiseGaussian(sx, sy, sz, w)

    def add_PairwiseBilateral(self, float sx, float sy, float sz, float sr,
                              float sg, float sb, float w):
        if not (self.has_positions and self.has_colours):
            raise RuntimeError("set_Positions() and set_Colours() are "
                               "required first")
        if not (sx > 0 and sy > 0 and sz > 0 and sr > 0 and sg > 0 and sb > 0):
            raise ValueError("standard deviations must be > 0")
        self.me.addPairwiseBilateral(sx, sy, sz, sr, sg, sb, w)

    def map_inference(self, int iterations=5, float relax=1.0):
        """The most likely label of each node after `iterations` of mean
        field."""
        import numpy as np
        if not self.has_unary:
            raise RuntimeError("set_UnaryEnergy() is required first")
        cdef vector[int] labels
        with nogil:
            self.me.mapInference(iterations, relax, labels)
        return np.asarray(labels, dtype=np.int32)

    def inference(self, int iterations=5, float relax=1.0):
        """(n, labels) marginals after `iterations` of mean field."""
        import numpy as np
        if not self.has_unary:
            raise RuntimeError("set_UnaryEnergy() is required first")
        cdef vector[float] probabilities
        with nogil:
            self.me.inference(iterations, relax, probabilities)
        return np.asarray(probabilities, dtype=np.float32).reshape(self.n,
                                                                   self.m)


cdef _positive(values, str what):
    for v in values:
        if not v > 0:
            raise ValueError("%s must be positive" % what)


cdef _non_negative(float w):
    if not w >= 0:
        raise ValueError("kernel weight must be non-negative")


cdef class CrfSegmentation:
    """Label a coloured cloud from a few annotated points with a dense CRF
    (pcl::CrfSegmentation's pipeline): the cloud is voxelized, each
    voxel holding annotated points is pinned (probability 0.9) to their
    majority label, and mean-field inference over a smoothness (position)
    kernel, an appearance (position + colour) kernel and, with normals,
    a surface (position + normal) kernel spreads the labels.

        crf = pcl.CrfSegmentation(cloud)            # PointCloud_PointXYZRGB
        crf.set_Annotations(labels)                 # (n,), 0 = unknown
        crf.set_VoxelGridLeafSize(0.01, 0.01, 0.01)
        labels = crf.segment()                      # (n,) uint32

    Kernel widths are in voxels for positions, 0..255 for colour and
    unit-normal components for normals; the weights scale each term.
    The defaults are the values PCL's own code was written with
    (smoothness 3 voxels, weight 2; appearance 20 voxels and 10 colour
    levels, weight 1.3); the surface kernel is off until its weight is set.

    PCL's class is wrong throughout (1.11 through master; measured in
    plain C++ on two colour blobs annotated 2 and 5, it returned only 0
    and 5): each annotated voxel's energy goes to slot "number of labels
    seen so far" instead of its label's, the output indexes past its
    label list, grid coordinates are computed from (x, y, y), positions
    come from the annotation cloud's voxels and colours from the input
    cloud's as if they lined up, kernel parameters are uninitialised,
    label 1 is hard-coded as unreliable, and it prints progress to
    stdout. The wrapper runs the same pipeline on pcl::DenseCrf with one
    voxel grid for everything, one CRF label per distinct annotation, and
    a label for every input point (0 for points without finite
    coordinates) rather than one per voxel.
    """

    cdef PointCloud_PointXYZRGB cloud
    cdef PointCloud_Normal normals
    cdef object annotations
    cdef float leaf[3]
    cdef vector[float] smoothness
    cdef vector[float] appearance
    cdef vector[float] surface
    cdef int iterations

    def __cinit__(self, PointCloud_PointXYZRGB cloud=None):
        self.cloud = cloud
        self.normals = None
        self.annotations = None
        self.leaf = [0.001, 0.001, 0.001]      # PCL's default
        self.smoothness = [3.0, 3.0, 3.0, 2.0]
        self.appearance = [20.0, 20.0, 20.0, 10.0, 10.0, 10.0, 1.3]
        self.surface = [3.0, 3.0, 3.0, 0.1, 0.1, 0.1, 0.0]
        self.iterations = 10

    def set_InputCloud(self, PointCloud_PointXYZRGB cloud not None):
        self.cloud = cloud

    def set_NormalCloud(self, PointCloud_Normal normals):
        """One normal per point, for the surface kernel (None removes)."""
        self.normals = normals

    def set_Annotations(self, labels):
        """One label per point; 0 means unknown. At least two distinct
        non-zero labels are needed."""
        import numpy as np
        arr = np.asarray(labels)
        if arr.ndim != 1:
            raise ValueError("labels must be a 1-D array, one per point")
        if arr.size and (arr.min() < 0 or arr.max() > 0xFFFFFFFF):
            raise ValueError("labels must be non-negative 32-bit values")
        self.annotations = arr.astype(np.uint32)

    def set_VoxelGridLeafSize(self, float x, float y, float z):
        if not (x > 0 and y > 0 and z > 0):
            raise ValueError("leaf sizes must be positive")
        self.leaf = [x, y, z]

    def get_VoxelGridLeafSize(self):
        return (self.leaf[0], self.leaf[1], self.leaf[2])

    def set_SmoothnessKernelParameters(self, float sx, float sy, float sz,
                                       float w):
        _positive((sx, sy, sz), "kernel widths")
        _non_negative(w)
        self.smoothness = [sx, sy, sz, w]

    def set_AppearanceKernelParameters(self, float sx, float sy, float sz,
                                       float sr, float sg, float sb, float w):
        _positive((sx, sy, sz, sr, sg, sb), "kernel widths")
        _non_negative(w)
        self.appearance = [sx, sy, sz, sr, sg, sb, w]

    def set_SurfaceKernelParameters(self, float sx, float sy, float sz,
                                    float snx, float sny, float snz, float w):
        _positive((sx, sy, sz, snx, sny, snz), "kernel widths")
        _non_negative(w)
        self.surface = [sx, sy, sz, snx, sny, snz, w]

    def set_NumberOfIterations(self, int n):
        if n < 1:
            raise ValueError("the number of iterations must be positive")
        self.iterations = n

    def segment(self):
        """A label per input point, ``(n,)`` uint32."""
        import numpy as np
        if self.cloud is None:
            raise RuntimeError("set_InputCloud(...) is required first")
        if self.annotations is None:
            raise RuntimeError("set_Annotations(...) is required first")
        cdef Py_ssize_t n = self.cloud.size
        if self.annotations.shape[0] != n:
            raise ValueError("annotations must match the cloud: %d points, "
                             "%d labels" % (n, self.annotations.shape[0]))
        cdef cPointCloud[Normal] no_normals
        cdef cPointCloud[Normal]* normals = &no_normals
        if self.normals is not None:
            if self.normals.size != n:
                raise ValueError("normals must match the cloud: %d points, "
                                 "%d normals" % (n, self.normals.size))
            normals = self.normals.ptr()
        cdef cPointCloud[PointXYZRGB]* points = self.cloud.ptr()
        cdef vector[unsigned int] ann = self.annotations.tolist()
        cdef vector[unsigned int] out
        cdef cbool ok
        with nogil:
            ok = crfSegment(deref(points), deref(normals), ann, self.leaf[0],
                            self.leaf[1], self.leaf[2], self.smoothness,
                            self.appearance, self.surface, self.iterations,
                            out)
        if not ok:
            raise ValueError("annotate points with at least two distinct "
                             "non-zero labels")
        return np.asarray(out, dtype=np.uint32)
