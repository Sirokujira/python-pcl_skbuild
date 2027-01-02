# python-pcl_skbuild

English | [日本語](README.ja.md)

PCL ([Point Cloud Library](https://pointclouds.org/)) Python bindings built
with **scikit-build + CMake + Cython**, with the Cython declaration files
(`.pxd`) **auto-generated** by
[cppast2autopxd](https://github.com/sirokujira/cppast2autopxd).

Project layout follows
[cython-scikit-build-template](https://github.com/sirokujira/cython-scikit-build-template).

## How it fits together

```
pxdgen/headers/pcl/**/*.h     self-contained "mirror" headers describing the
        |                     PCL API surface being wrapped
        v  cppast2autopxd (pxdgen/pcl_headers.toml + pxdgen/modules/*.toml)
src/pcl/pxd/**/*.pxd          auto-generated `cdef extern from "pcl/..."`
        |                     declarations (committed, regenerable)
        v  cimport
src/pcl/*.pyx                 hand-written Cython wrapper classes
        |  cython --cplus  (scikit-build / CMake: add_cython_target)
        v
*.cpp  --(C++ compiler + real PCL headers)-->  _pointcloud.so, _filters.so, ...
```

Key idea: pxd generation runs against small, dependency-free *mirror headers*
(`pxdgen/headers/`), but the generated declarations reference the **real**
PCL header paths (`cdef extern from "pcl/point_types.h"`). So:

- regenerating pxd files needs no PCL install (works in CI and on any dev box)
- compiling the extension uses the actual PCL headers/libraries, which
  type-check every declaration a wrapper uses; `python pxdgen/check_pcl.py`
  does the same for all of them, and CI runs it against PCL 1.11 to 1.15

## Build

Requires **PCL 1.11 or newer** development files (e.g.
`apt install libpcl-dev`, or set `PCL_ROOT` for a custom install),
CMake >= 3.12, and a C++14 compiler. Older PCL is rejected at configure
time: 1.11 is where `boost::shared_ptr` became `std::shared_ptr` across
the API, and supporting both would mean per-version declarations — the
duplication this pipeline exists to avoid. For PCL 1.7/1.8 use
[python-pcl](https://github.com/sirokujira/python-pcl).

```sh
pip install .
```

### Windows

CI builds Windows against conda-forge's prebuilt PCL — the same recipe
works locally and avoids the hours-long vcpkg compile:

```powershell
micromamba create -n pcl -c conda-forge pcl eigen flann libboost-devel qhull "fast_float=8"
$env:PCL_ROOT = "$env:MAMBA_ROOT_PREFIX\envs\pcl\Library"
pip install .
```

On Linux, a PCL outside the system's library path (a conda-forge one, for
instance) has to be findable at run time as well:
`export LD_LIBRARY_PATH=$PCL_ROOT/lib`.

Build for the instruction set PCL was built for: Eigen allocates memory
differently with AVX on, and a mismatch crashes in the first filter. For
conda-forge's PCL on a compiler that turns AVX on by itself (Ubuntu 26.04's
amd64v3 variant) or with `-march=native`, set `CXXFLAGS=-march=x86-64`.

Keep `PCL_ROOT` set when *running* too on Windows: Python 3.8+ ignores PATH when
resolving an extension module's dependent DLLs, so `pcl/__init__.py`
calls `os.add_dll_directory` on `%PCL_ROOT%\bin` (or each entry of
`PCL_DLL_DIRS`) before the first extension import. A "DLL load failed"
on `import pcl` means neither variable was set.

## Usage

The API follows [python-pcl](https://github.com/sirokujira/python-pcl),
including the `cloud.make_*()` factory methods.

```python
import numpy as np
import pcl

cloud = pcl.PointCloud(np.random.rand(1000, 3).astype(np.float32))

vg = cloud.make_voxel_grid_filter()
vg.set_leaf_size(0.1, 0.1, 0.1)
downsampled = vg.filter()

kd = cloud.make_kdtree_flann()
indices, sqr_distances = kd.nearest_k_search_for_cloud(cloud, k=5)

seg = cloud.make_segmenter()
seg.set_model_type(pcl.SACMODEL_PLANE)
seg.set_method_type(pcl.SAC_RANSAC)
seg.set_distance_threshold(0.01)
inliers, coefficients = seg.segment()

pcl.save(downsampled, "out.pcd", binary=True)
```

### Segmentation, end to end

PCL hands back indices and model coefficients; `ExtractIndices` and
`ProjectInliers` turn them into clouds:

```python
seg = cloud.make_segmenter()
seg.set_model_type(pcl.SACMODEL_PLANE)
seg.set_method_type(pcl.SAC_RANSAC)
seg.set_distance_threshold(0.01)
indices, coefficients = seg.segment()

extract = cloud.make_ExtractIndices()
extract.set_indices(indices)
plane = extract.filter()            # the fitted plane
extract.set_negative(True)
rest = extract.filter()             # everything else
```

### Meshes

Triangulation and the hulls produce index tuples into a cloud;
`save_mesh` writes that pair out, and `load_mesh` reads it back:

```python
mesher = cloud.make_GreedyProjectionTriangulation()
mesher.set_InputCloud(cloud, normals)
mesher.set_SearchRadius(0.3)
pcl.save_mesh(cloud, mesher.reconstruct(), "surface.ply")

points, triangles = pcl.load_mesh("surface.ply")
```

PLY, OBJ and VTK can be written; PLY and OBJ read back. VTK is
write-only here because PCL's VTK-format *reader* lives in
`pcl/io/vtk_lib_io.h`, which needs the VTK libraries.

### Colour

`to_array()` keeps python-pcl's `(n, 4)` layout, whose fourth column is
the packed RGB value reinterpreted as a float — a bit pattern, not a
number, so arithmetic on it is meaningless. The uint8 views are what
colour handling actually wants:

```python
cloud = pcl.load_XYZRGB("scene.pcd")
xyz = cloud.to_xyz_array()      # (n, 3) float32
rgb = cloud.to_rgb_array()      # (n, 3) uint8

cloud.from_rgb_array(xyz, rgb)  # and back
```

Both views read the same union, so neither costs a conversion.

### Sensors

A grabber is PCL's streaming-sensor interface. Register a callback and
PCL delivers a cloud per frame, on its own thread:

```python
import pcl

grabber = pcl.PCDGrabber("captures/", frames_per_second=30, repeat=True)
grabber.register_callback(lambda cloud: print(cloud.size))

with grabber:          # start() / stop()
    time.sleep(5)
```

`pcl.HDLGrabber(corrections_file, pcap_file)` replays a Velodyne
HDL/VLP capture through the same interface, provided PCL's io library
was built with libpcap (conda-forge's is not): without it PCL's grabber
starts and stays silent, so the wrapper raises instead, and
`pcl.PCAP_SUPPORTED` tells you beforehand. Exceptions raised inside a
handler are printed and the stream continues — letting one escape into
PCL's callback would terminate the interpreter.

A handler may call anything on its own grabber: `stop()` there means this
frame is the last one. Handlers can be replaced while frames arrive, and a
grabber can be dropped, or Python exit, without stopping it first. A LiDAR
replay that was stopped starts again from the beginning.

### Registration

```python
icp = source.make_IterativeClosestPoint()
converged, transform, estimate, fitness = icp.icp(source, target, max_iter=100)

ndt = source.make_NormalDistributionsTransform()   # not in python-pcl
ndt.set_Resolution(1.0)
ndt.set_StepSize(0.1)
converged, transform, estimate, fitness = ndt.ndt(source, target)
```

`transform` is a 4x4 float32 array in Fortran order (Eigen is
column-major, so that is the layout PCL already has). Apply it without a
numpy round trip — the same call takes what `recognize()` returns:

```python
aligned = source.transform(transform)      # or pcl.transform_cloud(source, m)
```

A matrix that is not a rigid motion is rejected: PCL would apply a
scaling or reflecting one silently and hand back a distorted cloud.

All four of those *refine* a pose that is already roughly right. When
there is no initial guess at all, align from FPFH descriptors first and
hand the result to ICP:

```python
def describe(cloud):
    normals = cloud.make_NormalEstimation(); normals.set_KSearch(15)
    fpfh = cloud.make_FPFHEstimation()
    fpfh.set_InputNormals(normals.compute_cloud())
    fpfh.set_RadiusSearch(0.12)
    return fpfh.compute()

align = source.make_SampleConsensusPrerejective()
align.set_MaxCorrespondenceDistance(0.05)      # cloud units; no default fits
converged, transform, estimate, fitness = align.align(
    source, describe(source), target, describe(target))

converged, refined, _, _ = icp.icp(source.transform(transform), target)
```

### NaN points, empty clouds, missing inputs

PCL trusts its input: a NaN point reaching a kd-tree search, an empty
cloud or an input that was never set ends the whole process (an
assertion or a segfault) in many of its classes. The wrappers check
first and raise instead:

- `RuntimeError` -- something was not set (`set_InputCloud`, normals,
  coefficients), or the computation has no solution (point-to-plane ICP
  between two scans of a single plane).
- `ValueError` -- NaN or infinite points where the algorithm cannot take
  them, or too few finite ones. `clean, kept = cloud.remove_nan()` drops
  them; every point type except `PointCloud_Normal` has it.

Algorithms that do skip NaN points (voxel grids, normals, the target of
an ICP, a kd-tree's own cloud) still accept them. `cloud.is_dense` now
says whether the points are all finite however the cloud was filled.

### Parameters PCL does not check

Nor does PCL check its parameters: a NaN radius, a voxel of 1e-30, a
window larger than the image or a table of 0 entries segfaults, aborts or
never returns. These raise `ValueError` too, at the setter or, when it
depends on the data, at the call. Three to know about:

- A feature estimator needs `set_KSearch` or `set_RadiusSearch`, not
  both. PCL logs the mistake and returns no rows; here it is a
  `RuntimeError`.
- Voxel and leaf sizes must leave fewer than 2^29 cells along each axis
  of the cloud (a dense grid, fewer than 1e9 cells in all).
- FPCS / KFPCS refuse a `delta` that is too large for the cloud's size
  and sample count: the matches they store would not fit in memory.

A value that is merely slow -- two billion iterations -- is accepted.

### Inputs that do not fit each other

Normals of another length than the cloud, indices outside it, polygons
pointing past the hull's vertices: PCL reads out of bounds, or logs and
returns nothing. These raise `ValueError` or `IndexError`. Good to know:

- Clouds are shared with PCL, not copied, so refilling one after
  `set_InputCloud` changes the algorithm's input. The checks run at the
  call, on what the clouds hold then. A sample consensus model is built
  on its points and has to be built again.
- `FPFHEstimation` gives a NaN point a NaN row, and `ConvexHull`,
  `BilateralFilter` and `OrganizedNeighbor` queries leave NaN points out.
- Normals for the organized classes may be a plain `(n, 4)` array in
  raster order.
- `RangeImage` and `RangeImageSpherical` ignore points at the sensor:
  scanners report a missing return as (0, 0, 0).

### Wrapped so far

| area | classes |
|---|---|
| core | `PointCloud`, `pcl.load` / `pcl.save` (PCD, PLY, `.gz`; OBJ vertices read-only), `cloud.transform` / `pcl.transform_cloud` |
| point types | `PointCloud_PointXYZI`, `PointCloud_PointXYZRGB`, `PointCloud_PointXYZRGBA`, `PointCloud_Normal`, `PointCloud_PointNormal`, `PointCloud_PointWithViewpoint` (+ `pcl.load_XYZI` / `load_XYZRGB` / `load_XYZRGBA` / `load_PointNormal` / `load_PointWithViewpoint`) |
| filters | `VoxelGridFilter`, `ApproximateVoxelGrid`, `PassThroughFilter`, `StatisticalOutlierRemovalFilter`, `RadiusOutlierRemoval`, `ExtractIndices`, `CropBox`, `ProjectInliers`, `RandomSample`, `UniformSampling`, `FastBilateralFilter`, `CropHull`, `ShadowPoints`, `NormalSpaceSampling`, `SamplingSurfaceNormal`, `GridMinimum`, `LocalMaximum`, `FrustumCulling`, `MedianFilter`, `BilateralFilter`, `ModelOutlierRemoval`, `cloud.remove_nan()`, `FarthestPointSampling`, `CovarianceSampling`, `FastBilateralFilterOMP`, `NormalRefinement`, `VoxelGridLabel` (the majority vote is the wrapper's: PCL keeps the label of whichever point sorts first in each voxel), `VoxelGridCovariance`, `VoxelGridOcclusionEstimation`, `PlaneClipper3D`, `BoxClipper3D`, `Convolution3D` (Gaussian, + RGB), `Convolution` (2-D, + `pcl.BORDERS_POLICY_*`), `pcl.apply_morphological_operator` (+ `pcl.MORPH_*`) |
| keypoints | `HarrisKeypoint3D`, `HarrisKeypoint6D` (RGB, serial), `ISSKeypoint3D`, `SIFTKeypoint` (RGB), `SUSANKeypoint` (RGB), `TrajkovicKeypoint3D`, `SmoothedSurfacesKeypoint`; on organized RGBA images `HarrisKeypoint2D` (PCL's detection step corrected: it read uninitialised border memory and raced its suppression), `TrajkovicKeypoint2D` (+ `pcl.FOUR_CORNERS` / `EIGHT_CORNERS`), `AgastKeypoint2D` (AGAST 7_12s / 5_8, OAST 9_16; a fresh detector per frame, PCL keeps the first frame's), `BriskKeypoint2D` + `BRISK2DEstimation`; NARF (via `RangeImage.narf_keypoints`) |
| range image | `RangeImage`, `RangeImagePlanar` (from a cloud or a depth image), `RangeImageSpherical` (not on Windows, see below), `RangeImageBorderExtractor` (+ `pcl.BORDER_TRAIT__*`), `NarfDescriptor` (+ `pcl.CAMERA_FRAME` / `LASER_FRAME`), `pcl.bearing_angle_image` / `bearing_angle` |
| conditions | `ConditionAnd`, `ConditionOr` (nestable; field, `TfQuadraticXYZ`, packed RGB / HSI comparisons), `ConditionalRemoval` on XYZ, XYZRGB and XYZRGBA clouds (+ `pcl.CompareOp_*`) |
| console | `pcl.set_verbosity_level` / `get_verbosity_level` (+ `pcl.L_ALWAYS` .. `L_VERBOSE`); `pcl.PCL_VERSION`, the `(major, minor, revision)` built against |
| sample consensus | `SampleConsensus` (RANSAC, LMedS, MSAC, RMSAC, MLESAC, PROSAC via `pcl.SAC_*`; RRANSAC from PCL 1.15, refused before it, see below) / `RandomSampleConsensus` + `SampleConsensusModel{Plane,Line,Circle2D,Circle3D,Sphere,Stick,Cylinder,Cone,NormalPlane,NormalSphere,ParallelPlane,PerpendicularPlane,NormalParallelPlane,ParallelLine,Registration,Ellipse3D}` (TORUS / PARALLEL_LINES / REGISTRATION_2D refused, see below) |
| search | `KdTreeFLANN`, `OrganizedNeighbor`, `BruteForceSearch`, `FlannSearch` (single / multi kd-tree, k-means index), `OctreePointCloudSearch` (+ ray casting: `get_intersected_voxel_centers` / `_indices`), `OctreePointCloudChangeDetector`, `OctreePointCloudVoxelCentroid`, `OctreePointCloudDensity`, `OctreePointCloudOccupancy`, `OctreePointCloudPointVector`, `OctreePointCloudSinglePoint`, `OctreePointCloudAdjacency` (voxel graph, occlusion test) |
| compression | `OctreePointCloudCompression` / `OctreePointCloudCompressionRGB` (bytes in, bytes out; the `pcl.*_COMPRESSION_*` profiles), `OrganizedPointCloudCompression` (depth + colour images, organized clouds; only where PCL was built with libpng) |
| features | `NormalEstimation`, `IntegralImageNormalEstimation`, `DifferenceOfNormalsEstimation`, `MomentOfInertiaEstimation`, `VFHEstimation`, `CVFHEstimation`, `ESFEstimation`, `FPFHEstimation`, `PFHEstimation`, `SHOTEstimation`, `BoundaryEstimation`, `PrincipalCurvaturesEstimation`, `RSDEstimation`, `GRSDEstimation`, `SpinImageEstimation`, `GASDEstimation` / `GASDColorEstimation`, `OURCVFHEstimation`, `CRHEstimation`, `MomentInvariantsEstimation`, `NormalEstimationOMP`, `FPFHEstimationOMP`, `SHOTEstimationOMP`, `SHOTColorEstimation` (+ OMP), `PFHRGBEstimation`, `ShapeContext3DEstimation`, `UniqueShapeContext`, `PPFEstimation`, `PPFRGBEstimation`, `CPPFEstimation`, `SHOTLocalReferenceFrameEstimation` (+ OMP), `BOARDLocalReferenceFrameEstimation`, `FLARELocalReferenceFrameEstimation`, `IntensityGradientEstimation`, `IntensitySpinEstimation`, `RIFTEstimation`, `LinearLeastSquaresNormalEstimation`, `OrganizedEdgeBase` / `FromNormals` / `FromRGB` / `FromRGBNormals` (+ `pcl.EDGELABEL_*`), `GFPFHEstimation`, `ROPSEstimation`, `NormalBasedSignatureEstimation` (PCL's returns only NaN; its DCT / DFT are the wrapper's), `StatisticalMultiscaleInterestRegionExtraction`, `MultiscaleFeaturePersistence` (FPFH, + `pcl.NORM_*`), `pcl.compute_approximate_normals`, `pcl.compute_pair_features` |
| surface | `MovingLeastSquares`, `ConcaveHull`, `ConvexHull`, `GreedyProjectionTriangulation`, `Poisson`, `MarchingCubesHoppe`, `MarchingCubesRBF`, `GridProjection`, `OrganizedFastMesh` (+ `pcl.TRIANGLE_*` / `QUAD_MESH`), `BilateralUpsampling`, `SurfelSmoothing`, `EarClipping`, `SimplificationRemoveUnusedVertices`, `pcl.texture_mesh_with_cameras` (TextureMapping: which camera textures each face, and its UVs), `pcl.save_mesh` / `pcl.load_mesh` (PLY, OBJ, VTK; STL where PCL has VTK); where PCL was built with VTK also `MeshSmoothingLaplacianVTK`, `MeshSmoothingWindowedSincVTK`, `MeshSubdivisionVTK` (linear, Loop, butterfly), `MeshQuadricDecimationVTK` |
| registration | `IterativeClosestPoint`, `IterativeClosestPointNonLinear`, `GeneralizedIterativeClosestPoint`, `NormalDistributionsTransform`, `IterativeClosestPointWithNormals`, `SampleConsensusPrerejective` / `SampleConsensusInitialAlignment` / `FPCSInitialAlignment` / `KFPCSInitialAlignment` (global), and the correspondence pipeline as functions: `pcl.estimate_correspondences`, `reject_one_to_one` / `reject_by_distance` / `reject_by_features` / `reject_median_distance` / `reject_trimmed` / `reject_sample_consensus` / `reject_surface_normal`, `estimate_transformation` (SVD, LM, dual quaternion, SVD with scale, 2-D, three-point), `estimate_transformation_point_to_plane` (LM, linear least squares, weighted, symmetric), `estimate_correspondences_normal_shooting` / `_back_projection` / `_organized_projection`, `reject_var_trimmed` / `reject_poly` / `reject_organized_boundary`, `validate_transformation`; `GeneralizedIterativeClosestPoint6D`, `NormalDistributionsTransform2D`, `JointIterativeClosestPoint`, `PPFRegistration`, `IncrementalRegistration`, `MetaRegistration`, `LUM`, `ELCH`, `pcl.compare_pyramid_feature_histograms` |
| segmentation | `Segmentation` (SAC), `SegmentationNormal`, `EuclideanClusterExtraction`, `ProgressiveMorphologicalFilter`, `MinCutSegmentation`, `ConditionalEuclideanClustering`, `RegionGrowing`, `RegionGrowingRGB`, `ExtractPolygonalPrismData`, `SegmentDifferences`, `ApproximateProgressiveMorphologicalFilter`, `SeededHueSegmentation`, `OrganizedMultiPlaneSegmentation`, `SupervoxelClustering` / `SupervoxelClusteringXYZ` (+ `.lccp()` / `.cpc()` for LCCP / CPC segmentation), `OrganizedMultiPlaneSegmentation.segment_and_refine()`, `OrganizedConnectedComponentSegmentation` with `EuclideanClusterComparator`, `PlaneCoefficientComparator`, `EuclideanPlaneCoefficientComparator`, `EdgeAwarePlaneComparator`, `GroundPlaneComparator`, `RGBPlaneCoefficientComparator`, `LabeledEuclideanClusterExtraction`, `GrabCut`, `UnaryClassifier`, `pcl.random_walker` |
| recognition | `GeometricConsistencyGrouping`, `Hough3DGrouping` (repeatable; BOARD hole detection optional, since it is random), `GreedyVerification`, `PapazovHV`, `GlobalHypothesesVerification` (PCL's class copied with its inverted normal test fixed: as shipped it keeps or drops every hypothesis), `pcl.match_descriptors` (FLANN), `CRHAlignment` (roll candidates from two CRH histograms), `TrimmedICP`, `pcl.occlusion_filter` / `get_occluded_cloud` (against an organized scene), `ZBuffering` (against an unorganized one; PCL's keeps the wrong points, so the buffer is the wrapper's), `ObjRecRANSAC` (its depth image corrected: PCL recognises nothing beyond the scene's last point), `ImplicitShapeModelEstimation` (FPFH words; train, find, save / load; the model is read by the wrapper, as PCL's reader zero-fills everything after a subnormal weight under libc++), `LineRGBD` (LINEMOD on colour gradients + normals, + semi-scale-invariant detection), `DOTMOD` (with PCL's colour-gradient DOT modality corrected: it uses pi = 4 tan 1 and does not compile with clang) |
| 2d | `pcl.image_kernel` (Sobel, Prewitt, Roberts, derivatives, Gaussian, LoG), `pcl.image_convolve` (correlation; clamp / mirror / zero borders), `pcl.image_edges` (Sobel / Prewitt / Roberts gradients), `pcl.image_canny`, `pcl.image_log`, `pcl.image_morphology` (gray and binary erosion / dilation / opening / closing), `pcl.image_binary_operation`, `pcl.structuring_element` |
| common | `PCA`, `pcl.line_line_intersection` / `plane_plane_intersection` / `three_planes_intersection`, `pcl.histogram_distance` (all 13 of norms.h), `pcl.transformation_from_correspondences` (weighted), `pcl.estimate_projection_matrix` (P and K of an organized cloud), `pcl.poses_from_matches` (PosesFromMatches: pose hypotheses from 1, 2 or 3 6-DoF matches) |
| ml | `pcl.kmeans`, `SVM` (libsvm: C / nu / one-class / regression, train, classify with probabilities, save / load) (not on Windows, see below), `DenseCrf` (Gaussian and bilateral pairwise terms, MAP and marginals), `CrfSegmentation` (labels a coloured cloud from a few annotated points; PCL's pipeline on `DenseCrf`, since PCL's class is wrong throughout) |
| outofcore | `OutofcoreOctree` (create / open a disk-backed octree, add, box queries, voxel centres, level of detail) -- only where PCL has outofcore, which it builds only with VTK |
| stereo | `BlockBasedStereoMatching`, `AdaptiveCostSOStereoMatching` (disparity map, organized cloud with or without colour, median filter), `pcl.disparity_to_cloud` (+ intensity), `pcl.digital_elevation_map` |
| tracking | `ParticleFilterTracker`, `KLDAdaptiveParticleFilterTracker` (on `PointCloud`, on `PointCloud_PointXYZRGBA` with `add_HSVColorCoherence`, on `PointCloud_PointNormal` with `add_NormalCoherence`; `exact_coherence` for kd-tree instead of voxel pairing), `PyramidalKLTTracker` (pixels across organized colour frames + the rigid motion they imply; PCL's own barely moves a point, so it runs with its gradients and window placement corrected) |
| people | `pcl.hog` / `pcl.hog_descriptor_size` |
| sensors | `PCDGrabber` (files, a directory or a .tar of PCD files), `HDLGrabber`, `VLPGrabber` (both replaying a .pcap where PCL's io was built with libpcap, `pcl.PCAP_SUPPORTED`), `ImageGrabber` (a directory of depth + colour images, PNG / TIFF or .pclzf, read by index) |
| io | `pcl.load` / `pcl.save` for PCD, PLY, OBJ (vertices), IFS and x-y-z text (`pcl.load_ascii` for other separators); `pcl.load_mesh` for PLY, OBJ, IFS; `pcl.load_polygon_file` / `save_polygon_file` (STL, VTK, PLY, OBJ through VTK, where PCL has it); `pcl.save_png`, `pcl.extract_image` (z / rgb / normal / curvature / intensity of an organized cloud), `pcl.label_image`, `pcl.lzf_compress` / `lzf_decompress`, `.pclzf` files (`write_pclzf_depth` / `_rgb` / `_yuv422` / `_bayer8` / `_parameters`, `read_pclzf_depth`, `read_pclzf_image` for any colour format, `read_pclzf`), `pcl.debayer` |

The built artifacts are native extension modules (`_pointcloud`,
`_filters`, `_kdtree`, `_segmentation`; `.so` on Linux/macOS, `.pyd` on
Windows) installed into the `pcl` package.

### Not wrapped, and why

- **`pcl/visualization`** — a VTK rendering front end (windows, an
  interactor loop, OpenGL); everything here works headless. Render with
  whatever the caller already has (matplotlib, Open3D, `pcl_viewer`).
  The parts of PCL that only *compute* through VTK — mesh smoothing,
  subdivision, decimation, STL files, the out-of-core octree — are
  wrapped where PCL was built with VTK.
- **The rest of `pcl/people`** — `person_cluster.h` does an unconditional
  `#include <pcl/visualization/pcl_visualizer.h>`, so `PersonCluster`,
  `HeightMap2D`, `HeadBasedSubclustering` and
  `GroundBasedPeopleDetectionApp` (and `PersonClassifier`, which takes
  a `PersonCluster`) all inherit the VTK rendering dependency above.
  `GroundBasedPeopleDetectionApp` additionally needs a trained SVM file
  that this package cannot ship. `HOG` includes only `point_types.h`, so
  it is wrapped.
- **`SAC_RRANSAC` before PCL 1.15** — `RandomizedRandomSampleConsensus`
  up to 1.14 never returns on data with outliers: its pre-test rejects a
  candidate as soon as one point of a random 10% subset is an outlier,
  and the loop bound is only lowered once a candidate passes, so
  `max_iterations` is never consulted (reproduced on a plane with 20%
  outliers; the process had to be killed). `SampleConsensus` and
  `Segmentation.set_method_type` refuse it there with that reason.
  `SAC_RMSAC` shares the pre-test but does stop. PCL 1.15 pre-tests a
  single point by default, and both fit that plane like RANSAC.
- **`RFFaceDetectorTrainer`** (`pcl/recognition/face_detection`) — trains
  only from a directory of posed head views read by
  `FaceDetectorDataProvider`, and detects only with a forest trained
  that way; there is no such dataset here to train or test against.
- **`StereoGrabber`** — publishes nothing: `readAhead()` has the read of
  each image pair commented out and `valid_` is never set (1.14 and
  master). `BlockBasedStereoMatching` / `AdaptiveCostSOStereoMatching`
  take the image pairs directly.
- **`CorrespondenceRejectorSampleConsensus2D`, `SACMODEL_REGISTRATION_2D`**
  — they read `.u` and `.v` from points that also need `x, y, z`, and
  PCL defines no point type with both, so there is nothing to
  instantiate them on. `SampleConsensusModel` refuses the constant.
- **`SACMODEL_TORUS`, `SACMODEL_PARALLEL_LINES`** — values of PCL's
  `SacModel` enum with no model class behind them anywhere in PCL.
  `SampleConsensusModel` refuses both with that reason.
- **Live sensors** — `OpenNIGrabber`, `OpenNI2Grabber`, `ONIGrabber`,
  `RealSenseGrabber`, `DinastGrabber`, `EnsensoGrabber`,
  `DavidSDKGrabber`, `FotonicGrabber`, `RobotEyeGrabber`, `TimGrabber`
  and the live-network `HDLGrabber` / `VLPGrabber` constructors each
  need a device (or its vendor SDK at build time), so nothing here could
  test them; `ONIGrabber` replays `.oni` files but only through the
  OpenNI 1 runtime. Recorded data is covered: `.pcap` through
  `HDLGrabber` / `VLPGrabber` (tested on a synthetic VLP-16 capture),
  depth + colour images and `.pclzf` through `ImageGrabber`, PCD
  sequences through `PCDGrabber`.
- **The rest of `pcl/io/vtk_lib_io.h`** — the point-cloud / range-image
  / texture-mesh converters to and from `vtkPolyData` hand VTK objects
  across, which a numpy caller has no use for. Its mesh files are
  wrapped (`pcl.load_polygon_file` / `save_polygon_file`, and STL in
  `pcl.save_mesh` / `load_mesh`) where PCL has VTK; without VTK, PLY,
  OBJ, IFS and the legacy VTK writer still cover meshes.
- **`RangeImageSpherical` on Windows** — its constructor is inline, so
  its vtable is built in the caller's module, and that vtable needs
  `RangeImage::getSubImage` / `getHalfImage` (not exported from
  `pcl_common`) plus inline overrides reading `RangeImage`'s static
  lookup tables, which no module outside PCL can link there
  (`PCL_EXPORTS` is empty for consumers, so data never gets `dllimport`).
  Measured: the MSVC link fails on exactly those five symbols. The class
  raises `RuntimeError` on Windows; Linux and macOS have it.
- **`SVM` on Windows** — neither `pcl::SVM` / `SVMTrain` / `SVMClassify`
  nor the libsvm copy built into `pcl_ml` is marked `PCL_EXPORTS` (1.11
  through master), and a Windows DLL exports only what is marked, so no
  module outside PCL can link them: the MSVC link of `_ml` failed on 12
  unresolved externals, all SVM or libsvm. `pcl.SVM()` raises
  `RuntimeError` on Windows; `pcl.kmeans` and `DenseCrf` are exported and
  work there.
- **`CrfNormalSegmentation`** — `segmentPoints()` has an empty body.
- **`PlanarPolygonFusion`** — `addInputPolygons` only appends to a
  protected vector and nothing reads it back; there is no fusion to call.
  `segment_and_refine()` returns the planar regions it would be fed.
- **`OctreePointCloud2Buf`** (python-pcl's double-buffered octree) — its
  one use, finding the voxels that are new since the previous frame, is
  what `OctreePointCloudChangeDetector` wraps; the second buffer is an
  implementation detail of that. The base `OctreePointCloud` methods
  python-pcl exposes (`is_voxel_occupied_at_point`,
  `delete_voxel_at_point`, `get_occupied_voxel_centers`, ...) live on
  `OctreePointCloudSearch` here.

### Everything else in PCL's headers

Every class and struct declared in PCL 1.14's installed headers was
checked against this package. Beyond the entries above, what is left is
one of these:

- **Applications, not library API** — `pcl/apps` (the point-cloud
  editor's tools and commands, `DominantPlaneSegmentation`,
  `RenderViewsTesselatedSphere`), `pcl/in_hand_scanner` and
  `pcl/modeler` are Qt / OpenGL programs and their widgets.
  `DominantPlaneSegmentation` is a chain of wrapped parts (voxel grid,
  SAC plane, `ExtractPolygonalPrismData`, `EuclideanClusterExtraction`);
  `RenderViewsTesselatedSphere` renders through VTK.
- **`pcl/gpu`, `pcl/cuda`, `pcl/simulation`** — Ubuntu's `libpcl-dev`
  installs none of their headers, and they need a CUDA device or an
  OpenGL context to run at all.
- **Base classes and the working parts of wrapped algorithms** —
  `PCLBase`, the `Feature*` bases, `FilterIndices`, `SHOTEstimationBase`,
  the surface bases (`PCLSurfaceBase`, `SurfaceReconstruction`,
  `MeshConstruction`, `MeshProcessing`, `CloudSurfaceProcessing`),
  `CorrespondenceEstimationBase`, `GrayStereoMatching`,
  `AgastKeypoint2DBase`, `PCDGrabberBase`, `FileGrabber`; and inside
  them MLS's `MLSResult` / `MLSVoxelGrid`, BRISK's scale space and
  sampling pattern, GrabCut's `BoykovKolmogorov` max-flow and
  `GaussianFitter`, the supervoxel / LCCP graph types, CPC's
  `WeightedRandomSampleConsensus`, LINEMOD's modalities, energy maps and
  quantized templates (driven through `LineRGBD`), ObjRecRANSAC's ORR
  octree, model library, hypotheses and rotation space, Hough 3-D's
  vote space, ISM's vote lists, the verifiers' `RecognitionModel`s,
  DenseCrf's pairwise potentials and permutohedral lattice, outofcore's
  nodes, metadata and iterators, the HDL packet structs, PPF's hash and
  vote types, the LUM / ELCH graph vertices. Nothing a caller builds.
- **Optimisers and functors** — `BFGS` (+ `PolynomialSolver`), the
  Levenberg–Marquardt `OptimizationFunctor`s and the
  `WarpPointRigid` / `3D` / `6D` parameterisations they optimise over,
  `DefaultConvergenceCriteria` (the registration classes' iteration and
  epsilon setters configure it), SAC-IA's error functions, the SAC
  models' fitting functors.
- **Octree internals** — the node, container and iterator classes
  (branch / leaf nodes, index containers, depth-first, breadth-first,
  fixed-depth and leaf iterators) and `Octree2BufBase` (see above): C++
  traversal, where the wrapped octrees return what a traversal computes —
  occupied voxel centres, per-voxel indices, bounds, depth.
- **Compression stages** — `PointCoding`, `ColorCoding`,
  `OrganizedConversion` and the range coders inside the two wrapped
  compressors. `StaticRangeCoder` / `AdaptiveRangeCoder` are
  general-purpose entropy coders over bytes, which `zlib` and `lzma`
  already are.
- **Half-edge meshes** (`pcl/geometry`: `TriangleMesh`, `QuadMesh`,
  `PolygonMesh`, `MeshBase`, the circulators, `MeshIO`) — a C++ data
  structure whose per-element data and manifoldness are compile-time
  traits; every mesh function here takes and returns vertices plus
  index tuples instead. `LineIterator` and `OrganizedIndexIterator` walk
  an organized image's pixels, which is numpy indexing.
- **Decision forests and ferns** (`pcl/ml`: the `DecisionForest`,
  `DecisionTree` and `Fern` trainers and evaluators, `MultiChannel2D*`,
  the branch and statistics estimators) — a template framework
  instantiated with C++ feature handlers, data providers and statistics;
  the one concrete set PCL ships, pixel-pair comparisons on multichannel
  images, exists for `RFFaceDetectorTrainer` (above). scikit-learn's
  forests fill that role for a Python caller.
- **Helpers numpy or the standard library already is** — `VectorAverage`
  (`np.mean`, `np.cov`, `np.linalg.eigh`), `CentroidPoint`,
  `CloudGenerator` and the random generators (`np.random`),
  `PiecewiseLinearFunction` (`np.interp`), `BivariatePolynomialT` /
  `PolynomialCalculationsT` (`numpy.polynomial`), `ColorLUT`,
  `StopWatch` / `ScopeTime` / `EventFrequency` / `TimeTrigger` / `TicToc`
  (`time`, `threading.Timer`), `Synchronizer` (pairs two timestamped C++
  streams), `IntegralImage2D` (`np.cumsum` twice), `FunctorFilter`
  (`filters/experimental`: a C++ predicate per point — a boolean mask
  over `to_array()`), the point representations (feature-space layouts
  for C++ kd-trees; the searches and `pcl.match_descriptors` here take
  float arrays), `PointCorrespondence3D`, cloud iterators, field mappers
  and conversion functors.
- **Readers and writers as classes** — `PCDReader` / `PCDWriter`,
  `PLYReader` / `PLYWriter`, `OBJReader` / `MTLReader`, `IFSReader`,
  `LZFImageWriter` and the image wrappers (`ImageRGB24`, `ImageYUV422`,
  `IRImage`, ...) are reached through `pcl.load` / `pcl.save` and the
  `.pclzf` functions; `TARHeader` through `PCDGrabber`'s .tar support.
- **Exceptions** — PCL's exception classes surface as Python exceptions
  (`RuntimeError`, through Cython's `except +`).
- **Live-sensor drivers** — the OpenNI / OpenNI2 device, driver and
  frame-listener classes behind the live grabbers listed above.

## Using the pxd files from your own Cython code

The wheel ships every `.pxd`, so your own extension modules can take a
`pcl.PointCloud` and work on the C++ cloud inside it:

```cython
# distutils: language = c++
from pcl._pointcloud cimport PointCloud

def total_x(PointCloud cloud):
    cdef Py_ssize_t i
    cdef double total = 0
    for i in range(<Py_ssize_t> cloud.ptr().size()):
        total += cloud.ptr().at(i).x
    return total
```

Compile with C++17, PCL's and Eigen's include directories, and
`pcl.get_include()`, which holds the C++ headers the declarations under
`pcl.pxd.compat` refer to. Link the PCL libraries you call. Use the same
PCL that this package was built against.

## Performance

Measured against an identical native C++ program (PCL 1.14, 1M points —
run it yourself with `sh bench/run.sh`):

| operation | ratio vs C++ |
|---|---|
| `from_array` / `to_array` | ~1.0x |
| PCD save / load | ~1.0x |
| per-point `cloud[i]` in a Python loop | **80x** |

Bulk transfers and PCL calls run at native speed; only per-point Python
iteration is expensive (~85 ns/point). Use the array and whole-cloud APIs
and let PCL keep the loop — see [`bench/README.md`](bench/README.md).

## Regenerating the pxd files

```sh
pip install "git+https://github.com/sirokujira/cppast2autopxd.git"
python pxdgen/generate.py           # rewrites src/pcl/pxd/**/*.pxd
python pxdgen/generate.py --check   # CI mode: fail if committed pxd is stale
python pxdgen/check_pcl.py          # every declaration against the installed PCL
```

`src/pcl/pxd/` mirrors PCL's own directory tree — a flat layout would
collide, since PCL ships both `kdtree/kdtree.h` and `Search/kdtree.h`,
both `common/common.h` and `visualization/common/common.h`, and more.

To wrap more of PCL:

1. Extend a mirror header in `pxdgen/headers/pcl/` (or add a new one that
   mirrors the corresponding real PCL header path).
2. Add the `[[headers]]` entry to `pxdgen/modules/<group>.toml` (these
   files hold `[[headers]]` entries only; generator settings live once in
   `pxdgen/pcl_headers.toml` so they cannot drift).
3. `python pxdgen/generate.py`
4. Use the new declarations from a `.pyx` module, add its name to the list
   in `src/pcl/CMakeLists.txt`, and add tests.

`cppast2autopxd <header> --scaffold` generates a starting-point `.pyx`
(owned pointer, constructor/destructor, primitive-typed methods forwarded,
everything else as TODO comments) so the wrapper layer starts from
working code rather than a blank file.

## Tests

```sh
pytest tests/test_pxd_pipeline.py   # no PCL needed: generation + transpile
pip install . && pytest tests/      # full runtime tests (needs PCL)
```

## License

MIT License (see `LICENSE`).
