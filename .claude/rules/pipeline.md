# Pipeline rules (always loaded)

## The one pipeline (memorize)

```
pxdgen/headers/pcl/**/*.h   mirror headers (self-contained PCL API stand-ins)
   -> cppast2autopxd        config: pxdgen/pcl_headers.toml + pxdgen/modules/*.toml
src/pcl/pxd/**/*.pxd        GENERATED, committed
   -> cimport
src/pcl/*.pyx               hand-written wrappers
   -> cython --cplus -> C++ compile with the REAL PCL headers -> .so/.pyd
```

## Two backends, one committed output

- cppast2autopxd has two implementations. The committed pxd are the
  **libclang** backend's output; `generate.py --backend cppast` writes the
  C++ tool's output for the same config instead, so the two can be diffed.
  It does not combine with `--check` — the backends differ cosmetically
  (block-level vs per-function `nogil`, cimport order), so a byte
  comparison is meaningless there.
- Parity is gated by `tests/test_pxd_pipeline.py::test_cppast_backend_parity`:
  every job through the cppast backend must declare the same API surface
  per extern block, skip nothing, and compile under cython with its
  siblings. It auto-skips where the `cppast_autopxd` binary is absent and
  gates where it is present — the same shape as the real-PCL tests. CI's
  `pxd-parity` job installs the binary and checks it is found first:
  while every runner skipped, `const bool PCAP_REPLAY = true;` broke the
  C++ output unnoticed.
- What a platform needs to parse at all (macOS's SDK path, the define
  that gets an older libclang past Visual Studio 18's STL) lives in
  cppast2autopxd, not in `pcl_headers.toml`.

## Generated files are read-only

- `src/pcl/pxd/**/*.pxd` are generator output; the settings deny editing
  them. To change a declaration: edit the mirror header and/or the config,
  then run `python pxdgen/generate.py`.
- `python pxdgen/generate.py --check` must pass before any commit that
  touches the mirror headers or generator config
  (`pytest tests/test_pxd_pipeline.py` enforces it).

## Layout mirrors PCL's own tree

- `src/pcl/pxd/` has one subpackage per PCL module (`filters/`, `kdtree/`,
  `io/`, `segmentation/`, `sample_consensus/`, ...), matching
  `pxdgen/headers/pcl/`. A flat layout collides: PCL ships
  `kdtree/kdtree.h` **and** `Search/kdtree.h`, `common/common.h` **and**
  `visualization/common/common.h`, and four more such pairs.
- Every pxd directory needs `__init__.py` (so the wheel ships it) **and**
  `__init__.pxd` (so `cimport pcl.pxd.<group>.<module>` resolves). Tests
  check this.
- `generate.py` refuses two headers that write the same output path.

## Config split

- `pxdgen/pcl_headers.toml` — `[generator]` settings, typemap
  substitutions, and headers at PCL's include root.
- `pxdgen/modules/<group>.toml` — `[[headers]]` entries only. Anything
  else in these files is a hard error, so generator settings cannot drift
  between modules. Relative paths resolve against `pxdgen/`, exactly as in
  the base config.

## Mirror header discipline

- Mirror headers only need NAMES and TYPES to match the real PCL API; the
  real layout comes from the actual PCL headers at C++ compile time
  (`extern_from` points at the `pcl/...` real paths).
- Keep them self-contained (std headers only, no Eigen/Boost) so pxd
  regeneration works on machines without PCL.
- **Flatten inherited methods.** A concrete class re-declares the
  `setInputCloud` / `filter` entry points it needs instead of mirroring
  the `PCLBase` -> `Filter` -> `FilterIndices` chain. A pxd only claims a
  name exists on a type; C++ resolves it through the real bases.
- **Drop `const` inside template arguments.** Declare
  `shared_ptr<PointCloud<PointT>>` where PCL takes
  `shared_ptr<const PointCloud<PointT>>`: the implicit conversion makes
  the call compile and Cython handles the const-free form far better.

## PCL version policy: 1.11+

PCL 1.11 is the supported floor, enforced in `CMakeLists.txt` with a
`FATAL_ERROR` so an old PCL fails at configure time with a readable
message instead of inside template instantiation. 1.11 is where
`boost::shared_ptr` became `std::shared_ptr` across the API — the break
that forced python-pcl into per-version copies of every pxd and pxi.

Handle a version difference at the LOWEST rung that works:

1. **Declare the common subset.** Only put names that exist in every
   supported version into the mirror header. A declaration you leave out
   is an API nobody can call — which is the correct outcome for something
   that does not exist everywhere.
2. **Type renames -> typemap substitution.** One `[typemap.substitutions]`
   entry in `pcl_headers.toml`; no mirror header or pxd changes.
3. **Presence/signature differences -> config.** `include` / `exclude` in
   the `[[headers]]` entry, split across per-version module configs. The
   diff stays a few lines instead of a copied file.
4. **Genuinely incompatible -> C++ shim.** A header under `src/pcl/compat/`
   using `PCL_VERSION_COMPARE(>=, 1, 11, 0)` from `pcl/pcl_config.h`,
   exposing ONE version-independent name to the pxd.

Never use Cython `IF` / `DEF` for version branching (deprecated in Cython
3.0), and never duplicate a pxd or pyx per version — that is the
maintenance trap this pipeline exists to avoid.

`pxdgen/check_pcl.py` compiles a use of EVERY generated declaration --
method, constructor, field, function, enumerator -- against a real PCL
(`-fsyntax-only`, about a minute), so a mirror header that claims a name
PCL lacks is found without a wrapper calling it.
`tests/test_pxd_real_pcl.py` runs it in every Linux / macOS build job.
A template is instantiated with the arguments the wrappers use; when a
new class needs others, add them to `INSTANTIATIONS` there. It checks
names and types, not the bodies of the shims or of PCL's own templates:
only a build does that.

CI's `build / PCL 1.11` job builds and tests against conda-forge's
1.11.1, the floor; the others use what the runner ships (1.14, 1.15).
Before that job existed the floor was only audited by header, and the
package neither compiled nor imported there: GRSD's two RSD settings and
FrustumCulling's two-bound angles are 1.13,
`OrganizedNeighbor::setInputCloud` returns void before 1.14 (and leaves
the previous cloud's camera in place when it fails, which
`setOrganizedInput` clears), 1.11's `getMeanPointDensity` without
indices does not compile at all, and its `flann_search.h` declares
`FlannSearch` without including the definitions, which no library has
(an undefined symbol on `import pcl`; `search_args.h` includes the impl).

Running the suite there then found what no header audit can: answers
that upstream corrected later. Each is absorbed below the version that
fixed it, so a caller sees 1.14's behaviour. 1.12 and 1.13 have no build
job; for them the version bound was read in their sources, not run.

- `CropHull` in 3-D with `crop_outside = false` returns every point
  (1.12), `LocalMaximum` omits the neighbours it skipped (1.13):
  `filter_fixes.h` takes the complement of the half that is right.
- `BoxClipper3D(rodrigues, translation, size)` stores the box's pose
  uninverted and at full size (1.14): `clipBox` builds the inverse.
- `GridProjection` leaves the mesh scaled to 1 (1.13): scaled back.
- `PPFRegistration` votes in radians instead of bins (1.12) and writes
  one bin past its accumulator (1.14): `ppf_voting.h` restates it.
- The particle filters' normals path is compiled out behind a macro
  nothing defines (1.12), and `NormalCoherence` calls `exit(1)` on a zero
  normal (1.13): `WeighingNormals` and `SafeNormalCoherence`.
- `vtk2mesh` dereferences the points of a failed read (1.12): the shim
  reads the file once itself first.
- `MultiscaleFeaturePersistence` assigns past the end of a vector it only
  reserved, tests no scale after the first and takes a sum for the mean
  (1.13): restated in `feature_types.h`. GCC 13 got away with it, CI's
  GCC 15 crashed -- run the floor with both.
- `SAC_MLESAC` has a wrong inlier weight (1.12) and `ImageGrabber` reads
  no frame whose name holds no time stamp (1.13.1): documented, the
  latter as a ValueError.

`LUM` is Eigen's doing, not PCL's: once every correspondence agrees it
solves G x = B with G = 0, which Eigen 3.3 answers with NaN and 3.4 with
0. `LUMGraph::compute` runs one iteration at a time and keeps the last
finite poses.

That job sets `CXXFLAGS=-march=x86-64`. The runner's Ubuntu is the
amd64v3 variant, where AVX is on by default; Eigen then uses its own
aligned malloc, conda-forge's PCL (no AVX) uses plain free, and the first
`filter()` segfaults. Reproduced with `-march=x86-64-v3`.

The header audit: every PCL header an `extern_from` or a shim `#include`
names was looked up at the `pcl-1.11.0` tag. Two are newer, both 1.13: `farthest_point_sampling.h`
and `sac_model_ellipse3d.h`. Both sit behind rung 4 —
`pclcompat::FarthestPointSampler` (`filter()` throws before 1.13) and
`SAC_MODEL_ELLIPSE3D` (-1 before 1.13) — and both shims were compiled
with `PCL_VERSION` forced to 1.12 to prove the fallback builds. The
recognition / stereo batch added twelve (CRH alignment, trimmed ICP, ObjRecRANSAC, occlusion reasoning, ISM,
LineRGBD, DOTMOD and its modality, the three stereo headers, FPFH's
impl): all at 1.11 with the signatures the shims call. So were the
extras' three (`agast_2d.h`, `texture_mapping.h`, the `.pclzf`
YUV / Bayer reader-writers in `lzf_image_io.h`). And the VTK mesh
batch's six (the four `vtk_smoothing/` classes, `vtk_lib_io.h`'s
`load` / `savePolygonFile`, `poses_from_matches.h`). The KLT status
getter was renamed in 1.12 (`getPointsToTrackStatus` returning
PointIndices before); `tracking_args.h` branches on the version and
both branches were compiled.

Behaviour can change between versions with no API change, too, which
no header audit finds: 1.15 made RRANSAC and RMSAC pre-test ONE point
by default instead of 10% of them (`setNrSamplesPretest`), which ends
the RRANSAC hang below and lets RMSAC fit noisy data. The refusal and
the RMSAC test branch on `pcl.PCL_VERSION`, the version compiled
against (`compat/version_args.h`, since `pcl_config.h` has only
macros). The CI runners are 1.15, so a 1.14-only expectation fails
there and nowhere else -- run the suite against both before trusting
a measured number (a conda-forge env gives a second PCL locally).

## C++ shims (src/pcl/compat/)

Shims are the rung-4 escape hatch, and not only for version differences —
also for anything Cython cannot state. They live in `src/pcl/compat/`,
are reached as `pcl/compat/<name>.h` (CMake puts `src/` on the include
path), and get a mirror header like any other.

The rule that makes them work: a shim exposes ONE name Cython can express
and keeps everything else on the C++ side. `grabber_callback.h` is the
worked example — it hides a `std::function` (unbuildable from a Python
callable) and the thread rules below, exposing a C function pointer plus
an object that holds the handler.

A shim lives in its own namespace (`pclcompat`), so its signatures name
PCL's types with a `pcl::` qualifier the extern block does not own. Those
resolve through `extra_cimports` — cppast2autopxd accepts a qualified
name whose tail is already known to the pxd.

## Callbacks and the GIL

PCL invokes grabber callbacks on its own thread with no GIL held. The
Cython trampoline must be `noexcept nogil` and acquire the GIL itself,
and it must swallow every Python exception: letting one unwind out of a
`noexcept` C function called from a signals2 slot is `std::terminate`,
i.e. the interpreter dies with no traceback. Print and continue instead.

The other direction is easier to miss. PCL waits for the frame in flight
in `stop()`, `start()` and the destructor (PCDGrabber's timer holds its
mutex during the callback, HDLGrabber joins its threads), and that frame
may be waiting for the GIL. Measured before `CloudStream` existed:
dropping a streaming grabber hung, so did leaving Python while one ran,
replacing a handler segfaulted, `stop()` inside a handler never returned.
The rules `grabber_callback.h` and `_grabber.pyx` now follow:

- Anything that waits for PCL's thread runs `nogil`, `__dealloc__`
  included.
- The slot is never given the handler itself. A frame waiting for the GIL
  would call one that was replaced meanwhile; it gets a `CloudTarget`, and
  reads the handler from it with the GIL held. Whoever changes the handler
  holds the GIL and tells the C++ side BEFORE dropping the reference.
- `@cython.no_gc_clear`, or the collector drops the handler before
  `__dealloc__` has stopped the thread that calls it.
- Inside a callback PCL can neither be stopped nor deleted by that thread;
  a helper thread does it.
- An `atexit` hook stops every stream: during finalization a thread that
  asks for the GIL never gets it.

HDLGrabber has faults of its own (1.11 through 1.15): its packet queue
stays closed after `stop()`, so a restart delivers nothing and the shim
builds a new grabber; and a .pcap libpcap cannot open is a null pointer it
goes on with, so `_check_capture` looks at the header first. Test such
things in a subprocess with a timeout (`test_grabber.py`), or a hang takes
the test run with it.

A class whose C++ object is made in `__init__` rather than `__cinit__` can
be reached without it (`__new__`, a subclass that forgets `super()`), so
its methods need a check; making every type with `__new__` alone and
calling each member in a forked child found the grabbers and comparators.

## Upstream bugs belong in the wrapper, not in the caller's lap

`VFHEstimation::compute()` segfaults when no normals were set, and
`PCDGrabber` with `frames_per_second=0` calls `std::terminate`, both
inside PCL 1.14.0 — reproducible in plain C++, so nothing a binding can catch. The
wrapper raises a `RuntimeError` naming the cause instead of letting the
process abort. Same principle for a silent no-op: PCL treats a directory
path as a single file and returns a zero-frame grabber, so the wrapper
expands directories itself.

`DifferenceOfNormalsEstimation` is the same shape of problem one level
up: it makes `Feature::compute()` **private**, so `computeFeature()` is
the only way in — and `computeFeature()` writes `output[i]` for every
input point without ever resizing `output`, because resizing was
`compute()`'s job. Calling the only public entry point as documented
therefore writes past the end of an empty cloud. The wrapper sizes the
output itself before the call. Verified both ways in plain C++: empty
output segfaults, pre-sized output returns.

`ParticleFilterTracker` is a third: it declares `bool changed_{false}`
and never assigns it — only the OMP subclasses do — while
`computeTracking()` gates both `resample()` and `update()` on that flag.
The plain tracker therefore computes particle weights and throws them
away, and `getResult()` returns the initial pose on every frame. The
wrapper tracks `ParticleFilterOMPTracker` instead. Verified in plain C++
against 1.14: the base reports (0,0,0) for a moving object, the OMP one
follows it.

`RandomizedRandomSampleConsensus` (`SAC_RRANSAC`) is a fourth, and a
hang rather than a crash: its loop runs while `iterations_ < k` with `k`
initialised to the largest double and only lowered once a candidate
passes the pre-test, and the pre-test rejects a candidate as soon as ONE
point of a random 10% subset is an outlier — so with any real outlier
fraction no candidate ever passes and `max_iterations` is never
consulted (read in `impl/rransac.hpp`; a plane with 20% outliers ran
for ten minutes before being killed). `SampleConsensus` and
`Segmentation.set_method_type` refuse the constant with that reason --
below 1.15 only: 1.15's one-point pre-test lets candidates pass, and the
same plane then fits (measured against conda-forge's 1.15.1).

Hypothesis verification has a quieter version of the same trap:
`PapazovHV` iterates `complete_models_`, which `addModels()` only fills
when occlusion reasoning is on, so called the obvious way it returns an
EMPTY mask (measured in plain C++ against 1.14; GreedyVerification reads
the visible models and is fine). `hypotheses_args.h` always passes the
models as both. `GlobalHypothesesVerification`'s `addModel` keeps only
the points whose normals are NOT finite (an inverted check, 1.11
through master), so a hypothesis is kept or dropped whatever the scene:
all kept on a noisy scene, none on exact normals (plain C++, two boxes
on a table plus two misplaced copies, 10 runs each: PCL kept none, the
corrected copy the two real boxes and neither copy). `addModel` is private and non-virtual in a class pcl_recognition
instantiates, so no subclass can reach it: `compat/hv_go_fixed.h` is
1.14's header and impl copied into `pcl::pclcompat_hv` (licence kept)
with that test inverted, its OpenMP pragma dropped (`default(none)`
again) and its three `pcl::ScopeTime`s -- which write "took n ms" to
`std::cerr` on every `verify()` -- silenced. Copying a whole class is
the last resort; say in its header exactly what differs from PCL's.

`EarClipping` mis-triangulates most concave polygons (L, U and C shapes,
both windings, jittered or not) while getting every convex one right.
`surface_args.h` clips polygon by polygon and checks that the triangles
tile the polygon, and the wrapper raises on a failure instead of
returning triangles outside it. Same for the octree's ray casting:
`max_voxel_count` is compared against each subtree's own count, so the
result overshoots (3 voxels for a maximum of 2); the list is nearest
first, so `octree_args.h` truncates it to what the limit means.

Several more absorbed in the second surface/search batch, each a silent
wrong answer otherwise: `BilateralUpsampling` never initialises its
camera matrix (the wrapper always sets one, Kinect VGA by default);
`SurfelSmoothing::computeSmoothedCloud` returns nothing at all when the
normals are missing or mis-sized (the wrapper checks first);
`NarfDescriptor`'s `support_size` defaults to -1 (the wrapper requires a
positive one); `OrganizedNeighbor::setInputCloud` returns false for a
non-projective cloud and then answers queries anyway (the wrapper
raises).

The remaining features added their own: `IntensitySpinEstimation` and
`RIFTEstimation` have a fixed-size output type but settable bin counts,
and a product above 20 / 32 writes past every histogram, so the
wrappers take the bins only as a pair whose product fits; `ROPSEstimation`
fixes its rotations at 3 for the same reason. `SHOTColorEstimation`
packs whichever halves are enabled at the front of its 1344 values, so
the wrapper returns exactly that width. `NormalBasedSignatureEstimation`
returns only NaN (0 of 18,000 values finite in plain C++; same on
master): its DFT evaluates `cos(2 pi / (N k n))`, dividing by zero for
every n = 0 term, its DCT indexes the cosine by the row instead of the
coefficient, and the sample angles use integer division.
`compat/normal_signature.h` overrides `computeFeature` -- PCL's sampling,
a real DCT-II and DFT magnitude -- and the result is exactly invariant
to a rotation about the normal by whole sample steps (saddle surface,
plain C++ and the tests). And the
`PPFRGBEstimation` impl calls a function its header never includes,
which `compat/ppfrgb.h` supplies.

The second keypoint/filter batch: `HarrisKeypoint2D` runs the 3-D
`Keypoint::initCompute`, which logs "init failed" and returns nothing
unless a neighbour-search radius or k is set -- a parameter the 2-D
detector never uses -- so the wrapper sets k = 1. `BRISK2DEstimation`
erases border keypoints from the cloud it is given; the wrapper returns
the survivors with the descriptors so the rows still line up.
`HarrisKeypoint6D` is header-only and its OpenMP loops say
`default(none)` without listing what they read, which GCC 9+ rejects
(same on master); it lives in `_keypoints_serial`, built with the
`PCL_WITHOUT_OPENMP` target property (top-level CMakeLists.txt) so the
pragmas are ignored. `convolution_3d.h` uses `pcl::search::KdTree`
without including it; `filter_args.h` includes it first.

`VoxelGridLabel`'s "majority label" is no vote at all (1.11 through
master): only each voxel's first point goes into the label map -- the
loop over the rest never adds one -- and its counter reads
`it->second = it->second++`, which does not count either. The answer is
the label of whichever point `std::sort` (not stable) puts first, so a
lone point beats four (plain C++), and libstdc++, libc++ and MSVC put
different points first: the test passed on Linux by luck and failed on
macOS and Windows. `filter_args.h` repeats PCL's voxel index arithmetic
through the public `getMinBoxCoordinates` / `getDivisionMultiplier`
(the output is one centroid per occupied voxel in index order) and
votes over every point; ties go to the smaller label, as PCL's map
would. No leaf layout: that allocates the whole grid.

Compile-time, too: `OctreePointCloudVoxelCentroid::getVoxelCentroidAtPoint`
in 1.14 calls a dependent-base member without `this->`, which two-phase
lookup rejects, and PCL never instantiates the header-only class itself
so nothing upstream notices. `octree_args.h` subclasses it and does the
lookup correctly; the broken member is never instantiated.

The registration batch: `PyramidFeatureHistogram` is a DENSE array --
every level allocates the product of its per-dimension bin counts, so
FPFH's 33 dimensions need 2^33 counters at two bins an axis (a
`vector::_M_fill_insert` length error in practice) -- and `at()`
indexes it with no bounds check, so a value outside the input range
writes past the end. `compare_pyramid_feature_histograms` takes 1..16
dimensions, caps the level-0 total and refuses out-of-range values.
The 2-D SAC registration pair needs a point type with x, y, z AND u, v
that PCL does not define, and `SACMODEL_TORUS` / `PARALLEL_LINES` are
enum values with no class: all are listed in the README and refused
where a constant reaches us. `CorrespondenceRejectorFeatures` is not
used at all: besides not compiling in 1.11-1.14 (it calls a
`getClassName()` its container lacks; 1.15 fixed that), it compares
descriptor i of the source with descriptor i of the target for the i-th
correspondence whatever points that one joins (four true matches in
reversed order: 0 kept), stops at the first descriptor that fails but
has already kept the pair for each one before it, and so writes up to
keys x n results into n slots (plain C++, two passing descriptors: ASan
heap overflow; same code in 1.11 and master).
`pcl.reject_by_features` is a loop in `_registration.pyx`.
Two merely surprising ones are documented in the docstrings instead:
`CorrespondenceEstimationOrganizedProjection` truncates the projected
pixel coordinate, and `NormalDistributionsTransform2D` stays at the
initial pose (reporting convergence) on zero-thickness structure,
whose near-singular cell Gaussians give no gradient.

The segmentation batch, each measured before it was absorbed:
`EuclideanClusterComparator::setExcludeLabels` keeps ONLY the labels in
its set (the 1.11 rewrite from `vector<bool>` inverted the test; still
so on master), so `segmentation_args.h` probes which way the installed
PCL reads it -- two coincident points, one label, that label in the
set -- and passes the set or its complement. `extractLabeledEuclideanClusters`
writes `labeled_clusters[label]` without sizing the vector, a segfault
in plain C++ (still on master); the shim sizes it. `PlaneCoefficientComparator`'s
constructor stores its 2-degree default as an angle where `compare()`
wants the cosine, so the shim always goes through the setter.
`GrabCut::setBackgroundPointsIndices` treats its indices as the possible
FOREGROUND, the opposite of its name; the wrapper calls it
`set_ForegroundRegion`. `segmentAndRefine` traces contours from the
last inlier, which `refine()` no longer keeps in raster order (a
refined wall ended on the image corner and got an empty contour); the
shim re-traces from the raster-last one. `pcl::Kmeans` divides by an
empty cluster's size, so `UnaryClassifier` training can return a NaN
centre that then poisons the chi-square search; the wrapper replaces
it with a duplicate centre of the same set. `CrfSegmentation` is wrong
throughout (1.11 through master): each annotated voxel's energy lands
in slot "labels seen so far" instead of its label's, the output reads
`labels[r[i]]` past the label list, grid coordinates come from
`(x, y, y)`, positions from the annotation cloud's voxels and colours
from the input cloud's as if the two lined up, kernel parameters are
uninitialised, label 1 is hard-coded as unreliable, and it prints to
stdout (plain C++, two colour blobs annotated 2 and 5: only 0s and
5s came back). Its members are protected but every step is wrong, so
`ml_args.h`'s `crfSegment` runs the same pipeline on `pcl::DenseCrf`
(exported, so Windows too): one voxel grid, majority label per voxel,
one CRF label per distinct annotation, a label per input point.

The io batch: `saveIFSFile<PointXYZ>` writes `PCLPointCloud2::data`
verbatim, PointXYZ's padding float included, while the reader takes 12
bytes per vertex -- every point after the first comes back shifted
(plain C++; same on master); `io_args.h` writes a packed blob through
`IFSWriter` instead. `ImageGrabberBase::getCloudPCLZF` bounds-checks
with `>` instead of `>=`; the shim checks first. And `ImageGrabber`
projects each indexed frame with that frame's XML but never updates the
intrinsics `getCameraIntrinsics` reports -- documented, not absorbed.
PNG writing goes through VTK inside PCL and `png_io.h` is only installed
when PCL had VTK, so the shim tests `__has_include` rather than the
private `PCL_BUILT_WITH_VTK`. conda-forge builds PCL's io without
libpcap, and `HDLGrabber` / `VLPGrabber` then start on a .pcap and
deliver nothing -- no error. PCLConfig.cmake lists io's optional
dependencies in `pcl_io_opt_dep`; the top-level CMakeLists.txt reads it,
`_grabber` refuses a `pcap_file` without pcap, and `pcl.PCAP_SUPPORTED`
says which applies.

The octree / compression batch: `OctreePointCloudAdjacency::testForOcclusion`
walks towards the camera casting `(p - min) / resolution` to unsigned
keys, so once the walk leaves the bounding box -- whenever the camera
is outside it, the usual case -- the keys wrap and hit unrelated voxels
(plain C++: a point with nothing in front of it reported occluded; the
same scene with the box stretched over the camera answers correctly).
`octree_args.h` re-walks with the public calls and stops at the box.
The same class resets its bounding box from the points on every
`addPointsFromInputCloud`, so it gets no `define_bounding_box`.
`OrganizedPointCloudCompression`'s decoder sets width / height and then
fills the cloud with `push_back`, which resets the height to 1;
`compression_args.h` restores the size from the stream header.

The tracking batch: the OMP particle trackers set `changed_` only on
their no-normals path, so `setUseNormal(true)` -- which normal coherence
needs -- brings back the base class's dropped updates (plain C++: a box
moved 8 cm reads 0.0000; 1.11 through master). `WeighingNormals` in
`tracking_args.h` sets the flag after `weight()`. `PyramidalKLTTracker`
had three faults, all in its two virtual stages (1.11 through master):
level 0's gradients are padded twice and so read with the wrong stride,
the Scharr gradients keep their 32x gain so every Lucas-Kanade step is
1/32 long, and `track()` places windows at unpadded coordinates in
padded images, `track_width * 2^level` pixels off. Stock PCL reports
0.5-0.9 px for a 2 px shift; `CorrectedKLT` overrides `computePyramids`
and `track` (PCL's code with those three fixed, plus a NaN guard on the
3-D pairs) and is exact on whole-pixel shifts. `pyramidal_klt.h` also
uses `InterpolationType` without including `pcl/common/io.h`; the shim
includes it first.

The recognition batch: `ImplicitShapeModelEstimation` casts its feature
estimator to `FeatureFromNormals` and calls through the result unchecked
(a spin-image estimator segfaults), its `alignYCoordWithNormal` divides
by zero for a normal exactly along x or z (NaN votes reach the
mean-shift kd-tree), it uses NaN normals as given, and `calculateSigmas`
takes the largest dot product of two points as the object's size;
`recognition_extra.h` fixes the estimator (FPFH into all 153 bins),
cleans and tilts the normals, and passes diameter / 10.
`occlusion_reasoning::ZBuffering` initialises a quarter of its depth
buffer, writes with row length w but reads with h, and its smoothing
overruns the buffer for a non-square image (plain C++, 64 x 48 wall:
12 of 96 visible points kept, then an ASan heap overflow; same on
master); `recognition_extra.h`'s `DepthBuffer` is the same projection
and test on one consistent buffer, with z <= 0 skipped and the
smoothing window clipped at the border rather than blanking it.
`implicit_shape_model.h` also includes an Eigen-internal header before
`<Eigen/Core>`. `LineRGBD::createAndAddTemplate` takes its 3-D box from
whatever cloud it is handed, so the shim hands it the masked points.
DOTMOD's template size and anchor are pixels (undocumented) and it reads
half a bin past the window; the wrapper refuses windows that do not fit.
Its only modality, `ColorGradientDOTModality`, sets `constexpr float pi
= std::tan(1.0f)*4` -- 6.23, halving every gradient angle -- and clang
rejects that line where the template is defined, so the header cannot be
included at all on macOS (GCC folds `std::tan` as an extension; found by
the Homebrew build). `recognition_extra.h` carries the class copied with
pi corrected (`ColourGradientDOT`); an explicit specialisation of the
member would not help, the error is at definition. Before trusting a
header-only PCL class, compile it with clang as well as GCC
(`clang++ -fsyntax-only`, no OpenMP needed for that).
ObjRecRANSAC prints progress on every call: `OBJ_REC_RANSAC_VERBOSE` is
defined in its header, so it is compiled into pcl_recognition.
`ISMModel::loadModelFromfile` reads its text format with `>>`, and
libc++ sets failbit on a subnormal float (ERANGE; libstdc++ does not)
-- learned weights underflow into that range routinely -- so on macOS
every value after the first such weight read as 0 while `true` came
back. PCL never checks the stream at all, so a truncated file "loads"
on every platform. `recognition_extra.h` reads the same format with
`strtof` and refuses a short, garbled or inconsistent file. Proven with
conda-forge's libc++ on Linux: `"0.5 8.4e-39 0.25" >> a >> b >> c`
leaves `c` unread.

The stereo batch: `DigitalElevationMapBuilder` can round a disparity
just under the maximum into one histogram past the end;
`stereo_args.h` drops those with the same float arithmetic first.

The 2d / common / ml / outofcore batch: `pcl::Edge` declares six
`computeDerivative*` members it never defines (a link error; the
`DERIVATIVE_*` kernels give the same), and `detectEdgeLoG` only compiles
with PointXYZI output. `Morphology`'s gray erosion / dilation use -1 as
"nothing seen yet", so a pixel of exactly -1 is mishandled;
`image2d_args.h` shifts negative images to non-negative and back (both
operations commute with that). The LoG kernel is divided by its own sum,
which tends to 0 as the kernel outgrows sigma -- documented, not
absorbed. `SVMTrain::trainClassifier` calls `exit(1)` when libsvm
rejects the parameters; `ml_args.h` runs `svm_check_parameter` first and
raises instead, and frees the libsvm problem rows PCL leaks (ASan).
`DenseCrf::mapInference` writes into a vector it never sizes.
`estimateProjectionMatrix`'s `indices` defaults to `{}`, and the
ConstCloudIterator it builds from that visits no point, so called as
documented it returns P = [1 0 0 ...] with residual 0; `common_args.h`
passes every index. In
outofcore a freshly built tree answers every query with nothing (reads
see only the node files, not the write buffers; 0 of 5,030 points), and
`OutofcoreOctreeBase::flushToDisk` calls a node method that does not
exist, so it has never compiled; `outofcore_args.h` closes and reopens
the tree after each change, which flushes through the destructor.
outofcore is optional at build time: PCL builds it only with VTK, and
asking `find_package(PCL)` for it would make VTK REQUIRED, so the
top-level CMakeLists.txt looks for the library and the VTK targets
itself. PCL 1.15 can also be built against a system cJSON (`HAVE_CJSON` in
`pcl_config.h`), and its outofcore headers then include
`<cjson/cJSON.h>`, which Ubuntu 26.04's libpcl-dev does not pull in;
CMakeLists.txt looks for that header too and skips `_outofcore` with a
message when it is missing (CI installs libcjson-dev).

The extras: `AgastKeypoint2D` builds its detector on the first
`compute()` -- from that image's size and threshold -- and keeps it, so
a later frame of another size is read with the first one's row length
and `setThreshold` after the first call does nothing (plain C++ against
1.14: a 120-wide frame after a 40-wide one, 0 corners where a fresh
detector finds 4; threshold 150 on a contrast of 100 still finds 4; same
code at 1.11). `keypoint_args.h` hands it a fresh detector of the chosen
kind on every call. `TextureMapping` logs each camera at INFO and treats
a principal point or focal length of exactly 0 as unset (`> 0` tests) --
documented, not absorbed.

The VTK mesh batch (`_vtk_mesh`, optional like outofcore: built where
PCL installed `vtk_smoothing/` and `vtk_lib_io.h`, which it does only
with VTK): `MeshSubdivisionVTK` and `MeshSmoothingWindowedSincVTK` hand
`vtk...::New()` to a `vtkSmartPointer`, which takes a second reference,
so every call leaks the filter and its output (ASan, 900-point grid:
214 KB and 68 KB per call; 1.11 through master). `VTKUtils::vtk2mesh`
dereferences the output's points unchecked, and VTK's Loop subdivision
fails -- null points -- on any mesh with a vertex no face uses: a
segfault in plain C++. `vtk_mesh_args.h` overrides both
`performProcessing`s (VTK's `vtkSmartPointer<T>::New()`, a null check);
Laplacian smoothing and decimation are PCL's own. `loadPolygonFile`
returns 0 points rather than an error for a missing file. In io,
`PCDGrabber` reads .tar archives of PCDs natively, but since 1.14
`PCDReader::readHeader` accepts a header with zero points (1.11-1.13
refused it), and the grabber's probe reads the archive itself as one
such PCD: three clouds in a tar came back as one empty frame (plain
C++, 1.14 and master). `_grabber.pyx` unpacks archives into a temporary
directory instead. And `PosesFromMatches` documents `max_no_of_results
= -1` as "all" only for its single-match estimator; the pair and
triple ones stop once `added >= max_results`, so -1 returned the first
hypothesis alone -- `common_args.h` passes INT_MAX.

Three flaky tests turned out to be three upstream causes, each found
by repeating the call in plain C++ until it varied. `HarrisKeypoint2D`
(1.11 through master): its derivative images are `Eigen::MatrixXf`s
`resize`d and never cleared, with the left / right columns of one and
the top / bottom rows of the other never written, so the border reads
heap garbage -- a NaN response sorts first and makes the suppression
threshold NaN, rejecting nothing (one thread, one 80 x 60 image: 8 to
121 corners depending on the process, 4 right); `computeSecondMomentMatrix`
keeps the image size in function-level `static`s; and the greedy
suppression runs as an OpenMP loop over a shared `std::vector<bool>`
(all cores: 2,866 different results in 3,000 runs). `CorrectedHarris2D`
in `keypoint_args.h` overrides `detectKeypoints` with those fixed, on
one thread (Trajkovic 2-D shares the suppression loop but measured
stable). BOARD's hole detection, which `recognition_args.h` had turned
on for Hough grouping as PCL's tutorial does, bins neighbours by angle
from an axis drawn with `std::rand()`, so its frames differ every run
(Hough found nothing in 14 of 1000 runs; 0 of 1000 without it); it is
now `Hough3DGrouping.set_FindHoles`, off by default as in PCL. And
`ObjRecRANSAC` seeds its sampler with `time(nullptr)`: calls in one
second repeat exactly, and about one in 40 returns only a poorer
hypothesis -- the algorithm, not a bug -- so its test retries in a new
second and the docstring says both. To sweep a time-seeded PCL class,
`LD_PRELOAD` a `time()` that returns the next second on every call.

The input checks (`compat/input_checks.h`). A sweep calling every class
and function with NaN, empty, one-point, identical and missing input, one
forked child per call, ended the process in about 60 of them. Four causes: nothing
in PCL computes `is_dense`, and every NaN test is skipped while it is
set, so `updateDense` runs wherever a cloud is filled; Debian / Ubuntu
build PCL with assertions on, and a kd-tree search asserts on a NaN query
whatever the flag says; an input never set, or empty, is dereferenced;
and `IterativeClosestPointWithNormals` inverts a 6 x 6 matrix that is
singular for a single plane, so two scans of one floor gave a NaN pose
and then that assertion (`CheckedNormalICP` raises instead). A new
wrapper calls `requireInput(deref(self.me), b"Name", minimum, all_finite)`
before `with nogil`. `all_finite` is for algorithms that search from
every input point; find out by trying a cloud with one NaN point rather
than by reading, and do not refuse NaN where PCL handles it. Setting
`is_dense` honestly also CHANGES paths: ConcaveHull and FlannSearch
crashed only once it was false. Hangs count too: ESF draws point triples
until one is not collinear, for ever on a line, and KFPCS without
`setDelta` uses all memory on a dense cloud.

Two wrong answers turned up on the way.
`CorrespondenceRejectorVarTrimmed` sorts its scores in place before
comparing them with the pairs by position, so it keeps the FIRST pairs of
the list (60 outliers at the front: all 60 kept; 1.11 through master),
and its FRMSD adds one score where the paper sums them;
`registration_extra.h` computes the criterion itself. And ISM's k-means
reads a single descriptor as 153 one-dimensional points, past the end of
the matrix; the shim counts descriptors first.

The parameter checks (`_params.pxd`, `input_checks.h`). A second sweep
took every numeric argument the test suite passes and re-ran the test,
in a forked child, with 0, -1, 1, +-2^31, NaN, inf, 1e+-30 and a few
mid-range values in its place: some 50 arguments ended the process or
never returned. The families: `if x <= 0` does not catch NaN (write
`not x > 0`, or `positive()`); a cell size the cloud does not fit --
an octree keeps its width as `1 << depth` in an int and doubles until
the point is inside, `requireOctree` -- a window larger than the image;
a table of size 0; a `bad_alloc` inside an OpenMP loop, which is
`std::terminate` and cannot be caught, so it must be predicted
(`prepareFpcs`, whose threshold was measured). Not refused: values that
are only slow. Run such a sweep with `OMP_THREAD_LIMIT=1`, since libgomp
hangs in a forked child.

Wrong whatever the parameters, found on the way (1.11 through master
unless noted): the stereo ratio filter searches a range that ends before
it starts when the best disparity is the first or one of the last two,
and the peak filter indexes with the -2 a rejected pixel returns;
`stereo_matchers.h` is the two matchers rewritten on
`GrayStereoMatching`, identical to PCL's on 60 random pairs with the
ratio filter off. `FPCSInitialAlignment` with a normalised delta
multiplies it by the point spacing on EVERY `align()`; `prepareFpcs` sets
it again first. `Feature::initCompute` logs a missing or double search
and returns no rows; `requireInput` recognises a `pcl::Feature` and
throws. GlobalHypothesesVerification queried a kd-tree of the scene
before its normal-less points were dropped unless clutter detection was
on; `hv_go_fixed.h` rebuilds it.

The paired inputs (`requireInput`, `tests/test_paired_inputs.py`). A
third sweep replaced every object and array the test suite passes (None,
empty, one, half or twice as long, one NaN) and, separately, refilled
each cloud after it had been handed over: 152 calls ended the process.
The checks therefore belong at the CALL, not in the setter -- clouds are
shared, so what a setter saw proves nothing later. `requireInput` finds
an algorithm's normals through `getInputNormals()` / `getNormals()` and
compares their count with its search surface; a class without such a
getter (spin images, ISS, SUSAN, Trajkovic 3-D, whose getter is declared
`void`) keeps the two clouds in the wrapper and compares them there, or
the mismatch passes unnoticed. `requireOrganized` is the same for image
algorithms.

What that found in PCL, each reproduced in plain C++ against 1.14 and
the same in the 1.11.0 and master sources: `Feature::initCompute` hands
its search tree the surface only when the POINTER changed, so a refilled
cloud is searched with the tree of the old points (`requireInput` sets
it again). `FPFHEstimation` computes an SPFH for every index, NaN ones
included, and the kd-tree asserts; `useFinitePoints` limits it to the
finite points and the wrapper puts the rows back. `ConvexHull` hands NaN
to qhull. `OrganizedEdgeFromNormals` and `TrajkovicKeypoint3D` address
normals by the normals' OWN width, so a flat array of the right length
still segfaults; `normalsAsImage` gives them the cloud's shape.
`RangeImageSpherical::getImagePoint` divides by the range without the
base class's zero test, so one (0, 0, 0) point segfaults. `GrabCut`'s
weights are NaN on a single colour (beta = 1 / 0) or for two coincident
points, and its graph asserts. The demosaicing in `debayer.cpp` handles
the first and last 2 x 2 block apart, so an odd side or one below 4
writes past the image.

The leak sweep: run each runtime test some twenty times in one process and
compare `mallinfo2()` between rounds (one minute for all of them;
valgrind then names the allocation). `ObjRecRANSAC` lost 270 KB a call,
and the cause was a wrong answer: `ORROctreeZProjection::build` passes its
members `num_pixels_x_` / `num_pixels_y_` to `getPixelCoordinates` as the
output, so they end as the last leaf's pixel (1.11 through 1.15).
`clear()` then frees only that much, and `getPixel` knows nothing beyond
it: one scene gave confidence 0.64, 0.2 or nothing depending on the order
of its points. `CompleteObjRecRANSAC` repeats `recognize()` with the size
restored, through pointers to the protected members. `UnaryClassifier`
never deletes its FLANN index (190 KB for 3,000 points);
`NearestCentreClassifier` does that one linear search itself, with
identical labels. Left alone, being small and inside PCL's library: CRH's
FFT plan (2.4 KB per `compute()`, 7 KB with an alignment), libpng's info
struct (0.7 KB per image coded or decoded), the capture handle a LiDAR
replay never closes (10 KB per start).

Not every quirk is worth absorbing, though. PCL's octree treats the FIRST
point of a cloud specially: `voxelSearch` can miss it, and
`getPointIndicesFromNewVoxels` reports index 0 as new even for an
unchanged cloud. Both reproduce in plain C++ against 1.14.0. Nothing here
papers over them — a wrapper that silently dropped index 0 would be lying
about what PCL returned — so the tests document the behaviour instead.
The root cause is where the grid goes: with no `defineBoundingBox`, PCL
aligns it on the first point added, which then sits exactly on a voxel
corner, so anything clustered around that point is split across up to
eight voxels. `OctreePointCloudVoxelCentroid` and
`OctreePointCloudDensity` expose `define_bounding_box` and say so in
their docstrings; the tests place the first point away from the
clusters they measure.

And sometimes the bug is in the *documentation*: `pcl::people::HOG`'s
`descriptor` out-parameter has no stated length, and a short buffer is a
silent heap overflow. The size was measured by sentinel-filling across
six parameter sets — `(h/bin - 2) * (w/bin - 2) * n_orients * 4` — and
`people_args.h` owns the allocation so a caller cannot get it wrong.

When PCL does something unusable, verify it in C++ first (that is what
tells you it is not your bug), then decide in the `.pyx` layer: absorb it
when it would otherwise crash or silently no-op, document it when it is
merely surprising.

## Windows linking (MSVC against conda-forge PCL)

`PCL_EXPORTS` is `__declspec(dllexport)` while PCL builds and EMPTY for
everyone else, so a consumer reaches PCL's exported FUNCTIONS through
the import library but can never link its static DATA (that needs
`dllimport`). Anything that makes our module instantiate PCL inline code
touching such data fails to link on Windows only. The live case:
`RangeImageSpherical` has an inline constructor, so its vtable lands in
our module, dragging in `RangeImage::getSubImage` / `getHalfImage` (not
exported) and inline overrides that read the static lookup tables --
Linux links it, MSVC cannot, and neither could any C++ program outside
PCL. `range_image_args.h` refuses it under `_WIN32`. Before wrapping a
PCL class with an inline constructor, check that every virtual it
inherits is exported. A class with no `PCL_EXPORTS` at all is the plain
case: `pcl::SVM` and PCL's bundled libsvm export nothing, so `_ml`
failed to link on 12 SVM symbols while `Kmeans` / `DenseCrf` (marked)
linked; `ml_args.h` compiles a throwing `SupportVectorMachine` under
`_WIN32`. grep a header for `PCL_EXPORTS` before wrapping its
non-template classes. Separately, MSVC needs `/bigobj` for the biggest
generated modules (`src/pcl/CMakeLists.txt` sets it for all).

## VTK leaks `kiss_fft_scalar=double`

VTK's imported `VTK::kissfft` target carries
`INTERFACE_COMPILE_DEFINITIONS kiss_fft_scalar=double`, and PCL's
VTK-linked targets pass it to every module here. PCL ships its own
kiss_fft in `pcl_common`, built with float, so any PCL header code that
calls it from our side -- `CRHAlignment` -- passes double pairs to a
float FFT. Same histograms: the right roll in plain C++, five wrong ones
from Python. `src/pcl/CMakeLists.txt` adds `-Ukiss_fft_scalar` (MSVC
`/U`) to every module -- options follow definitions on the command line
-- and `recognition_extra.h` static_asserts the float layout.

## Cython traps found the hard way

- **Cython's default methods do not check `self`.** With `binding=True`
  (the default since 3.0) `pcl.PointCloud.to_array(other)` reads any object
  as a PointCloud: of 1,703 methods given a float, 1,050 crashed and the
  rest went on with garbage. `src/pcl/CMakeLists.txt` sets `binding=False`
  for every module, plus a clinic-format `embedsignature` so that
  `inspect.signature()` still works; `tests/test_self_type.py` checks it.
- **No comprehension or generator over a C++ reference.** Cython builds a
  closure that holds the reference, and the generated scope object
  segfaults on construction. `_polygon_list` in `_surface.pyx` uses plain
  loops for exactly this reason; the crash looked like a PCL bug until a
  backtrace put it in the closure's `tp_new`.
- Every `cdef` method needs a declaration in the type's `.pxd` once one
  exists, internal helpers included.
- **No generator expression inside a fused-type function.** Cython 3
  names the generator's closure after the specialisation without
  mangling it (`..._result[ParticleTrackerT[PointXYZ] *]_genexpr`), and
  the C++ does not compile. Loop into a list instead.

## Environment (relative/discovered only)

- PCL is found via CMake `find_package(PCL)`; a custom install is passed
  with the `PCL_ROOT` environment variable — never hard-code a path.
- Runtime tests auto-skip when the extension is not built; "all skipped"
  after a successful `pip install .` means the install went to the wrong
  interpreter.
- Stale `_skbuild/` cache after a failed rebuild: delete the `_skbuild`
  directory and rebuild.
- A test that reads PCL's console output through `capfd` must flush C
  stdio first (`fflush(NULL)` via ctypes). PCL prints with C `stdout`,
  fully buffered on a pipe or file, so the text reaches the descriptor
  late. Where `PYTHONUNBUFFERED` is set -- this sandbox -- Python turns
  C stdio buffering off and the test passes; in CI it read nothing.

## Performance shape (measured, see bench/README.md)

Bulk transfers and PCL calls run at native speed; per-point access from
Python costs ~85 ns/point (80x a C++ loop). So: every wrapped operation
needs a bulk form, and loops belong on the C++ side. Do not spend effort
optimizing the transfer layer — it is already at parity.
