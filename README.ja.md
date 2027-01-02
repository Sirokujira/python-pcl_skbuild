# python-pcl_skbuild

[English](README.md) | 日本語

PCL ([Point Cloud Library](https://pointclouds.org/)) の Python バインディングです。
**scikit-build + CMake + Cython** でビルドし、Cython の宣言ファイル
(`.pxd`)は [cppast2autopxd](https://github.com/sirokujira/cppast2autopxd)
で**自動生成**します。

プロジェクトの構成は
[cython-scikit-build-template](https://github.com/sirokujira/cython-scikit-build-template)
に従っています。

## 全体の仕組み

```
pxdgen/headers/pcl/**/*.h     ラップする PCL API の形を記述した、
        |                     自己完結した「ミラー」ヘッダー
        v  cppast2autopxd (pxdgen/pcl_headers.toml + pxdgen/modules/*.toml)
src/pcl/pxd/**/*.pxd          自動生成された `cdef extern from "pcl/..."`
        |                     宣言(コミット済み、再生成可能)
        v  cimport
src/pcl/*.pyx                 手書きの Cython ラッパークラス
        |  cython --cplus  (scikit-build / CMake: add_cython_target)
        v
*.cpp  --(C++ コンパイラ + 本物の PCL ヘッダー)-->  _pointcloud.so, _filters.so, ...
```

要点は、pxd の生成は依存のない小さな*ミラーヘッダー*(`pxdgen/headers/`)
に対して行い、生成される宣言は**本物の** PCL ヘッダーのパス
(`cdef extern from "pcl/point_types.h"`)を参照する、という点です。そのため:

- pxd の再生成に PCL のインストールは不要です(CI でも、どの開発環境でも動きます)
- 拡張モジュールのコンパイルには本物の PCL ヘッダーとライブラリを使うので、
  ラッパーが使う宣言はそこで型チェックされます。使っていないものも含む全宣言は
  `python pxdgen/check_pcl.py` で確認でき、CI では PCL 1.11〜1.15 に対して実行します

## ビルド

**PCL 1.11 以降**の開発用ファイル(例: `apt install libpcl-dev`。独自にインストールした
場合は `PCL_ROOT` を設定)、CMake 3.12 以降、C++14 コンパイラが必要です。
それより古い PCL は configure の時点で拒否します。1.11 は API 全体で
`boost::shared_ptr` が `std::shared_ptr` に変わったバージョンで、両方に対応すると
バージョンごとの宣言が必要になります。それはこのパイプラインが避けるために
ある重複そのものです。PCL 1.7/1.8 には
[python-pcl](https://github.com/sirokujira/python-pcl) を使ってください。

```sh
pip install .
```

### Windows

CI は conda-forge のビルド済み PCL を使って Windows 版をビルドしています。
同じ手順はローカルでも使え、何時間もかかる vcpkg のコンパイルを避けられます:

```powershell
micromamba create -n pcl -c conda-forge pcl eigen flann libboost-devel qhull "fast_float=8"
$env:PCL_ROOT = "$env:MAMBA_ROOT_PREFIX\envs\pcl\Library"
pip install .
```

Linux で PCL がシステムのライブラリパスの外にある場合(conda-forge のものなど)は、
実行時にも見つけられるようにします: `export LD_LIBRARY_PATH=$PCL_ROOT/lib`

ビルドは PCL と同じ命令セットで行ってください。AVX の有無で Eigen のメモリ確保方法が
変わるため、食い違うと最初のフィルター処理でクラッシュします。conda-forge の PCL を、
AVX を既定で使うコンパイラ(Ubuntu 26.04 の amd64v3 版)や `-march=native` で使う場合は、
`CXXFLAGS=-march=x86-64` を設定します。

Windows では*実行時*も `PCL_ROOT` を設定したままにしてください。Python 3.8 以降は、
拡張モジュールが依存する DLL を探すときに PATH を見ません。そのため
`pcl/__init__.py` は、最初の拡張モジュールを import する前に
`%PCL_ROOT%\bin`(または `PCL_DLL_DIRS` の各エントリ)に対して
`os.add_dll_directory` を呼びます。`import pcl` で "DLL load failed" が出る場合は、
どちらの変数も設定されていません。

## 使い方

API は [python-pcl](https://github.com/sirokujira/python-pcl) に合わせており、
`cloud.make_*()` のファクトリメソッドも同じです。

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

### セグメンテーションの一連の流れ

PCL はインデックスとモデル係数を返します。`ExtractIndices` と
`ProjectInliers` で、それを点群に変換します:

```python
seg = cloud.make_segmenter()
seg.set_model_type(pcl.SACMODEL_PLANE)
seg.set_method_type(pcl.SAC_RANSAC)
seg.set_distance_threshold(0.01)
indices, coefficients = seg.segment()

extract = cloud.make_ExtractIndices()
extract.set_indices(indices)
plane = extract.filter()            # 当てはめた平面
extract.set_negative(True)
rest = extract.filter()             # それ以外のすべて
```

### メッシュ

三角形分割と凸包・凹包は、点群へのインデックスのタプルを返します。
`save_mesh` はその組を書き出し、`load_mesh` で読み戻せます:

```python
mesher = cloud.make_GreedyProjectionTriangulation()
mesher.set_InputCloud(cloud, normals)
mesher.set_SearchRadius(0.3)
pcl.save_mesh(cloud, mesher.reconstruct(), "surface.ply")

points, triangles = pcl.load_mesh("surface.ply")
```

PLY、OBJ、VTK に書き出せ、PLY と OBJ は読み戻せます。VTK が書き出し専用なのは、
PCL の VTK 形式の*リーダー*が `pcl/io/vtk_lib_io.h` にあり、VTK ライブラリを
必要とするためです。

### 色

`to_array()` は python-pcl の `(n, 4)` レイアウトのままで、4 列目は
パックした RGB 値を float として読み替えたものです。これは数値ではなくビット
パターンなので、算術演算には意味がありません。色を扱うときに本当に必要なのは
uint8 のビューです:

```python
cloud = pcl.load_XYZRGB("scene.pcd")
xyz = cloud.to_xyz_array()      # (n, 3) float32
rgb = cloud.to_rgb_array()      # (n, 3) uint8

cloud.from_rgb_array(xyz, rgb)  # 逆方向
```

どちらのビューも同じ共用体を読むので、変換のコストはかかりません。

### センサー

グラバーは PCL のストリーミング型センサーのインターフェースです。
コールバックを登録すると、PCL が自身のスレッドでフレームごとに点群を渡します:

```python
import pcl

grabber = pcl.PCDGrabber("captures/", frames_per_second=30, repeat=True)
grabber.register_callback(lambda cloud: print(cloud.size))

with grabber:          # start() / stop()
    time.sleep(5)
```

`pcl.HDLGrabber(corrections_file, pcap_file)` は、Velodyne HDL/VLP のキャプチャを
同じインターフェースで再生します。ただし PCL の io ライブラリが libpcap 付きで
ビルドされている必要があります(conda-forge のものは付いていません)。
libpcap がないと PCL のグラバーは起動しても何も配信しないので、ラッパーは
代わりに例外を出します。`pcl.PCAP_SUPPORTED` で事前に確認できます。
ハンドラー内で発生した例外は表示され、ストリームはそのまま続きます。
PCL のコールバックへ例外を漏らすと、インタープリターが終了してしまうためです。

ハンドラーの中から、そのグラバーのどのメソッドでも呼べます。`stop()` を呼ぶと、
そのフレームが最後になります。フレームを受信している間にハンドラーを差し替える
ことも、停止せずにグラバーを破棄したり Python を終了したりすることもできます。
停止した LiDAR の再生は、もう一度開始すると先頭から始まります。

### 位置合わせ

```python
icp = source.make_IterativeClosestPoint()
converged, transform, estimate, fitness = icp.icp(source, target, max_iter=100)

ndt = source.make_NormalDistributionsTransform()   # python-pcl にはない
ndt.set_Resolution(1.0)
ndt.set_StepSize(0.1)
converged, transform, estimate, fitness = ndt.ndt(source, target)
```

`transform` は Fortran 順の 4x4 float32 配列です(Eigen は列優先なので、
これが PCL がもともと持っているレイアウトです)。numpy を経由せずに
そのまま適用できます。`recognize()` の戻り値にも同じ呼び出しが使えます:

```python
aligned = source.transform(transform)      # または pcl.transform_cloud(source, m)
```

剛体変換でない行列は拒否します。PCL は拡大縮小や鏡映を含む行列も黙って
適用し、歪んだ点群を返してしまうためです。

上の 4 つはどれも、だいたい合っている姿勢を*詰める*ものです。初期推定が
まったくない場合は、まず FPFH 記述子から位置合わせし、その結果を ICP に渡します:

```python
def describe(cloud):
    normals = cloud.make_NormalEstimation(); normals.set_KSearch(15)
    fpfh = cloud.make_FPFHEstimation()
    fpfh.set_InputNormals(normals.compute_cloud())
    fpfh.set_RadiusSearch(0.12)
    return fpfh.compute()

align = source.make_SampleConsensusPrerejective()
align.set_MaxCorrespondenceDistance(0.05)      # 点群の単位。万能な既定値はない
converged, transform, estimate, fitness = align.align(
    source, describe(source), target, describe(target))

converged, refined, _, _ = icp.icp(source.transform(transform), target)
```

### NaN の点・空の点群・未設定の入力

PCL は入力を検査しません。NaN の点が kd-tree の検索に渡る、点群が空、入力が未設定
といった場合に、多くのクラスでプロセスごと終了します(アサーション失敗または
セグメンテーション違反)。ラッパーは先に検査し、例外を送出します。

- `RuntimeError`: 入力・法線・係数などが未設定、または解が存在しない(1 枚の平面
  どうしの point-to-plane ICP など)
- `ValueError`: NaN / 無限大の点を扱えないアルゴリズムにそれらを渡した、または有限な
  点が足りない。`clean, kept = cloud.remove_nan()` で取り除けます
  (`PointCloud_Normal` 以外のすべての点の型にあります)

NaN の点を読み飛ばせるアルゴリズム(ボクセルグリッド、法線推定、ICP のターゲット、
kd-tree 自身の点群)には、これまでどおり渡せます。`cloud.is_dense` は、点群の作り方に
かかわらず「すべての点が有限か」を表すようになりました。

### PCL が検査しないパラメータ

PCL はパラメータも検査しません。NaN の半径、1e-30 のボクセル、画像より大きい窓、
要素数 0 の表などで、異常終了したり、処理が終わらなくなったりします。これらも
`ValueError` にします(設定時、またはデータに依存する場合は実行時)。次の 3 点に
注意してください。

- 特徴量の推定には `set_KSearch` と `set_RadiusSearch` のどちらか一方だけを設定します。
  PCL は誤りをログに出して 0 行を返しますが、ここでは `RuntimeError` にします
- ボクセルやリーフの大きさは、点群の各軸で 2^29 セル未満に収まる必要があります
  (密な格子では全体で 1e9 セル未満)
- FPCS / KFPCS は、点群の大きさとサンプル数に対して `delta` が大きすぎると拒否します。
  保持する対応の組がメモリに収まらないためです

反復 20 億回のように、単に時間がかかるだけの値は受け付けます。

### 互いに合わない入力

点群と長さの違う法線、点群の外を指すインデックス、頂点の数を超える多角形などを渡すと、
PCL は範囲外を読むか、ログを出して空の結果を返します。これらは `ValueError` または
`IndexError` にします。次の点に注意してください。

- 点群はコピーせず PCL と共有するため、`set_InputCloud` の後に中身を入れ替えると
  アルゴリズムの入力も変わります。検査は実行時に、その時点の中身に対して行います。
  サンプルコンセンサスのモデルだけは、作り直しが必要です
- `FPFHEstimation` は NaN の点に NaN の行を返します。`ConvexHull` と
  `BilateralFilter`、`OrganizedNeighbor` の検索点では、NaN の点を除いて処理します
- 画像形式の点群を使うクラスには、行順に並べた `(n, 4)` 配列の法線をそのまま渡せます
- `RangeImage` と `RangeImageSpherical` は、センサー位置の点を無視します。
  反射が返らなかった点を (0, 0, 0) と記録するスキャナがあるためです

### ラップ済みのもの

| 分野 | クラス |
|---|---|
| 基本 | `PointCloud`、`pcl.load` / `pcl.save`(PCD、PLY、`.gz`。OBJ は頂点の読み込みのみ)、`cloud.transform` / `pcl.transform_cloud` |
| 点の型 | `PointCloud_PointXYZI`、`PointCloud_PointXYZRGB`、`PointCloud_PointXYZRGBA`、`PointCloud_Normal`、`PointCloud_PointNormal`、`PointCloud_PointWithViewpoint`(+ `pcl.load_XYZI` / `load_XYZRGB` / `load_XYZRGBA` / `load_PointNormal` / `load_PointWithViewpoint`) |
| フィルター | `VoxelGridFilter`、`ApproximateVoxelGrid`、`PassThroughFilter`、`StatisticalOutlierRemovalFilter`、`RadiusOutlierRemoval`、`ExtractIndices`、`CropBox`、`ProjectInliers`、`RandomSample`、`UniformSampling`、`FastBilateralFilter`、`CropHull`、`ShadowPoints`、`NormalSpaceSampling`、`SamplingSurfaceNormal`、`GridMinimum`、`LocalMaximum`、`FrustumCulling`、`MedianFilter`、`BilateralFilter`、`ModelOutlierRemoval`、`cloud.remove_nan()`、`FarthestPointSampling`、`CovarianceSampling`、`FastBilateralFilterOMP`、`NormalRefinement`、`VoxelGridLabel`(多数決はラッパー側で計算。PCL は各ボクセルでソート順が先頭になった点のラベルを返すため)、`VoxelGridCovariance`、`VoxelGridOcclusionEstimation`、`PlaneClipper3D`、`BoxClipper3D`、`Convolution3D`(ガウシアン、+ RGB)、`Convolution`(2 次元、+ `pcl.BORDERS_POLICY_*`)、`pcl.apply_morphological_operator`(+ `pcl.MORPH_*`) |
| キーポイント | `HarrisKeypoint3D`、`HarrisKeypoint6D`(RGB、逐次実行)、`ISSKeypoint3D`、`SIFTKeypoint`(RGB)、`SUSANKeypoint`(RGB)、`TrajkovicKeypoint3D`、`SmoothedSurfacesKeypoint`。整列済み RGBA 画像に対して `HarrisKeypoint2D`(PCL の検出処理を修正済み: 未初期化の境界メモリを読み、抑制処理が競合していた)、`TrajkovicKeypoint2D`(+ `pcl.FOUR_CORNERS` / `EIGHT_CORNERS`)、`AgastKeypoint2D`(AGAST 7_12s / 5_8、OAST 9_16。フレームごとに新しい検出器を使う。PCL は最初のフレームのものを使い続ける)、`BriskKeypoint2D` + `BRISK2DEstimation`。NARF(`RangeImage.narf_keypoints` 経由) |
| 距離画像 | `RangeImage`、`RangeImagePlanar`(点群または深度画像から)、`RangeImageSpherical`(Windows を除く。後述)、`RangeImageBorderExtractor`(+ `pcl.BORDER_TRAIT__*`)、`NarfDescriptor`(+ `pcl.CAMERA_FRAME` / `LASER_FRAME`)、`pcl.bearing_angle_image` / `bearing_angle` |
| 条件 | `ConditionAnd`、`ConditionOr`(入れ子可。フィールド、`TfQuadraticXYZ`、パックした RGB / HSI の比較)、XYZ・XYZRGB・XYZRGBA 点群に対する `ConditionalRemoval`(+ `pcl.CompareOp_*`) |
| コンソール | `pcl.set_verbosity_level` / `get_verbosity_level`(+ `pcl.L_ALWAYS` .. `L_VERBOSE`)。ビルドに使った PCL の `(major, minor, revision)` を表す `pcl.PCL_VERSION` |
| サンプルコンセンサス | `SampleConsensus`(`pcl.SAC_*` で RANSAC、LMedS、MSAC、RMSAC、MLESAC、PROSAC。RRANSAC は PCL 1.15 以降のみで、それより前は拒否。後述)/ `RandomSampleConsensus` + `SampleConsensusModel{Plane,Line,Circle2D,Circle3D,Sphere,Stick,Cylinder,Cone,NormalPlane,NormalSphere,ParallelPlane,PerpendicularPlane,NormalParallelPlane,ParallelLine,Registration,Ellipse3D}`(TORUS / PARALLEL_LINES / REGISTRATION_2D は拒否。後述) |
| 探索 | `KdTreeFLANN`、`OrganizedNeighbor`、`BruteForceSearch`、`FlannSearch`(単一 / 複数 kd 木、k-means インデックス)、`OctreePointCloudSearch`(+ レイキャスティング: `get_intersected_voxel_centers` / `_indices`)、`OctreePointCloudChangeDetector`、`OctreePointCloudVoxelCentroid`、`OctreePointCloudDensity`、`OctreePointCloudOccupancy`、`OctreePointCloudPointVector`、`OctreePointCloudSinglePoint`、`OctreePointCloudAdjacency`(ボクセルグラフ、遮蔽判定) |
| 圧縮 | `OctreePointCloudCompression` / `OctreePointCloudCompressionRGB`(バイト列を入出力。`pcl.*_COMPRESSION_*` プロファイル)、`OrganizedPointCloudCompression`(深度 + カラー画像、整列済み点群。PCL が libpng 付きでビルドされている場合のみ) |
| 特徴量 | `NormalEstimation`、`IntegralImageNormalEstimation`、`DifferenceOfNormalsEstimation`、`MomentOfInertiaEstimation`、`VFHEstimation`、`CVFHEstimation`、`ESFEstimation`、`FPFHEstimation`、`PFHEstimation`、`SHOTEstimation`、`BoundaryEstimation`、`PrincipalCurvaturesEstimation`、`RSDEstimation`、`GRSDEstimation`、`SpinImageEstimation`、`GASDEstimation` / `GASDColorEstimation`、`OURCVFHEstimation`、`CRHEstimation`、`MomentInvariantsEstimation`、`NormalEstimationOMP`、`FPFHEstimationOMP`、`SHOTEstimationOMP`、`SHOTColorEstimation`(+ OMP)、`PFHRGBEstimation`、`ShapeContext3DEstimation`、`UniqueShapeContext`、`PPFEstimation`、`PPFRGBEstimation`、`CPPFEstimation`、`SHOTLocalReferenceFrameEstimation`(+ OMP)、`BOARDLocalReferenceFrameEstimation`、`FLARELocalReferenceFrameEstimation`、`IntensityGradientEstimation`、`IntensitySpinEstimation`、`RIFTEstimation`、`LinearLeastSquaresNormalEstimation`、`OrganizedEdgeBase` / `FromNormals` / `FromRGB` / `FromRGBNormals`(+ `pcl.EDGELABEL_*`)、`GFPFHEstimation`、`ROPSEstimation`、`NormalBasedSignatureEstimation`(PCL の実装は NaN しか返さないため、DCT / DFT はラッパー側で計算)、`StatisticalMultiscaleInterestRegionExtraction`、`MultiscaleFeaturePersistence`(FPFH、+ `pcl.NORM_*`)、`pcl.compute_approximate_normals`、`pcl.compute_pair_features` |
| 表面 | `MovingLeastSquares`、`ConcaveHull`、`ConvexHull`、`GreedyProjectionTriangulation`、`Poisson`、`MarchingCubesHoppe`、`MarchingCubesRBF`、`GridProjection`、`OrganizedFastMesh`(+ `pcl.TRIANGLE_*` / `QUAD_MESH`)、`BilateralUpsampling`、`SurfelSmoothing`、`EarClipping`、`SimplificationRemoveUnusedVertices`、`pcl.texture_mesh_with_cameras`(TextureMapping: 各面をどのカメラでテクスチャ付けするかと、その UV)、`pcl.save_mesh` / `pcl.load_mesh`(PLY、OBJ、VTK。PCL に VTK があれば STL も)。PCL が VTK 付きでビルドされていれば、さらに `MeshSmoothingLaplacianVTK`、`MeshSmoothingWindowedSincVTK`、`MeshSubdivisionVTK`(線形、Loop、butterfly)、`MeshQuadricDecimationVTK` |
| 位置合わせ | `IterativeClosestPoint`、`IterativeClosestPointNonLinear`、`GeneralizedIterativeClosestPoint`、`NormalDistributionsTransform`、`IterativeClosestPointWithNormals`、`SampleConsensusPrerejective` / `SampleConsensusInitialAlignment` / `FPCSInitialAlignment` / `KFPCSInitialAlignment`(大域的位置合わせ)、および関数としての対応点パイプライン: `pcl.estimate_correspondences`、`reject_one_to_one` / `reject_by_distance` / `reject_by_features` / `reject_median_distance` / `reject_trimmed` / `reject_sample_consensus` / `reject_surface_normal`、`estimate_transformation`(SVD、LM、デュアルクォータニオン、スケール付き SVD、2 次元、3 点)、`estimate_transformation_point_to_plane`(LM、線形最小二乗、重み付き、対称)、`estimate_correspondences_normal_shooting` / `_back_projection` / `_organized_projection`、`reject_var_trimmed` / `reject_poly` / `reject_organized_boundary`、`validate_transformation`。`GeneralizedIterativeClosestPoint6D`、`NormalDistributionsTransform2D`、`JointIterativeClosestPoint`、`PPFRegistration`、`IncrementalRegistration`、`MetaRegistration`、`LUM`、`ELCH`、`pcl.compare_pyramid_feature_histograms` |
| セグメンテーション | `Segmentation`(SAC)、`SegmentationNormal`、`EuclideanClusterExtraction`、`ProgressiveMorphologicalFilter`、`MinCutSegmentation`、`ConditionalEuclideanClustering`、`RegionGrowing`、`RegionGrowingRGB`、`ExtractPolygonalPrismData`、`SegmentDifferences`、`ApproximateProgressiveMorphologicalFilter`、`SeededHueSegmentation`、`OrganizedMultiPlaneSegmentation`、`SupervoxelClustering` / `SupervoxelClusteringXYZ`(+ LCCP / CPC セグメンテーション用の `.lccp()` / `.cpc()`)、`OrganizedMultiPlaneSegmentation.segment_and_refine()`、`OrganizedConnectedComponentSegmentation` と `EuclideanClusterComparator`、`PlaneCoefficientComparator`、`EuclideanPlaneCoefficientComparator`、`EdgeAwarePlaneComparator`、`GroundPlaneComparator`、`RGBPlaneCoefficientComparator`、`LabeledEuclideanClusterExtraction`、`GrabCut`、`UnaryClassifier`、`pcl.random_walker` |
| 認識 | `GeometricConsistencyGrouping`、`Hough3DGrouping`(再現性あり。BOARD の穴検出はランダムなので任意)、`GreedyVerification`、`PapazovHV`、`GlobalHypothesesVerification`(PCL のクラスをコピーし、逆向きの法線判定を修正。PCL のままだと仮説をすべて採用するかすべて棄却する)、`pcl.match_descriptors`(FLANN)、`CRHAlignment`(2 つの CRH ヒストグラムからロール角の候補)、`TrimmedICP`、`pcl.occlusion_filter` / `get_occluded_cloud`(整列済みシーンに対して)、`ZBuffering`(整列していないシーンに対して。PCL の実装は誤った点を残すため、バッファはラッパー側で実装)、`ObjRecRANSAC`(深度画像を修正済み。PCL のものは、シーンの最後の点より先にある物体を認識しません)、`ImplicitShapeModelEstimation`(FPFH の視覚単語。学習、検出、保存 / 読み込み。libc++ では PCL のリーダーが非正規化数の重み以降をすべて 0 にしてしまうため、モデルはラッパー側で読む)、`LineRGBD`(カラー勾配 + 法線の LINEMOD、+ 半スケール不変な検出)、`DOTMOD`(PCL のカラー勾配 DOT モダリティを修正済み: pi = 4 tan 1 を使っており、clang でコンパイルできない) |
| 2 次元 | `pcl.image_kernel`(Sobel、Prewitt、Roberts、微分、ガウシアン、LoG)、`pcl.image_convolve`(相関。clamp / mirror / zero の境界処理)、`pcl.image_edges`(Sobel / Prewitt / Roberts の勾配)、`pcl.image_canny`、`pcl.image_log`、`pcl.image_morphology`(グレー / 二値の収縮・膨張・オープニング・クロージング)、`pcl.image_binary_operation`、`pcl.structuring_element` |
| 共通 | `PCA`、`pcl.line_line_intersection` / `plane_plane_intersection` / `three_planes_intersection`、`pcl.histogram_distance`(norms.h の 13 種すべて)、`pcl.transformation_from_correspondences`(重み付き)、`pcl.estimate_projection_matrix`(整列済み点群の P と K)、`pcl.poses_from_matches`(PosesFromMatches: 1、2、3 個の 6 自由度対応から姿勢仮説) |
| 機械学習 | `pcl.kmeans`、`SVM`(libsvm: C / nu / one-class / 回帰、学習、確率付き分類、保存 / 読み込み。Windows を除く。後述)、`DenseCrf`(ガウシアンとバイラテラルのペアワイズ項、MAP と周辺分布)、`CrfSegmentation`(少数の注釈付きの点から色付き点群にラベルを付ける。PCL のクラスは全体的に誤っているため、同じ処理の流れを `DenseCrf` の上で実装) |
| outofcore | `OutofcoreOctree`(ディスク上の八分木の作成 / オープン、追加、範囲検索、ボクセル中心、詳細度)。PCL に outofcore がある場合のみで、PCL は VTK 付きのときしかこれをビルドしない |
| ステレオ | `BlockBasedStereoMatching`、`AdaptiveCostSOStereoMatching`(視差マップ、色付き / 色なしの整列済み点群、メディアンフィルター)、`pcl.disparity_to_cloud`(+ 輝度)、`pcl.digital_elevation_map` |
| 追跡 | `ParticleFilterTracker`、`KLDAdaptiveParticleFilterTracker`(`PointCloud` に対して、`add_HSVColorCoherence` 付きで `PointCloud_PointXYZRGBA` に対して、`add_NormalCoherence` 付きで `PointCloud_PointNormal` に対して。ボクセル対応の代わりに kd 木を使う `exact_coherence`)、`PyramidalKLTTracker`(整列済みカラーフレーム間の画素追跡 + それが示す剛体運動。PCL の実装は点をほとんど動かさないため、勾配と窓の配置を修正して動かしている) |
| 人物検出 | `pcl.hog` / `pcl.hog_descriptor_size` |
| センサー | `PCDGrabber`(ファイル、ディレクトリ、PCD ファイルの .tar)、`HDLGrabber`、`VLPGrabber`(どちらも PCL の io が libpcap 付きの場合に .pcap を再生。`pcl.PCAP_SUPPORTED`)、`ImageGrabber`(深度 + カラー画像のディレクトリ。PNG / TIFF または .pclzf をインデックスで読む) |
| 入出力 | PCD、PLY、OBJ(頂点)、IFS、x-y-z テキストに対する `pcl.load` / `pcl.save`(他の区切り文字には `pcl.load_ascii`)。PLY、OBJ、IFS に対する `pcl.load_mesh`。`pcl.load_polygon_file` / `save_polygon_file`(VTK 経由の STL、VTK、PLY、OBJ。PCL に VTK がある場合)。`pcl.save_png`、`pcl.extract_image`(整列済み点群の z / rgb / 法線 / 曲率 / 輝度)、`pcl.label_image`、`pcl.lzf_compress` / `lzf_decompress`、`.pclzf` ファイル(`write_pclzf_depth` / `_rgb` / `_yuv422` / `_bayer8` / `_parameters`、`read_pclzf_depth`、任意のカラー形式に対する `read_pclzf_image`、`read_pclzf`)、`pcl.debayer` |

ビルド成果物はネイティブの拡張モジュール(`_pointcloud`、`_filters`、
`_kdtree`、`_segmentation` など。Linux / macOS では `.so`、Windows では `.pyd`)で、
`pcl` パッケージにインストールされます。

### ラップしないものとその理由

- **`pcl/visualization`** — VTK による描画のフロントエンド(ウィンドウ、
  インタラクターのループ、OpenGL)です。このパッケージはすべて画面なしで動きます。
  描画には呼び出し側がすでに持っているもの(matplotlib、Open3D、`pcl_viewer`)を
  使ってください。VTK を*計算*のためだけに使う部分(メッシュの平滑化、細分割、
  間引き、STL ファイル、outofcore 八分木)は、PCL が VTK 付きでビルドされていれば
  ラップしています。
- **`pcl/people` の残り** — `person_cluster.h` が無条件に
  `#include <pcl/visualization/pcl_visualizer.h>` するので、`PersonCluster`、
  `HeightMap2D`、`HeadBasedSubclustering`、`GroundBasedPeopleDetectionApp`
  (および `PersonCluster` を受け取る `PersonClassifier`)はすべて、上記の VTK
  描画への依存を引き継ぎます。`GroundBasedPeopleDetectionApp` はさらに、
  このパッケージでは同梱できない学習済み SVM ファイルを必要とします。
  `HOG` は `point_types.h` しか include しないので、ラップしています。
- **PCL 1.15 より前の `SAC_RRANSAC`** — 1.14 までの
  `RandomizedRandomSampleConsensus` は、外れ値を含むデータでは終了しません。
  ランダムに選んだ 10% の点のうち 1 点でも外れ値なら候補を事前判定で棄却し、
  ループの上限は候補が通って初めて下がるので、`max_iterations` が参照されないためです
  (外れ値 20% の平面で再現し、プロセスを強制終了するしかありませんでした)。
  その場合 `SampleConsensus` と `Segmentation.set_method_type` は、この理由を示して
  拒否します。`SAC_RMSAC` も同じ事前判定を使いますが、こちらは終了します。
  PCL 1.15 は既定で 1 点だけを事前判定するので、どちらも RANSAC と同じように
  その平面に当てはまります。
- **`RFFaceDetectorTrainer`**(`pcl/recognition/face_detection`)— 学習は
  `FaceDetectorDataProvider` が読む、姿勢付きの頭部画像のディレクトリからしか
  できず、検出もそうして学習した森でしかできません。学習やテストに使える
  そのようなデータセットはここにはありません。
- **`StereoGrabber`** — 何も配信しません。`readAhead()` では画像ペアの読み込みが
  コメントアウトされており、`valid_` も設定されません(1.14 と master)。
  `BlockBasedStereoMatching` / `AdaptiveCostSOStereoMatching` は画像ペアを
  直接受け取ります。
- **`CorrespondenceRejectorSampleConsensus2D`、`SACMODEL_REGISTRATION_2D`**
  — `x, y, z` も必要な点から `.u` と `.v` を読みますが、PCL には両方を持つ点の型が
  定義されていないので、インスタンス化できる型がありません。
  `SampleConsensusModel` はこの定数を拒否します。
- **`SACMODEL_TORUS`、`SACMODEL_PARALLEL_LINES`** — PCL の `SacModel` 列挙型の
  値ですが、PCL のどこにも対応するモデルクラスがありません。
  `SampleConsensusModel` は、この理由を示してどちらも拒否します。
- **実機のセンサー** — `OpenNIGrabber`、`OpenNI2Grabber`、`ONIGrabber`、
  `RealSenseGrabber`、`DinastGrabber`、`EnsensoGrabber`、`DavidSDKGrabber`、
  `FotonicGrabber`、`RobotEyeGrabber`、`TimGrabber`、およびネットワークから
  ライブで受信する `HDLGrabber` / `VLPGrabber` のコンストラクターは、どれも
  デバイス(またはビルド時にベンダーの SDK)が必要で、ここでは何もテストできません。
  `ONIGrabber` は `.oni` ファイルを再生しますが、OpenNI 1 のランタイム経由に限られます。
  記録済みのデータには対応しています: `HDLGrabber` / `VLPGrabber` で `.pcap`
  (合成した VLP-16 のキャプチャでテスト済み)、`ImageGrabber` で深度 + カラー画像と
  `.pclzf`、`PCDGrabber` で PCD の連番です。
- **`pcl/io/vtk_lib_io.h` の残り** — 点群 / 距離画像 / テクスチャ付きメッシュと
  `vtkPolyData` の相互変換は VTK のオブジェクトを受け渡すもので、numpy を使う
  呼び出し側には用途がありません。メッシュファイルの入出力は、PCL に VTK があれば
  ラップしています(`pcl.load_polygon_file` / `save_polygon_file`、および
  `pcl.save_mesh` / `load_mesh` の STL)。VTK がなくても、PLY、OBJ、IFS と
  旧形式の VTK ライターでメッシュを扱えます。
- **Windows の `RangeImageSpherical`** — コンストラクターがインラインなので、
  vtable は呼び出し側のモジュールで作られます。その vtable は
  `RangeImage::getSubImage` / `getHalfImage`(`pcl_common` からエクスポート
  されていない)と、`RangeImage` の静的な参照テーブルを読むインラインの
  オーバーライドを必要とし、Windows では PCL の外のモジュールからはリンクできません
  (利用側では `PCL_EXPORTS` が空なので、データに `dllimport` が付きません)。
  実測では、MSVC のリンクがちょうどこの 5 シンボルで失敗しました。このクラスは
  Windows では `RuntimeError` を出します。Linux と macOS では使えます。
- **Windows の `SVM`** — `pcl::SVM` / `SVMTrain` / `SVMClassify` も、`pcl_ml` に
  組み込まれた libsvm のコピーも `PCL_EXPORTS` が付いておらず(1.11 から master
  まで)、Windows の DLL は付いているものしかエクスポートしないので、PCL の外の
  モジュールからはリンクできません。`_ml` の MSVC リンクは、未解決の外部シンボル
  12 個で失敗しました(すべて SVM か libsvm)。Windows では `pcl.SVM()` が
  `RuntimeError` を出します。`pcl.kmeans` と `DenseCrf` はエクスポートされており、
  Windows でも動きます。
- **`CrfNormalSegmentation`** — `segmentPoints()` の中身が空です。
- **`PlanarPolygonFusion`** — `addInputPolygons` は protected なベクターに追加する
  だけで、それを読む処理がなく、呼び出せる融合処理がありません。
  `segment_and_refine()` は、これに渡すはずの平面領域を返します。
- **`OctreePointCloud2Buf`**(python-pcl のダブルバッファ八分木)— 唯一の用途である
  「前フレームから新しく現れたボクセルの検出」は `OctreePointCloudChangeDetector`
  がラップしており、2 つ目のバッファはその実装の詳細です。python-pcl が公開している
  基底の `OctreePointCloud` のメソッド(`is_voxel_occupied_at_point`、
  `delete_voxel_at_point`、`get_occupied_voxel_centers` など)は、ここでは
  `OctreePointCloudSearch` にあります。

### PCL のヘッダーにあるその他のもの

PCL 1.14 がインストールするヘッダーで宣言されたクラスと構造体は、すべてこの
パッケージと突き合わせて確認しました。上の項目以外で残っているものは、
次のいずれかです:

- **ライブラリの API ではなくアプリケーション** — `pcl/apps`(点群エディターの
  ツールとコマンド、`DominantPlaneSegmentation`、`RenderViewsTesselatedSphere`)、
  `pcl/in_hand_scanner`、`pcl/modeler` は Qt / OpenGL のプログラムとその
  ウィジェットです。`DominantPlaneSegmentation` はラップ済みの部品(ボクセル
  グリッド、SAC 平面、`ExtractPolygonalPrismData`、`EuclideanClusterExtraction`)
  を順につないだもので、`RenderViewsTesselatedSphere` は VTK で描画します。
- **`pcl/gpu`、`pcl/cuda`、`pcl/simulation`** — Ubuntu の `libpcl-dev` はこれらの
  ヘッダーを一切インストールせず、動かすには CUDA デバイスか OpenGL コンテキストが
  必要です。
- **基底クラスと、ラップ済みアルゴリズムの内部の部品** — `PCLBase`、`Feature*` の
  基底クラス、`FilterIndices`、`SHOTEstimationBase`、表面の基底クラス
  (`PCLSurfaceBase`、`SurfaceReconstruction`、`MeshConstruction`、`MeshProcessing`、
  `CloudSurfaceProcessing`)、`CorrespondenceEstimationBase`、`GrayStereoMatching`、
  `AgastKeypoint2DBase`、`PCDGrabberBase`、`FileGrabber`。そしてその内部にある、
  MLS の `MLSResult` / `MLSVoxelGrid`、BRISK のスケール空間とサンプリングパターン、
  GrabCut の `BoykovKolmogorov` 最大流と `GaussianFitter`、スーパーボクセル /
  LCCP のグラフ型、CPC の `WeightedRandomSampleConsensus`、LINEMOD の
  モダリティ・エネルギーマップ・量子化テンプレート(`LineRGBD` から使う)、
  ObjRecRANSAC の ORR 八分木・モデルライブラリ・仮説・回転空間、Hough 3D の
  投票空間、ISM の投票リスト、検証器の `RecognitionModel`、DenseCrf の
  ペアワイズポテンシャルとパーミュトヘドラル格子、outofcore のノード・メタデータ・
  イテレーター、HDL のパケット構造体、PPF のハッシュと投票の型、LUM / ELCH の
  グラフ頂点。どれも呼び出し側が組み立てるものではありません。
- **最適化器と関数オブジェクト** — `BFGS`(+ `PolynomialSolver`)、
  Levenberg–Marquardt の `OptimizationFunctor` と、それが最適化する
  `WarpPointRigid` / `3D` / `6D` のパラメーター化、`DefaultConvergenceCriteria`
  (位置合わせクラスの反復回数と epsilon のセッターで設定)、SAC-IA の誤差関数、
  SAC モデルの当てはめ用関数オブジェクト。
- **八分木の内部** — ノード、コンテナ、イテレーターのクラス(分岐 / 葉ノード、
  インデックスのコンテナ、深さ優先・幅優先・固定深さ・葉のイテレーター)と
  `Octree2BufBase`(上記参照)。これらは C++ での走査用で、ラップ済みの八分木は
  走査で求めるもの(占有ボクセルの中心、ボクセルごとのインデックス、範囲、深さ)を
  直接返します。
- **圧縮の段階** — 2 つのラップ済み圧縮器の内部にある `PointCoding`、`ColorCoding`、
  `OrganizedConversion` とレンジコーダー。`StaticRangeCoder` /
  `AdaptiveRangeCoder` はバイト列に対する汎用のエントロピー符号化器で、
  その役割は `zlib` や `lzma` がすでに果たしています。
- **ハーフエッジメッシュ**(`pcl/geometry`: `TriangleMesh`、`QuadMesh`、
  `PolygonMesh`、`MeshBase`、サーキュレーター、`MeshIO`)— 要素ごとのデータと
  多様体性がコンパイル時の trait で決まる C++ のデータ構造です。このパッケージの
  メッシュ関数は、代わりに頂点とインデックスのタプルを受け渡しします。
  `LineIterator` と `OrganizedIndexIterator` は整列済み画像の画素を巡るもので、
  numpy のインデックス操作で済みます。
- **決定森とファーン**(`pcl/ml`: `DecisionForest`、`DecisionTree`、`Fern` の
  学習器と評価器、`MultiChannel2D*`、分岐と統計の推定器)— C++ の特徴量
  ハンドラー、データ提供者、統計量でインスタンス化するテンプレートの枠組みです。
  PCL が提供する唯一の具体的な組み合わせ(マルチチャンネル画像の画素ペア比較)は
  `RFFaceDetectorTrainer`(上記)のためのものです。Python からは scikit-learn の
  森がその役割を果たします。
- **numpy や標準ライブラリがすでに提供している補助機能** — `VectorAverage`
  (`np.mean`、`np.cov`、`np.linalg.eigh`)、`CentroidPoint`、`CloudGenerator` と
  乱数生成器(`np.random`)、`PiecewiseLinearFunction`(`np.interp`)、
  `BivariatePolynomialT` / `PolynomialCalculationsT`(`numpy.polynomial`)、
  `ColorLUT`、`StopWatch` / `ScopeTime` / `EventFrequency` / `TimeTrigger` /
  `TicToc`(`time`、`threading.Timer`)、`Synchronizer`(タイムスタンプ付きの
  C++ ストリーム 2 本の対応付け)、`IntegralImage2D`(`np.cumsum` を 2 回)、
  `FunctorFilter`(`filters/experimental`: 点ごとの C++ 述語。`to_array()` への
  真偽値マスクで済む)、点の表現(C++ の kd 木用の特徴空間レイアウト。このパッケージの
  探索と `pcl.match_descriptors` は float 配列を受け取る)、
  `PointCorrespondence3D`、点群イテレーター、フィールドマッパー、変換用の
  関数オブジェクト。
- **クラスとしてのリーダーとライター** — `PCDReader` / `PCDWriter`、
  `PLYReader` / `PLYWriter`、`OBJReader` / `MTLReader`、`IFSReader`、
  `LZFImageWriter` と画像のラッパー(`ImageRGB24`、`ImageYUV422`、`IRImage` など)
  は、`pcl.load` / `pcl.save` と `.pclzf` 関数から使えます。`TARHeader` は
  `PCDGrabber` の .tar 対応から使えます。
- **例外** — PCL の例外クラスは Python の例外(Cython の `except +` 経由の
  `RuntimeError`)として現れます。
- **実機センサーのドライバー** — 上に挙げた実機用グラバーの背後にある、
  OpenNI / OpenNI2 のデバイス、ドライバー、フレームリスナーのクラス。

## 自分の Cython コードから pxd ファイルを使う

wheel にはすべての `.pxd` が入っているので、自分の拡張モジュールで
`pcl.PointCloud` を受け取り、中の C++ の点群を直接扱えます。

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

コンパイルには C++17 と、PCL と Eigen のインクルードディレクトリ、
`pcl.get_include()` を指定します。`pcl.get_include()` の場所には、
`pcl.pxd.compat` 以下の宣言が参照する C++ ヘッダーがあります。呼び出す PCL の
ライブラリもリンクしてください。PCL は、このパッケージのビルドに使ったものと
同じものを使います。

## 性能

同じ処理をするネイティブの C++ プログラムとの比較です(PCL 1.14、100 万点。
`sh bench/run.sh` で自分でも計測できます):

| 操作 | C++ との比 |
|---|---|
| `from_array` / `to_array` | 約 1.0 倍 |
| PCD の保存 / 読み込み | 約 1.0 倍 |
| Python のループで点ごとに `cloud[i]` | **80 倍** |

一括転送と PCL の呼び出しはネイティブと同じ速度で動き、高くつくのは Python で
点ごとに回す場合だけです(1 点あたり約 85 ns)。配列や点群全体を扱う API を使い、
ループは PCL に任せてください。詳しくは [`bench/README.md`](bench/README.md)
を参照してください。

## pxd ファイルの再生成

```sh
pip install "git+https://github.com/sirokujira/cppast2autopxd.git"
python pxdgen/generate.py           # src/pcl/pxd/**/*.pxd を書き直す
python pxdgen/generate.py --check   # CI 用: コミット済みの pxd が古ければ失敗する
python pxdgen/check_pcl.py          # 全宣言をインストール済みの PCL と照合する
```

`src/pcl/pxd/` は PCL 自身のディレクトリ構成をそのまま写しています。PCL には
`kdtree/kdtree.h` と `Search/kdtree.h`、`common/common.h` と
`visualization/common/common.h` などが両方あるため、フラットな構成では名前が
衝突します。

PCL をさらにラップするには:

1. `pxdgen/headers/pcl/` のミラーヘッダーを拡張します(または、対応する本物の
   PCL ヘッダーのパスを写した新しいヘッダーを追加します)。
2. `pxdgen/modules/<group>.toml` に `[[headers]]` エントリを追加します(これらの
   ファイルには `[[headers]]` エントリだけを書きます。生成器の設定は
   `pxdgen/pcl_headers.toml` に一度だけ書くので、ずれることがありません)。
3. `python pxdgen/generate.py` を実行します。
4. 新しい宣言を `.pyx` モジュールから使い、そのモジュール名を
   `src/pcl/CMakeLists.txt` の一覧に追加し、テストを書きます。

`cppast2autopxd <header> --scaffold` は、出発点となる `.pyx`(所有ポインター、
コンストラクター / デストラクター、基本型のメソッドは転送済み、それ以外は TODO
コメント)を生成するので、ラッパー層を白紙からではなく動くコードから書き始め
られます。

## テスト

```sh
pytest tests/test_pxd_pipeline.py   # PCL 不要: 生成 + トランスパイル
pip install . && pytest tests/      # ランタイムテスト一式(PCL が必要)
```

## ライセンス

MIT License(`LICENSE` を参照)。
