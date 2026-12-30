// What PCL leaves unchecked about its input, checked here.
//
// `is_dense` promises that a cloud holds no NaN / Inf point, and PCL's
// algorithms skip their own validity tests when it is set. Nothing in
// PCL computes it for a cloud filled by hand, so updateDense does.
//
// Many algorithms do not look at the flag at all: ICP, the clustering
// and region growing classes and others hand every point to a kd-tree
// whose search asserts that the point is finite, which ends the process
// (Debian and Ubuntu build PCL with assertions on; without them the
// search answers with garbage). Others dereference an input that was
// never set. requireInput / requirePoints turn both into an exception:
// std::runtime_error (RuntimeError) for a missing input,
// std::invalid_argument (ValueError) for unusable points.
//
// Parameters are the other half. requireGrid / requireOctree refuse a
// cell size the cloud does not fit (PCL doubles its octree until the
// point is inside, which never ends once a double or an int runs out of
// digits), and requireInput refuses a feature estimator whose search is
// not set, or set twice: PCL logs that and returns an empty cloud.
//
// Inputs also have to fit each other. requireInput compares the normals
// an algorithm holds with its points at the moment of the call, since
// both clouds are shared with Python and can be refilled in between.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/common/point_tests.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace pcl {
template <typename PointInT, typename PointOutT>
class Feature;
}

namespace pclcompat {

template <typename PointT>
bool isFinitePoint(const PointT& point) {
    return pcl::isFinite(point);
}

/// Set `is_dense` to what it claims: every point is finite.
template <typename PointT>
void updateDense(pcl::PointCloud<PointT>& cloud) {
    cloud.is_dense = true;
    for (const auto& point : cloud) {
        if (!pcl::isFinite(point)) {
            cloud.is_dense = false;
            return;
        }
    }
}

/// Throw unless `cloud` has at least `minimum` finite points and, with
/// `all_finite`, no others.
template <typename PointT>
void requirePoints(const pcl::PointCloud<PointT>& cloud, const std::string& who,
                   std::size_t minimum, bool all_finite) {
    std::size_t finite = 0;
    for (const auto& point : cloud) {
        if (pcl::isFinite(point)) {
            ++finite;
        }
    }
    if (all_finite && finite != cloud.size()) {
        throw std::invalid_argument(
            who + ": " + std::to_string(cloud.size() - finite) + " of " +
            std::to_string(cloud.size()) +
            " points are NaN or infinite, which PCL does not check for here; "
            "drop them first with remove_nan()");
    }
    if (finite < minimum) {
        throw std::invalid_argument(who + ": needs at least " + std::to_string(minimum) +
                                    " finite point(s), got " + std::to_string(finite));
    }
}

/// Feature::initCompute() wants exactly one of k and radius, and hands
/// its search tree the cloud only when the pointer is a new one: after
/// the same cloud is refilled it would search the tree of the old points.
inline void requireSearch(const void*, const std::string&) {}
template <typename PointInT, typename PointOutT>
void requireSearch(const pcl::Feature<PointInT, PointOutT>* feature, const std::string& who) {
    const int k = feature->getKSearch();
    const double radius = feature->getRadiusSearch();
    if (k < 0 || !(radius >= 0.0)) {
        throw std::invalid_argument(who + ": the search radius and k must not be negative or NaN");
    }
    if (k == 0 && radius == 0.0) {
        throw std::runtime_error(
            who + ": no neighbourhood; call set_KSearch() or set_RadiusSearch() first");
    }
    if (k != 0 && radius != 0.0) {
        throw std::runtime_error(
            who + ": both k and a search radius are set; set one of them to 0");
    }
    const auto tree = const_cast<pcl::Feature<PointInT, PointOutT>*>(feature)->getSearchMethod();
    const auto input = feature->getInputCloud();
    const auto surface = feature->getSearchSurface() ? feature->getSearchSurface() : input;
    if (tree && surface && !surface->empty() && tree->getInputCloud() == surface) {
        tree->setInputCloud(surface);
    }
}

// The normals an algorithm holds: getInputNormals(), getNormals(), or a
// null pointer for one that takes none. TrajkovicKeypoint3D's getter is
// declared void, so it counts as one of the latter.
template <typename AlgorithmT>
auto normalsOf(AlgorithmT& algorithm, int) -> decltype(algorithm.getInputNormals()) {
    return algorithm.getInputNormals();
}
template <typename AlgorithmT>
auto normalsOf(AlgorithmT& algorithm, long)
    -> std::enable_if_t<!std::is_void<decltype(algorithm.getNormals())>::value,
                        decltype(algorithm.getNormals())> {
    return algorithm.getNormals();
}
template <typename AlgorithmT>
std::shared_ptr<const pcl::PointCloud<pcl::Normal>> normalsOf(AlgorithmT&, ...) {
    return nullptr;
}

/// The cloud a feature's normals belong to: its search surface when one
/// was set.
inline std::size_t surfaceSize(const void*, std::size_t input) { return input; }
template <typename PointInT, typename PointOutT>
std::size_t surfaceSize(const pcl::Feature<PointInT, PointOutT>* feature, std::size_t input) {
    const auto surface = feature->getSearchSurface();
    return surface ? surface->size() : input;
}

/// Throw unless the normals an algorithm holds, if any, pair up with its
/// points. PCL reads them by point index: some classes read past the end
/// of a shorter cloud, some log an error and return nothing, and some
/// pair every point with another point's normal.
template <typename AlgorithmT>
void requireNormals(const AlgorithmT& algorithm, const std::string& who) {
    const auto normals = normalsOf(const_cast<AlgorithmT&>(algorithm), 0);
    const auto cloud = algorithm.getInputCloud();
    if (!normals || !cloud) {
        return;
    }
    const std::size_t points = surfaceSize(&algorithm, cloud->size());
    if (normals->size() != points) {
        throw std::invalid_argument(who + ": needs one normal per point, got " +
                                    std::to_string(normals->size()) + " normals for " +
                                    std::to_string(points) + " points");
    }
}

/// Throw unless the algorithm's input is still an image: a cloud that
/// was organized when it was set can have been refilled since.
template <typename AlgorithmT>
void requireOrganized(const AlgorithmT& algorithm, const std::string& who) {
    const auto cloud = algorithm.getInputCloud();
    if (!cloud) {
        throw std::runtime_error(who + ": no input cloud; call set_InputCloud() first");
    }
    if (cloud->height < 2 || cloud->width < 1 ||
        cloud->size() != static_cast<std::size_t>(cloud->width) * cloud->height) {
        throw std::invalid_argument(who + ": needs an organized cloud (height > 1), got " +
                                    std::to_string(cloud->width) + " x " +
                                    std::to_string(cloud->height) + " with " +
                                    std::to_string(cloud->size()) + " points");
    }
    requireNormals(algorithm, who);
}

/// The normals of an organized cloud, in its shape. The classes that
/// address them by (column, row) go by the normals' own width, and
/// normals that came from an (n, 4) array are a single row.
template <typename NormalT, typename PointT>
std::shared_ptr<pcl::PointCloud<NormalT>> normalsAsImage(const pcl::PointCloud<NormalT>& normals,
                                                         const pcl::PointCloud<PointT>& cloud,
                                                         const std::string& who) {
    if (normals.size() != cloud.size()) {
        throw std::invalid_argument(who + ": needs one normal per point, got " +
                                    std::to_string(normals.size()) + " normals for " +
                                    std::to_string(cloud.size()) + " points");
    }
    auto image = std::make_shared<pcl::PointCloud<NormalT>>(normals);
    image->width = cloud.width;
    image->height = cloud.height;
    return image;
}

/// requirePoints on the cloud an algorithm was given, or throw when it
/// was given none.
template <typename AlgorithmT>
void requireInput(const AlgorithmT& algorithm, const std::string& who, std::size_t minimum,
                  bool all_finite) {
    const auto cloud = algorithm.getInputCloud();
    if (!cloud) {
        throw std::runtime_error(who + ": no input cloud; call set_InputCloud() first");
    }
    if (cloud->empty() && minimum > 0) {
        throw std::runtime_error(who + ": the input cloud is empty");
    }
    requirePoints(*cloud, who, minimum, all_finite);
    requireSearch(&algorithm, who);
    requireNormals(algorithm, who);
}

/// Limit an algorithm to its finite points, whose indices go to `kept`.
/// For the classes that hand every point they are given to a kd-tree or
/// to qhull; their output then has one entry per kept point, or none.
template <typename AlgorithmT>
void useFinitePoints(AlgorithmT& algorithm, std::vector<int>& kept) {
    kept.clear();
    const auto cloud = algorithm.getInputCloud();
    for (std::size_t i = 0; i < cloud->size(); ++i) {
        if (pcl::isFinite((*cloud)[i])) {
            kept.push_back(static_cast<int>(i));
        }
    }
    algorithm.setIndices(std::make_shared<std::vector<int>>(kept));
}

/// The box around some points, grown point by point.
struct Extent {
    double lo[3] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
    double hi[3] = {-std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};

    void add(double x, double y, double z) {
        const double p[3] = {x, y, z};
        for (int i = 0; i < 3; ++i) {
            lo[i] = std::min(lo[i], p[i]);
            hi[i] = std::max(hi[i], p[i]);
        }
    }
    template <typename PointT>
    void add(const pcl::PointCloud<PointT>& cloud) {
        for (const auto& p : cloud) {
            if (pcl::isFinite(p)) {
                add(p.x, p.y, p.z);
            }
        }
    }
    double side() const {
        return std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 0.0});
    }
    /// The largest coordinate, 0 when there is no point.
    double farthest() const {
        double most = 0.0;
        for (int i = 0; i < 3; ++i) {
            if (lo[i] <= hi[i]) {
                most = std::max({most, std::abs(lo[i]), std::abs(hi[i])});
            }
        }
        return most;
    }
};

/// Throw unless `cell` is a usable size and at most `most` cells cover
/// `extent` along an axis. Coordinates must also be worth less than 2^50
/// cells, or adding one cell to them changes nothing.
inline void requireCells(const Extent& extent, double cell, double most,
                         const std::string& who) {
    if (!(cell > 0.0) || !std::isfinite(cell)) {
        throw std::invalid_argument(who + ": the cell size must be positive and finite");
    }
    const double cells = extent.side() / cell;
    if (!(cells <= most) || !(extent.farthest() / cell < 1125899906842624.0)) {
        throw std::invalid_argument(who + ": a cell size of " + std::to_string(cell) +
                                    " is too small for these points (" +
                                    std::to_string(cells) + " cells along one axis, at most " +
                                    std::to_string(static_cast<long long>(most)) + ")");
    }
}

/// requireCells for the cloud's own box.
template <typename PointT>
void requireGrid(const pcl::PointCloud<PointT>& cloud, double cell, double most,
                 const std::string& who) {
    Extent extent;
    extent.add(cloud);
    requireCells(extent, cell, most, who);
}

/// FastBilateralFilter allocates image / sigma_s x depth / sigma_r cells,
/// twice.
template <typename FilterT>
void requireBilateralGrid(const FilterT& filter) {
    requireInput(filter, "FastBilateralFilter", 0, false);
    const auto& cloud = *filter.getInputCloud();
    double lo = std::numeric_limits<double>::infinity();
    double hi = -lo;
    for (const auto& p : cloud) {
        if (std::isfinite(p.z)) {
            lo = std::min(lo, static_cast<double>(p.z));
            hi = std::max(hi, static_cast<double>(p.z));
        }
    }
    if (lo > hi) {
        return;
    }
    const double cells = (cloud.width / filter.getSigmaS() + 5.0) *
                         (cloud.height / filter.getSigmaS() + 5.0) *
                         ((hi - lo) / filter.getSigmaR() + 5.0);
    if (!(cells < 5e8)) {
        throw std::invalid_argument(
            "FastBilateralFilter: sigma_s and sigma_r are too small for this image (" +
            std::to_string(cells) + " cells)");
    }
}

/// An octree keeps its width as `1 << depth` in an int, and doubles from
/// its first voxel, so it can end up twice as wide as the points: 2^29
/// voxels along an axis leave room for that.
constexpr double kOctreeCells = 536870912.0;

/// Throw unless `octree` can grow to hold the box as well as what it
/// already covers.
template <typename OctreeT>
void requireOctreeBox(const OctreeT& octree, double x0, double y0, double z0, double x1,
                      double y1, double z1) {
    if (!std::isfinite(x0 + y0 + z0 + x1 + y1 + z1)) {
        throw std::invalid_argument("octree: the coordinates must be finite");
    }
    Extent extent;
    double a, b, c, d, e, f;
    octree.getBoundingBox(a, b, c, d, e, f);
    if (a < d) {  // all zero until the first point
        extent.add(a, b, c);
        extent.add(d, e, f);
    }
    extent.add(x0, y0, z0);
    extent.add(x1, y1, z1);
    requireCells(extent, octree.getResolution(), kOctreeCells, "octree");
}

/// The same for the octree's input cloud.
template <typename OctreeT>
void requireOctree(const OctreeT& octree) {
    requireInput(octree, "octree", 0, false);
    Extent extent;
    extent.add(*octree.getInputCloud());
    if (extent.lo[0] <= extent.hi[0]) {
        requireOctreeBox(octree, extent.lo[0], extent.lo[1], extent.lo[2], extent.hi[0],
                         extent.hi[1], extent.hi[2]);
    }
}

/// The finite points of `in`, and the index each one had. PCL's
/// removeNaNFromPointCloud copies everything when `in` is flagged dense.
template <typename PointT>
void keepFinite(const pcl::PointCloud<PointT>& in, pcl::PointCloud<PointT>& out,
                std::vector<int>& kept) {
    out.clear();
    kept.clear();
    for (std::size_t i = 0; i < in.size(); ++i) {
        if (pcl::isFinite(in[i])) {
            out.push_back(in[i]);
            kept.push_back(static_cast<int>(i));
        }
    }
    out.is_dense = true;
}

/// Throw when all finite points lie on one line. ESFEstimation draws
/// random triples until it has 20,000 whose squared area exceeds 0.001
/// (with the cloud scaled to a radius of 32), so without one such triple
/// it never returns.
template <typename AlgorithmT>
void requireNotCollinear(const AlgorithmT& algorithm, const std::string& who) {
    std::vector<Eigen::Vector3d> points;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto& p : *algorithm.getInputCloud()) {
        if (pcl::isFinite(p)) {
            points.emplace_back(p.x, p.y, p.z);
            mean += points.back();
        }
    }
    if (!points.empty()) {
        mean /= static_cast<double>(points.size());
        const auto farthest = [&](const Eigen::Vector3d& from) {
            return *std::max_element(points.begin(), points.end(),
                                     [&](const Eigen::Vector3d& l, const Eigen::Vector3d& r) {
                                         return (l - from).squaredNorm() <
                                                (r - from).squaredNorm();
                                     });
        };
        const Eigen::Vector3d a = farthest(mean);
        const Eigen::Vector3d ab = farthest(a) - a;
        double area = 0.0;
        for (const auto& p : points) {
            area = std::max(area, 0.5 * ab.cross(p - a).norm());
        }
        const double radius = (a - mean).norm();
        const double scale = radius > 0.0 ? 32.0 / radius : 0.0;
        area *= scale * scale;
        if (area * area > 0.001) {
            return;
        }
    }
    throw std::invalid_argument(who + ": needs three points that are not on one line");
}

}  // namespace pclcompat
