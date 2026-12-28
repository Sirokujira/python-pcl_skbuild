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
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/common/point_tests.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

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
