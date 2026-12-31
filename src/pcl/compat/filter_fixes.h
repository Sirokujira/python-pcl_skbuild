// Filters whose answer is wrong in the older supported PCL versions.
//
// - CropHull, 3-D, crop_outside = false, returns EVERY point in 1.11 (the
//   hull test guards only the other branch; fixed in 1.12).
// - LocalMaximum returns, for the default (non-negative) output, only the
//   points it happened to visit on their own: the neighbours of a maximum
//   are skipped without being written (fixed in 1.13). The maxima
//   themselves, the negative output, are right.
//
// Either way the other half of the answer is right, so the wrong half is
// taken as its complement.
#pragma once

#include <vector>

#include <pcl/common/point_tests.h>
#include <pcl/filters/crop_hull.h>
#include <pcl/filters/local_maximum.h>
#include <pcl/pcl_config.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace pclcompat {

/// The points of `in` whose index is not in `indices`.
inline void copyOthers(const pcl::PointCloud<pcl::PointXYZ>& in,
                       const pcl::Indices& indices, bool keep_nan,
                       pcl::PointCloud<pcl::PointXYZ>& out) {
    std::vector<bool> listed(in.size(), false);
    for (const auto index : indices) {
        listed[index] = true;
    }
    pcl::PointCloud<pcl::PointXYZ> kept;
    kept.header = in.header;
    for (std::size_t i = 0; i < in.size(); ++i) {
        if (!listed[i] && (keep_nan || pcl::isFinite(in[i]))) {
            kept.push_back(in[i]);
        }
    }
    kept.is_dense = in.is_dense;
    out = kept;
}

/// CropHull::filter; `crop_outside` is what setCropOutside was given.
inline void cropHull(pcl::CropHull<pcl::PointXYZ>& crop, bool crop_outside,
                     pcl::PointCloud<pcl::PointXYZ>& out) {
#if PCL_VERSION_COMPARE(<, 1, 12, 0)
    if (!crop_outside) {
        pcl::Indices inside;
        crop.setCropOutside(true);
        crop.filter(inside);
        crop.setCropOutside(false);
        copyOthers(*crop.getInputCloud(), inside, true, out);
        return;
    }
#endif
    (void)crop_outside;
    crop.filter(out);
}

/// LocalMaximum::filter.
inline void localMaximum(pcl::LocalMaximum<pcl::PointXYZ>& filter,
                         pcl::PointCloud<pcl::PointXYZ>& out) {
#if PCL_VERSION_COMPARE(<, 1, 13, 0)
    if (!filter.getNegative()) {
        pcl::Indices maxima;
        filter.setNegative(true);
        filter.filter(maxima);
        filter.setNegative(false);
        copyOthers(*filter.getInputCloud(), maxima, false, out);
        return;
    }
#endif
    filter.filter(out);
}

}  // namespace pclcompat
