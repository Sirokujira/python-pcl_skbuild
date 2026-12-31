// Mirror header: self-contained stand-in for the C++ shim at
// src/pcl/compat/filter_fixes.h, which corrects two filters in the older
// supported PCL versions.
#pragma once

#include <pcl/filters/crop_hull.h>
#include <pcl/filters/local_maximum.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace pclcompat {

// filter(); `crop_outside` is what setCropOutside was given.
void cropHull(pcl::CropHull<pcl::PointXYZ>& crop, bool crop_outside,
              pcl::PointCloud<pcl::PointXYZ>& out);

void localMaximum(pcl::LocalMaximum<pcl::PointXYZ>& filter,
                  pcl::PointCloud<pcl::PointXYZ>& out);

}  // namespace pclcompat
